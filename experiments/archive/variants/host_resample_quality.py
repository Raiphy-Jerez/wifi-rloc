"""Probe whether hop-deletion prediction scatter identifies unreliable RF measurements."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from host_resample import OUT,BASE,load,windows,predict,draws,prepared


def measure(data,nets,role):
    w,s,t,y=windows(data,role)
    xy=predict(nets,w,s)
    draws_xy=np.stack([predict(nets,h,s) for h in draws(w,"hop_jackknife")])
    scatter=np.sqrt(((draws_xy-xy[None])**2).sum(-1).mean(0))
    error=np.linalg.norm(xy-y,axis=1)
    return t,scatter,error


def main():
    torch.set_num_threads(2)
    r={}
    for tag in ("spatial","chrono"):
        nets=load(tag); d=prepared(chrono=tag=="chrono")
        t,s,e=measure(d,nets,"test")
        r[tag]=dict(count=len(e),rank_correlation=float(spearmanr(s,e).statistic),
                    scatter_median_m=float(np.median(s)),actual_median_m=float(np.median(e)),
                    high_scatter_quartile_median_m=float(np.median(e[s>=np.quantile(s,.75)])),
                    lower_scatter_quartiles_median_m=float(np.median(e[s<np.quantile(s,.75)])))
        np.savez_compressed(OUT/f"{tag}-hop-scatter.npz",epochs=t,scatter_m=s,error_m=e)
    (OUT/"quality.json").write_text(json.dumps(r,indent=2))
    print(r,flush=True)


if __name__=="__main__":main()
