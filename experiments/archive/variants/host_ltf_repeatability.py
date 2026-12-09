"""Training-only diagnostic of residual LTF shape repeatability on revisits."""
import csv,json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from combined_history import ROOT
from host_ltf import load, aggregate, OUT

def main():
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    with (ROOT/"spatial-split.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r['role']=='train']
    ts=np.array([int(r["elapsed_us"]) for r in rows])
    xy=np.array([[float(r["x_m"]),float(r["y_m"])] for r in rows])
    d, _=load(paths,{"train":ts})
    x,m,c=d["train"]
    blocks=aggregate(x,m,c)
    distances=[]
    for name in ["mean","variation","band"]:
        v=blocks[name]
        lo,hi=np.percentile(v,[10,90],axis=0)
        z=(v-np.median(v,axis=0))/np.maximum((hi-lo)/2.56,.002)
        distances.append(pdist(np.clip(z,-6,6))/np.sqrt(v.shape[1]))
    drf=np.sqrt(np.mean(np.square(distances),axis=0))
    # Base packet encoder first field is per-packet RSSI in dBm/10 with offset.
    levels=np.nanmedian(np.where(m,x[...,0],np.nan),axis=1)
    levels-=levels.mean(1,keepdims=True)
    rssi=pdist(levels)*10/2
    inds=pdist(ts[:,None])>10_000_000
    dx=pdist(xy)
    def q(mask):
        valid=inds&mask
        return dict(pairs=int(valid.sum()),median_normalized_residual_distance=float(np.median(drf[valid])),
                    median_physical_distance_m=float(np.median(dx[valid])))
    sample=inds&(rssi<2.5)
    report=dict(per_pair_time_gap_s=10,spearman_residual_vs_xy=float(spearmanr(drf[inds],dx[inds]).statistic),
                median_residual_close_revisits=q(dx<1),median_residual_far_revisits=q(dx>8),
                similar_RSSI_near=q((rssi<2.5)&(dx<2)),similar_RSSI_far=q((rssi<2.5)&(dx>8)),
                spearman_given_within_2d5_db_rssi=float(spearmanr(drf[sample],dx[sample]).statistic))
    (OUT/"training-repeatability.json").write_text(json.dumps(report,indent=2))
    print(report)

if __name__=="__main__":
    main()
