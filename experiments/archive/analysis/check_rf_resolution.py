"""Measure how accurately passive RF discriminates separations below and above one meter on the labeled track."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from scipy.spatial.distance import cdist

HERE=(Path.cwd() / "analysis")
EXP=Path.cwd()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "variants"))
from host_mixture import frozen_features
from host_sim_metric import prepared


def estimate():
    torch.set_num_threads(2)
    ds=prepared()
    tr=np.where((ds["role"]=="train")&~ds["pseudo"])[0]
    t=ds["t"][tr]
    xy=ds["xy"][tr].numpy()
    keep=np.triu((abs(t[:,None]-t)>10e6),1)
    geo=cdist(xy,xy)
    feat=frozen_features(ds)
    radio=[]
    for v in feat:
        z=v[tr]
        q=np.percentile(z,[10,50,90],axis=0)
        x=(z-q[1])/np.maximum((q[2]-q[0])/2.56,.08)
        radio.append(cdist(x/np.sqrt(x.shape[1]),x/np.sqrt(x.shape[1])))
    d=np.mean(radio,axis=0)
    bins=np.array([0,.5,1,2,4,8,12,20,40])
    result=[]
    for lo,hi in zip(bins,bins[1:]):
        a,b=np.where(keep&(geo>=lo)&(geo<hi))
        idx=np.floor((xy[a]+xy[b])/4).astype(int) # midpoint in a 2m cell
        unique,ii=np.unique(idx,axis=0,return_inverse=True)
        cell_medians=np.array([np.median(d[a[ii==i],b[ii==i]]) for i in range(len(unique))])
        if len(cell_medians):
            quant=np.quantile(cell_medians,[.10,.50,.90])
            result.append(dict(dist_m=[lo,hi],pairs=len(a),midpoint_cells=len(unique),p10=quant[0],median=quant[1],p90=quant[2]))
    # With each position occupied by just one pass, far apart same-visit samples can
    # exaggerate apparent spatial information. Report this as descriptive training evidence.
    data=dict(basis="Synthetic-only frozen encoder normalized on training rows. Every pair uses two measured training fixes separated by >10 s. Each occupied midpoint cell contributes once within each distance bin. Multiple pairs share fixes. A dimensionless distance is reported; no localization error is inferred.",bins=result)
    (HERE/"rf-resolution.json").write_text(json.dumps(data,indent=2)+"\n")
    return result


if __name__=="__main__":
    print(estimate())
