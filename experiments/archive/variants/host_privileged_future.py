"""Gate a future-view teacher on grouped training cells before distilling its OOF posterior."""
from collections import Counter
import csv
import json

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import softmax
import torch

from host_mixture import frozen_features
from host_sim_metric import FIELD,FRAME,packet_features,geometry,prepared
from host_ordinal import report
from host_spectral import ROOT

OUT=FIELD/"host-privileged-future"
SEED=8457
LENGTH=40
STEP=20
SIGNAL_SD=2.5
TEACHER_WEIGHT=.40


def training_register(chrono):
    if not chrono:
        with (FIELD/"spatial-split.csv").open() as f:
            registry={int(r["elapsed_us"]):np.array([float(r["x_m"]),float(r["y_m"])]) for r in csv.DictReader(f) if r["role"]=="train"}
        paths=json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]
    else:
        registry=None
        paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["train"]
    return registry,paths


def collect(chrono):
    registry,paths=training_register(chrono)
    rows=[]
    for path in paths:
        with np.load(path) as f:
            ts=f["elapsed_us"];mask=f["mask"][:,:4]
            if registry is None:
                # Chronological manifest is explicitly restricted to training captures.
                target=f["target"];ends=np.flatnonzero(np.isfinite(target).all(1))
                loc={int(i):target[i,:2] for i in ends}
            else:
                ends=np.flatnonzero(np.isin(ts,list(registry)))
                loc={int(i):registry[int(ts[i])] for i in ends}
            good=[];owned=np.zeros(len(ts),bool)
            for i in ends:
                if i<39 or np.any(np.diff(ts[i-39:i+1])!=FRAME) or not mask[i-15:i+1].any(0).all():continue
                owned[i-39:i+1]=True;good.append(i)
            if not good:continue
            cut=np.flatnonzero(owned)
            # Extract descriptors only on the union of actual RF frames already
            # used in measured training windows. All other packets are excluded.
            packet={k:f[k][cut] for k in ("mask","raw","channel","length","meta")}
            fn,_=packet_features(packet)
            site=geometry(packet);yo=site[:,1].argsort()
            order=np.r_[yo[:2][np.argsort(site[yo[:2],0])],yo[2:][np.argsort(site[yo[2:],0])]]
            vals=np.zeros((len(ts),4,fn.shape[-1]),dtype=fn.dtype);vals[cut]=fn[:,order]
        for i in good:
            if i+20>=len(ts) or not owned[i-19:i+21].all() or np.any(np.diff(ts[i-39:i+21])!=FRAME):continue
            ca=vals[i-39:i+1];ce=vals[i-19:i+21]
            if not ce[:,:, -1].any(0).all():continue
            rows.append((ts[i],loc[i],ca.copy(),ce.copy(),site[order],ts[i-39],ts[i+20]))
    rows.sort(key=lambda r:r[0])
    t,y,ca,ce,site,lo,hi=map(np.stack,zip(*rows))
    common=dict(t=t,xy=torch.from_numpy(y.astype("f")),site=torch.from_numpy(site.astype("f")))
    fb=lambda z:frozen_features(dict(common,windows=torch.from_numpy(z)))
    return t,y,fb(ca),fb(ce),lo,hi


def kernel(blocks,train):
    pieces=[]
    for weight,b in zip((.15,.3,.15,.3,.1),blocks):
        lim=np.percentile(b[train],[10,50,90],axis=0)
        z=np.clip((b-lim[1])/np.maximum((lim[2]-lim[0])/2.56,.07),-5,5)
        pieces.append(weight*cdist(z,z[train],"sqeuclidean")/z.shape[1])
    return np.exp(-sum(pieces)/(2*1.4**2))


def grid_axes():
    # Fixed project-site extents, in meters. No test coordinates enter the grid.
    return np.arange(-15,40,1.5)


def targets(xy):
    axis=grid_axes()
    raw=-.5*((axis[None,None]-xy[:,:,None])/SIGNAL_SD)**2
    return softmax(raw,axis=-1)


def predict(blocks,tr,xy,dist_targets):
    kn=kernel(blocks,tr)
    ct=Counter(map(tuple,np.floor(xy[tr]/2)))
    rw=np.sqrt([ct[tuple(c)] for c in np.floor(xy[tr]/2)])
    target=np.c_[xy[tr],dist_targets.reshape(len(tr),-1)]
    mean=target.mean(0)
    co=solve(kn[tr]+.075*np.diag(rw),target-mean,assume_a="pos")
    z=kn@co+mean
    # Project the (ridge-smoothed) training posterior to a proper probability row.
    prob=z[:,2:].reshape(len(z),2,-1).clip(0)
    prob/=prob.sum(-1,keepdims=True).clip(1e-8)
    return z[:,:2],prob


def teacher(chrono,gate):
    t,y,ca,ce,lo,hi=collect(chrono)
    cells=np.floor(y/2).astype(int)
    unique,inv=np.unique(cells,axis=0,return_inverse=True)
    rng=np.random.default_rng(SEED);fold=rng.permutation(len(unique))[inv]%4
    base=np.empty_like(y);priv=np.empty_like(y)
    soft=np.empty((len(t),2,len(grid_axes())));identical=np.empty_like(soft)
    audit=[]
    for f in range(4):
        val=np.flatnonzero(fold==f)
        # Training/query time support includes BOTH views: [-975,+500] ms.
        intersects=(lo[:,None]<=hi[val][None])&(hi[:,None]>=lo[val][None])
        tr=np.flatnonzero((fold!=f)&~intersects.any(1))
        assert not np.any(intersects[tr]) and not (set(map(tuple,cells[tr]))&set(map(tuple,cells[val])))
        target=targets(y[tr])
        a,aa=predict(ca,tr,y,target);b,bb=predict(ce,tr,y,target)
        base[val]=a[val];priv[val]=b[val];soft[val]=bb[val];identical[val]=aa[val]
        audit.append(dict(rows=len(tr),queries=len(val),reserved_cells=len(np.unique(cells[val],axis=0)),
            causal_rmse=report(a[val],y[val])["position_rmse"],centered_rmse=report(b[val],y[val])["position_rmse"]))
    stats={k:report(v,y) for k,v in (("causal",base),("centered",priv))}
    wins=sum(f["centered_rmse"]<f["causal_rmse"] for f in audit)
    # No student/field holdout is examined unless improvement generalizes across training cells.
    passed=(stats["centered"]["position_rmse"]<stats["causal"]["position_rmse"]
        and stats["centered"]["median_tail_score"]<stats["causal"]["median_tail_score"] and wins>=3)
    tag="chronology" if chrono else "spatial"
    (OUT/f"{tag}-teacher-check.json").write_text(json.dumps(dict(train_rows=len(t),unique_cells=len(unique),
        fold_audit=audit,metrics=stats,rmse_winning_folds=wins,teacher_pass=bool(passed)),indent=2))
    np.savez_compressed(OUT/f"{tag}-training-oof.npz",train_epochs=t,truth=y,fold=fold,causal=base,centered=priv,
            causal_distribution=identical,centered_distribution=soft,lower_bound=lo,upper_bound=hi)
    print(tag,len(t),[(k,round(v['position_rmse'],4),round(v['median_tail_score'],4)) for k,v in stats.items()],wins,passed,flush=True)
    return bool(passed) or not gate


if __name__=="__main__":
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    if teacher(False,True):
        teacher(True,False)
