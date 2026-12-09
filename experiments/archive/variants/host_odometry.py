"""Estimate one-second displacement from successive disjoint passive RF histories."""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from combined_history import ROOT, evaluate, load_sources, reference, infer, transform
from combined_history_chronology import windows

OUT=ROOT/"host-odometry"
SECOND=1_000_000


def sources(chrono):
    if not chrono:
        rows,training,audit=load_sources()
        stamps=np.array([r[0] for r in rows])
        labels=np.array([r[1] for r in rows])
        xy=np.empty((len(rows),2))
        for role in ("train","validation","test"):
            mask=labels==role
            xy[mask]=np.stack([training[t] for t in stamps[mask]]) if role=="train" else reference(stamps[mask],role)
        return stamps,labels,xy,np.array([r[2] for r in rows]),[r[3] for r in rows],np.array([r[4] for r in rows]),audit
    splits=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    rows=[]
    assigned={}
    for role,paths in splits.items():
        label="validation" if role=="val" else role
        subset,used=windows(paths,label=="train")
        assigned[label]=used
        rows.extend((t,label,xy,extra,feat) for t,xy,extra,feat in subset)
    for a in assigned:
        for b in assigned:
            if a!=b: assert assigned[a].isdisjoint(assigned[b])
    # Chronology inputs come from separate files with a temporal guard on both boundaries.
    # Determine complete contiguous histories directly from the same RF clocks.
    depths={}
    for paths in splits.values():
        for p in paths:
            with np.load(p) as data:
                t=data["elapsed_us"]
            start=np.maximum.accumulate(np.where(np.r_[True,np.diff(t)!=25000],np.arange(len(t)),0))
            depths.update(zip(t,np.minimum(40,1+np.arange(len(t))-start)))
    rows.sort(key=lambda r:r[0])
    return (np.array([r[0] for r in rows]),np.array([r[1] for r in rows]),np.stack([r[2] for r in rows]),
            np.array([r[3] for r in rows]),[r[4] for r in rows],np.array([depths[r[0]] for r in rows]),
            dict(pairwise_shared_frames=0))


def pair_index(ts,role,depth):
    index={t:i for i,t in enumerate(ts)}
    prev=np.array([index.get(t-SECOND,-1) for t in ts])
    exists=(prev>=0)&(role==role[prev])&(depth==40)&(depth[prev]==40)
    prev[~exists]=-1
    return prev


def causal_fuse(fixes,delta,previous,carry):
    output=fixes.copy()
    for i,j in enumerate(previous):
        if j>=0:
            output[i]=(1-carry)*fixes[i]+carry*(output[j]+delta[i])
    return output


def delta_errors(x,y):
    return dict(count=len(y),rmse_m=float(np.sqrt(np.mean(np.sum((x-y)**2,axis=1)))),
                baseline_stationary_rmse_m=float(np.sqrt(np.mean(np.sum(y**2,axis=1)))),
                median_m=float(np.median(np.linalg.norm(x-y,axis=1))),
                mean_dot=float(np.mean(np.sum(x*y,axis=1))))


def test(chrono=False):
    ts,roles,truth,extra,feat,depth,audit=sources(chrono)
    prev=pair_index(ts,roles,depth)
    use={role:np.flatnonzero((prev>=0)&(roles==role)) for role in ("train","validation","test")}
    tr,v,te=[use[k] for k in use]
    y=truth[tr]-truth[prev[tr]]
    assert np.all(ts[tr]-ts[prev[tr]]==SECOND)
    prefix="chronology-" if chrono else ""
    with np.load(ROOT/("combined-history/"+prefix+"model.npz")) as data:
        model=dict(data)
    fixes=infer(model,feat)
    # For the non-overlapping one-second inputs, features concatenate relative
    # RSSI, fading quantiles, per-anchor CSI and their relative changes.
    z=np.concatenate([transform(np.array([r[b] for r in feat]),model[b+"_center"],model[b+"_scale"],b)*np.sqrt(w)
                      for b,w in zip(model["blocks"],model["block_weights"])],axis=1)
    d=z-z[np.clip(prev,0,None)]
    mid=(z+z[np.clip(prev,0,None)])/2
    delta_dist=cdist(d,d[tr],"sqeuclidean")
    reverse_dist=cdist(d,-d[tr],"sqeuclidean")
    mid_dist=cdist(mid,mid[tr],"sqeuclidean")
    # Antisymmetric kernel ensures zero displacement for unchanged RF input
    # and reverses the sign of the estimate when packet windows are swapped.
    regular=np.where(extra[tr]|extra[prev[tr]],2.85,1.)
    best=None
    for w in (.4,.8,1.6):
        for m in (.8,2.,np.inf):
            g=.5*(np.exp(-delta_dist/(2*w*w))-np.exp(-reverse_dist/(2*w*w)))
            if np.isfinite(m):
                g*=np.exp(-mid_dist/(2*m*m))
            for ridge in (.04,.2,1.):
                coeff=solve(g[tr]+np.diag(regular*ridge),y,assume_a="pos")
                dv=g[v]@coeff
                stats=delta_errors(dv,truth[v]-truth[prev[v]])
                if best is None or stats["rmse_m"]<best[0]:
                    best=stats["rmse_m"],dict(displacement_width=w,location_context_width=float(m) if np.isfinite(m) else None,ridge=ridge),coeff,g,stats
    _,cfg,coeff,g,val_delta=best
    delta=g@coeff
    valid_idx=np.flatnonzero(roles=="validation")
    best=None
    for carry in (0,.2,.4,.6,.8,.9):
        guess=causal_fuse(fixes,delta,prev,carry)
        stats=evaluate(guess[valid_idx],truth[valid_idx])
        if best is None or stats["selection_score"]<best[0]:
            best=stats["selection_score"],carry,stats,guess
    _,carry,vmet,pred=best
    cfg["carry"]=carry
    cfg["training_pairs"]=len(tr)
    cfg["interpolated_training_pairs"]=int(np.sum(extra[tr]|extra[prev[tr]]))
    (OUT/(prefix+"selection.json")).write_text(json.dumps(dict(config=cfg,validation=vmet,validation_displacement=val_delta),indent=2))
    ti=np.flatnonzero(roles=="test")
    with np.load(ROOT/("combined-history/"+prefix+"predictions.npz")) as prior:
        np.testing.assert_array_equal(ts[ti],prior["epochs"])
        np.testing.assert_allclose(fixes[ti],prior["pred"],rtol=0,atol=1e-6)
    stats=dict(selection=cfg,validation=vmet,test=evaluate(pred[ti],truth[ti]),base_validation=evaluate(fixes[valid_idx],truth[valid_idx]),
               base_test=evaluate(fixes[ti],truth[ti]),validation_displacement=val_delta,
               test_displacement=delta_errors(delta[te],truth[te]-truth[prev[te]]),
               zero_motion_same_carry_test=evaluate(causal_fuse(fixes,delta*0,prev,carry)[ti],truth[ti]),isolation=audit)
    np.savez_compressed(OUT/(prefix+"predictions.npz"),epochs=ts[ti],pred=pred[ti],truth=truth[ti],delta=delta[te],
                        delta_epochs=ts[te],delta_truth=truth[te]-truth[prev[te]],val_epochs=ts[valid_idx],
                        val_pred=pred[valid_idx],val_truth=truth[valid_idx])
    np.savez_compressed(OUT/(prefix+"model.npz"),change=d[tr],context=mid[tr],coefficients=coeff,**{
        k:v for k,v in cfg.items() if v is not None})
    (OUT/(prefix+"results.json")).write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    test()
    test(True)
