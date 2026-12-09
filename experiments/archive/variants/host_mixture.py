"""Conditional mixture of local Gaussian affine predictions in a synthetic RF representation."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch

from host_sim_metric import Encoder, OUT as BASE, infer, prepared, evaluate
from combined_history import ROOT

OUT=ROOT/"host-mixture"


def frozen_features(ds):
    blocks=[]
    for seed in (31,73):
        net=Encoder()
        net.load_state_dict(torch.load(BASE/f"synthetic-seed-{seed}.pt",weights_only=True))
        # Encoders are frozen at the synthetic-only state for all inner and outer fits.
        pred, z, signal=infer(net, ds, np.arange(len(ds["t"])))
        blocks.extend([pred,z])
    return blocks+[signal]


def expert_groups(y,weights,n):
    center=[y[np.argmin(np.linalg.norm(y-np.average(y,weights=weights,axis=0),axis=1))]]
    for _ in range(1,n):
        far=cdist(y,center,"sqeuclidean").min(1)
        center.append(y[np.argmax(far*weights**.25)])
    center=np.asarray(center)
    for _ in range(16):
        label=cdist(y,center).argmin(1)
        center=np.stack([np.average(y[label==j],axis=0,weights=weights[label==j]) for j in range(n)])
    return label


def density_components(blocks, train, held, y, pseudo, experts):
    """Use broad, stable local affine experts at arbitrary XY; means can extrapolate."""
    z=[]
    for block,weight in zip(blocks,(.15,.3,.15,.3,.1)):
        sample=block[train]
        lo,hi=np.quantile(sample,[.1,.9],axis=0)
        v=np.clip((block-np.median(sample,axis=0))/np.maximum((hi-lo)/2.563,.07),-5,5)
        z.append(v*np.sqrt(weight/block.shape[1]))
    z=np.concatenate(z,axis=1)
    ty=y[train]
    cells=[tuple(c) for c in np.floor(ty/2)]
    counts=Counter(cells)
    weights=np.where(pseudo[train],.35,1)/np.sqrt([counts[c] for c in cells])
    groups=expert_groups(ty,weights,experts)
    d=cdist(z[held],z[train],"sqeuclidean")
    means=[]; conditional=[]; stds=[]
    for k in range(experts):
        idx=groups==k
        w=weights[idx]; w=w/w.sum()
        tx=z[train][idx]
        xbar=w@tx; ybar=w@ty[idx]
        dx=tx-xbar; dy=ty[idx]-ybar
        beta=solve(dx.T@(dx*w[:,None])+.008*np.eye(dx.shape[1]),dx.T@(dy*w[:,None]),assume_a="pos")
        mean=ybar+(z[held]-xbar)@beta
        residual=dy-dx@beta
        sigma=np.sqrt((w[:,None]*residual**2).sum(axis=0)+1.)
        conditional.append(d[:,idx]);means.append(mean);stds.append(sigma)
    return np.stack(means,axis=1),np.asarray(stds),conditional,[weights[groups==k] for k in range(experts)]


def decode(components,bw,decision,truth=None):
    means,sigmas,dist,cal_w=components
    # Density gate is fitted with training locations. Every component permits
    # extrapolated continuous XY and every query is covered.
    logp=[]
    for d,w in zip(dist,cal_w):
        v=-d/(2*bw**2)+np.log(w)[None,:]
        peak=v.max(1)
        logp.append(peak+np.log(np.exp(v-peak[:,None]).sum(1)))
    logp=np.stack(logp,axis=1)
    prob=np.exp(logp-logp.max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    mean=(means*prob[:,:,None]).sum(1)
    if decision=="mode":
        # Mean shift from every component mean, then select the highest-density candidate.
        candidates=means.copy()
        var=sigmas**2; vol=np.prod(sigmas,axis=1)
        def joint(c):
            norm=((c[:,:,None,:]-means[:,None,:,:])**2/var).sum(-1)
            return np.exp(-norm*.5)*prob[:,None,:]/vol
        for _ in range(8):
            weight=joint(candidates)[:,:,:,None]/var
            candidates=(weight*means[:,None,:,:]).sum(2)/weight.sum(2).clip(1e-20)
        idx=joint(candidates).sum(2).argmax(1)
        pred=candidates[np.arange(len(mean)),idx]
    else:
        pred=mean
    variance=(prob[:,:,None]*(sigmas**2+(means-mean[:,None,:])**2)).sum(1)
    radial=np.sqrt(variance.sum(1))
    return pred,radial


def fit_select(part):
    ds=prepared(chrono=part=="chrono")
    labels=ds["xy"].numpy()
    tr=np.flatnonzero(ds["role"]=="train"); tt=np.flatnonzero(ds["role"]=="test")
    vv=np.flatnonzero(ds["role"]=="validation")
    if part=="chrono" and not len(vv):
        # Earlier chronological prepared() does carry val as "validation" on archive versions.
        vv=np.flatnonzero(ds["role"]=="val")
    blocks=frozen_features(ds)
    t=ds["t"]
    xy=labels[tr]
    unique,inverse=np.unique(np.floor(xy/3),axis=0,return_inverse=True)
    fold=np.random.default_rng(4509).permutation(len(unique))[inverse]%4
    recipes=[(k,bw,rule) for k in (1,3,6) for bw in ((.7,) if k==1 else (.38,.75)) for rule in
             (("mean",) if k==1 else ("mean","mode"))]
    scores={recipe:[] for recipe in recipes}
    measured=~ds["pseudo"][tr]
    for f in range(4):
        protect=tr[fold==f]
        fit=tr[(fold!=f)&(np.abs(t[tr,None]-t[protect]).min(1)>=1.05e6)]
        # Even interpolation endpoints from the holdout fold cannot contribute a label.
        hold=tr[(fold==f)&measured]
        for k in (1,3,6):
            components=density_components(blocks,fit,hold,labels,ds["pseudo"],k)
            for recipe in recipes:
                if recipe[0]==k:
                    prediction,_=decode(components,*recipe[1:])
                    scores[recipe].extend(zip(hold,prediction))
    bests={}
    for recipe,samples in scores.items():
        idx=np.array([i for i,_ in samples]);pred=np.array([p for _,p in samples])
        stats=evaluate(pred,labels[idx]); key="single" if recipe[0]==1 else "mixture"
        if key not in bests or stats["selection_score"] < bests[key][0]:
            bests[key]=(stats["selection_score"],recipe,stats)
    cfgs={k:dict(experts=r[1][0],width=r[1][1],decision=r[1][2],oof=r[2]) for k,r in bests.items()}
    OUT.mkdir(exist_ok=True)
    (OUT/f"{part}-selection.json").write_text(json.dumps(cfgs,indent=2))
    result={}; bundle=dict(epochs=t[tt],truth=labels[tt],val_epochs=t[vv],val_truth=labels[vv])
    for key,(_,recipe,metrics) in bests.items():
        held=np.r_[vv,tt]
        comp=density_components(blocks,tr,held,labels,ds["pseudo"],recipe[0])
        pred,radial=decode(comp,*recipe[1:])
        v,p=pred[:len(vv)],pred[len(vv):]
        err=np.linalg.norm(p-labels[tt],axis=1)
        sigma=radial[len(vv):]
        result[key]=dict(selection=cfgs[key],validation=evaluate(v,labels[vv]) if len(vv) else None,
                         test=evaluate(p,labels[tt]),estimated_radial_rms=float(np.mean(sigma)),
                         actual_mean_error=float(err.mean()),coverage_at_estimated_rms=float((err<sigma).mean()))
        bundle[key]=p;bundle["val_"+key]=v;bundle["sigma_"+key]=sigma
    with np.load(BASE/f"synthetic-{part}-predictions.npz") as baseline:
        np.testing.assert_array_equal(baseline["epochs"], t[tt])
        result["host_sim_reference"]=evaluate(baseline["pred"],labels[tt])
    (OUT/f"{part}-results.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(OUT/f"{part}-predictions.npz",**bundle)
    print(part,{k:[r["test"][v] for v in ("p50","position_rmse","p95","p99","max")] for k,r in result.items() if "test" in r},flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for part in ("spatial","chrono"):
        fit_select(part)
