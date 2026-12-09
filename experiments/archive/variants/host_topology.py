"""Online reference-transition HMM with a free-position off-route alternative."""

from collections import Counter
import json
import numpy as np
from scipy.spatial.distance import cdist
import torch

from host_sim_metric import FIELD,prepared
from host_ordinal import OUT as ORDINAL, SEEDS, Compare, inputs, report

OUT=FIELD/"host-topology"


def observed_graph(xy,stamps):
    """Adjacency admits stay, observed forward/backward steps and a small local-junction route transfer."""
    n=len(xy)
    near=cdist(xy,xy)
    kernel=np.exp(-near**2/(2*1.5**2));kernel[near>3.5]=0
    kernel/=kernel.sum(1,keepdims=True)
    observed=np.eye(n)*.42
    for i,j in zip(range(n-1),range(1,n)):
        if stamps[j]-stamps[i]!=1_000_000 or near[i,j]>3.0:
            continue
        observed[i,j]+=.42
        observed[j,i]+=.16
    observed/=observed.sum(1,keepdims=True)
    return .82*observed+.18*kernel


def comparisons(d,tr,held,part):
    x=inputs(d,tr)
    step=json.loads((ORDINAL/"selection.json").read_text())["selected"]["step"]
    raw=[]
    for seed in SEEDS:
        net=Compare(x.shape[-1])
        net.load_state_dict(torch.load(ORDINAL/f"{part}-{seed}-{step}.pt",weights_only=True))
        net.eval()
        with torch.inference_mode():
            z=net.single(x); output=[]
            for q in held:
                sign,off,sigma=net.compare(z[q].expand(len(tr),-1),z[tr])
                output.append(np.stack([sign.numpy(),off.numpy(),sigma.numpy()]))
            raw.append(output)
    return np.mean(raw,axis=0)


def estimate(observations, reset, xy, base, weights, transition, tau, free_scale):
    """No time-of-day, training index order, query labels or true route enter map matching."""
    prior=np.r_[weights*.5,.5]
    n=len(xy)
    T=np.zeros((n+1,n+1))
    T[:n,:n]=transition*.85
    T[:n,-1]=.15
    T[-1,:n]=weights*.25
    T[-1,-1]=.75
    all_est=[];free_prob=[]
    for i,(sign,off,sigma) in enumerate(observations):
        # Each map state carries an ordinal RF offset with broad uncertainty.
        # Explicit free branch can explain positions well outside surveyed routes.
        q=base[i]
        if reset[i]:p=prior.copy()
        else:p=p@T
        var=sigma**2+tau**2
        residual=off**2/var
        ref_likelihood=np.exp(-.5*residual.sum(1))/np.sqrt(var.prod(1))
        # Free-space motion has a broad prior over signed displacement.
        free_var=sigma**2+free_scale**2
        free_likelihood=np.average(np.exp(-.5*(off**2/free_var).sum(1))/np.sqrt(free_var.prod(1)),weights=weights)
        likelihood=np.r_[ref_likelihood, free_likelihood]
        p=p*likelihood; p/=p.sum()
        # Fuse per-reference RF offset with a finite local-motion allowance.
        # The map state's posterior offset is continuous and can leave its reference point.
        local=xy+off*(tau**2/var)
        pos=p[:-1]@local+p[-1]*q
        all_est.append(pos);free_prob.append(p[-1])
    return np.asarray(all_est),np.asarray(free_prob)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    results={}
    for part in ("spatial","chronology"):
        d=prepared(chrono=part=="chronology")
        tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        val=np.flatnonzero(d["role"]=="validation");te=np.flatnonzero(d["role"]=="test")
        xy=d["xy"][tr].numpy(); t=d["t"]
        weights=Counter(map(tuple,np.floor(xy/2)))
        w=np.array([1/weights[tuple(k)] for k in np.floor(xy/2)]);w/=w.sum()
        g=observed_graph(xy,t[tr])
        with np.load(ORDINAL/f"{part}.npz") as f:
            base=f["pred"];np.testing.assert_array_equal(t[te],f["epochs"])
            if part=="spatial":
                prior=f["val_pred"];np.testing.assert_array_equal(t[val],f["val_epochs"])
        # The RTK labels designate evaluation epochs only. Difference is converted
        # to one bit, same consecutive RF stream / gap, before online filtering.
        resets=lambda ix:np.r_[True,np.diff(t[ix])!=1_000_000]
        if part=="spatial":
            ov=comparisons(d,tr,val,part)
            candidates=[]
            for width in (1.,2.5,4.5):
                for free_scale in (3.,7.):
                    pred,free=estimate(ov,resets(val),xy,prior,w,g,width,free_scale)
                    for alpha in (0,.25,.5,.75,1.):
                        vp=(1-alpha)*prior+alpha*pred
                        met=report(vp,d["xy"][val].numpy())
                        candidates.append((met["median_tail_score"],dict(tau=width,free_scale=free_scale,weight=alpha),
                                           met,vp))
            _,cfg,vm,vp=min(candidates,key=lambda x:x[0])
            _,pure,_,_=min([c for c in candidates if c[1]["weight"]==1],key=lambda x:x[0])
            if cfg["weight"]==0:cfg=dict(pure,weight=0.)
            (OUT/"selection.json").write_text(json.dumps(dict(config=cfg,pure=pure,validation=vm),indent=2))
        assert np.abs(t[tr,None]-t[te]).min()>=1e6
        obs=comparisons(d,tr,te,part)
        reset=resets(te)
        p,free=estimate(obs,reset,xy,base,w,g,cfg["tau"],cfg["free_scale"])
        stand,_=estimate(obs,reset,xy,base,w,g,pure["tau"],pure["free_scale"])
        pred=p*cfg["weight"]+(1-cfg["weight"])*base
        # Compare the learned RF observations with independent resetting to quantify transition impact.
        untracked,_=estimate(obs,np.ones(len(te),bool),xy,base,w,g,pure["tau"],pure["free_scale"])
        y=d["xy"][te].numpy()
        results[part]=dict(primary=report(pred,y),standalone=report(stand,y),reset_each_epoch=report(untracked,y),
                           baseline=report(base,y),sequence_updates=int((~reset).sum()),mean_offroute=float(free.mean()))
        payload=dict(epochs=t[te],truth=y,pred=pred,free=free,standalone=stand)
        if part=="spatial":
            payload.update(val_epochs=t[val],val_pred=vp,val_truth=d["xy"][val].numpy())
        np.savez_compressed(OUT/f"{part}.npz",**payload)
        (OUT/"results.json").write_text(json.dumps(results,indent=2))
        print(part,cfg,results[part]["primary"],flush=True)


if __name__=="__main__":
    main()
