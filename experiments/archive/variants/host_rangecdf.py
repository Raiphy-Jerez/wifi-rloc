"""Fit monotone distance-threshold probabilities and invert them on the survey geometry."""
from collections import Counter
import json
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F

from host_sim_metric import FIELD,prepared
from host_ordinal import OUT as ORD, report

OUT=FIELD/"host-rangecdf"
THRESH=np.arange(2,32,2,dtype=np.float32)
SEED=7719


def observations(ds,tr):
    x=ds["windows"].numpy();present=x[...,-1]>0
    db=x[...,0]*10-60
    codes=np.rint(x[...,1]*5+5).astype(int)
    accepted=[0,2,4,6,9,13,14,16,17]
    feats=[];strs=[]
    for anchor in range(4):
        # Empirical amplitude ranks are anchored to each transmitter's training-only levels.
        training=db[tr,:,anchor][present[tr,:,anchor]]
        training.sort()
        amp=np.where(present[:,:,anchor],db[:,:,anchor],np.nan)
        q=np.nanquantile(amp,[.25,.5,.8],axis=1).T
        rank=np.searchsorted(training,q).astype(float)/len(training)
        signal=rank[:,1]
        strength=np.c_[signal,q[:,1]/10]
        # Keep monotonicity in median strength by giving the unrestricted head only contrasts, shape and visibility.
        cols=[rank[:,2]-rank[:,0],q[:,2]-q[:,0],present[:,:,anchor].mean(1)]
        for ch in (0,3,6,9):
            keep=present[:,:,anchor] & (codes[:,:,anchor]>=ch) & (codes[:,:,anchor]<ch+3)
            count=keep.sum(1)
            mean=np.sum(x[:,:,anchor,:][:,:,accepted]*keep[...,None],axis=1)/np.maximum(count,1)[:,None]
            mean[:,0]-=(q[:,1]+60)/10
            cols.extend(np.where((count>0)[:,None],mean,0).T)
            cols.append(count/12.)
        feats.append(np.stack(cols,axis=1))
        strs.append(strength)
    features=np.stack(feats,axis=1);strength=np.stack(strs,axis=1)
    def norm(v):
        limits=np.nanquantile(v[tr],[.1,.5,.9],axis=0)
        return np.nan_to_num(np.clip((v-limits[1])/np.maximum((limits[2]-limits[0])/2.56,.03),-5,5))
    return torch.tensor(norm(features),dtype=torch.float32),torch.tensor(norm(strength),dtype=torch.float32)


class RangeCDF(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.w=nn.Parameter(torch.zeros(4,2))
        self.head=nn.Sequential(nn.Linear(n+4,24),nn.LayerNorm(24),nn.SiLU(),nn.Linear(24,1+len(THRESH)-1))
        self.bias=nn.Parameter(torch.full((4,),-3.5))
    def forward(self,obs,strength):
        ident=torch.eye(4)[None].expand(len(obs),-1,-1)
        h=self.head(torch.cat((obs,ident),dim=-1))
        shift=(strength*F.softplus(self.w)[None]).sum(-1)
        start=self.bias[None]+h[...,0]+shift
        increments=F.softplus(h[...,1:])*.78+.03
        return torch.cat((start[...,None],start[...,None]+torch.cumsum(increments,-1)),axis=-1)


def fit(ds,x,s,tr,steps):
    torch.manual_seed(SEED);net=RangeCDF(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.02)
    rng=np.random.default_rng(SEED)
    xy=ds["xy"][tr].numpy();site=ds["site"][tr].numpy()
    dist=np.linalg.norm(xy[:,None]-site,axis=-1)
    threshold=torch.tensor(THRESH)
    # Sub-2m and >30m observations contribute only their categorical tail. Soft boundaries avoid brittle cutoffs.
    target=torch.tensor(1/(1+np.exp(np.clip((dist[:,:,None]-THRESH)/.75,-25,25))),dtype=torch.float32)
    target[torch.as_tensor(dist<2)]=1;target[torch.as_tensor(dist>=30)]=0
    cell=np.floor(xy/2);count=Counter(map(tuple,cell))
    prob=np.where(ds['pseudo'][tr],.25,1.)/np.sqrt([count[tuple(c)] for c in cell]);prob/=prob.sum()
    states={}
    for step in range(1,max(steps)+1):
        j=rng.choice(len(tr),128,p=prob)
        logits=net(x[tr[j]],s[tr[j]])
        loss=F.binary_cross_entropy_with_logits(logits,target[j])
        p=logits.sigmoid()
        mass=torch.diff(torch.cat((torch.zeros_like(p[...,:1]),p,torch.ones_like(p[...,:1])),dim=-1),dim=-1)
        smooth=(mass[...,2:]-2*mass[...,1:-1]+mass[...,:-2]).square().mean()
        loss+=.10*smooth
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        if step in steps:states[step]={k:v.detach().clone() for k,v in net.state_dict().items()}
    return net,states


def grid(site):
    lo,hi=site.min(0)-12,site.max(0)+12
    u,v=np.meshgrid(np.arange(lo[0],hi[0]+.1,.25),np.arange(lo[1],hi[1]+.1,.25))
    return np.stack((u.ravel(),v.ravel()),axis=1)


def posterior(logits,site,qpt,sd):
    pos=grid(site)
    radii=cdist(pos,site)
    with torch.no_grad():cdf=logits.sigmoid().numpy()
    assert (np.diff(cdf,axis=-1)>=-1e-7).all()
    mass=np.diff(np.concatenate((np.zeros_like(cdf[...,:1]),cdf,np.ones_like(cdf[...,:1])),axis=-1),axis=-1)
    center=np.r_[THRESH-1,31.]
    pred=[]
    for i,p in enumerate(mass):
        lp=np.zeros(len(pos))
        for a in range(4):
            prob=np.interp(radii[:,a],center,p[a],left=p[a,0],right=p[a,-1])
            # Prevent artificial outer-tail pileup at the edge of a finite grid.
            beyond=np.maximum(0,radii[:,a]-center[-1])
            prob*=np.exp(-beyond/8.)
            lp+=np.log(np.maximum(prob,.002))
        if np.isfinite(sd):
            lp-=((pos-qpt[i])**2).sum(1)/(2*sd**2)
        density=np.exp(lp-lp.max());pred.append(density@pos/density.sum())
    return np.array(pred)


def run(tag):
    chrono=tag=="chronology";ds=prepared(chrono);roles=ds["role"]
    tr,val,test=[np.flatnonzero(roles==role) for role in ("train","validation","test")]
    tr_measured=tr[~ds["pseudo"][tr]]
    x,s=observations(ds,tr_measured)
    with np.load(ORD/f"{tag}.npz") as d:reference=dict(d)
    np.testing.assert_array_equal(ds["t"][test],reference["epochs"])
    if chrono:
        cfg=json.loads((OUT/"selection.json").read_text());fit_steps=sorted({cfg[k]["step"] for k in ("best_soft","pure")})
    else:
        fit_steps=(60,160,350)
    net,states=fit(ds,x,s,tr,fit_steps)
    site=ds["site"][tr[0]].numpy()
    if not chrono:
        y=ds["xy"][val].numpy();base=reference["val_pred"]
        choices=[dict(step=0,radius=0.,val=report(base,y))]
        vout={(0,0.):base}
        for it in fit_steps:
            net.load_state_dict(states[it])
            with torch.no_grad():cdf=net(x[val],s[val])
            for sd in (2.,4.,7.,np.inf):
                p=posterior(cdf,site,base,sd)
                vout[it,sd]=p
                choices.append(dict(step=it,radius=sd,val=report(p,y)))
        best=min(choices,key=lambda r:r["val"]["median_tail_score"])
        interior=min((r for r in choices if 0<r["radius"]<np.inf),key=lambda r:r["val"]["median_tail_score"])
        pure=min((r for r in choices if np.isinf(r["radius"])),key=lambda r:r["val"]["median_tail_score"])
        cfg=dict(selected=best,best_soft=interior,pure=pure,choices=choices)
        (OUT/"selection.json").write_text(json.dumps(cfg,indent=2))
        vp=vout[best["step"],best["radius"]]
    else:vp=np.zeros((0,2))
    out=dict(epochs=ds["t"][test],truth=ds["xy"][test].numpy(),val_epochs=ds["t"][val],val_truth=ds["xy"][val].numpy(),val_pred=vp)
    base=reference["pred"]
    out["baseline"]=base
    for name in ("best_soft","pure","selected"):
        rule=cfg[name]
        if rule["step"]==0:
            out[name]=base
        else:
            net.load_state_dict(states[rule["step"]])
            with torch.no_grad():lo=net(x[test],s[test])
            out[name]=posterior(lo,site,base,rule["radius"])
    out["pred"]=out["selected"]
    scores={k:report(out[k],out["truth"]) for k in ("baseline","selected","best_soft","pure")}
    (OUT/f"{tag}-results.json").write_text(json.dumps(scores,indent=2))
    np.savez_compressed(OUT/f"{tag}-predictions.npz",**out)
    print(tag,cfg["selected"]["step"],cfg["selected"]["radius"],[(k,[round(v[f],3) for f in ("p50","position_rmse","p95","p99","max")]) for k,v in scores.items()],flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    run("spatial");run("chronology")
