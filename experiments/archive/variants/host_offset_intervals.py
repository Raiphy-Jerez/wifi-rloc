"""Predict a monotone distribution of signed inter-reference offsets and fuse quantiles."""
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from host_ordinal import inputs,refs,report,SEEDS
from host_sim_metric import FIELD,prepared

OUT=FIELD/"host-offset-intervals"
EDGE=np.array([-12.,-6.,-3.,-1.5,-.75,0.,.75,1.5,3.,6.,12.])
BINS=len(EDGE)+1


class Probability(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.e=nn.Sequential(nn.Linear(n,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,32))
        self.link=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,2*BINS))
    def compare(self,a,b):
        mid=(a+b)/2;dist=abs(a-b)
        left=self.link(torch.cat((a-b,mid,dist),-1)).reshape(-1,2,BINS)
        right=self.link(torch.cat((b-a,mid,dist),-1)).reshape(-1,2,BINS)
        return ((left+right.flip(-1))*.5).softmax(-1)


def decoded(net,x,tr,held,xy,w):
    rng=[np.arange(col.min()-8,col.max()+8,.1) for col in xy.T]
    size=np.diff(np.r_[-22.,EDGE,22.])
    centers=(np.r_[-22.,EDGE]+np.r_[EDGE,22.])/2
    result=[]
    with torch.no_grad():
        z=net.e(x);support=z[tr]
        for j in held:
            pm=net.compare(z[j].expand(len(tr),-1),support).numpy()
            xyhat=[]
            for axis,g in enumerate(rng):
                # Linear interpolation of smoothed log densities at bin centers
                # avoids a preference for a large tail bin.
                diff=g[None,:]-xy[:,axis,None]
                hist=np.log(np.maximum(pm[:,axis],.001)/size[None])
                density=np.stack([np.interp(u,centers,h) for u,h in zip(diff,hist)])
                near=np.minimum(abs(diff-centers[0]),abs(diff-centers[-1]))
                density-=np.where((diff<centers[0])|(diff>centers[-1]),near/5,0)
                value=w@density
                xyhat.append(g[value.argmax()])
            result.append(xyhat)
    return np.array(result)


def fit(d,x,tr,q,iters,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    xy=d["xy"][tr]
    t=d["t"][tr];w,candidates,close=refs(xy.numpy(),t)
    edge=torch.tensor(EDGE,dtype=torch.float32)
    net=Probability(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    preds={}
    for step in range(1,max(iters)+1):
        net.train()
        a=rng.choice(len(tr),192,p=w)
        b=np.asarray([rng.choice(close[i] if len(close[i]) and j%2==0 else candidates[i]) for j,i in enumerate(a)])
        eb=net.e(torch.cat((x[tr[a]],x[tr[b]]))+.03*torch.randn(2*len(a),x.shape[1]))
        p=net.compare(*eb.chunk(2))
        delta=xy[a]-xy[b]
        cdf=p.cumsum(-1)[...,:-1].clamp(1e-5,1-1e-5)
        target=((edge[None,None]-delta[...,None])/.65).sigmoid()
        with torch.no_grad():
            probs=torch.diff(target,prepend=torch.zeros_like(target[...,:1]),append=torch.ones_like(target[...,:1]),dim=-1).clamp_min(0)
        loss=F.binary_cross_entropy(cdf,target)-.35*(probs*p.clamp_min(1e-8).log()).sum(-1).mean()
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        if step in iters:
            net.eval()
            preds[step]=decoded(net,x,tr,q,xy.numpy(),w)
    return preds


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    for tag in ("spatial","chrono"):
        d=prepared(chrono=tag=="chrono")
        tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        v,e=[np.flatnonzero(d["role"]==r) for r in ("validation","test")]
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if tag=="spatial" else "chronology.npz")) as f:base=dict(f)
        steps=(200,650) if tag=="spatial" else (cfg["steps"],)
        x=inputs(d,tr)
        pp=[fit(d,x,tr,np.r_[v,e],steps,s) for s in SEEDS]
        pred={k:np.mean([p[k] for p in pp],axis=0) for k in steps}
        if tag=="spatial":
            opt=[]
            for k,i in pred.items():
                for frac in (0.,.35,.70,1.):
                    a=i[:len(v)]*frac+base["val_pred"]*(1-frac)
                    opt.append(dict(steps=k,frac=frac,metrics=report(a,base["val_truth"])))
            cfg=min(opt,key=lambda c:c["metrics"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=cfg,opts=opt),indent=2))
        src=pred[cfg["steps"]][-len(e):]
        q=src*cfg["frac"]+base["pred"]*(1-cfg["frac"])
        np.testing.assert_array_equal(d["t"][e],base["epochs"])
        met=dict(selected=report(q,base["truth"]),standalone=report(src,base["truth"]))
        (OUT/(tag+".json")).write_text(json.dumps(met,indent=2))
        np.savez_compressed(OUT/(tag+".npz"),epochs=base["epochs"],truth=base["truth"],pred=q)
        print(tag,cfg,met,flush=True)

if __name__=="__main__":main()
