"""Invert RF-only antisymmetric pair comparisons against labeled site references."""

import json
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.distance import cdist

from host_sim_metric import FIELD, prepared,evaluate
from host_mixture import frozen_features

OUT=FIELD/"host-ordinal"
SEEDS=(128,613)


class Compare(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.single=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32))
        self.joint=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,6))

    def compare(self,a,b):
        def side(d):
            return self.joint(torch.cat((d,(a+b)/2,abs(d)),dim=-1))
        l=side(a-b);r=side(b-a)
        delta=.5*(l[...,:4]-r[...,:4])
        sigma=.4+4.5*torch.sigmoid(.5*(l[...,4:]+r[...,4:]))
        return delta[...,:2],10*delta[...,2:],sigma


def inputs(ds,tr):
    tensors=[]
    for v in frozen_features(ds):
        q=np.percentile(v[tr],[10,50,90],axis=0)
        tensors.append(np.clip((v-q[1])/np.maximum((q[2]-q[0])/2.56,.05),-5,5))
    return torch.tensor(np.concatenate(tensors,axis=-1),dtype=torch.float32)


def refs(xy,t):
    cells=np.floor(xy/2).astype(int)
    count=Counter(map(tuple,cells))
    w=np.array([1/count[tuple(c)] for c in cells]);w/=w.sum()
    distance=cdist(xy,xy)
    close=(distance>0.3)&(distance<4.5)
    time=np.abs(t[:,None]-t)>=1.05e6
    same=(cells[:,None,:]==cells[None,:,:]).all(2)
    all_pairs=[np.flatnonzero(row) for row in (time&~same)]
    hard=[np.flatnonzero(row) for row in (time&~same&close)]
    return w,all_pairs,hard


def invert(net,x,train,held,trxy,weights):
    result=[]
    with torch.no_grad():
        z=net.single(x)
        for q in held:
            a=z[q].expand(len(train),-1);b=z[train]
            sign,offset,sd=net.compare(a,b)
            flag=sign.sigmoid().numpy();offset=offset.numpy();sd=sd.numpy()
            estimates=[]
            for k in range(2):
                loc=np.arange(trxy[:,k].min()-8,trxy[:,k].max()+8,.05)
                ref=trxy[:,k]
                delta=loc[:,None]-ref
                # Pair classifier probabilities give a likelihood for each half-space. Smooth proposal
                # thresholds by the learned comparison scale to avoid interval boundary artifacts.
                expected=np.clip(1/(1+np.exp(-delta/1.)),1e-7,1-1e-7)
                agreement=expected*flag[None,:,k]+(1-expected)*(1-flag[None,:,k])
                signcost=-(np.log(agreement.clip(.005,1))@weights)
                # Offset predictions remain centered on individual known references.
                err=(delta-offset[None,:,k])/sd[None,:,k].clip(.5,6)
                robust=np.log1p(.5*err**2)@weights
                cost=signcost+.22*robust
                estimates.append(loc[np.argmin(cost)])
            result.append(estimates)
    return np.stack(result)


def fit(data,held,steps,save=False):
    roles=data["role"];tr=np.flatnonzero((roles=="train")&~data["pseudo"])
    xy=data["xy"][tr];ts=data["t"][tr]
    w,pairs,hard=refs(xy.numpy(),ts)
    x=inputs(data,tr);yp=data["xy"]
    preds={s:[] for s in steps}
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        net=Compare(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        for s in range(1,max(steps)+1):
            # Half local cross-cell hard pairs, half globally sampled comparison points.
            i=rng.choice(len(tr),192,p=w);j=[]
            for n,ids in enumerate(i):
                options=hard[ids] if n%2==0 and len(hard[ids]) else pairs[ids]
                j.append(rng.choice(options))
            a=tr[i];b=tr[j]
            z=net.single(torch.cat((x[a],x[b]))+.035*torch.randn(2*len(i),x.shape[-1]))
            sign,off,sigma=net.compare(z[:len(i)],z[len(i):])
            delta=yp[a]-yp[b]
            target=(delta/.6).sigmoid()
            loss=F.binary_cross_entropy_with_logits(sign,target)+.36*(torch.log(sigma)+
                 torch.log1p(.5*((delta-off)/sigma)**2)).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
            if s in steps:
                preds[s].append(invert(net,x,tr,held,xy.numpy(),w))
                if save:torch.save(net.state_dict(),OUT/f"{save}-{seed}-{s}.pt")
    return {s:np.mean(v,axis=0) for s,v in preds.items()}


def report(p,y):
    m=evaluate(p,y);m["median_tail_score"]=m["p50"]+.25*m["p95"]
    return m


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    result={}
    for part,chrono in (("spatial",False),("chronology",True)):
        d=prepared(chrono=chrono);tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        val=np.flatnonzero(d["role"]=="validation");tt=np.flatnonzero(d["role"]=="test")
        assert np.abs(d["t"][tr,None]-d["t"][tt]).min()>=1e6
        with np.load(FIELD/"host-domain"/("chrono-predictions.npz" if chrono else "spatial-predictions.npz")) as s:
            base=s["pred"];np.testing.assert_array_equal(s["epochs"],d["t"][tt])
            if not chrono:
                bv=s["val_pred"];np.testing.assert_array_equal(s["val_epochs"],d["t"][val])
        if not chrono:
            vs=fit(d,val,(200,650))
            choices=[]
            for step,p in vs.items():
                for w in (0,.25,.5,.75,1):
                    score=report(w*p+(1-w)*bv,d["xy"][val].numpy())
                    choices.append(dict(step=step,ordinal_fraction=w,validation=score))
            primary=min(choices,key=lambda k:k["validation"]["median_tail_score"])
            pure=min((c for c in choices if c["ordinal_fraction"]==1),key=lambda k:k["validation"]["median_tail_score"])
            if primary["ordinal_fraction"]==0:primary=dict(primary,step=pure["step"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=primary,standalone=pure,choices=choices),indent=2)+"\n")
        steps=sorted({primary["step"],pure["step"]})
        test=fit(d,tt,steps,part)
        w=primary["ordinal_fraction"];p=w*test[primary["step"]]+(1-w)*base
        subs={}
        if not chrono:subs=dict(val_epochs=d["t"][val],val_truth=d["xy"][val].numpy(),val_pred=w*vs[primary["step"]]+(1-w)*bv)
        np.savez_compressed(OUT/f"{part}.npz",epochs=d["t"][tt],truth=d["xy"][tt],pred=p,standalone=test[pure["step"]],**subs)
        result[part]=dict(primary=report(p,d["xy"][tt].numpy()),standalone=report(test[pure["step"]],d["xy"][tt].numpy()),
                          measurement_support_rows=len(tr),minimum_support_to_query_time_s=np.abs(d["t"][tr,None]-d["t"][tt]).min()/1e6)
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(primary=primary,results=result),indent=2))


if __name__=="__main__":
    main()
