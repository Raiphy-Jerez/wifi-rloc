"""Distance-to-landmark supervision at actual geometric landmarks independent of anchor IDs."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.distance import cdist, pdist, squareform
from host_ordinal import inputs,report
from host_sim_metric import FIELD,prepared

OUT=FIELD/"host-landmark-range"
SEEDS=(127,231)


def landmarks(xy,k):
    sel=[np.linalg.norm(xy-xy.mean(0),axis=1).argmin()]
    dist=cdist(xy,xy)
    for _ in range(1,k):
        sel.append(dist[:,sel].min(1).argmax())
    # Aggregate nearby surveyed training points so a single fix cannot define the map geometry.
    means=xy[sel]
    for _ in range(4):
        lab=cdist(xy,means).argmin(1)
        means=np.array([xy[lab==j].mean(0) for j in range(k)])
    return means


class Landmark(nn.Module):
    def __init__(self,n,k):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,80),nn.LayerNorm(80),nn.SiLU(),nn.Dropout(.1),
                               nn.Linear(80,64),nn.SiLU(),nn.Linear(64,k*2))
        self.k=k
    def forward(self,z):
        out=self.net(z).reshape(len(z),self.k,2)
        return 10*F.softplus(out[...,0]),.6+5*torch.sigmoid(out[...,1])


def fit(data,tr,other,x,k,epoch_set):
    xy=data["xy"][tr].numpy()
    refs=landmarks(xy,k)
    ranges=torch.tensor(cdist(xy,refs),dtype=torch.float32)
    targets=torch.from_numpy(xy)
    _,inv,counts=np.unique(np.floor(xy/2),axis=0,return_inverse=True,return_counts=True)
    prob=counts[inv]**-.8
    prob/=prob.sum()
    support=len(tr)
    outputs={e:[] for e in epoch_set}
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        net=Landmark(x.shape[1],k);opt=torch.optim.AdamW(net.parameters(),lr=.0011,weight_decay=.01)
        for step in range(1,max(epoch_set)+1):
            net.train()
            i=rng.choice(support,64,p=prob)
            r,s=net(x[tr[i]]+.04*torch.randn_like(x[tr[i]]))
            # Emphasize proximal landmarks, whose short distance offers more precise localization.
            w=1/(1+ranges[i]/5)
            diff=(r-ranges[i])/s
            loss=(w*(s.log()+2*torch.log1p(diff.square()/2))).sum()/w.sum()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),6)
            opt.step()
            if step in epoch_set:
                net.eval()
                with torch.inference_mode():
                    r,s=net(x[other]);outputs[step].append((r.numpy(),s.numpy()))
    return refs,{e:np.mean(v,axis=0) for e,v in outputs.items()}


def decode(refs,r,s,prior,power):
    if power==0:
        return prior
    axes=[np.arange(v.min()-10,v.max()+10,.25) for v in refs.T]
    grid=np.stack(np.meshgrid(*axes,indexing="ij"),-1).reshape(-1,2)
    d=cdist(grid,refs)
    result=[]
    for mu,scale,xy in zip(r,s,prior):
        # Coherent errors across reference ranges reduce the effective sample count.
        w=1/(1+mu/5)
        cost=np.log1p(((d-mu[None])/(scale[None]+.75))**2/2)@w/w.sum()
        prior_cost=np.sum((grid-xy)**2,axis=1)/(2*power**2)
        result.append(grid[np.argmin(prior_cost+cost)])
    return np.array(result)


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    for part in ("spatial","chrono"):
        dat=prepared(chrono=part=="chrono")
        tr=np.flatnonzero((dat["role"]=="train")&~dat["pseudo"])
        v,e=[np.flatnonzero(dat["role"]==x) for x in ("validation","test")]
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if part=="spatial" else "chronology.npz")) as f:
            base=dict(f)
        x=inputs(dat,tr)
        counts=(8,24) if part=="spatial" else (cfg["landmarks"],)
        epochs=(200,550) if part=="spatial" else (cfg["updates"],)
        trials={}
        for k in counts: trials[k]=fit(dat,tr,np.r_[v,e],x,k,epochs)
        if part=="spatial":
            options=[]
            for k,(refs,values) in trials.items():
                for ep,(r,s) in values.items():
                    for mix in (0.,2.5,5.,10.):
                        p=decode(refs,r[:len(v)],s[:len(v)],base["val_pred"],mix)
                        options.append(dict(landmarks=k,updates=ep,prior=mix,val=report(p,base["val_truth"])))
            cfg=min(options,key=lambda z:z["val"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(recipe=cfg,options=options),indent=2))
        refs,vals=trials[cfg["landmarks"]]
        r,s=vals[cfg["updates"]]
        p=decode(refs,r[-len(e):],s[-len(e):],base["pred"],cfg["prior"])
        np.testing.assert_array_equal(dat["t"][e],base["epochs"])
        stats=report(p,base["truth"])
        np.savez_compressed(OUT/(part+".npz"),truth=base["truth"],pred=p,epochs=base["epochs"],refs=refs,ranges=r)
        (OUT/(part+".json")).write_text(json.dumps(stats,indent=2))
        print(part,cfg,stats,flush=True)


if __name__=="__main__": main()
