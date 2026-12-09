"""Fully connected retrieved support graph over frozen synthetic RF representations."""
import json

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from host_sim_metric import FIELD,prepared
from host_ordinal import inputs,report

OUT=FIELD/"host-local-gat"
SEEDS=(139,311)
K=12


class Message(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(40,32);self.k=nn.Linear(40,32);self.v=nn.Linear(40,40)
        self.bias=nn.Sequential(nn.Linear(5,16),nn.SiLU(),nn.Linear(16,4))
        self.offset=nn.Sequential(nn.Linear(5,12),nn.SiLU(),nn.Linear(12,40))
        self.norm=nn.LayerNorm(40)
        self.mlp=nn.Sequential(nn.Linear(40,48),nn.SiLU(),nn.Linear(48,40))
        self.residual=nn.LayerNorm(40)

    def forward(self,h,edge):
        b,n,_=h.shape
        q=self.q(h).reshape(b,n,4,8)
        k=self.k(h).reshape(b,n,4,8)
        coef=torch.einsum("bihf,bjhf->bijh",q,k)/np.sqrt(8)
        coef=(coef+self.bias(edge)).softmax(dim=2)
        value=self.v(h).reshape(b,1,n,4,10)+self.offset(edge).reshape(b,n,n,4,10)
        info=(coef[...,None]*value).sum(dim=2).reshape(b,n,40)
        hidden=self.norm(h+F.silu(info))
        return self.residual(hidden+self.mlp(hidden))


class LocalGraph(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.node=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,40))
        self.location=nn.Linear(3,40)
        self.layers=nn.ModuleList((Message(),Message()))
        self.final=nn.Sequential(nn.Linear(40,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,z,xy):
        # No query XY is passed; center is relative to the known support geometry.
        centroid=xy.mean(1,keepdim=True)
        loc=torch.cat((torch.zeros_like(centroid),(xy-centroid)/6),dim=1)
        flag=torch.ones_like(loc[:,:,:1]);flag[:,0]=0
        v=self.node(z)+self.location(torch.cat((loc,flag),dim=-1))
        delta=loc[:,:,None]-loc[:,None]
        known=flag[:,:,None]*flag[:,None]
        d=(delta.square().sum(-1,keepdim=True)+1.e-8).sqrt()
        rf=torch.cdist(z,z).unsqueeze(-1)/np.sqrt(z.shape[-1])
        edge=torch.cat((delta*known,d*known,rf,known),dim=-1)
        for layer in self.layers:v=layer(v,edge)
        return centroid[:,0]+6*self.final(v[:,0])


def train(data,held,steps,part=None):
    tr=np.flatnonzero((data["role"]=="train")&~data["pseudo"])
    x=inputs(data,tr);y=data["xy"];ts=data["t"]
    cells=np.floor(y[tr].numpy()/2)
    same=(cells[:,None]==cells[None]).all(2)
    safe=(~same)&(abs(ts[tr,None]-ts[tr])>=1.05e6)&(cdist(y[tr],y[tr])>=.65)
    # Pure RF retrieval. Restrict eligible support windows by cell/guard during fitting.
    dist=cdist(x,x[tr],"sqeuclidean")
    order=np.argsort(dist,axis=1)
    admissible=[order[tr[j]][safe[j,order[tr[j]]]] for j in range(len(tr))]
    near=tr[order[held,:K]]
    indices=torch.tensor(np.column_stack((held,near)))
    storage={k:[] for k in steps}
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        net=LocalGraph(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.012)
        for step in range(1,max(steps)+1):
            q=rng.choice(len(tr),size=32,replace=False)
            # Stochastic retrieval within the nearest 16 makes training robust to missing references.
            picks=[tr[rng.choice(admissible[j][:16],K,replace=False)] for j in q]
            graph=np.column_stack((tr[q],np.array(picks)))
            rf=x[graph]+.025*torch.randn(len(q),K+1,x.shape[-1])
            pred=net(rf,y[graph[:,1:]])
            err=F.smooth_l1_loss(pred,y[tr[q]],beta=2.)
            opt.zero_grad();err.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
            if step in steps:
                with torch.no_grad():p=net(x[indices],y[indices[:,1:]]).numpy()
                storage[step].append(p)
                if part:torch.save(net.state_dict(),OUT/f"{part}-{seed}-{step}.pt")
    return {k:np.mean(v,axis=0) for k,v in storage.items()}


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    result={}
    for part,is_chrono in (("spatial",False),("chronology",True)):
        ds=prepared(chrono=is_chrono);tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
        te=np.flatnonzero(ds["role"]=="test");val=np.flatnonzero(ds["role"]=="validation")
        assert np.abs(ds["t"][tr,None]-ds["t"][te]).min()>=1e6
        with np.load(FIELD/"host-ot"/f"{part}-predictions.npz") as ref:
            np.testing.assert_array_equal(ds["t"][te],ref["epochs"]);prior=ref["pred"]
            if not is_chrono:
                np.testing.assert_array_equal(ds["t"][val],ref["val_epochs"]);priorval=ref["val_pred"]
        with np.load(FIELD/"host-ordinal"/f"{part}.npz") as ref:
            np.testing.assert_array_equal(ds["t"][te],ref["epochs"]);ordinal=ref["pred"]
        if not is_chrono:
            fits=train(ds,val,(150,450))
            choices=[]
            for k,arr in fits.items():
                for f in (0.,.25,.5,1.):
                    m=report(f*arr+(1-f)*priorval,ds["xy"][val].numpy())
                    choices.append(dict(steps=k,fraction=f,validation=m))
            kept=min(choices,key=lambda c:c["validation"]["median_tail_score"])
            pure=min((c for c in choices if c["fraction"]==1.),key=lambda c:c["validation"]["median_tail_score"])
            if kept["fraction"]==0:kept=dict(kept,steps=pure["steps"])
            (OUT/"selection.json").write_text(json.dumps(dict(primary=kept,pure=pure,options=choices),indent=2)+"\n")
        scores=train(ds,te,tuple(sorted(set((kept["steps"],pure["steps"])))),part)
        p=kept["fraction"]*scores[kept["steps"]]+(1-kept["fraction"])*prior
        truth=ds["xy"][te].numpy();g=scores[pure["steps"]]
        result[part]=dict(selected=report(p,truth),graph=report(g,truth),transport_prior=report(prior,truth),
                          ordinal=report(ordinal,truth),support_observations=len(tr),test=len(te))
        vr={}
        if not is_chrono:vr=dict(val_epochs=ds["t"][val],val_truth=ds["xy"][val].numpy(),
                             val_pred=kept["fraction"]*fits[kept["steps"]]+(1-kept["fraction"])*priorval)
        np.savez_compressed(OUT/f"{part}.npz",epochs=ds["t"][te],truth=truth,pred=p,graph=g,**vr)
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(primary=kept,results=result),indent=2))


if __name__=="__main__":
    main()
