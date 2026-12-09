"""Estimate the joint continuous conditional position density with a normalizing flow."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from host_ordinal import inputs,report
from host_sim_metric import prepared,FIELD

OUT=FIELD/"host-position-density"
SEEDS=(391,254)


class Coupler(nn.Module):
    def __init__(self,side,d):
        super().__init__()
        self.side=side
        self.params=nn.Sequential(nn.Linear(d+1,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.params[-1].weight)
        nn.init.zeros_(self.params[-1].bias)
    def forward(self,pos,h,reverse=False):
        a,b=pos[:,self.side:self.side+1],pos[:,1-self.side:2-self.side]
        shift,scale=self.params(torch.cat((a,h),-1)).chunk(2,-1)
        scale=1.4*torch.tanh(scale)
        y=(b-shift)*torch.exp(-scale) if reverse else b*torch.exp(scale)+shift
        out=torch.cat((a,y),-1) if self.side==0 else torch.cat((y,a),-1)
        return out,scale[:,0]*(-1 if reverse else 1)


class Flow(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(n,56),nn.LayerNorm(56),nn.SiLU(),nn.Dropout(.10),nn.Linear(56,20))
        self.layers=nn.ModuleList(Coupler(i%2,20) for i in range(6))
    def loss(self,x,y):
        h=self.embed(x)
        logdet=torch.zeros(len(y))
        for layer in self.layers:
            y,d=layer(y,h);logdet+=d
        return (.5*y.square().sum(1)-logdet).mean()
    def sample(self,x,noise):
        h=self.embed(x).repeat_interleave(len(noise),dim=0)
        p=noise.repeat(len(x),1)
        for layer in reversed(self.layers): p,_=layer(p,h,reverse=True)
        return p.reshape(len(x),len(noise),2)


def fit(d,x,idx,query,epochs,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Flow(x.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.01)
    y=d["xy"][idx];center=d["site"][0].mean(0)
    _,inv,counts=np.unique(np.floor(y.numpy()/2),axis=0,return_inverse=True,return_counts=True)
    weights=counts[inv]**-.55/np.where(d["pseudo"][idx],2.8,1.)
    weights/=weights.sum()
    sampler=torch.quasirandom.SobolEngine(2,scramble=True,seed=1000)
    noise=torch.erfinv(2*sampler.draw(256).clamp(.0001,.9999)-1)*np.sqrt(2)
    results={}
    for it in range(1,max(epochs)+1):
        model.train()
        rows=rng.choice(len(idx),64,p=weights)
        xq=x[idx[rows]]+.07*torch.randn_like(x[idx[rows]])
        # Label dequantization avoids assigning near-infinite likelihood to static survey clusters.
        target=(y[rows]+.3*torch.randn_like(y[rows])-center)/10
        loss=model.loss(xq,target)
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),4)
        opt.step()
        if it in epochs:
            model.eval()
            with torch.no_grad():
                results[it]=np.concatenate([(model.sample(x[ids],noise)*10+center).numpy()
                                             for ids in np.array_split(query,max(1,len(query)//24))])
    return results


def readout(samples,prior,factor):
    # Geometric median of samples, optionally reweighted by a calibrated baseline position.
    delta=samples-prior[:,None]
    if factor:
        weight=np.exp(-np.minimum((delta*delta).sum(2)/(2*factor**2),45))
    else: weight=np.ones(delta.shape[:2])
    p=np.einsum('bsd,bs->bd',samples,weight)/weight.sum(1)[:,None]
    for _ in range(16):
        v=weight/np.maximum(.02,np.linalg.norm(samples-p[:,None],axis=2))
        p=np.einsum('bsd,bs->bd',samples,v)/v.sum(1)[:,None]
    return p


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    for tag in ("spatial","chrono"):
        d=prepared(chrono=tag=="chrono");tr,v,e=[np.flatnonzero(d["role"]==r) for r in ("train","validation","test")]
        x=inputs(d,tr)
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if tag=="spatial" else "chronology.npz")) as f: ref=dict(f)
        ep=(180,500,1000) if tag=="spatial" else (choice["epoch"],)
        out=[fit(d,x,tr,np.r_[v,e],ep,seed) for seed in SEEDS]
        z={n:np.concatenate([s[n] for s in out],axis=1) for n in ep}
        if tag=="spatial":
            checks=[]
            for n,views in z.items():
                for sd in (0.,2.,5.):
                    q=readout(views[:len(v)],ref["val_pred"],sd)
                    for frac in (0.,.35,.75,1.):
                        p=q*frac+(1-frac)*ref["val_pred"]
                        checks.append(dict(epoch=n,prior=sd,frac=frac,val=report(p,ref["val_truth"])))
            choice=min(checks,key=lambda c:c["val"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=choice,options=checks),indent=2))
        p=readout(z[choice["epoch"]][-len(e):],ref["pred"],choice["prior"])
        pred=choice["frac"]*p+(1-choice["frac"])*ref["pred"]
        met=report(pred,ref["truth"])
        np.testing.assert_array_equal(ref["epochs"],d["t"][e])
        (OUT/(tag+".json")).write_text(json.dumps(met,indent=2))
        np.savez_compressed(OUT/(tag+".npz"),epochs=ref["epochs"],truth=ref["truth"],pred=pred)
        print(tag,choice,met,flush=True)

if __name__=="__main__": main()
