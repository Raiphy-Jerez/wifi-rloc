"""Center the learned representation on the reference anchor, predicting bearing and distance."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from host_sim_metric import FIELD, prepared
from host_ordinal import inputs, report

OUT=FIELD/"host-polar-rep"
SEEDS=(852,1961)


def encode_targets(xy,anchors):
    delta=xy[:,None]-anchors
    radius=torch.sqrt(delta.square().sum(-1)+.01)
    direction=delta/radius[...,None]
    harmonic=torch.stack((direction[...,0].square()-direction[...,1].square(),2*direction[...,0]*direction[...,1]),-1)
    return direction,harmonic,radius


class Polar(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.layer=nn.Sequential(nn.Linear(n,80),nn.LayerNorm(80),nn.SiLU(),nn.Dropout(.06),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,4*5))
    def forward(self,x):
        f=self.layer(x).reshape(-1,4,5)
        norm=f[...,:4].reshape(-1,4,2,2)
        n=norm.square().sum(-1,keepdim=True).clamp_min(1e-8).sqrt()
        return (norm*(n.tanh()/n))[...,0,:],(norm*(n.tanh()/n))[...,1,:],15*F.softplus(f[...,4])


def train(d,x,tr,query,ep,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    y=d["xy"][tr];site=d["site"][tr]
    unit,h,r=encode_targets(y,site)
    _,inv,n=np.unique(np.floor(y.numpy()/2),axis=0,return_inverse=True,return_counts=True)
    weights=n[inv]**-.6 / np.where(d["pseudo"][tr],2.,1.)
    weights/=weights.sum()
    model=Polar(x.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=.0009,weight_decay=.015)
    out={};states={}
    for s in range(1,max(ep)+1):
        model.train()
        idx=rng.choice(len(tr),64,p=weights)
        u,hh,rr=model(x[tr[idx]]+.04*torch.randn_like(x[tr[idx]]))
        # Angular uncertainty is large directly at the Wi-Fi phase center.
        angular=(r[idx]/2).clamp(0,1)
        error=((u-unit[idx]).square().sum(-1)+.35*(hh-h[idx]).square().sum(-1))*angular
        loss=error.mean()+.14*F.smooth_l1_loss(rr,r[idx],beta=2.)
        opt.zero_grad();loss.backward();opt.step()
        if s in ep:
            model.eval()
            with torch.inference_mode(): out[s]=[z.numpy() for z in model(x[query])]
            states[s]={k:v.clone().detach() for k,v in model.state_dict().items()}
    return out,states


def invert(moments,site,base,prior_sd,angular_sd,range_sd):
    axes=[np.arange(v.min()-10,v.max()+10,.25) for v in site.T]
    grid=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,2)
    u,h,r=encode_targets(torch.tensor(grid),torch.tensor(site))
    a,b,p=moments
    a_fit=np.einsum("bai,gai->bg",a,u.numpy(),optimize=True)
    h_fit=np.einsum("bai,gai->bg",b,h.numpy(),optimize=True)
    dist=((p[:,None]-r.numpy())/range_sd)**2
    total=(a_fit+.35*h_fit)/angular_sd-np.log1p(.5*dist).sum(2)
    prior=((grid[None]-base[:,None])**2).sum(-1)/(2*prior_sd**2)
    return grid[(total-prior).argmax(1)]


def run():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    for part in ("spatial","chrono"):
        d=prepared(chrono=part=="chrono");site=d["site"][0].numpy()
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if part=="spatial" else "chronology.npz")) as f: baseline=dict(f)
        tr,v,e=[np.flatnonzero(d["role"]==r) for r in ("train","validation","test")]
        x=inputs(d,tr);query=np.r_[v,e]
        epochs=(200,500) if part=="spatial" else (cfg["steps"],)
        bundle={k:[] for k in epochs};models={}
        for seed in SEEDS:
            o,m=train(d,x,tr,query,epochs,seed)
            for k in epochs:
                bundle[k].append(o[k]);models[seed,k]=m[k]
        means={k:[np.mean([a[i] for a in val],axis=0) for i in range(3)] for k,val in bundle.items()}
        if part=="spatial":
            opts=[dict(steps=epochs[0],prior=0,bearing=1.,range=5.,metrics=report(baseline["val_pred"],baseline["val_truth"]))]
            for k in epochs:
                for prior in (1.5,3.5):
                    for bearing,range_sd in ((.3,4.),(.1,8.),(.7,2.5)):
                        y=invert([a[:len(v)] for a in means[k]],site,baseline["val_pred"],prior,bearing,range_sd)
                        m=report(y,baseline["val_truth"])
                        opts.append(dict(steps=k,prior=prior,bearing=bearing,range=range_sd,metrics=m))
            cfg=min(opts,key=lambda c:c["metrics"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(choice=cfg,candidates=opts),indent=2))
        pred=baseline["pred"] if cfg["prior"]==0 else invert([a[-len(e):] for a in means[cfg["steps"]]],site,baseline["pred"],cfg["prior"],cfg["bearing"],cfg["range"])
        res=report(pred,baseline["truth"])
        np.testing.assert_array_equal(d["t"][e],baseline["epochs"])
        for seed in SEEDS: torch.save(models[seed,cfg["steps"]],OUT/f"{part}-{seed}.pt")
        (OUT/(part+".json")).write_text(json.dumps(res,indent=2))
        np.savez_compressed(OUT/(part+".npz"),epochs=baseline["epochs"],truth=baseline["truth"],pred=pred)
        print(part,cfg,res,flush=True)


if __name__=="__main__":
    run()
