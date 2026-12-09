"""Mitigate track and survey imbalance by emphasizing hard training groups."""
import json

import numpy as np
import torch
from torch.nn import functional as F

from host_domain import prime
from host_sim_metric import FIELD,SEEDS,prepared,infer
from host_ordinal import report

OUT=FIELD/"host-group-risk"


def train(net,d,idx,grouping,epochs,seed):
    torch.manual_seed(seed+56)
    rng=np.random.default_rng(seed+8219)
    xy=d["xy"][idx].numpy()
    # LOS coverage, approximate position and fix density vary over the survey.
    if grouping=="sector":
        center=d["site"][0].numpy().mean(0)
        vec=xy-center
        radial=np.linalg.norm(vec,axis=1)
        az=np.mod(np.arctan2(vec[:,1],vec[:,0]),2*np.pi)
        group=np.c_[np.floor(radial/5),np.floor(az/(np.pi/3))]
    else:
        group=np.floor(xy/4)
    _,group=np.unique(group,axis=0,return_inverse=True)
    weight=np.zeros(group.max()+1)
    groups=np.unique(group)
    bank=[np.flatnonzero(group==i) for i in groups]
    conf=np.where(d["pseudo"][idx],.35,1.)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.005)
    states={}
    for e in range(1,max(epochs)+1):
        for _ in range(12):
            n=int(min(12,len(groups)))
            prior=np.exp(np.clip(weight-weight.mean(),-2,2)); prior/=prior.sum()
            chosen=rng.choice(groups,n,replace=False,p=prior)
            samples=np.stack([rng.choice(bank[i],6,p=conf[bank[i]]/conf[bank[i]].sum()) for i in chosen])
            use=idx[samples.ravel()]
            pos,rg,_,_=net(d["windows"][use],d["site"][use])
            true=d["xy"][use]
            residual=(pos-true).norm(dim=1)
            ran=F.smooth_l1_loss(rg,(d["site"][use]-true[:,None]).norm(dim=2),reduction="none",beta=2.).mean(1)
            gr=(residual+.25*ran).reshape(n,6).mean(1)
            # Focus on below-median geographic performance, but bound the leverage
            # of one noisy training region and decay stale group scores.
            observed=gr.detach().numpy()
            weight*=.985
            weight[chosen]+=.012*(observed-np.median(observed)).clip(-5,5)
            loss=gr.mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),6)
            opt.step()
        if e in epochs:states[e]={k:v.clone().detach() for k,v in net.state_dict().items()}
    return states


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    sim=prepared(sim=True)
    for tag in ("spatial","chrono"):
        d=prepared(chrono=tag=="chrono")
        with np.load(FIELD/"host-domain"/(tag+"-transform.npz")) as f: tabs=[f[k] for k in ("channel","ranges","regions")]
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if tag=="spatial" else "chronology.npz")) as f: base=dict(f)
        tr,v,te=[np.flatnonzero(d["role"]==r) for r in ("train","validation","test")]
        grp=("sector","square") if tag=="spatial" else (recipe["group"],)
        eps=(20,50,90) if tag=="spatial" else (recipe["epoch"],)
        outputs={}
        models={}
        for seed in SEEDS:
            net=prime(d,sim,seed,"region",tag,tabs)
            init={k:v.detach().clone() for k,v in net.state_dict().items()}
            for g in grp:
                net.load_state_dict(init)
                states=train(net,d,tr,g,eps,seed)
                for e,st in states.items():
                    models[seed,g,e]=st
                    net.load_state_dict(st);net.eval()
                    outputs.setdefault((g,e),[]).append(infer(net,d,np.r_[v,te])[0])
        if tag=="spatial":
            options=[]
            np.testing.assert_array_equal(d["t"][v],base["val_epochs"])
            for (g,e),out in outputs.items():
                cand=np.mean(out,axis=0)[:len(v)]
                for weight in (0.,.35,.7,1.):
                    q=weight*cand+(1-weight)*base["val_pred"]
                    options.append(dict(group=g,epoch=e,frac=weight,val=report(q,base["val_truth"])))
            recipe=min(options,key=lambda r:r["val"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=recipe,candidates=options),indent=2))
        for seed in SEEDS:
            torch.save(models[seed,recipe["group"],recipe["epoch"]],OUT/f"{tag}-{seed}.pt")
        candidate=np.mean(outputs[recipe["group"],recipe["epoch"]],axis=0)[-len(te):]
        p=recipe["frac"]*candidate+(1-recipe["frac"])*base["pred"]
        np.testing.assert_array_equal(d["t"][te],base["epochs"])
        m=dict(selected=report(p,base["truth"]),standalone=report(candidate,base["truth"]))
        (OUT/(tag+".json")).write_text(json.dumps(m,indent=2))
        np.savez_compressed(OUT/(tag+".npz"),epochs=base["epochs"],truth=base["truth"],pred=p,standalone=candidate)
        print(tag,recipe,m,flush=True)


if __name__=="__main__": main()
