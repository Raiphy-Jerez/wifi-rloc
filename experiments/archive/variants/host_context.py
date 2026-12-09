"""Learn a conditional site interpolator with labelled RF/XY context per episode."""
import json
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.distance import cdist

from host_sim_metric import packet_features, geometry, prepared, FIELD, ROOT
from calibrate_rssi import evaluate

OUT=FIELD/"host-context"
SEEDS=(1049,2113)


def summaries(w):
    m=w[...,-1:]>0
    h=np.where(m,w[...,:-1],np.nan)
    with np.errstate(invalid="ignore"):
        middle=np.nanmedian(h,axis=1)
        lo,hi=np.nanpercentile(h[...,0],[15,85],axis=1)
        sd=np.nanstd(h[...,2:],axis=1)
    return np.nan_to_num(np.concatenate([middle,(hi-lo)[...,None],hi[...,None],sd],axis=-1),nan=0.).astype('f')


def sim_episodes():
    spec=json.loads((ROOT/"synthetic-splits.json").read_text())["splits"]
    episodes=[]
    for group in ("train","val"):
        for path in spec[group]:
            with np.load(path) as d:
                vec,seen=packet_features(d)
                y=d["target"][:,:2]
                site=geometry(d)
                assert (d["truth_source"]=="SIMULATED").all()
            order=site[:,1].argsort()
            order=np.r_[order[:2][np.argsort(site[order[:2],0])],order[2:][np.argsort(site[order[2:],0])]]
            # Nonoverlapping complete windows are the only possible context/query rows.
            t=np.array([j for j in range(39,len(vec),40) if seen[j-39:j+1].any(0).all()])
            if len(t)>=6 and np.ptp(y[t],axis=0).max()>1.:
                episodes.append((group,summaries(np.stack([vec[j-39:j+1][:,order] for j in t])),y[t],t,
                                 np.zeros(len(t),int)))
    path=FIELD/"host-sim-metric-extended/persistent-rows.npz"
    with np.load(path) as d:
        z=summaries(d["windows"])
        ids=d["t"]//480
        for site in np.unique(ids):
            keep=ids==site
            episodes.append((str(d["role"][keep][0]),z[keep],d["xy"][keep],d["t"][keep],(d["t"][keep]%480)//160))
    return episodes


class Similarity(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.anchor=nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Linear(48,20),nn.LayerNorm(20))
        self.merge=nn.Sequential(nn.Linear(80,64),nn.SiLU(),nn.Linear(64,24))
        self.temperature=nn.Parameter(torch.tensor(-2.0))

    def forward(self,z):
        return F.normalize(self.merge(self.anchor(z).flatten(1)),dim=1)


def scalers(x):
    q=np.percentile(x,[10,50,90],axis=0)
    return q[1].astype('f'),np.maximum((q[2]-q[0])/2.56,.02).astype('f')


def scale(x,center,spread):
    return torch.tensor(np.clip((x-center)/spread,-6,6),dtype=torch.float32)


def infer(net,x,y,context,query,bias=None):
    z=net(x[torch.cat([context,query])])
    train,qq=z[:len(context)],z[len(context):]
    logits=-torch.cdist(qq,train).square()/net.temperature.exp().clamp(.012,.9)
    if bias is not None: logits=logits+bias
    weight=logits.softmax(1)
    return weight@y[context],logits


def pretrain(site_data,seed):
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    train=[s for s in site_data if s[0]=="train"]
    sim_train=np.concatenate([s[1] for s in train])
    center,spread=scalers(sim_train)
    converted=[]
    for group,x,y,t,visit in site_data:
        converted.append((group,scale(x,center,spread),torch.tensor(y,dtype=torch.float32),t,visit))
    train=[s for s in converted if s[0]=="train"];val=[s for s in converted if s[0]=="val"]
    model=Similarity(train[0][1].shape[-1]);opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.006)
    def task(ep,rng):
        _,x,y,t,visit=ep
        if len(np.unique(visit))>1:
            q=visit==rng.choice(np.unique(visit))
            ctx=np.flatnonzero(~q);query=np.flatnonzero(q)
        else:
            order=rng.permutation(len(x));ctx=order[:len(order)//2];query=order[len(order)//2:]
        return x,y,torch.tensor(ctx),torch.tensor(query)
    best=None
    for step in range(1,651):
        loss=0.
        for _ in range(3):
            x,y,c,q=task(train[rng.integers(len(train))],rng)
            assert not set(c.tolist()) & set(q.tolist())
            # Vary per-anchor and per-feature gains within the training-domain envelope.
            xx=x*(1+.07*torch.randn(1,*x.shape[1:]))+.07*torch.randn(x.shape)
            p,logits=infer(model,xx,y,c,q)
            soft=(-torch.cdist(y[q],y[c]).square()/4.).softmax(1)
            loss+=(F.smooth_l1_loss(p,y[q],beta=2)+.15*(-soft*logits.log_softmax(1)).sum(1).mean())/3
        opt.zero_grad();loss.backward();opt.step()
        if step in (250,650):
            evrng=np.random.default_rng(91)
            with torch.no_grad():
                err=[]
                for ep in val:
                    x,y,c,q=task(ep,evrng)
                    p,_=infer(model,x,y,c,q)
                    err.extend(torch.linalg.vector_norm(p-y[q],dim=1).tolist())
            score=float(np.mean(err))
            if best is None or score<best[0]:
                best=(score,step,{k:v.clone().detach() for k,v in model.state_dict().items()})
    return best,center,spread


def field_load(chrono):
    d=prepared(chrono=chrono)
    windows=d["windows"].numpy()
    x=summaries(windows)
    return x,d["xy"].numpy(),d["t"],d["pseudo"],d["role"]


def field_fit(data,pretrained,seed,held,steps,save=None):
    x,xy,t,pseudo,role=data
    train=np.flatnonzero(role=="train")
    center,spread=scalers(x[train])
    # Per-site location-independent normalisation aligns simulator and field features.
    z=scale(x,center,spread);y=torch.tensor(xy,dtype=torch.float32)
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    net=Similarity(x.shape[-1]);net.load_state_dict(pretrained)
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.006)
    cells=np.floor(xy[train]/2).astype(int)
    unique,inverse=np.unique(cells,axis=0,return_inverse=True)
    counts=np.bincount(inverse)
    bias=np.log(np.where(pseudo[train],.35,1.)/np.sqrt(counts[inverse]))
    # Every support/query mask below sees only field-training coordinates and RF time.
    d2=cdist(xy[train],xy[train],"sqeuclidean")
    time_gap=np.abs(t[train,None]-t[train])
    disjoint=(d2>=.65**2)&(time_gap>=1_000_000)
    original=np.flatnonzero(~pseudo[train])
    predictions={}
    for step in range(max(steps)+1):
        if step in steps:
            with torch.no_grad():
                p,_=infer(net,z,y,torch.tensor(train),torch.tensor(held),torch.tensor(bias,dtype=torch.float32))
                predictions[step]=p.numpy()
            if save is not None:
                torch.save(dict(state=net.state_dict(),center=torch.tensor(center),spread=torch.tensor(spread),
                                context_features=z[train],context_xy=y[train],context_logpriors=torch.tensor(bias)),
                           OUT/f"{save}-{seed}-{step}.pt")
        if step==max(steps):break
        qcells=rng.choice(len(unique),size=5,replace=False)
        qr=original[np.isin(inverse[original],qcells)]
        if len(qr)>12:qr=rng.choice(qr,12,replace=False)
        eligible=np.flatnonzero((~np.isin(inverse,qcells))&disjoint[qr].all(0))
        if len(eligible)<8:continue
        cr=rng.choice(eligible,min(128,len(eligible)),replace=False)
        q,c=torch.tensor(train[qr]),torch.tensor(train[cr])
        p,logits=infer(net,z,y,c,q,torch.tensor(bias[cr],dtype=torch.float32))
        soft=(-torch.cdist(y[q],y[c]).square()/8.).softmax(1)
        loss=F.smooth_l1_loss(p,y[q],beta=2.)+.12*(-soft*logits.log_softmax(1)).sum(1).mean()
        opt.zero_grad();loss.backward();opt.step()
    return predictions


def standard(data,held,width):
    x,xy,t,pseudo,role=data
    tr=np.flatnonzero(role=="train")
    cen,spread=scalers(x[tr])
    z=scale(x,cen,spread).numpy()
    # Standard interpolation uses identical context examples and a fixed RF distance.
    dist=cdist(z[held].reshape(len(held),-1),z[tr].reshape(len(tr),-1),"sqeuclidean")/np.prod(x.shape[1:])
    cells=np.floor(xy[tr]/2).astype(int)
    ct=Counter(map(tuple,cells))
    prior=np.where(pseudo[tr],.35,1.)/np.sqrt([ct[tuple(c)] for c in cells])
    w=np.exp(-(dist-dist.min(1,keepdims=True))/(2*width**2))*prior
    return w@xy[tr]/w.sum(1,keepdims=True)


def report(p,y):
    v=evaluate(p,y)
    v["median_tail_score"]=v["p50"]+.25*v["p95"]
    return v


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    sites=sim_episodes()
    trained={};sa={}
    for seed in SEEDS:
        best,_,_=pretrain(sites,seed);trained[seed]=best[2]
        sa[seed]=dict(selected_step=best[1],holdout_mean=best[0])
    field=field_load(False);val=np.flatnonzero(field[-1]=="validation");test=np.flatnonzero(field[-1]=="test")
    assert len(val)==29 and len(test)==38
    steps=(0,160,500)
    neu=[field_fit(field,trained[s],s,val,steps) for s in SEEDS]
    candidates={}
    for step in steps:
        candidates[f"learned-{step}"]=np.mean([v[step] for v in neu],axis=0)
    for width in (.15,.3,.6):
        candidates[f"ordinary-{width}"]=standard(field,val,width)
    val_scores={n:report(p,field[1][val]) for n,p in candidates.items()}
    neural=min((n for n in candidates if n.startswith("learned")),key=lambda n:val_scores[n]["median_tail_score"])
    base=min((n for n in candidates if n.startswith("ordinary")),key=lambda n:val_scores[n]["median_tail_score"])
    chosen=min((base,neural),key=lambda n:val_scores[n]["median_tail_score"])
    (OUT/"selection.json").write_text(json.dumps(dict(primary=chosen,learned=neural,baseline=base,validation=val_scores,
        simulator=sa,simulation_training_sites=sum(s[0]=="train" for s in sites),simulation_validation_sites=sum(s[0]=="val" for s in sites)),indent=2)+"\n")
    result={};preds={}
    for partition,d,held in (("spatial",field,test),("chronology",field_load(True),None)):
        if held is None:held=np.flatnonzero(d[-1]=="test")
        k=int(neural.split("-")[1]);width=float(base.split("-")[1])
        pred=np.mean([field_fit(d,trained[s],s,held,(k,),partition)[k] for s in SEEDS],axis=0)
        baseline=standard(d,held,width)
        result[partition]=dict(learned=report(pred,d[1][held]),standard=report(baseline,d[1][held]))
        preds[partition+"_epochs"]=d[2][held];preds[partition+"_truth"]=d[1][held]
        preds[partition+"_learned"]=pred;preds[partition+"_baseline"]=baseline
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(OUT/"predictions.npz",val_epochs=field[2][val],val_truth=field[1][val],val_pred=candidates[chosen],**preds)
    print(json.dumps(dict(primary=chosen,results=result),indent=2))


if __name__=="__main__":
    main()
