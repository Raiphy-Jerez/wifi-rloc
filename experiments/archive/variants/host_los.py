"""Range mixture density from per-channel RF, learned reliability and grid fusion."""

import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from host_sim_metric import FIELD, ROOT, prepared, evaluate

OUT=FIELD/"host-los"
SEEDS=(27,190)
GRIDSTEP=.85


def channels(windows):
    """Return all eleven hop-channel signatures and their availability."""
    out=[]
    for start in range(0,len(windows),160):
        w=np.asarray(windows[start:start+160])
        seen=w[...,-1]>0
        ch=np.rint(w[...,1]*5+5).astype(np.int8)
        packets=w[...,:18]
        # The same RF packet convention is used from the simulator to the field.
        count=seen.sum(1).clip(min=1)[...,None]
        prior=(packets*seen[...,None]).sum(1)/count
        z=[]
        for k in range(11):
            keep=seen&(ch==k)
            nc=keep.sum(1)[...,None]
            power=(packets*keep[...,None]).sum(1)
            mean=(power+prior)/(nc+1)
            var=((packets-mean[:,None])**2*keep[...,None]).sum(1)/(nc+1)
            a=np.concatenate((mean, np.sqrt(var[..., [0,2,4,14,16]]), nc/4),axis=-1)
            z.append(a)
        out.append(np.stack(z,2))
    return torch.tensor(np.concatenate(out),dtype=torch.float32)


def simdata():
    sim=prepared(sim=True)
    with np.load(FIELD/"host-sim-metric-extended/persistent-rows.npz") as repeated:
        for k,v in sim.items():
            a=repeated[k]
            sim[k]=torch.cat([v,torch.as_tensor(a,dtype=v.dtype)]) if torch.is_tensor(v) else np.concatenate([v,a])
    return sim


class RangeMixture(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.spectrum=nn.Sequential(nn.Conv1d(dim,32,3,padding=1),nn.SiLU(),nn.Conv1d(32,32,3,padding=1),nn.SiLU())
        self.weight=nn.Linear(32,1)
        self.head=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,10))
        self.geo=nn.Sequential(nn.Linear(2,8),nn.SiLU(),nn.Linear(8,3))
        # Reliability input contains power-envelope variation, high-lag correlation,
        # CSI spectral slope and packet availability over the eleven hop channels.
        self.reliability=nn.Sequential(nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,x,sites):
        n=len(x)
        h=self.spectrum(x.reshape(-1,11,x.shape[-1]).transpose(1,2)).transpose(1,2)
        a=self.weight(h).softmax(1)
        z=torch.cat((h.mean(1),h.amax(1),(h*a).sum(1)),dim=1)
        theta=self.head(z).reshape(n,4,10)
        summary=x[...,[0,2,4,5,6,8,12,14,15,16,17,23]]
        profile=torch.cat((summary.mean(2),summary.std(2),summary.amin(2),summary.amax(2)),dim=-1)
        rel=.15+.85*self.reliability(profile).squeeze(-1).sigmoid()
        # Anchor coordinate features allow stable, site-specific path loss bias.
        bias=self.geo((sites-sites.mean(1,keepdim=True))/10.)
        mu=(theta[...,:3]+.12*bias).sigmoid()*35
        sigma=.6+7.5*theta[...,3:6].sigmoid()
        weights=theta[...,6:9].log_softmax(-1)
        # When the received shape offers little range information, increase the uniform outlier probability.
        null=torch.clamp(.04+(1-rel)*.65+.18*theta[...,9].sigmoid(),max=.93)
        return mu,sigma,weights,rel,null


def range_logdensity(state,distances):
    # r is a batch of candidate points, four physical ranges per point.
    mu,sigma,weight,rel,null=state
    r=distances[...,None]
    parts=weight[:,None] - .5*((r-mu[:,None])/sigma[:,None]).square()-sigma[:,None].log()-.918939
    density=torch.logsumexp(parts,-1)
    return torch.logaddexp(density+torch.log1p(-null[:,None]),torch.log(null[:,None]/35.))


def grid():
    axis=np.arange(-4,28.5,GRIDSTEP)
    return torch.tensor(np.stack(np.meshgrid(axis,axis),-1).reshape(-1,2),dtype=torch.float32)


def train_step(net,opt,x,y,sites,idx,g,gen,aug):
    a=x[idx].clone()
    a[...,0]+=torch.randn((len(idx),4,1),generator=gen)*aug
    a+=torch.randn(a.shape,generator=gen)*(.045*aug)
    s=sites[idx]
    d=torch.linalg.vector_norm(y[idx,None]-s,dim=-1)
    params=net(a,s)
    scores=range_logdensity(params,d[:,None])
    # Sample negatives in the entire survey footprint and dense local neighborhoods.
    neg=g[torch.randint(len(g),(len(idx),80),generator=gen)]
    local=y[idx,None]+2.5*torch.randn((len(idx),60,2),generator=gen)
    pts=torch.cat((y[idx,None],neg,local),dim=1)
    all_d=torch.linalg.vector_norm(pts[:,:,None]-s[:,None],dim=-1)
    score=range_logdensity(params,all_d).sum(-1)
    target=(-.5*torch.linalg.vector_norm(pts-y[idx,None],dim=-1).square()/1.35**2).softmax(1)
    objective=-scores.mean()-.7*(target*score.log_softmax(1)).sum(1).mean()
    opt.zero_grad();objective.backward()
    nn.utils.clip_grad_norm_(net.parameters(),3)
    opt.step()


def infer(net,x,site,ids,g):
    loc=[];reliability=[];mu=[]
    with torch.no_grad():
        for st in range(0,len(ids),32):
            idx=ids[st:st+32]
            params=net(x[idx],site[idx])
            d=torch.linalg.vector_norm(g[None,:,None]-site[idx,None],dim=-1)
            logits=range_logdensity(params,d).sum(-1)
            p=logits.softmax(1)
            loc.append((p@g).numpy())
            reliability.append(params[3].numpy())
            mu.append(params[0].numpy())
    return np.concatenate(loc),np.concatenate(reliability),np.concatenate(mu)


def normalize(x,train):
    vals=x[train].reshape(-1,x.shape[-1]).numpy()
    med=np.median(vals,axis=0)
    q=np.percentile(vals,[15,85],axis=0)
    scale=np.maximum((q[1]-q[0])/2.07,.025).astype('f')
    return ((x-torch.tensor(med))/torch.tensor(scale)).clamp(-6,6),med,scale


def report(p,y):
    v=evaluate(p,y)
    v["median_tail_score"]=v["p50"]+.25*v["p95"]
    return v


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    d=simdata();t=np.flatnonzero(d["role"]=="train")
    sx,_,_=normalize(channels(d["windows"]),t);g=grid()
    sy=d["xy"];sites=d["site"]
    weights={}
    for seed in SEEDS:
        torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed+1)
        rng=np.random.default_rng(seed);net=RangeMixture(sx.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.005)
        for _ in range(650):
            train_step(net,opt,sx,sy,sites,rng.choice(t,56),g,gen,.13)
        weights[seed]={k:v.clone().detach() for k,v in net.state_dict().items()}
    info=dict(synthetic_training_windows=len(t))
    for part,ischrono in (("spatial",False),("chronology",True)):
        domain=prepared(chrono=ischrono);roles=domain["role"]
        tr=np.flatnonzero((roles=="train")&~domain["pseudo"]);val=np.flatnonzero(roles=="validation")
        ts=np.flatnonzero(roles=="test")
        x,center,spread=normalize(channels(domain["windows"]),tr)
        y,s=domain["xy"],domain["site"]
        prior=FIELD/"host-domain"/("chrono-predictions.npz" if ischrono else "spatial-predictions.npz")
        with np.load(prior) as case:
            np.testing.assert_array_equal(case["epochs"],domain["t"][ts])
            btest=case["pred"]
            if not ischrono:
                np.testing.assert_array_equal(case["val_epochs"],domain["t"][val])
                bval=case["val_pred"]
        ep=(150,500) if not ischrono else (selected["steps"],)
        vals={k:[] for k in ep}; states={k:[] for k in ep}
        for seed in SEEDS:
            torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed+2)
            rng=np.random.default_rng(seed+1)
            net=RangeMixture(x.shape[-1]);net.load_state_dict(weights[seed])
            opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.008)
            for step in range(1,max(ep)+1):
                train_step(net,opt,x,y,s,rng.choice(tr,40),g,gen,.065)
                if step in ep:
                    states[step].append({k:v.clone().detach() for k,v in net.state_dict().items()})
                    if not ischrono:
                        vals[step].append(infer(net,x,s,val,g)[0])
        if not ischrono:
            candidates=[]
            for k in ep:
                a=np.mean(vals[k],axis=0)
                for w in (0.,.25,.5,.75,1.):
                    metric=report(w*a+(1-w)*bval,y[val].numpy())
                    candidates.append(dict(steps=k,fraction=w,validation=metric))
            best_pure=min((c for c in candidates if c["fraction"]==1),key=lambda c:c["validation"]["median_tail_score"])
            selected=min(candidates,key=lambda c:c["validation"]["median_tail_score"])
            # Keep a pure-model comparison even if validation retains the baseline.
            if selected["fraction"]==0:
                selected=dict(selected,steps=best_pure["steps"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=selected,standalone=best_pure,options=candidates),indent=2)+"\n")
        k=selected["steps"];pred=[];rel=[]
        for seed,state in zip(SEEDS,states[k]):
            net=RangeMixture(x.shape[-1]);net.load_state_dict(state)
            p,r,m=infer(net,x,s,ts,g);pred.append(p);rel.append(r)
            torch.save(dict(state=state,center=torch.tensor(center),spread=torch.tensor(spread),grid=g),OUT/f"{part}-{seed}.pt")
        pure=np.mean(pred,axis=0);w=selected["fraction"];blend=w*pure+(1-w)*btest
        info[part]=dict(primary=report(blend,y[ts].numpy()),pure=report(pure,y[ts].numpy()),baseline=report(btest,y[ts].numpy()),
                        train=len(tr),test=len(ts),mean_learned_reliability=float(np.mean(rel)))
        vr={}
        if not ischrono:
            vp=w*np.mean(vals[k],axis=0)+(1-w)*bval
            vr=dict(val_epochs=domain["t"][val],val_truth=y[val].numpy(),val_pred=vp)
        np.savez_compressed(OUT/f"{part}.npz",epochs=domain["t"][ts],truth=y[ts].numpy(),pred=blend,pure=pure,
                            learned_reliability=np.mean(rel,axis=0),**vr)
    (OUT/"results.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info,indent=2))


if __name__=="__main__":
    main()
