"""Conditional variational simulator for 40-frame channel-tagged passive RF windows."""
import json
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from host_sim_metric import FIELD,prepared,evaluate
from host_ordinal import OUT as ORDINAL,report

OUT=FIELD/"host-generative"
SEED=17961
RANK=24
LATENT=4


def observations(ds):
    """Compress the full four-anchor, eleven-hop window while retaining cross-hop covariance."""
    windows=ds["windows"].numpy()
    # Include RSSI, signal strength, full 8 pooled spectral bins and four
    # frequency lags. Interpolated field windows may repeat supervised packets.
    ix=[0,2,3,4,*range(6,18)]
    fields=windows[:,:,:,:-1][:,:,:,ix];seen=windows[:,:,:,-1]>0
    channels=np.rint(windows[:,:,:,1]*5+6).astype(int)
    avg=(fields*seen[...,None]).sum(1)/np.maximum(seen.sum(1),1)[:,:,None]
    block=[]
    for ch in range(1,12):
        m=seen&(channels==ch)
        value=((fields*m[...,None]).sum(1)+avg)/(m.sum(1)[:,:,None]+1)
        block.append(value)
    return np.stack(block,axis=2).reshape(len(windows),-1).astype('f')


def condition(xy,anchors):
    if anchors.ndim==2: anchors=anchors.expand(len(xy),-1,-1)
    delta=(xy[:,None]-anchors)/10
    dist=torch.sqrt((delta**2).sum(2)+.02)
    relative=(xy-anchors.mean(1))/10
    return torch.cat([relative,delta.flatten(1),torch.log(dist+.1),dist,
                      torch.sin(1.6*relative),torch.cos(1.6*relative)],axis=1)


class Conditional(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(RANK+22,80),nn.SiLU(),nn.Linear(80,64),nn.SiLU(),nn.Linear(64,2*LATENT))
        self.geo=nn.Sequential(nn.Linear(22,48),nn.SiLU(),nn.Linear(48,40),nn.SiLU())
        self.dec=nn.Sequential(nn.Linear(LATENT+40,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2*RANK))

    def decode(self,c,z):
        g=self.geo(c)
        m,raw=self.dec(torch.cat([g,z],axis=-1)).chunk(2,axis=-1)
        return m, .15+F.softplus(raw).clamp(max=4.)

    def objective(self,x,c):
        mu,logs=self.enc(torch.cat([x,c],-1)).chunk(2,-1)
        logs=logs.clamp(-3.,2.)
        z=mu+torch.randn_like(mu)*torch.exp(logs)
        pred,sd=self.decode(c,z)
        err=(.5*((x-pred)/sd)**2+torch.log(sd)+.5*np.log(2*np.pi)).sum(1)
        kl=.5*(mu.square()+torch.exp(2*logs)-1-2*logs).sum(1)
        return (err+kl).mean()/RANK


def project(field,sim,tr):
    x=observations(field);s=observations(sim)
    lo,med,hi=np.percentile(x[tr],[10,50,90],axis=0)
    scale=np.maximum((hi-lo)/2.56,.06)
    v=np.clip((x-med)/scale,-6,6)
    _,sv,u=np.linalg.svd(v[tr],full_matrices=False)
    basis=(u[:RANK].T/np.maximum(sv[:RANK]/np.sqrt(len(tr)),.12)).astype('f')
    return torch.tensor(v@basis,dtype=torch.float32),torch.tensor(np.clip((s-med)/scale,-6,6)@basis,dtype=torch.float32)


def fit(ds,sim,x,s,tr):
    torch.manual_seed(SEED)
    net=Conditional();rng=np.random.default_rng(SEED)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    sc=condition(sim["xy"],sim["site"])
    fc=condition(ds["xy"][tr],ds["site"][tr])
    st=np.flatnonzero(sim["role"]=="train")
    for step in range(450):
        ix=rng.choice(st,64)
        loss=net.objective(s[ix],sc[ix]);opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
    cells=[tuple(c) for c in np.floor(ds["xy"][tr].numpy()/2)]
    counts=Counter(cells)
    imp=np.array([1/np.sqrt(counts[c]) for c in cells])*np.where(ds["pseudo"][tr],.35,1.)
    imp/=imp.sum()
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.01)
    states={}
    for step in range(1,651):
        ix=rng.choice(len(tr),48,p=imp)
        jitter=torch.randn(len(ix),2)*.18
        c=condition(ds["xy"][tr[ix]]+jitter,ds["site"][tr[ix]])
        isyn=rng.choice(st,24)
        loss=net.objective(x[tr[ix]],c)+.08*net.objective(s[isyn],sc[isyn])
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        if step in (150,350,650):
            states[step]={k:v.detach().clone() for k,v in net.state_dict().items()}
    return net,states


def latent_samples():
    u=torch.quasirandom.SobolEngine(LATENT,scramble=True,seed=SEED+77).draw(32)
    return torch.erfinv(2*u-1)*np.sqrt(2.)


@torch.inference_mode()
def decoded(net,c):
    z=latent_samples()
    output=[net.decode(batch[:,None].expand(-1,len(z),-1).reshape(-1,c.shape[-1]),
                       z[None].expand(len(batch),-1,-1).reshape(-1,LATENT)) for batch in c.split(64)]
    mu,sd=[torch.cat(v).reshape(len(c),len(z),RANK).numpy() for v in zip(*output)]
    return mu,sd


def likelihood(net,obs,c,paired=False):
    mu,sd=decoded(net,c)
    normalizer=-np.log(sd).sum(2)-.5*RANK*np.log(2*np.pi)
    if paired:
        each=normalizer-.5*(((obs[:,None]-mu)/sd)**2).sum(-1)
        return logsumexp(each,axis=1)-np.log(mu.shape[1])
    result=[]
    for v in obs:
        each=normalizer-.5*(((v-mu)/sd)**2).sum(-1)
        result.append(logsumexp(each,axis=1)-np.log(mu.shape[1]))
    return np.stack(result)


def invert(like,grid,prior,width,temp):
    logp=like/temp
    if width is not None:
        logp-=cdist(prior,grid,"sqeuclidean")/(2*width**2)
    p=np.exp(logp-logsumexp(logp,axis=1,keepdims=True))
    return p@grid


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    sim=prepared(sim=True)
    for part in ("spatial","chronology"):
        ds=prepared(chrono=part=="chronology")
        tr,v,te=[np.flatnonzero(ds["role"]==r) for r in ("train","validation","test")]
        x,s=project(ds,sim,tr)
        net,states=fit(ds,sim,x,s,tr)
        site=ds["site"][tr[0]]
        axes=[np.arange(a.min()-10,a.max()+10.01,.5) for a in site.numpy().T]
        grid=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2).astype('f')
        cgrid=condition(torch.from_numpy(grid),site)
        with np.load(ORDINAL/f"{part}.npz") as b:
            np.testing.assert_array_equal(b["epochs"],ds["t"][te]);base=b["pred"]
            if part=="spatial":
                np.testing.assert_array_equal(b["val_epochs"],ds["t"][v]);bv=b["val_pred"]
        if part=="spatial":
            selected={};ll_scores={}
            for step,weights in states.items():
                net.load_state_dict(weights)
                ll=likelihood(net,x[v].numpy(),cgrid)
                yt=ds["xy"][v].numpy()
                train_ll=likelihood(net,x[tr].numpy(),condition(ds["xy"][tr],ds["site"][tr]),True)
                valid_ll=likelihood(net,x[v].numpy(),condition(ds["xy"][v],ds["site"][v]),True)
                ll_scores[step]=dict(train_nll=float(-train_ll.mean()/RANK), validation_nll=float(-valid_ll.mean()/RANK))
                for width in (0.,1.5,3.,6.,None):
                    for temp in (1.,3.,8.):
                        pred=bv.copy() if width==0. else invert(ll,grid,bv,width,temp)
                        m=report(pred,yt);score=m["median_tail_score"]
                        for category in ("primary","generative_only"):
                            if width is not None and category=="generative_only":continue
                            if category not in selected or score<selected[category][0]:
                                selected[category]=(score,dict(step=step,width=width,temp=temp),m,pred)
            pure=selected["generative_only"][1]; main_cfg=selected["primary"][1]
            (OUT/"selection.json").write_text(json.dumps(dict(primary=main_cfg,pure=pure,likelihood=ll_scores,
                 validation={k:vv[2] for k,vv in selected.items()}),indent=2))
        pred={}; metrics={};scores={}
        for name,cfg in (("primary",main_cfg),("generative_only",pure)):
            net.load_state_dict(states[cfg["step"]])
            ll=likelihood(net,x[te].numpy(),cgrid)
            guess=base if cfg["width"]==0. else invert(ll,grid,base,cfg["width"],cfg["temp"])
            y=ds["xy"][te].numpy(); pred[name]=guess;metrics[name]=report(guess,y)
            for label,rows in (("train",tr),("test",te)):
                paired=likelihood(net,x[rows].numpy(),condition(ds["xy"][rows],ds["site"][rows]),True)
                scores[name+"_"+label+"_nll"]=float(-paired.mean()/RANK)
        metrics.update(prior=report(base,ds["xy"][te].numpy()),likelihood=scores)
        (OUT/f"{part}-results.json").write_text(json.dumps(metrics,indent=2))
        payload=dict(epochs=ds["t"][te],truth=ds["xy"][te].numpy(),pred=pred["primary"],standalone=pred["generative_only"])
        if part=="spatial":payload.update(val_epochs=ds["t"][v],val_truth=ds["xy"][v].numpy(),val_pred=selected["primary"][3])
        np.savez_compressed(OUT/f"{part}.npz",**payload)
        print(part,metrics,flush=True)


if __name__=="__main__":
    main()
