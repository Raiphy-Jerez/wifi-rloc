"""Conditional gradient reversal on range- and geometry-matched synthetic and field RF links."""

import json
from collections import Counter
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from host_sim_metric import Encoder, OUT as SYNTH, FIELD, prepared
from host_ordinal import report

OUT=FIELD/"host-adversarial"
ARMS={"joint":0., "adversarial":-.3, "cooperative":.3}
SEEDS=(31,73)


def strata(data,ids):
    rel=data["xy"][ids,None]-data["site"][ids]
    rad=torch.linalg.vector_norm(rel,dim=-1).numpy()
    q=(rel[...,0]>=0).int().numpy()+2*(rel[...,1]>=0).int().numpy()
    distance=np.floor(rad/4).astype(int).clip(0,9)
    anchor=np.arange(4)[None]
    return 40*anchor+4*distance+q,rad


def make_pairs(sim,field,it):
    simtr=np.flatnonzero(sim["role"]=="train")
    sk,_=strata(sim,simtr);fk,_=strata(field,it)
    possible={}
    for key in np.unique(fk):
        if (sk==key).any():
            fi,fa=np.nonzero(fk==key)
            si,sa=np.nonzero(sk==key)
            possible[int(key)]=(it[fi],fa,simtr[si],sa)
    return possible,dict(strata=len(possible),coverage_field_links=float(np.isin(fk,list(possible)).mean()),
                         measured_training=len(it),simulated_training=len(simtr))


def draw_pairs(bank,rng,n):
    # Choose common strata once. Domain labels then have exactly identical
    # frequencies over anchor ID, range bin and bearing sector, every batch.
    keys=rng.choice(sorted(bank),n)
    ids=[]
    for key in keys:
        f,fa,s,sa=bank[key]
        j=rng.integers(len(f));k=rng.integers(len(s))
        ids.append((f[j],fa[j],s[k],sa[k]))
    return np.asarray(ids).T,torch.nn.functional.one_hot(torch.tensor(keys),160).float()


def task_loss(data,ids,out):
    xy=data["xy"][ids]
    r=torch.linalg.vector_norm(data["site"][ids]-xy[:,None],dim=-1)
    return F.smooth_l1_loss(out[0],xy,beta=2.)+.27*F.smooth_l1_loss(out[1],r,beta=2.)


def domain_output(net,x1,x2,fa,sa,onehot,factor):
    i=np.arange(len(fa))
    zs=x1[2][i,fa];zt=x2[2][i,sa]
    z=torch.cat((zs,zt))
    # Network-forward values agree at every gradient scale. Only the encoder
    # is exposed to reversed, zero or cooperative domain gradients.
    z=z.detach()+factor*(z-z.detach())
    scores=net(torch.cat((z,torch.cat((onehot,onehot))),dim=-1)).squeeze(-1)
    target=torch.cat((torch.zeros(len(fa)),torch.ones(len(fa))))
    return F.binary_cross_entropy_with_logits(scores,target),((scores>0)==target.bool()).float().mean()


def readings(net,data,it,predict):
    # Regularized field-only interpolation in supervised embeddings and RF power.
    ix=np.r_[it,predict]
    with torch.no_grad():
        chunks=[net(data["windows"][part],data["site"][part]) for part in np.array_split(ix,max(1,len(ix)//96))]
        h=np.concatenate([out[2].flatten(1).numpy() for out in chunks])
        sig=np.concatenate([out[3].flatten(1).numpy() for out in chunks])
    blocks=[]
    for feat,frac in ((h,.7),(sig,.3)):
        q=np.quantile(feat[:len(it)],[.1,.5,.9],axis=0)
        v=np.clip((feat-q[1])/np.maximum((q[2]-q[0])/2.56,.08),-5,5)
        blocks.append(v*np.sqrt(frac/v.shape[1]))
    z=np.concatenate(blocks,axis=1)
    gram=np.exp(-cdist(z,z[:len(it)],"sqeuclidean")/(2*1.35**2))
    xy=data["xy"][it].numpy();cells=list(map(tuple,np.floor(xy/2)))
    counts=Counter(cells); reg=.025*np.sqrt([counts[c] for c in cells])
    center=xy.mean(0)
    coef=solve(gram[:len(it)]+np.diag(reg),xy-center,assume_a="pos")
    return center+gram[len(it):]@coef


def fit(sim,field,it,held,bank,seed,arm):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed+560)
    enc=Encoder()
    enc.load_state_dict(torch.load(SYNTH/f"synthetic-seed-{seed}.pt",weights_only=True))
    disc=nn.Sequential(nn.Linear(176,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    opt=torch.optim.AdamW([{"params":enc.parameters(),"lr":.00065},
                           {"params":disc.parameters(),"lr":.002}],weight_decay=.004)
    for step in range(1,221):
        (fi,fa,si,sa),ck=draw_pairs(bank,rng,64)
        f=enc(field["windows"][fi],field["site"][fi]);s=enc(sim["windows"][si],sim["site"][si])
        dom,_=domain_output(disc,f,s,fa,sa,ck,ARMS[arm])
        loss=(task_loss(field,fi,f)+.35*task_loss(sim,si,s))/3.+dom
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(enc.parameters(),4);nn.utils.clip_grad_norm_(disc.parameters(),4)
        opt.step()
    rng=np.random.default_rng(seed+9437)
    correct=[]
    with torch.no_grad():
        for _ in range(12):
            (fi,fa,si,sa),ck=draw_pairs(bank,rng,96)
            f=enc(field["windows"][fi],field["site"][fi]);s=enc(sim["windows"][si],sim["site"][si])
            correct.append(float(domain_output(disc,f,s,fa,sa,ck,0)[1]))
    return readings(enc,field,it,held),float(np.mean(correct))


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    sim=prepared(sim=True)
    result={}
    for part in ("spatial","chronology"):
        field=prepared(chrono=part=="chronology")
        it=np.flatnonzero((field["role"]=="train")&~field["pseudo"])
        v=np.flatnonzero(field["role"]=="validation");q=np.flatnonzero(field["role"]=="test")
        bank,audit=make_pairs(sim,field,it)
        with np.load(FIELD/"host-ordinal"/f"{part}.npz") as d:
            np.testing.assert_array_equal(field["t"][q],d["epochs"])
            testbase=d["pred"]
            if part=="spatial":
                valbase=d["val_pred"];np.testing.assert_array_equal(field["t"][v],d["val_epochs"])
        trials={};disc={}
        for arm in ARMS:
            rows=[fit(sim,field,it,np.r_[v,q],bank,seed,arm) for seed in SEEDS]
            trials[arm]=np.mean([r[0] for r in rows],axis=0)
            disc[arm]=[r[1] for r in rows]
        if part=="spatial":
            choices=[]
            for arm,y in trials.items():
                for weight in (0.,.25,.5,1.):
                    p=weight*y[:len(v)]+(1-weight)*valbase
                    choices.append(dict(arm=arm,weight=weight,validation=report(p,field["xy"][v].numpy())))
            selection=min(choices,key=lambda c:c["validation"]["median_tail_score"])
            nonzero={a:min((c for c in choices if c["arm"]==a and c["weight"]),
                            key=lambda c:c["validation"]["median_tail_score"])["weight"] for a in ARMS}
            (OUT/"selection.json").write_text(json.dumps(dict(primary=selection,nonzero=nonzero,choices=choices),indent=2))
        truth=field["xy"][q].numpy(); ptest={k:t[len(v):] for k,t in trials.items()}
        p={"baseline":testbase,**{k:nonzero[k]*y+(1-nonzero[k])*testbase for k,y in ptest.items()}}
        w=selection["weight"];p["selected"]=w*ptest[selection["arm"]]+(1-w)*testbase
        p.update({k+"_pure":y for k,y in ptest.items()})
        result[part]=dict(geometry_matching=audit,domain_accuracy_train_distribution=disc,
                          metrics={k:report(y,truth) for k,y in p.items()})
        pkg=dict(epochs=field["t"][q],truth=truth,**p)
        if part=="spatial":
            pkg.update(val_epochs=field["t"][v],val_truth=field["xy"][v].numpy(),
                       val_pred=w*trials[selection["arm"]][:len(v)]+(1-w)*valbase)
        np.savez_compressed(OUT/f"{part}.npz",**pkg)
        print(part,audit,disc,flush=True)
    (OUT/"results.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
