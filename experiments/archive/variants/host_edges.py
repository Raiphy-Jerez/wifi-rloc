"""Learn oriented boundary distances and reconstruct XY without clipping to the hull."""
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from host_sim_metric import FIELD, Encoder, prepared, evaluate
from host_los import simdata

OUT=FIELD/"host-edges"
SEEDS=(1349,2731)


def edge_frame(site):
    # Canonical geometry order is lower-left, lower-right, upper-left, upper-right.
    mid=site.mean(1)
    rel=site-mid[:,None]
    angle=torch.atan2(rel[...,1],rel[...,0])
    order=angle.argsort(1)
    # Rotate this convex CCW list to start at canonical anchor zero for each site.
    zero=(order==0).long().argmax(1)
    lookup=(zero[:,None]+torch.arange(4)[None]) %4
    idx=order.gather(1,lookup)
    a=torch.gather(site,1,idx[:,:,None].expand(-1,-1,2))
    end=torch.roll(a,-1,1)
    side=end-a
    norm=F.normalize(torch.stack((-side[...,1],side[...,0]),-1),dim=-1)
    origin=((a-mid[:,None])*norm).sum(-1)
    return mid,norm,origin


def signed(x,mid,n,origin):
    return ((x-mid)[:,None]*n).sum(-1)-origin


class EdgeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.rf=Encoder()
        self.head=nn.Sequential(nn.Linear(64+12+8,72),nn.SiLU(),nn.Linear(72,48),nn.SiLU(),nn.Linear(48,12))

    def forward(self,w,site):
        mid,n,off=edge_frame(site)
        xy,_,h,s=self.rf(w,site)
        vec=self.head(torch.cat((h.flatten(1),s.flatten(1),((site-mid[:,None])/10).flatten(1)),1))
        d=vec[:,:4]*10
        inside=vec[:,4:8]
        # Weighted normal equations recover an unrestricted XY intersection in local coordinates.
        scale=.4+1.2*vec[:,8:].sigmoid()
        normal=n.transpose(1,2)@(n*scale[:,:,None])
        rhs=n.transpose(1,2)@((d+off)*scale)[:,:,None]
        offset=torch.linalg.solve(normal,rhs).squeeze(-1)
        signed_xy=mid+offset
        return signed_xy,xy,d,inside,mid,n,off


def fit_step(net,opt,data,idx,generator,aug):
    w=data["windows"][idx]
    if aug:
        w=w.clone()
        gain=torch.randn((len(w),1,4),generator=generator)*.16
        w[...,0]+=gain*w[...,-1]
    p,xy,d,side,mid,n,offset=net(w,data["site"][idx])
    target=data["xy"][idx]
    truth=signed(target,mid,n,offset)
    # Soft signs tolerate sub-meter uncertainty close to the hull.
    flag=(truth/1.0).sigmoid()
    class_loss=F.binary_cross_entropy_with_logits(side,flag)
    union_prob=side.sigmoid().prod(1).clamp(.0001,.9999)
    membership=F.binary_cross_entropy(union_prob,flag.prod(1))
    geom=F.smooth_l1_loss(d/10,truth/10,beta=.22)
    recon=F.smooth_l1_loss(p/10,target/10,beta=.22)
    prior=F.smooth_l1_loss(xy/10,target/10,beta=.22)
    consistency=F.smooth_l1_loss(signed(p,mid,n,offset)/10,d/10,beta=.22)
    loss=recon+.55*prior+.5*geom+.15*class_loss+.1*membership+.1*consistency
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()


def predict(net,data,ids):
    pred=[];sides=[]
    with torch.no_grad():
        for block in np.array_split(ids,max(1,int(np.ceil(len(ids)/128)))):
            p,base,_,side,*_=net(data["windows"][block],data["site"][block])
            pred.append((.65*p+.35*base).numpy());sides.append(side.sigmoid().numpy())
    return np.concatenate(pred),np.concatenate(sides)


def score(p,truth):
    m=evaluate(p,truth);m["median_tail_score"]=m["p50"]+.25*m["p95"]
    return m


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    sim=simdata(); sim_tr=np.flatnonzero(sim["role"]=="train"); pre={}
    for seed in SEEDS:
        torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=EdgeModel()
        # Shared starting encoder was learned on purely synthetic data.
        chk=FIELD/"host-sim-metric"/f"synthetic-seed-{31 if seed==SEEDS[0] else 73}.pt"
        net.rf.load_state_dict(torch.load(chk,weights_only=True))
        opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.006)
        for _ in range(360): fit_step(net,opt,sim,rng.choice(sim_tr,56),gen,True)
        pre[seed]={k:t.detach().clone() for k,t in net.state_dict().items()}
    result=dict(sim_training=len(sim_tr))
    for partition,is_chrono in (("spatial",False),("chronology",True)):
        ds=prepared(chrono=is_chrono)
        tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"]);val=np.flatnonzero(ds["role"]=="validation")
        te=np.flatnonzero(ds["role"]=="test")
        with np.load(FIELD/"host-domain"/("chrono-predictions.npz" if is_chrono else "spatial-predictions.npz")) as b:
            np.testing.assert_array_equal(b["epochs"],ds["t"][te]);bt=b["pred"]
            if not is_chrono:
                np.testing.assert_array_equal(b["val_epochs"],ds["t"][val]);bv=b["val_pred"]
        stages=(100,350) if not is_chrono else (sel["step"],)
        states={k:[] for k in stages};vv={k:[] for k in stages}
        for seed in SEEDS:
            torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
            rng=np.random.default_rng(seed+1)
            net=EdgeModel();net.load_state_dict(pre[seed])
            opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.007)
            for step in range(1,max(stages)+1):
                fit_step(net,opt,ds,rng.choice(tr,40),gen,False)
                if step in stages:
                    states[step].append({k:t.detach().clone() for k,t in net.state_dict().items()})
                    if not is_chrono: vv[step].append(predict(net,ds,val)[0])
        if not is_chrono:
            choices=[]
            for k in stages:
                p=np.mean(vv[k],axis=0)
                for w in (0.,.25,.5,1.):
                    m=score(w*p+(1-w)*bv,ds["xy"][val].numpy())
                    choices.append(dict(step=k,fraction=w,validation=m))
            pure=min((c for c in choices if c["fraction"]==1),key=lambda c:c["validation"]["median_tail_score"])
            sel=min(choices,key=lambda c:c["validation"]["median_tail_score"])
            if sel["fraction"]==0:sel=dict(sel,step=pure["step"])
            (OUT/"selection.json").write_text(json.dumps(dict(chosen=sel,standalone=pure,options=choices),indent=2)+"\n")
        tp=[];prob=[]
        for j,seed in enumerate(SEEDS):
            net=EdgeModel();net.load_state_dict(states[sel["step"]][j]);p,flags=predict(net,ds,te)
            tp.append(p);prob.append(flags)
        p=np.mean(tp,axis=0);flags=np.mean(prob,axis=0);w=sel["fraction"];pred=w*p+(1-w)*bt
        yy=ds["xy"][te]
        truthside=(signed(yy,*edge_frame(ds["site"][te]))>=0).numpy()
        truth=yy.numpy();out=~truthside.all(1)
        res=dict(primary=score(pred,truth),standalone=score(p,truth),baseline=score(bt,truth),
                 measured_training=len(tr),outside_labels=int(out.sum()),
                 per_edge_sign_accuracy=float(((flags>.5)==truthside).mean()),
                 inside_outside_Brier=float(np.mean((flags.prod(1)-truthside.all(1))**2)))
        extras={}
        if not is_chrono:
            extras.update(val_epochs=ds["t"][val],val_truth=ds["xy"][val].numpy(),val_pred=w*np.mean(vv[sel["step"]],axis=0)+(1-w)*bv)
        result[partition]=res
        np.savez_compressed(OUT/f"{partition}.npz",epochs=ds["t"][te],truth=truth,pred=pred,pure=p,sign_prob=flags,**extras)
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
