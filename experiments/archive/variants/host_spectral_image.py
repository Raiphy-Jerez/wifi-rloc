"""Inpaint the hop-by-subcarrier CSI surface on exclusively disjoint training packets."""
import json
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from host_spectral import ROOT,FIELD,K,FRAME,load_registry,chrono_labels
from host_sim_metric import OUT as PRIOR
from calibrate_rssi import evaluate

OUT=FIELD/"host-spectral-image"
SEED=37214


def raw_fields(raw,length,rssi):
    z=raw[...,1:256:2].astype('f')+1j*raw[...,:256:2].astype('f')
    ll=z[...,K%64];ht=np.where((length>=256)[...,None],z[...,64+K%64],ll)
    a=np.log(np.maximum(np.abs(ht),1))
    b=np.log(np.maximum(np.abs(ll),1))
    curvature=np.zeros_like(a)
    unit=ht/np.maximum(np.abs(ht),1)
    turn=unit[...,2:]*unit[...,:-2]*unit[...,1:-1].conj()**2
    good=(np.diff(K)[1:]==1)&(np.diff(K)[:-1]==1)
    curvature[...,1:-1]=np.where(good,np.abs(1-turn),0)
    return np.stack((a-a.mean(-1,keepdims=True),b-a,curvature,np.broadcast_to((rssi[...,None]+65)/10,a.shape)),axis=2)


def image(fields,visible,channels):
    out=np.zeros((4,5,11,len(K)),np.float32)
    for c in range(1,12):
        m=visible[channels==c]
        f=fields[channels==c]
        count=m.sum(0)
        if len(f):
            out[:,:4,c-1]=(f*m[:,:,None,None]).sum(0)/np.maximum(count,1)[:,None,None]
            out[:,4,c-1]=np.broadcast_to((count>0)[:,None],(4,len(K)))
    return out


def dataset(part):
    registry,paths=load_registry(part=="chrono")
    if part=="chrono":
        splits=json.loads((ROOT/"field-splits.json").read_text())["splits"]
        paths.extend([("validation",p) for p in splits["val"]])
    data=[]; selfsupervised=[]; ssl_used=set(); used={r:set() for r in ("train","test","validation","buffer")}
    for role,path in paths:
        with np.load(path) as d:
            ts=d["elapsed_us"]; seen=d["mask"][:,:4]; ch=d["channel"]
            raw=d["raw"][:,:4];length=d["length"][:,:4]; rssi=np.rint(d["meta"][:,:4,0]*100)
            if part=="chrono": registry=chrono_labels(ts,d["target"],role)
        fields=raw_fields(raw,length,rssi)
        earliest=np.maximum.accumulate(np.where(np.r_[True,np.diff(ts)!=FRAME],np.arange(len(ts)),0))
        train_mask=np.zeros(len(ts),bool)
        items=sorted([i for i,t in enumerate(ts) if t in registry],key=lambda i:registry[ts[i]][1])
        for i in items:
            role,pseudo,xy=registry[ts[i]]
            first=max(i-39,earliest[i])
            if i-first+1<16 or not seen[i-15:i+1].any(0).all(): continue
            sl=slice(first,i+1); rf=set(ts[sl])
            if pseudo and any(rf&used[r] for r in ("validation","test","buffer")): continue
            used[role].update(rf)
            if role=="train":train_mask[sl]=True
            if role=="buffer":continue
            data.append((int(ts[i]),role,pseudo,xy,image(fields[sl],seen[sl],ch[sl])))
        ids=np.flatnonzero(train_mask)
        for seq in np.split(ids,np.flatnonzero(np.diff(ts[ids])!=FRAME)+1):
            for begin in range(0,len(seq)-10,11):
                # One sweep once in the self-supervision pool. Train windows
                # can later overlap when carrying distinct supervised labels.
                ix=seq[begin:begin+11]
                assert ssl_used.isdisjoint(ts[ix])
                ssl_used.update(ts[ix])
                selfsupervised.append(image(fields[ix],seen[ix],ch[ix]))
    assert ssl_used <= used["train"]
    for a in used:
        for b in used:
            if a!=b:assert used[a].isdisjoint(used[b])
    return sorted(data),np.stack(selfsupervised),dict(ssl_unique_frames=len(ssl_used),
        ssl_train_only=True,held_overlap=0,full_sweeps=len(selfsupervised))


class ImageNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias=nn.Parameter(torch.zeros(1,4,11,len(K)))
        self.first=nn.Sequential(nn.Conv2d(5,10,(3,5),padding=(1,2)),nn.SiLU(),
                                 nn.Conv2d(10,12,(3,5),stride=(1,2),padding=(1,2)),nn.SiLU())
        self.second=nn.Sequential(nn.Conv2d(12,16,(3,5),stride=(2,2),padding=(1,2)),nn.SiLU())
        self.reconstruct=nn.Sequential(nn.Conv2d(16,12,(3,3),padding=1),nn.SiLU(),nn.Conv2d(12,4,1))
        self.anchor=nn.Sequential(nn.Linear(16*3*4,24),nn.LayerNorm(24),nn.SiLU())
        self.output=nn.Sequential(nn.Linear(4*24,32),nn.SiLU(),nn.Linear(32,2))

    def encode(self,x):
        return self.second(self.first(x))

    def forward(self,x):
        n=len(x)
        z=self.encode(x.flatten(0,1))
        e=self.anchor(F.adaptive_avg_pool2d(z,(3,4)).flatten(1)).reshape(n,-1)
        return self.output(e), e


def masked_pretrain(net,pool):
    x=torch.from_numpy(pool.reshape(-1,5,11,len(K)))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003)
    hist=[]
    for step in range(320):
        b=x[torch.randint(len(x),(32,))]
        grid=torch.rand(32,1,11,9)<.23
        holes=F.interpolate(grid.float(),size=(11,len(K)),mode="nearest").bool() | (torch.rand(32,1,11,1)<.09)
        measured=b[:,4:]>0
        observed=measured&~holes
        masked=torch.cat((b[:,:4]*observed,observed.float()),dim=1)
        z=net.encode(masked)
        pred=F.interpolate(net.reconstruct(z),size=(11,len(K)),mode="bilinear",align_corners=False)+net.bias
        err=F.smooth_l1_loss(pred,b[:,:4],reduction="none",beta=.15)
        loss=(err*(measured&holes)).sum()/((measured&holes).sum()*4).clamp_min(1)
        opt.zero_grad();loss.backward();opt.step()
        hist.append(loss.item())
    return np.mean(hist[:20]),np.mean(hist[-20:])


def training(part):
    torch.manual_seed(SEED)
    rows,pool,audit=dataset(part)
    roles=np.array([r[1] for r in rows]); ts=np.array([r[0] for r in rows])
    x=torch.from_numpy(np.stack([r[4] for r in rows]))
    y=np.stack([r[3] for r in rows])
    tr,va,te=[np.flatnonzero(roles==r) for r in ("train","validation","test")]
    target=torch.tensor((y[tr]-10)/10,dtype=torch.float32)
    net=ImageNet()
    audit["early_late_train_masked_huber"]=list(masked_pretrain(net,pool))
    with np.load(PRIOR/f"synthetic-{part}-predictions.npz") as d:
        np.testing.assert_array_equal(d["epochs"],ts[te]); prior=d["pred"]
        if part=="spatial":
            np.testing.assert_array_equal(d["val_epochs"],ts[va]); vp=d["val_pred"]
    if part=="chrono":
        # Use the spatial-selected blend and number of updates without access
        # to later-walk target labels. Chronological validation is unused.
        saved=json.loads((OUT/"spatial-selection.json").read_text())
        frozen=saved["recipe"]
        standalone_step=saved["standalone_step"]
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.008)
    cells=list(map(tuple,np.floor(y[tr]/2)));counts=Counter(cells)
    weight=torch.tensor(np.array([1/np.sqrt(counts[c]) for c in cells])*np.where(
        [rows[i][2] for i in tr],.35,1),dtype=torch.float32);weight/=weight.mean()
    independent=None
    best=None
    stages=(40,120,250,450) if part=="spatial" else (frozen["steps"],standalone_step)
    for step in range(max(stages)+1):
        if step>0:
            net.train()
            ids=torch.randint(len(tr),(20,))
            sample=x[tr[ids]].clone()
            suppress=torch.rand(len(ids),4,1,11,1)<.05
            sample*=~suppress
            estimate,_=net(sample)
            err=F.smooth_l1_loss(estimate,target[ids],beta=.3,reduction="none").sum(1)
            loss=(err*weight[ids]).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
        if step not in stages:continue
        net.eval()
        if part=="spatial":
            with torch.no_grad(): p=net(x[va])[0].numpy()*10+10
            direct=evaluate(p,y[va])
            if independent is None or direct["selection_score"]<independent[0]:
                independent=(direct["selection_score"],step,{n:v.detach().clone() for n,v in net.state_dict().items()})
            for fraction in (0.,.25,.5,.75,1.):
                pred=p*fraction+vp*(1-fraction); m=evaluate(pred,y[va])
                if best is None or m["selection_score"] < best[0]:
                    best=m["selection_score"],dict(steps=step,fraction=fraction),{n:v.detach().clone() for n,v in net.state_dict().items()},pred,m
        else:
            if step==frozen["steps"]:
                best=0,frozen,{n:v.detach().clone() for n,v in net.state_dict().items()},None,None
            if step==standalone_step:
                independent=0,step,{n:v.detach().clone() for n,v in net.state_dict().items()}
    _,cfg,state,val_pred,val_metric=best
    OUT.mkdir(exist_ok=True)
    (OUT/f"{part}-selection.json").write_text(json.dumps(dict(audit=audit,recipe=cfg,standalone_step=independent[1],validation=val_metric),indent=2))
    net.load_state_dict(state)
    with torch.no_grad():
        stand=net(x[te])[0].numpy()*10+10
        p=cfg["fraction"]*stand+(1-cfg["fraction"])*prior
        net.load_state_dict(independent[2])
        stand=net(x[te])[0].numpy()*10+10
    result=dict(recipe=cfg,standalone_steps=independent[1],audit=audit,standalone=evaluate(stand,y[te]),combined=evaluate(p,y[te]),
                prior=evaluate(prior,y[te]))
    (OUT/f"{part}-results.json").write_text(json.dumps(result,indent=2))
    payload=dict(epochs=ts[te],truth=y[te],pred=p,standalone=stand)
    if part=="spatial":payload.update(val_epochs=ts[va],val_truth=y[va],val_pred=val_pred)
    np.savez_compressed(OUT/f"{part}-predictions.npz",**payload)
    print(part,result,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    training("spatial")
    training("chrono")
