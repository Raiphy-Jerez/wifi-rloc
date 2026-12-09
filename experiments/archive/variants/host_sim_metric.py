"""Compare synthetic-first and random initialization of a shared field RF encoder."""
import argparse
from collections import Counter
from hashlib import sha256
import json

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from calibrate_rssi import evaluate
from host_spectral import FIELD, ROOT, K, FRAME, load_registry, chrono_labels

OUT = FIELD / "host-sim-metric"
SEEDS = (31,73)
HISTORY = 40


def packet_features(data):
    signal = np.rint(data["meta"][:,:4,0]*100)
    mask = data["mask"][:,:4]
    raw = data["raw"][:,:4,:256]
    length = data["length"][:,:4]
    channel = data["channel"]
    h = raw[...,1::2].astype(np.float32)+1j*raw[...,::2].astype(np.float32)
    l = h[...,K%64]
    h = np.where((length>=256)[...,None],h[...,64+K%64],l)
    mag = 20*np.log10(np.maximum(abs(h),1))
    mag_l = 20*np.log10(np.maximum(abs(l),1))
    rel = (mag-mag.mean(-1,keepdims=True))/5
    base = [(signal+60)/10,np.broadcast_to(((channel-6)/5)[:,None],signal.shape),
            (mag.mean(-1)-25)/8,(mag_l.mean(-1)-25)/8,
            mag.std(-1)/4,mag_l.std(-1)/4]
    for part in np.array_split(np.arange(len(K)),8):
        base.append(rel[...,part].mean(-1))
    for lag in (2,6,12,20):
        i=np.flatnonzero(np.isin(K+lag,K))
        a,b=h[...,i],h[...,np.searchsorted(K,K[i]+lag)]
        power=np.maximum((abs(a)**2).sum(-1)*(abs(b)**2).sum(-1),1.)
        corr=np.abs((a*b.conj()).sum(-1))/np.sqrt(power)
        base.append(np.log(np.maximum(1-corr*corr,.002))/3)
    vec=np.stack(base,-1).astype(np.float32)
    vec=np.where(mask[...,None],vec,0)
    return np.concatenate([vec,mask[...,None]],axis=-1).astype(np.float32),mask


def geometry(data):
    meta=data["meta"][:,:4,5:7]*20
    seen=data["mask"][:,:4]
    return np.stack([np.median(meta[seen[:,a],a],axis=0) for a in range(4)])


def pack(rows):
    ts,role,pseudo,xy,windows,sites=zip(*rows)
    pos=np.stack(sites).astype(np.float32)
    return dict(t=np.array(ts),role=np.array(role),pseudo=np.array(pseudo),xy=torch.tensor(np.stack(xy),dtype=torch.float32),
                windows=torch.from_numpy(np.stack(windows)),site=torch.from_numpy(pos))


def prepared(chrono=False,sim=False,synthetic_manifest=None):
    split_path=synthetic_manifest or ROOT/"synthetic-splits.json"
    if sim:
        splits=json.loads(split_path.read_text())["splits"]
        files=[(role,p) for role in ("train","val") for p in splits[role]]
        labels=None
    else:
        labels,files=load_registry(chrono)
    rows=[]
    used={r:set() for r in ("train","test","validation","buffer")}
    for part,path in files:
        with np.load(path) as d:
            ts=d["elapsed_us"]; vec,seen=packet_features(d)
            anchors=geometry(d)
            if sim:
                assert (d["truth_source"]=="SIMULATED").all()
                target=d["target"]
                entries=[(i,(part,False,target[i,:2])) for i in range(39,len(ts),12)
                         if np.isfinite(target[i,:2]).all()]
            else:
                registry=chrono_labels(ts,d["target"],part) if chrono else labels
                indexes=np.flatnonzero([t in registry for t in ts])
                entries=[(i,registry[int(ts[i])]) for i in sorted(indexes,key=lambda j:registry[int(ts[j])][1])]
        for i,(role,pseudo,xy) in entries:
            lo=max(0,i-HISTORY+1)
            if not sim:
                breaks=np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
                if len(breaks):
                    lo+=breaks[-1]+1
            if i-lo<15 or not seen[i-15:i+1].any(0).all():
                continue
            if not sim:
                frames=set(ts[lo:i+1])
                if pseudo and any(frames&used[r] for r in ("test","validation","buffer")):
                    continue
                used[role].update(frames)
            if role=="buffer":
                continue
            w=np.zeros((HISTORY,4,vec.shape[-1]),dtype=np.float32)
            w[-(i-lo+1):]=vec[lo:i+1]
            # Canonical geometry order: lower then upper anchors, each ordered by X.
            yorder=anchors[:,1].argsort()
            order=np.r_[yorder[:2][np.argsort(anchors[yorder[:2],0])],
                        yorder[2:][np.argsort(anchors[yorder[2:],0])]]
            rows.append((int(ts[i]),role,pseudo,xy,w[:,order],anchors[order]))
    if not sim:
        for a in used:
            for b in used:
                if a!=b:
                    assert used[a].isdisjoint(used[b])
        rows.sort(key=lambda r:r[0])
    return pack(rows)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.packet=nn.Sequential(nn.Linear(18,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU())
        self.anchor=nn.Sequential(nn.Linear(36,32),nn.SiLU(),nn.Linear(32,16),nn.LayerNorm(16),nn.SiLU())
        self.range=nn.Linear(16,1)
        self.fuse=nn.Sequential(nn.Linear(4*18,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.xy=nn.Linear(24,2)

    def forward(self,window,site):
        mask=window[...,-1:]
        count=mask.sum(1).clamp_min(1)
        z=self.packet(window[...,:-1])
        avg=(z*mask).sum(1)/count
        std=((z.square()*mask).sum(1)/count-avg.square()).clamp_min(1e-6).sqrt()
        rssi=window[...,0:1]
        level=(rssi*mask).sum(1)/count
        spread=((rssi.square()*mask).sum(1)/count-level.square()).clamp_min(1e-6).sqrt()
        high=rssi.masked_fill(mask==0,-20).amax(1)
        h=self.anchor(torch.cat([avg,std,level,high,spread,count/HISTORY],-1))
        center=site.mean(1,keepdim=True)
        xy=self.fuse(torch.cat([h,(site-center)/10],-1).flatten(1))
        return self.xy(xy)*10+center[:,0],F.softplus(self.range(h)[...,0])*10,h,torch.cat([level,high,spread],-1)


def gather(data,index):
    return data["windows"][index],data["site"][index],data["xy"][index]


@torch.no_grad()
def infer(net,data,ix):
    preds,embeddings,signals=[],[],[]
    for part in np.array_split(ix,max(1,int(np.ceil(len(ix)/96)))):
        w,s,_=gather(data,part)
        pred,_,h,signal=net(w,s)
        preds.extend(pred.numpy())
        embeddings.extend(h.flatten(1).numpy())
        signals.extend(signal.flatten(1).numpy())
    return np.asarray(preds),np.asarray(embeddings),np.asarray(signals)


def train_epoch(model,opt,data,train_ix,rng,sim=False):
    model.train()
    for idx in np.array_split(rng.permutation(train_ix),max(1,int(np.ceil(len(train_ix)/64)))):
        w,s,t=gather(data,idx)
        if sim:
            # Uncertain board gain, noncoherent amplitude and fluctuating RF noise.
            w=w.clone()
            w[...,0]+=(torch.randn(len(idx),1,4)*.4+torch.randn(len(idx),1,1)*.5)*w[...,-1]
            w[...,2:4]+=torch.randn(len(idx),1,4,2)*.32*w[...,-1:]
        xy,ranges,_,_=model(w,s)
        dist=(s-t[:,None]).square().sum(-1).sqrt()
        loss=F.smooth_l1_loss(xy,t,beta=2.,reduction="none").mean(-1)+.35*F.smooth_l1_loss(ranges,dist,beta=2.,reduction="none").mean(-1)
        importance=torch.tensor(np.where(data["pseudo"][idx],.35,1),dtype=torch.float32)
        loss=(loss*importance).sum()/importance.sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),8.)
        opt.step()


def pretrain(model,seed,data):
    train=np.flatnonzero(data["role"]=="train")
    val=np.flatnonzero(data["role"]=="val")
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.002)
    best=None
    for ep in range(1,13):
        train_epoch(model,opt,data,train,rng,sim=True)
        if ep in (4,8,12):
            metric=evaluate(infer(model,data,val)[0],data["xy"][val].numpy())
            if best is None or metric["selection_score"]<best[0]:
                best=(metric["selection_score"],ep,{k:v.detach().clone() for k,v in model.state_dict().items()},metric)
    model.load_state_dict(best[2])
    torch.save(best[2],OUT/f"synthetic-seed-{seed}.pt")
    return dict(seed=seed,epoch=best[1],sim_train=len(train),sim_val=len(val),validation=best[3])


def scaled_dists(features,signal,ntrain):
    blocks=[]
    for x in (features,signal):
        lo,hi=np.quantile(x[:ntrain],[.1,.9],axis=0)
        std=np.maximum((hi-lo)/2.563,.07)
        z=np.clip((x-np.median(x[:ntrain],axis=0))/std,-5,5)/np.sqrt(x.shape[-1])
        blocks.append(cdist(z,z[:ntrain],"sqeuclidean"))
    return .6*blocks[0]+.4*blocks[1]


def fit_field(net,data,epoch_set,seed,chrono=False,freeze_method=None):
    train=np.flatnonzero(data["role"]=="train")
    val=np.flatnonzero(data["role"]==("test" if chrono else "validation"))
    test=np.flatnonzero(data["role"]=="test")
    y=data["xy"][train].numpy()
    cells=list(map(tuple,np.floor(y/2)))
    count=Counter(cells)
    reg=np.sqrt([count[c] for c in cells])/np.where(data["pseudo"][train],.35,1.)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
    rng=np.random.default_rng(seed+8259)
    best=None
    for ep in range(1,max(epoch_set)+1):
        train_epoch(net,opt,data,train,rng)
        if ep not in epoch_set: continue
        pred,emb,signals=infer(net,data,np.r_[train,val])
        d2=scaled_dists(emb,signals,len(train))
        for method in (["direct","readout"] if freeze_method is None else [freeze_method]):
            if method=="readout":
                gram=np.exp(-d2/(2*1.4**2))
                coef=solve(gram[:len(train)]+np.diag(.02*reg),y-y.mean(0),assume_a="pos")
                provisional=y.mean(0)+gram[len(train):]@coef
            else: provisional=pred[len(train):]
            metric={} if chrono else evaluate(provisional,data["xy"][val].numpy())
            score=0 if chrono else metric["selection_score"]
            if best is None or score<best[0]:
                best=(score,ep,method,{k:v.detach().clone() for k,v in net.state_dict().items()},provisional.copy(),metric)
    _,ep,method,state,vpred,metrics=best
    net.load_state_dict(state)
    if chrono:
        return ep,method,state,vpred,metrics,vpred
    pred,emb,signals=infer(net,data,np.r_[train,test])
    if method=="readout":
        d2=scaled_dists(emb,signals,len(train)); gram=np.exp(-d2/(2*1.4**2))
        coef=solve(gram[:len(train)]+np.diag(.02*reg),y-y.mean(0),assume_a="pos")
        pred=y.mean(0)+gram@coef
    return ep,method,state,vpred,metrics,pred[len(train):]


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cfg=json.loads((ROOT/"synthetic-splits.json").read_text())["splits"]
    field=prepared()
    sim=prepared(sim=True)
    chrono=prepared(chrono=True)
    manifest=dict(synthetic_sessions={k:len(v) for k,v in cfg.items()},spatial_split_sha256=sha256((FIELD/"spatial-split.csv").read_bytes()).hexdigest(),
                  synthetic_manifest_sha256=sha256((ROOT/"synthetic-splits.json").read_bytes()).hexdigest(),spatial_overlap_frames=0,chrono_overlap_frames=0,
                  seeds=list(SEEDS),spatial_rows={str(r):int(np.sum(field["role"]==r)) for r in np.unique(field["role"])})
    (OUT/"protocol.json").write_text(json.dumps(manifest,indent=2))
    for seed in SEEDS:
        torch.manual_seed(seed)
        synthetic=Encoder()
        sm=pretrain(synthetic,seed,sim)
        print("synthetic seed",seed,sm,flush=True)
        (OUT/f"synthetic-seed-{seed}.json").write_text(json.dumps(sm,indent=2))
        for mode in ("synthetic","scratch"):
            torch.manual_seed(seed)
            net=Encoder()
            if mode=="synthetic": net.load_state_dict(synthetic.state_dict())
            ep,method,state,vpred,metrics,pred=fit_field(net,field,(4,12,24,48),seed)
            selected=dict(seed=seed,mode=mode,epoch=ep,method=method,validation=metrics)
            (OUT/f"{mode}-{seed}-selection.json").write_text(json.dumps(selected,indent=2))
            torch.save(state,OUT/f"{mode}-{seed}.pt")
            val=np.flatnonzero(field["role"]=="validation")
            test=np.flatnonzero(field["role"]=="test")
            np.savez_compressed(OUT/f"{mode}-{seed}-spatial.npz",epochs=field["t"][test],truth=field["xy"][test].numpy(),pred=pred,
                                val_epochs=field["t"][val],val_truth=field["xy"][val].numpy(),val_pred=vpred)
            torch.manual_seed(seed)
            net=Encoder()
            if mode=="synthetic": net.load_state_dict(synthetic.state_dict())
            _,_,_,_,_,cpred=fit_field(net,chrono,[ep],seed,True,method)
            test=np.flatnonzero(chrono["role"]=="test")
            np.savez_compressed(OUT/f"{mode}-{seed}-chrono.npz",epochs=chrono["t"][test],truth=chrono["xy"][test].numpy(),pred=cpred)
            print("finished",mode,seed,"selection",selected,flush=True)
    results={}
    for mode in ("synthetic","scratch"):
        for split in ("spatial","chrono"):
            allp=[dict(np.load(OUT/f"{mode}-{seed}-{split}.npz")) for seed in SEEDS]
            for a in allp:
                np.testing.assert_array_equal(a["epochs"],allp[0]["epochs"])
            pred=np.mean([a["pred"] for a in allp],axis=0)
            truth=allp[0]["truth"]; epochs=allp[0]["epochs"]
            with np.load(ROOT/"field-comparison-predictions.npz" if split=="chrono" else FIELD/"predictions.npz") as ref:
                np.testing.assert_array_equal(epochs,ref["elapsed_us" if split=="chrono" else "epochs"])
                np.testing.assert_allclose(truth,ref["truth"])
            metrics=evaluate(pred,truth)
            payload=dict(epochs=epochs,truth=truth,pred=pred)
            if split=="spatial":
                payload.update(val_epochs=allp[0]["val_epochs"],val_truth=allp[0]["val_truth"],val_pred=np.mean([a["val_pred"] for a in allp],axis=0))
                metrics["validation"]=evaluate(payload["val_pred"],payload["val_truth"])
            results[f"{mode}-{split}"]=metrics
            np.savez_compressed(OUT/f"{mode}-{split}-predictions.npz",**payload)
    (OUT/"results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__":
    main()
