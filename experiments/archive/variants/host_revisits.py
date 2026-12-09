"""Site-specific supervised augmentation from channel-aligned repeated visits."""
import csv
import json
from collections import Counter

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch.nn import functional as F

from dense_train import segment_allowed
from host_metric import Encoder, ROOT, evaluate, load, reference
from combined_history_chronology import windows

OUT=ROOT/"host-revisits"
SEED=7689


def make_pairs(data, masks, ts, xy, synthetic, protected, split):
    measured=np.flatnonzero(~synthetic)
    cells={tuple(c) for c in np.floor(xy/2).astype(int)}
    distance=cdist(xy[measured],xy[measured])
    elapsed=np.abs(ts[measured,None]-ts[measured])
    qualified=np.triu((elapsed>=12e6)&(distance<=1.8),k=1)
    rng=np.random.default_rng(SEED)
    a,b=np.nonzero(qualified)
    order=rng.permutation(len(a))
    used=Counter()
    selected=[]
    for idx in order:
        i,j=measured[a[idx]],measured[b[idx]]
        # Cap high-density dwell regions and repeatedly used pairs.
        if max(used[i],used[j])>=5:
            continue
        if not segment_allowed(xy[i],xy[j],cells,protected):
            continue
        used[i]+=1;used[j]+=1
        selected.append((i,j,float(distance[a[idx],b[idx]])))
    assert selected
    generated={k:[[],[],[]] for k in ("resample","convex")}
    range_stats={}
    for i,j,d in selected:
        # Keep dominant source RF coherent. Replace a subset of anchor histories, or interpolate
        # features only on bins where both endpoints recorded the same Wi-Fi channel.
        home=data[i]
        donor=data[j]
        home_ch=np.rint(home[:,0,2]*5+6).astype(int)
        donor_ch=np.rint(donor[:,0,2]*5+6).astype(int)
        align=[]
        for n,ch in enumerate(home_ch):
            candidates=np.flatnonzero((donor_ch==ch)&masks[j].any(1))
            align.append(int(candidates[np.argmin(abs(candidates-n))]) if len(candidates) else -1)
        valid=np.array(align)>=0
        donor=donor[np.maximum(align,0)].copy()
        dm=masks[j,np.maximum(align,0)] & valid[:,None]
        active=masks[i]
        mean_rssi=[]
        for packets,mask in ((home,active),(donor,dm)):
            strengths=[np.median(packets[mask[:,k],k,0]) for k in range(4) if mask[:,k].any()]
            mean_rssi.append(np.mean(strengths))
        gain=np.clip(mean_rssi[0]-mean_rssi[1],-.45,.45)
        donor[...,0]+=gain
        if d<=.8:
            for src,src_mask,other,other_mask,base in ((home,active,donor,dm,i),):
                x=src.copy(); m=src_mask.copy()
                anchors=rng.choice(4,size=rng.integers(1,3),replace=False)
                use=other_mask[:,anchors]
                x[:,anchors]=np.where(use[...,None],other[:,anchors],x[:,anchors])
                m[:,anchors]|=use
                # Recompute relative RSSI from retained multi-anchor common gain, where available.
                mean=np.divide((x[...,0]*m).sum(1),m.sum(1),out=np.zeros(len(x)),where=m.sum(1)>0)
                x[...,1]=x[...,0]-mean[:,None]
                g=generated["resample"];g[0].append(x);g[1].append(m);g[2].append(xy[base])
        if .3<=d<=1.8:
            for t in (.25,.5,.75):
                x=home.copy(); m=active.copy()
                joint=active&dm
                for k in (0,*range(5,x.shape[-1])):
                    # Interpolate packet features in the real magnitude/phase-curvature domain.
                    x[...,k]=np.where(joint,(1-t)*home[...,k]+t*donor[...,k],home[...,k])
                x=np.where((dm&~active)[...,None],donor,x)
                m|=dm
                mean=np.divide((x[...,0]*m).sum(1),m.sum(1),out=np.zeros(len(x)),where=m.sum(1)>0)
                x[...,1]=x[...,0]-mean[:,None]
                y=(1-t)*xy[i]+t*xy[j]
                g=generated["convex"];g[0].append(x);g[1].append(m);g[2].append(y)
    output={}
    for method,(feat,mask,positions) in generated.items():
        positions=np.stack(positions)
        assert all(tuple(c) in cells for c in np.floor(positions/2).astype(int))
        mind=cdist(positions,protected).min() if split=="spatial" else None
        if mind is not None:
            assert mind>=.65-1e-8
        output[method]=(np.stack(feat),np.stack(mask),positions)
        range_stats[method]=dict(count=len(positions),min_guard_m=mind)
    info=dict(pairs=len(selected),unique_measured_fixes=len(used),min_visit_separation_s=min(abs(ts[i]-ts[j])/1e6 for i,j,_ in selected),
              generation=range_stats)
    return output,info


def finetune(x,m,y,extra,generated,ex,em,checkpoint,method,frac,save=None):
    torch.manual_seed(SEED)
    state=torch.load(checkpoint,weights_only=True)
    net=Encoder(x.shape[-1],"metric");net.load_state_dict(state["state"])
    mid=state["input_center"].numpy();scale=state["input_scale"].numpy()
    def normalize(arr):
        return torch.tensor(np.clip((arr-mid)/scale,-6,6),dtype=torch.float32)
    tx,tm=normalize(x),torch.tensor(m)
    target=torch.tensor((y-10)/10,dtype=torch.float32)
    cells=[tuple(c) for c in np.floor(y/2)]
    ct=Counter(cells)
    weights=torch.tensor(np.where(extra,.35,1)/np.sqrt([ct[c] for c in cells]),dtype=torch.float32)
    weights/=weights.mean()
    if method!="clean":
        sx,sm,sy=generated[method]
        sx,sm,sy=normalize(sx),torch.tensor(sm),torch.tensor((sy-10)/10,dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.008)
    gen=torch.Generator().manual_seed(SEED+1); ag=torch.Generator().manual_seed(SEED+2)
    for step in range(230):
        i=torch.randint(len(x),(48,),generator=gen)
        bx,bm,by,wt=tx[i].clone(),tm[i].clone(),target[i].clone(),weights[i].clone()
        if method!="clean":
            n=round(frac*len(i))
            k=torch.randint(len(sx),(n,),generator=ag)
            bx[-n:],bm[-n:],by[-n:],wt[-n:]=sx[k],sm[k],sy[k],.7
        pp,rr,emb=net(bx+.025*torch.randn(bx.shape,generator=gen),bm&(torch.rand(bm.shape,generator=gen)>.05))
        loss=F.smooth_l1_loss(pp,by,beta=.25,reduction="none").sum(1)
        delta=torch.linalg.vector_norm(by[:,None]-net.anchors,dim=-1)
        ranges=F.smooth_l1_loss(rr,delta,beta=.3,reduction="none").mean(1)
        metric=F.smooth_l1_loss(torch.cdist(emb,emb)/4,torch.cdist(by,by),beta=.25)
        obj=((loss+.35*ranges)*wt).mean()+.2*metric
        opt.zero_grad();obj.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
    if save:
        torch.save(dict(state=net.state_dict(),center=mid.tolist(),scale=scale.tolist()),save)
    with torch.no_grad():
        return net(normalize(ex),torch.tensor(em))[0].numpy()*10+10


def stats(p,y):
    v=evaluate(p,y)
    v["median_tail_score"]=v["p50"]+.25*v["p95"]
    return v


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    exp=ROOT/"host-metric"
    with (ROOT/"spatial-split.csv").open() as f:
        rows=list(csv.DictReader(f))
    def when(role):
        return np.array([int(r["elapsed_us"]) for r in rows if r["role"]==role])
    val,test=when("validation"),when("test")
    protected=np.stack([[float(r["x_m"]),float(r["y_m"])] for r in rows if r["role"]!="train"])
    with np.load(ROOT/"dense-training/training-labels.npz") as s:
        ts,xy,extra=s["epochs"],s["xy"],s["interpolated"]
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    blocked={f for t in np.r_[val,test,when("buffer")] for f in np.arange(t-39*25000,t+1,25000)}
    tx,tm,tf=load(paths,ts,blocked)
    vx,vm,vf=load(paths,val,tf)
    ex,em,ef=load(paths,test,tf|vf)
    aug,audit=make_pairs(tx,tm,ts,xy,extra,protected,"spatial")
    valxy=reference(val,"validation")
    with np.load(ROOT/"combined-history/predictions.npz") as base:
        kv,kt=base["val_pred"],base["pred"]
        np.testing.assert_array_equal(test,base["epochs"])
    chosen=None
    val_stats=[]
    conditions=[("clean",0.),("resample",.2),("resample",.4),("convex",.2),("convex",.4)]
    for method,frac in conditions:
        p=.75*finetune(tx,tm,xy,extra,aug,vx,vm,exp/"packet-encoder.pt",method,frac)+.25*kv
        record=dict(method=method,fraction=frac,validation=stats(p,valxy))
        val_stats.append(record)
        if chosen is None or record["validation"]["median_tail_score"]<chosen["validation"]["median_tail_score"]:
            chosen=record;vp=p.copy()
    (OUT/"selection.json").write_text(json.dumps(dict(selected=chosen,validation=val_stats,audit=audit),indent=2)+"\n")
    candidates={(chosen["method"],chosen["fraction"]),("clean",0.)}
    output={}
    result=dict(spatial_augmentation=audit,spatial_train_frames=len(tf),cross_role_frames=0)
    for split in ("spatial","chronology"):
        if split=="chronology":
            spec=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
            tr,fr=windows(spec["train"],True);te,fe=windows(spec["test"],False)
            assert fr.isdisjoint(fe)
            ts=np.array([r[0] for r in tr]); stamps=np.array([r[0] for r in te])
            tx,tm,tf=load(spec["train"],ts);ex,em,ef=load(spec["test"],stamps,tf)
            xy=np.stack([r[1] for r in tr]); extra=np.array([r[2] for r in tr])
            # The chronological protocol reserves time. Use only training positions to place new rows.
            aug,info=make_pairs(tx,tm,ts,xy,extra,np.array([[-1e6,-1e6]]),split)
            result["chronology_augmentation"]=info
            truth=np.stack([r[1] for r in te])
            with np.load(ROOT/"combined-history/chronology-predictions.npz") as base:
                np.testing.assert_array_equal(stamps,base["epochs"])
                kb=base["pred"]
            ckpt=exp/"chronology-packet-encoder.pt"
        else:
            truth=reference(test,"test");stamps=test;kb=kt;ckpt=exp/"packet-encoder.pt"
        output[split+"_epochs"]=stamps;output[split+"_truth"]=truth
        result[split]={}
        for method,frac in sorted(candidates):
            p=.75*finetune(tx,tm,xy,extra,aug,ex,em,ckpt,method,frac,OUT/f"{split}-{method}.pt")+.25*kb
            result[split][method]=stats(p,truth)
            output[split+"_"+method]=p
    np.savez_compressed(OUT/"predictions.npz",val_epochs=val,val_pred=vp,val_truth=valxy,**output)
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(chosen=chosen,result=result),indent=2))


if __name__=="__main__":
    main()
