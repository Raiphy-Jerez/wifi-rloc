"""Compare masked RF contrastive pretraining and matched scratch fits."""

import csv
import json
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from host_metric import Encoder, ROOT, load, evaluate, reference
from combined_history_chronology import windows


OUT=ROOT/"host-pretrain"
SEEDS=(71,271,571)
PRE_STEPS=400
FIT_STEPS=700


def masked_view(x,m,channel,gen,scale,strong=True):
    batch=len(m)
    prob=.22 if strong else .07
    m=m & (torch.rand(m.shape,generator=gen)>prob)
    if strong:
        channel_keep=torch.rand((batch,11),generator=gen)>.27
        use=channel_keep.gather(1,channel.long()).unsqueeze(-1)
        m=m & use
    drift=torch.randn((batch,1,4),generator=gen)*(.14 if strong else .05)
    slope=torch.randn((batch,1,4),generator=gen)*(.1 if strong else .03)
    gain=drift+slope*torch.linspace(-1,1,x.shape[1]).view(1,-1,1)
    clone=x.clone()
    clone[...,0]+=gain/scale[0]
    clone[...,1]+=(gain-gain.mean(-1,keepdim=True))/scale[1]
    clone+=torch.randn(x.shape,generator=gen)*(.065 if strong else .025)
    return clone,m


def fit_one(x,m,xy,pseudo,eval_x,eval_m,seed,pretrain,path):
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed+20)
    sample=x[m]
    q=np.percentile(sample,[15,85],axis=0)
    scale=np.maximum((q[1]-q[0])/2.07,.025).astype('f')
    center=np.median(sample,axis=0)
    def tensor(z):
        return torch.as_tensor(np.clip((z-center)/scale,-6,6),dtype=torch.float32)
    # Packet feature 2 is the channel scaled by (ch-6)/5. It is identical across radios.
    ch=torch.tensor(np.clip(np.rint(x[:,:,0,2]*5+5),0,10),dtype=torch.int64)
    xx,mm=tensor(x),torch.tensor(m)
    ex,em=tensor(eval_x),torch.tensor(eval_m)
    yy=torch.tensor((xy-10)/10,dtype=torch.float32)
    cells=[tuple(c) for c in np.floor(xy/2)]
    counts=Counter(cells)
    importance=torch.tensor(np.where(pseudo,.35,1)/np.sqrt([counts[c] for c in cells]),dtype=torch.float32)
    importance/=importance.mean()
    net=Encoder(x.shape[-1],"metric")
    if pretrain:
        projection=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,24))
        decoder=nn.Linear(16,4*x.shape[-1])
        opt=torch.optim.AdamW([*net.parameters(),*projection.parameters(),*decoder.parameters()],lr=.001,weight_decay=.006)
        for step in range(PRE_STEPS):
            i=torch.randperm(len(xx),generator=gen)[:40]
            xa,ma=masked_view(xx[i],mm[i],ch[i],gen,scale)
            xb,mb=masked_view(xx[i],mm[i],ch[i],gen,scale)
            va=net(xa,ma)[2]; vb=net(xb,mb)[2]
            za=F.normalize(projection(va),dim=-1); zb=F.normalize(projection(vb),dim=-1)
            logits=za@zb.T/.15
            diagonal=torch.arange(len(i))
            contrast=.5*(F.cross_entropy(logits,diagonal)+F.cross_entropy(logits.T,diagonal))
            # Reconstruct average features from complementary masked channels for each anchor.
            def decode(emb, mask):
                mask=mask[:,:,:,None]
                avg=(xx[i]*mask).sum(1)/mask.sum(1).clamp_min(1)
                valid=mask.any(1).float()
                pred=decoder(emb).reshape_as(avg)
                loss=F.smooth_l1_loss(pred,avg,beta=.5,reduction="none")
                return (loss*valid).sum()/(valid.sum()*x.shape[-1]).clamp_min(1)
            recon=decode(va,mb&~ma)+decode(vb,ma&~mb)
            loss=contrast+.2*recon
            opt.zero_grad(); loss.backward(); opt.step()
    # Reset the sampling stream so the scratch and pretrained networks get identical supervised batches.
    gen=torch.Generator().manual_seed(seed+101)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.008)
    for step in range(FIT_STEPS):
        i=torch.randint(len(xx),(40,),generator=gen)
        batch,bmask=masked_view(xx[i],mm[i],ch[i],gen,scale,strong=False)
        pred,dist,key=net(batch,bmask)
        rt=torch.linalg.vector_norm(yy[i,None]-net.anchors,dim=-1)
        pos=F.smooth_l1_loss(pred,yy[i],beta=.25,reduction="none").sum(-1)
        ranges=F.smooth_l1_loss(dist,rt,beta=.3,reduction="none").mean(1)
        metric=F.smooth_l1_loss(torch.cdist(key,key)/4,torch.cdist(yy[i],yy[i]),beta=.25)
        loss=((pos+.35*ranges)*importance[i]).mean()+.2*metric
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
    if path is not None:
        torch.save(dict(weights=net.state_dict(),seed=seed,pretrained=pretrain,center=torch.tensor(center),
                        scale=torch.tensor(scale)),path)
    with torch.no_grad():
        return torch.cat([net(ex[s:s+128],em[s:s+128])[0] for s in range(0,len(ex),128)]).numpy()*10+10


def collect_spatial():
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    with np.load(ROOT/"dense-training/training-labels.npz") as s:
        ts,xy,add=s["epochs"],s["xy"],s["interpolated"]
    with (ROOT/"spatial-split.csv").open() as f:
        rows=list(csv.DictReader(f))
    def when(role):
        return np.array([int(r["elapsed_us"]) for r in rows if r["role"]==role])
    val,test=when("validation"),when("test")
    blocked=set().union(*(set(np.arange(t-39*25000,t+1,25000)) for t in np.r_[val,test,when("buffer")]))
    tx,tm,tf=load(paths,ts,blocked)
    measured=when("train")
    original_frames=set()
    for path in paths:
        with np.load(path) as d:
            epoch=d["elapsed_us"]
        for index in np.flatnonzero(np.isin(epoch,measured)):
            start=index
            while start>0 and index-start+1<40 and epoch[start]-epoch[start-1]==25000:
                start-=1
            original_frames.update(epoch[start:index+1])
    assert tf == original_frames
    vx,vm,vf=load(paths,val,tf)
    ex,em,ef=load(paths,test,tf|vf)
    return tx,tm,xy,add, vx,vm,ex,em,val,test,dict(train_frames=len(tf),val_frames=len(vf),test_frames=len(ef),
                                                    spatial_overlap=0,original_training_union_frames=len(original_frames),frames_outside_original_training_union=0)


def summaries(predictions,truth):
    stats=evaluate(np.mean(predictions,axis=0),truth)
    stats["median_tail_score"]=stats["p50"]+.25*stats["p95"]
    seeds={}
    for seed,p in zip(SEEDS,predictions):
        seeds[str(seed)]=evaluate(p,truth)
    return dict(ensemble=stats,per_seed=seeds)


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",choices=("spatial","chronology"),default="spatial")
    args=parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    if args.split=="spatial":
        tx,tm,xy,add,vx,vm,ex,em,val,test,audit=collect_spatial()
        # Test features can be used for forward passes only after saving the selected method.
        valxy=reference(val,"validation")
        vals={}
        for method in ("scratch","pretrained"):
            predictions=[fit_one(tx,tm,xy,add,vx,vm,s,method=="pretrained",OUT/f"{method}-{s}.pt") for s in SEEDS]
            vals[method]=summaries(predictions,valxy)
            np.savez_compressed(OUT/f"{method}-validation.npz",epochs=val,pred=np.mean(predictions,axis=0),
                                truth=valxy,seeds=SEEDS,individual=predictions)
        chosen=min(vals,key=lambda k:vals[k]["ensemble"]["median_tail_score"])
        (OUT/"selection.json").write_text(json.dumps(dict(validation=vals,chosen=chosen,audit=audit),indent=2)+"\n")
        truth=reference(test,"test")
        metrics={}
        for method in vals:
            ps=[]
            for s in SEEDS:
                state=torch.load(OUT/f"{method}-{s}.pt",weights_only=True)
                net=Encoder(tx.shape[-1],"metric"); net.load_state_dict(state["weights"])
                test_input=torch.tensor(ex,dtype=torch.float32)
                scaled=((test_input-state["center"])/state["scale"]).clamp(-6,6)
                with torch.no_grad():
                    ps.append(net(scaled,torch.tensor(em))[0].numpy()*10+10)
            metrics[method]=summaries(ps,truth)
            np.savez_compressed(OUT/f"{method}-spatial.npz",epochs=test,truth=truth,pred=np.mean(ps,axis=0),individual=ps)
        (OUT/"spatial.json").write_text(json.dumps(metrics,indent=2)+"\n")
        print(chosen,metrics[chosen]["ensemble"])
    else:
        spec=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
        tr,fr=windows(spec["train"],True); te,fe=windows(spec["test"],False)
        assert fr.isdisjoint(fe)
        tx,tm,f=load(spec["train"],[r[0] for r in tr])
        stamps=np.array([r[0] for r in te])
        ex,em,_=load(spec["test"],stamps,f)
        xy=np.stack([r[1] for r in tr]); inter=np.array([r[2] for r in tr])
        ctruth=np.stack([r[1] for r in te])
        result={}
        for method in ("scratch","pretrained"):
            ps=[fit_one(tx,tm,xy,inter,ex,em,s,method=="pretrained",None) for s in SEEDS]
            result[method]=summaries(ps,ctruth)
            np.savez_compressed(OUT/f"{method}-chronology.npz",epochs=stamps,truth=ctruth,pred=np.mean(ps,axis=0),individual=ps)
        (OUT/"chronology.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
