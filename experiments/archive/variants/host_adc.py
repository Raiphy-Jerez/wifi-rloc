"""Test field CSI code occupancy and residual hardware-state features in ordinal localization."""
import json
import copy
import numpy as np
import torch
from torch.nn import functional as F
from host_ordinal import OUT as ORD, Compare, inputs, refs, invert, report, SEEDS
from host_ord_spectra import OrdinalFeatures,load_net
from host_sim_metric import FIELD, prepared,geometry
from host_spectral import K,FRAME,load_registry

OUT=FIELD/"host-adc"
FEATURES=("code_entropy","occupied_fraction","code_gcd","even_code_rate","signed_limit_rate",
          "both_zero_rate","nearzero_rate","iq_eigen_ratio","amplitude_scaling","q10_frac_grid")
FAMILIES={"codes":[0,1,2,3,4,5,6],"ellipse":[0,1,2,3,4,5,6,7,8,9]}


def packet_measurements(raw):
    z=raw.reshape(*raw.shape[:2],2,64,2)[:,:,:,K%64,:].astype(np.int16)
    shape=z.shape[:-2]
    vals=z.reshape(-1,z.shape[-2]*2)
    codes=vals+128
    hist=np.bincount((np.arange(len(vals))[:,None]*256+codes).ravel(),minlength=len(vals)*256).reshape(len(vals),256)/vals.shape[1]
    entropy=-(hist*np.log2(np.maximum(hist,1e-8))).sum(1)
    occupancy=(hist>0).mean(1)
    spacing=np.gcd.reduce(np.abs(np.diff(np.sort(vals,axis=1),axis=1)),axis=1)
    even=(vals%2==0).mean(1)
    signedlim=((vals==127)|(vals==-128)).mean(1)
    q,i=z[...,0].reshape(len(vals),-1),z[...,1].reshape(len(vals),-1)
    null=((q==0)&(i==0)).mean(1)
    near=((np.abs(q)<=1)&(np.abs(i)<=1)).mean(1)
    q=q.astype(float)-q.mean(1)[:,None]
    i=i.astype(float)-i.mean(1)[:,None]
    a,b,c=(q*q).mean(1),(i*i).mean(1),(q*i).mean(1)
    eigspread=np.sqrt(np.maximum(0,(a-b)**2+4*c*c))
    ratio=(a+b-eigspread)/np.maximum(a+b+eigspread,1e-10)
    norm=np.maximum(np.quantile(abs(vals),.75,axis=1),1.)
    # Robust high-code envelope and low-amplitude step size.
    scale=np.quantile(abs(vals),.95,axis=1)/norm
    tenth=np.quantile(abs(vals),.10,axis=1)/norm
    return np.stack((entropy,occupancy,spacing,even,signedlim,null,near,ratio,scale,tenth),axis=-1).reshape(*shape,-1)


def measure(ds,chrono):
    tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
    train_stamps=set(ds["t"][tr])
    wanted=set(ds["t"])
    captures=[]
    pooled=[]
    for group,path in load_registry(chrono)[1]:
        with np.load(path) as data:
            ts=data["elapsed_us"]; mask=data["mask"][:,:4]
            site=geometry(data);yo=site[:,1].argsort()
            order=np.r_[yo[:2][np.argsort(site[yo[:2],0])],yo[2:][np.argsort(site[yo[2:],0])]]
            mask=mask[:,order];raw=data["raw"][:,order,:256];channel=data["channel"]
        val=np.concatenate([packet_measurements(raw[j:j+200]) for j in range(0,len(ts),200)])
        segments=[];tr_frames=set()
        for i,t in enumerate(ts):
            if t not in wanted:continue
            lo=max(0,i-39);breaks=np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
            if len(breaks):lo+=breaks[-1]+1
            segments.append((lo,i,t))
            if t in train_stamps:tr_frames.update(range(lo,i+1))
        ix=np.array(sorted(tr_frames),int)
        pooled.extend((a,c,val[ix[(channel[ix]==c)&mask[ix,a]],a]) for a in range(4) for c in range(1,12))
        captures.append((channel,mask,segments,val))
    center=np.empty((11,4,2,len(FEATURES)))
    spread=center.copy()
    counts=[]
    two_or_more=0
    for a in range(4):
        for c in range(1,12):
            obs=np.concatenate([v for i,j,v in pooled if (i,j)==(a,c)])
            center[c-1,a]=np.median(obs,axis=0)
            spread[c-1,a]=np.ptp(np.quantile(obs,[.10,.90],axis=0),axis=0)
            two_or_more+=int(np.sum(obs[:,:,2]>=2))
            counts.append(len(obs))
    group_spread=np.median(spread,axis=(0,1))
    active=np.any(group_spread>1e-5,axis=0)
    info=dict(columns=list(FEATURES),median_within_anchor_channel_p90_minus_p10=group_spread.tolist(),
              retained_features=[FEATURES[k] for k in np.flatnonzero(active)],
              training_packets=sum(counts),ltf_packets_gcd_at_least_two=two_or_more,
              anchor_channel_count_range=[min(counts),max(counts)])
    assert active.sum()>=2
    rows={}
    for ch,mask,segments,spec in captures:
        residual=spec-center[ch-1]
        for lo,i,t in segments:
            span=slice(lo,i+1)
            parts=[]
            for a in range(4):
                v=residual[span,a][mask[span,a]]
                lim=np.quantile(v,[.15,.5,.85],axis=0)
                parts.append(np.stack((lim[1],lim[2]-lim[0]),0))
            rows[t]=np.stack(parts)
    return np.stack([rows[t] for t in ds["t"]]),active,info


def main_part(tag):
    chrono=tag=="chronology";ds=prepared(chrono)
    tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
    val=np.flatnonzero(ds["role"]=="validation");test=np.flatnonzero(ds["role"]=="test")
    xy=ds["xy"];base=inputs(ds,tr)
    w,full,hard=refs(xy[tr].numpy(),ds["t"][tr])
    raw,active,audit=measure(ds,chrono)
    (OUT/f"{tag}-adc-audit.json").write_text(json.dumps(audit,indent=2))
    forecasts={}
    with np.load(ORD/f"{tag}.npz") as f:previous=dict(f)
    with np.load(FIELD/"host-domain"/("chrono-predictions.npz" if chrono else "spatial-predictions.npz")) as f:domain=dict(f)
    specs=[(name,steps) for name in FAMILIES for steps in (64,180)]
    if chrono:
        use=json.loads((OUT/"selection.json").read_text())["adc_best"]
        specs=[(use["name"],use["steps"])]
    query=val if not chrono else test
    nets={}
    for name in sorted(set(k for k,s in specs)):
        cols=[k for k in FAMILIES[name] if active[k]]
        v=raw[...,cols].reshape(len(raw),-1)
        lim=np.quantile(v[tr],[.10,.50,.90],axis=0)
        z=np.clip((v-lim[1])/np.maximum((lim[2]-lim[0])/2.563,.003),-5,5)
        x=torch.cat((base,torch.tensor(z,dtype=torch.float32)),axis=1)
        steps={s for k,s in specs if k==name}
        for it in steps:nets[name,it]=[]
        for seed in SEEDS:
            torch.manual_seed(seed+43);rng=np.random.default_rng(seed+43)
            m=load_net(tag,seed,base.shape[1],z.shape[1]);opt=torch.optim.AdamW(m.add.parameters(),lr=.00045,weight_decay=.01)
            for it in range(1,max(steps)+1):
                left=rng.choice(len(tr),160,p=w)
                right=[rng.choice(hard[j] if n%2==0 and len(hard[j]) else full[j]) for n,j in enumerate(left)]
                a,b=tr[left],tr[right]
                emb=m.single(x[np.r_[a,b]])
                sign,off,sigma=m.compare(emb[:len(a)],emb[len(a):]);delta=xy[a]-xy[b]
                loss=F.binary_cross_entropy_with_logits(sign,(delta/.6).sigmoid())+.36*(
                    torch.log(sigma)+torch.log1p(.5*((delta-off)/sigma)**2)).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),4);opt.step()
                if it in steps:nets[name,it].append((copy.deepcopy(m).eval(),x))
        for it in steps:
            o=np.mean([invert(m,x,tr,query,xy[tr].numpy(),w) for m,x in nets[name,it]],axis=0)
            forecasts[name,it]=.75*o+.25*domain["pred" if chrono else "val_pred"]
    if not chrono:
        seedp=previous["val_pred"];truth=xy[val].numpy()
        choices=[dict(name="zero",steps=0,mix=0.,score=report(seedp,truth))]
        for (name,it),p in forecasts.items():
            for blend in (.5,1.):
                choices.append(dict(name=name,steps=it,mix=blend,score=report(seedp+blend*(p-seedp),truth)))
        best=min(choices,key=lambda r:r["score"]["median_tail_score"])
        adc=min(choices[1:],key=lambda r:r["score"]["median_tail_score"])
        cfg=dict(selected=best,adc_best=adc,choices=choices)
        (OUT/"selection.json").write_text(json.dumps(cfg,indent=2))
        valadc=seedp+adc["mix"]*(forecasts[adc["name"],adc["steps"]]-seedp)
        valp=seedp if best["name"]=="zero" else valadc
    else:
        cfg=json.loads((OUT/"selection.json").read_text())
        adc=cfg["adc_best"];best=cfg["selected"];valp=np.zeros((0,2))
    o=np.mean([invert(m,x,tr,test,xy[tr].numpy(),w) for m,x in nets[adc["name"],adc["steps"]]],axis=0)
    baseline=previous["pred"]
    np.testing.assert_array_equal(previous["epochs"],ds["t"][test])
    p=baseline+adc["mix"]*(.75*o+.25*domain["pred"]-baseline)
    chosen=baseline if best["name"]=="zero" else p
    met={k:report(v,xy[test].numpy()) for k,v in (("base",baseline),("adc",p),("selected",chosen))}
    (OUT/f"{tag}-results.json").write_text(json.dumps(met,indent=2))
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=ds["t"][test],truth=xy[test].numpy(),pred=chosen,
                        adc=p,val_pred=valp,val_epochs=ds["t"][val],val_truth=xy[val].numpy())
    for k,m in met.items():print(tag,k,[round(m[key],4) for key in ("p50","position_rmse","p95","p99","max")],flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    main_part("spatial");main_part("chronology")
