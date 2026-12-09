"""Compare field reference fingerprints with shared-frequency power and relative phase."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from host_ordinal import OUT as ORD, Compare, inputs, refs, invert, report, SEEDS
from host_sim_metric import FIELD, prepared,geometry
from host_spectral import K, FRAME, load_registry

OUT=FIELD/"host-ord-spectra"
# Bins are absolute offsets from ch6, grouped into roughly 8 MHz physical bands.
FREQ_EDGES=np.linspace(-34,34,9)
REG=.75
SHRINK=.4


def packet_shapes(raw,channel):
    z=raw[...,1:256:2].astype(np.float32)+1j*raw[...,:256:2].astype(np.float32)
    z=z.reshape(*z.shape[:-1],2,64)[:,:, :,K%64]
    norm=np.maximum(abs(z),1.)
    p=(norm**2).mean(-2)
    fractional=p/np.maximum(p.sum(-1,keepdims=True),1)*len(K)
    unit=z/norm
    # Fit a constant phase slope from across the occupied band, separately for each LTF.
    use=np.diff(K)==1
    step=(z[...,1:]*z[...,:-1].conj())[...,use]
    slope=np.angle(step.sum(-1))
    ref=int(np.where(K==8)[0][0])
    aligned=unit*unit[...,ref,None].conj()*np.exp(-1j*slope[...,None]*(K-8))
    aligned=aligned.mean(-2)
    bins=np.digitize((channel[:,None]-6)*5+K*.3125,FREQ_EDGES)-1
    # A packet contributes a band only when that absolute range has actual carriers.
    out=np.full((*raw.shape[:2],8,3),np.nan)
    for ch in range(1,12):
        ids=np.flatnonzero(channel==ch)
        if not len(ids):
            continue
        for b in np.unique(bins[ids[0]]):
            mask=bins[ids[0]]==b
            out[ids,:,b,0]=np.log(np.maximum(fractional[ids][:,:,mask].mean(-1),.01))
            val=aligned[ids][:,:,mask].mean(-1)
            out[ids,:,b,1]=val.real
            out[ids,:,b,2]=val.imag
    return out


def spectral_data(ds,chrono):
    stamps=ds["t"]
    points=set(stamps)
    result={}
    paths=load_registry(chrono)[1]
    for part,path in paths:
        with np.load(path) as d:
            ts=d["elapsed_us"]
            if not any(t in points for t in ts):
                continue
            anchors=geometry(d);yo=anchors[:,1].argsort()
            order=np.r_[yo[:2][np.argsort(anchors[yo[:2],0])],yo[2:][np.argsort(anchors[yo[2:],0])]]
            valid=d["mask"][:,order]
            ch=d["channel"]
            raw=d["raw"][:,order,:256]
        packet=np.concatenate([packet_shapes(raw[j:j+100],ch[j:j+100]) for j in range(0,len(ts),100)])
        valid=valid[:,:,None,None]&np.isfinite(packet)
        sums=np.concatenate((np.zeros_like(packet[:1]),np.cumsum(np.where(valid,packet,0.),axis=0)))
        cnt=np.concatenate((np.zeros_like(packet[:1]),np.cumsum(valid,axis=0)))
        for i,t in enumerate(ts):
            if t not in points:
                continue
            lo=max(0,i-39)
            gap=np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
            if len(gap):lo+=gap[-1]+1
            n=cnt[i+1]-cnt[lo]
            result[t]=np.divide(sums[i+1]-sums[lo],n,out=np.full_like(n,np.nan),where=n>0)
    assert points==result.keys()
    return np.stack([result[t] for t in stamps])


class OrdinalFeatures(nn.Module):
    def __init__(self,base,extra):
        super().__init__()
        self.base=base
        self.add=nn.Sequential(nn.Linear(extra,36),nn.LayerNorm(36),nn.SiLU(),nn.Linear(36,32))
        nn.init.zeros_(self.add[-1].weight)
        nn.init.zeros_(self.add[-1].bias)
        self.width=base.single[0].in_features

    def single(self,x):
        return self.base.single(x[:,:self.width])+SHRINK*self.add(x[:,self.width:])

    def compare(self,a,b):
        return self.base.compare(a,b)


def load_net(tag,seed,n,extra):
    base=Compare(n)
    base.load_state_dict(torch.load(ORD/f"{tag}-{seed}-200.pt",weights_only=True))
    for p in base.parameters():
        p.requires_grad=False
    if extra:
        return OrdinalFeatures(base,extra)
    return base


def fit(ds,tag):
    xy=ds["xy"];tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
    va=np.flatnonzero(ds["role"]=="validation");te=np.flatnonzero(ds["role"]=="test")
    site,wset,hard=refs(xy[tr].numpy(),ds["t"][tr])
    features=inputs(ds,tr)
    raw=spectral_data(ds,tag!="spatial")
    archive={}
    for plan,cols in (("power",[0]),("power_phase",[0,1,2])):
        h=raw[...,cols].reshape(len(raw),-1)
        med=np.nanmedian(h[tr],axis=0)
        q=np.nanquantile(h[tr],[.10,.90],axis=0)
        v=np.where(np.isfinite(h),h,med)
        z=np.clip((v-med)/np.maximum((q[1]-q[0])/2.56,.04),-5,5)
        x=torch.cat((features,torch.tensor(z,dtype=torch.float32)),dim=-1)
        checkpoints=(60,180)
        cfg=None
        if tag!="spatial":
            cfg=json.loads((OUT/"selection.json").read_text())["best_augmented"]
            if plan!=cfg["plan"]:
                continue
            checkpoints=(cfg["steps"],)
        saved={it:[] for it in checkpoints}
        for seed in SEEDS:
            torch.manual_seed(seed+28)
            gen=np.random.default_rng(seed+28)
            m=load_net(tag,seed,features.shape[1],z.shape[1])
            opt=torch.optim.AdamW(m.add.parameters(),lr=.00045,weight_decay=.01)
            for it in range(1,max(checkpoints)+1):
                i=gen.choice(len(tr),160,p=site)
                j=[gen.choice(hard[o] if n%2==0 and len(hard[o]) else wset[o]) for n,o in enumerate(i)]
                a,b=tr[i],tr[j]
                e=m.single(x[np.r_[a,b]])
                sign,off,sigma=m.compare(e[:len(i)],e[len(i):])
                delta=xy[a]-xy[b]
                loss=F.binary_cross_entropy_with_logits(sign,(delta/.6).sigmoid())+.36*(
                        torch.log(sigma)+torch.log1p(.5*((delta-off)/sigma)**2)).mean()
                loss+=.003*sum(p.square().mean() for p in m.add.parameters())
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),4);opt.step()
                if it in checkpoints:
                    saved[it].append({k:v.detach().clone() for k,v in m.state_dict().items()})
        for it,nets in saved.items():
            archive[(plan,it)]=(x,nets)
    # Score validation only to choose features, checkpoint and shrinkage toward the unchanged predictor.
    chosen={}
    def predict(plan,it,held):
        x,nets=archive[(plan,it)];pred=[]
        for seed,state in zip(SEEDS,nets):
            m=load_net(tag,seed,features.shape[1],x.shape[1]-features.shape[1])
            m.load_state_dict(state);m.eval()
            pred.append(invert(m,x,tr,held,xy[tr].numpy(),site))
        return np.mean(pred,axis=0)

    with np.load(ORD/f"{tag}.npz") as old:
        base={k:old[k] for k in old.files}
    with np.load(FIELD/"host-domain"/("spatial-predictions.npz" if tag=="spatial" else "chrono-predictions.npz")) as saved:
        pred0={k:saved[k] for k in saved.files}
    if tag=="spatial":
        orig=base["val_pred"]
        np.testing.assert_array_equal(ds["t"][va],base["val_epochs"])
        candidates=[dict(plan="unchanged",steps=0,mix=0.,validation=report(orig,xy[va].numpy()))]
        vals={}
        for plan,it in archive:
            trial=.75*predict(plan,it,va)+.25*pred0["val_pred"]
            vals[(plan,it)]=trial
            for w in (.45,1.):
                p=(1-w)*orig+w*trial
                candidates.append(dict(plan=plan,steps=it,mix=w,validation=report(p,xy[va].numpy())))
        best=min(candidates,key=lambda o:o["validation"]["median_tail_score"])
        augmented=min(candidates[1:],key=lambda o:o["validation"]["median_tail_score"])
        chosen=dict(best=best,best_augmented=augmented,candidates=candidates)
        (OUT/"selection.json").write_text(json.dumps(chosen,indent=2))
        valpred=(1-best["mix"])*orig+best["mix"]*vals.get((best["plan"],best["steps"]),orig)
    else:
        chosen=json.loads((OUT/"selection.json").read_text())
        valpred=np.zeros((0,2))
    np.testing.assert_array_equal(ds["t"][te],base["epochs"])
    # Independently replay the frozen checkpoints as the no-change control.
    original=np.mean([invert(load_net(tag,seed,features.shape[1],0),features,tr,te,xy[tr].numpy(),site) for seed in SEEDS],axis=0)*.75 +.25*pred0["pred"]
    np.testing.assert_allclose(original,base["pred"],atol=1e-4,rtol=0)
    aug=chosen["best_augmented"];w=aug["mix"]
    ap=.75*predict(aug["plan"],aug["steps"],te)+.25*pred0["pred"]
    ap=w*ap+(1-w)*original
    p=original if chosen["best"]["plan"]=="unchanged" else ap
    metrics={k:report(val,xy[te].numpy()) for k,val in (("baseline",original),("selected",p),("best_augmented",ap))}
    (OUT/f"{tag}-results.json").write_text(json.dumps(metrics,indent=2))
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=ds["t"][te],pred=p,truth=xy[te].numpy(),best_augmented=ap,
                        val_epochs=ds["t"][va],val_pred=valpred,val_truth=xy[va].numpy())
    print(tag,chosen["best"]["plan"],metrics,flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    fit(prepared(),"spatial")
    fit(prepared(chrono=True),"chronology")
