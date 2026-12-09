"""Compare coherent, extra unlabeled field RF with time/channel-shuffled extra RF."""

import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from host_sim_metric import packet_features
from host_ordinal import report
from host_spectral import ROOT, FIELD, FRAME
from host_unlabeled_audit import OUT

SEEDS=(31,197)
ARMS=("original","extra","shuffled")


def extract(splits, original, extra):
    channels=[]
    features=[]
    groups={"original":[], "extra":[]}
    lookup={}
    for role, files in splits.items():
        for path in files:
            with np.load(path) as d:
                ts=d["elapsed_us"]
                feat,_=packet_features(d)
                ch=d["channel"].astype(int)-1
            offset=sum(map(len,channels))
            channels.append(ch)
            # Preserve all 17 observed RF features and the mask. Channel is
            # separately provided and stays on the known hopping schedule.
            features.append(np.concatenate((feat[:,:,:1],feat[:,:,2:]),axis=-1))
            for j,t in enumerate(ts):
                lo=max(0,j-39)
                breaks=np.flatnonzero(np.diff(ts[lo:j+1])!=FRAME)
                if len(breaks):lo+=1+breaks[-1]
                lookup[int(t)]=offset+np.arange(lo,j+1)
            if role!="train":continue
            for key,allowed in (("original",original),("extra",extra)):
                idx=np.flatnonzero(np.isin(ts,list(allowed)))
                for seq in np.split(idx,np.flatnonzero(np.diff(ts[idx])!=FRAME)+1):
                    for lo in range(0,len(seq)-21,11):
                        window=seq[lo:lo+22]
                        assert set(ts[window])<=allowed
                        groups[key].append(offset+window)
    return (torch.tensor(np.concatenate(features)),torch.tensor(np.concatenate(channels)),
            {k:torch.tensor(np.stack(v)) for k,v in groups.items()},lookup)


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.step=nn.Sequential(nn.Linear(20,22),nn.SiLU(),nn.Linear(22,16))
        self.time=nn.GRU(16,15,batch_first=True)
        self.prediction=nn.Sequential(nn.Linear(17,24),nn.SiLU(),nn.Linear(24,17))
        self.residual=nn.Sequential(nn.LayerNorm(60),nn.Linear(60,24),nn.SiLU(),nn.Linear(24,2))

    def encode(self, rf, hop):
        m=rf[...,-1:]
        b,n,a,_=rf.shape
        code=torch.stack((torch.sin(hop*2*torch.pi/11),torch.cos(hop*2*torch.pi/11)),-1)
        inp=torch.cat((rf*m,code[:,:,None,:].expand(-1,-1,a,-1)),-1)
        z=self.step(inp)*(m+.12*(1-m))
        seq=z.transpose(1,2).reshape(b*a,n,16)
        _,h=self.time(seq)
        return h.reshape(b,a,15)

    def forecast(self,features,hop):
        h=self.encode(features[:,:11],hop[:,:11])
        ch=hop[:,11:]
        code=torch.stack((torch.sin(ch*2*torch.pi/11),torch.cos(ch*2*torch.pi/11)),-1)
        inp=torch.cat((h[:,None].expand(-1,11,-1,-1),code[:,:,None].expand(-1,-1,4,-1)),-1)
        return self.prediction(inp)


def labeled_windows(ts,x,c,lookup):
    ix=np.zeros((len(ts),40),int)
    visible=np.zeros(ix.shape,dtype=bool)
    for i,t in enumerate(ts):
        s=lookup[t]
        ix[i,-len(s):]=s;visible[i,-len(s):]=True
    batch=x[ix]*torch.tensor(visible[:,:,None,None])
    return batch,c[ix]


def run(arm,seed,x,c,g,sup,groups):
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed+19)
    rng=np.random.default_rng(seed)
    model=Forecast()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005)
    # Original observations use the same mini-batches in all three arms. In
    # the 12 additional slots, the control resamples fresh original examples.
    orig=g["original"];extra=g["extra"]
    for _ in range(210):
        p=torch.randint(len(orig),(48,),generator=gen)
        q=torch.randint(len(extra),(12,),generator=gen)
        idx=torch.cat((orig[p[:36]], orig[p[36:]] if arm=="original" else extra[q]))
        rf=x[idx].clone();hop=c[idx]
        if arm=="shuffled":
            # Shuffle observed packet vectors and their presence masks across
            # all extra times independently per antenna. Retain the actual
            # channel schedule and anchor-specific feature marginals.
            n=12*22
            for a in range(4):
                sh=rng.permutation(n)
                block=rf[36:,:,a].reshape(n,-1).clone()
                rf[36:,:,a]=block[sh].reshape(12,22,-1)
        pred=model.forecast(rf,hop)
        target=rf[:,11:,:,:-1]
        mask=rf[:,11:,:,-1:]
        loss=(F.smooth_l1_loss(pred,target,reduction="none",beta=.5)*mask).sum()/(mask.sum()*17).clamp_min(1)
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
    # Same deterministic supervised batches for every pretraining arm.
    xx,cc,delta,weight=sup
    opt=torch.optim.AdamW([{"params":model.step.parameters(),"lr":.00015},
                            {"params":model.time.parameters(),"lr":.00015},
                            {"params":model.residual.parameters(),"lr":.0009}],weight_decay=.015)
    gen=torch.Generator().manual_seed(seed+3201)
    for _ in range(110):
        i=torch.randint(len(xx),(56,),generator=gen)
        pred=model.residual(model.encode(xx[i],cc[i]).flatten(1))*3.
        loss=(weight[i]*F.smooth_l1_loss(pred,delta[i],beta=1.5,reduction="none").mean(1)).mean()
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.5);opt.step()
    with torch.no_grad():
        return {k:(3*model.residual(model.encode(r,h).flatten(1))).numpy() for k,(r,h) in groups.items()}


def main():
    torch.set_num_threads(2)
    splits=json.loads((ROOT/"field-splits.json").read_text())["splits"]
    with np.load(OUT/"frame-inventory.npz") as f:
        extra=set(f["new_both_strict"]);original=set(f["chronological_existing"])
    assert original.isdisjoint(extra)
    x,c,seq,lookup=extract(splits,original,extra)
    unique=torch.unique(seq["original"])
    pkt=x[unique]; values=pkt[...,:-1][pkt[...,-1].bool()]
    low,mid,hi=torch.quantile(values,torch.tensor([.1,.5,.9]),dim=0)
    x[...,:-1]=((x[...,:-1]-mid)/((hi-low)/2.56).clamp_min(.10)).clamp(-5,5)
    # Only timestamps and labels for already assigned training rows enter adaptation.
    ref=FIELD/"host-ord-balance"
    oo=[]
    for i in range(3):
        with np.load(ref/f"chrono-fold-{i}"/"oof.npz") as f:
            oo.extend(zip(f["epochs"],f["truth"],f["ord"]))
    oo.sort(key=lambda a:a[0]);t,y,b=map(np.stack,zip(*oo))
    cell,n=np.unique(np.floor(y/2),axis=0,return_inverse=True)
    weight=1/np.sqrt(np.bincount(n)[n]);weight/=weight.mean()
    xx,cc=labeled_windows(t,x,c,lookup)
    sup=xx,cc,torch.tensor(y-b,dtype=torch.float32),torch.tensor(weight,dtype=torch.float32)
    # Chronological validation is separate from the previously scored 59-fix tail.
    # Build its ordinal predictions from archived fitted training-only weights.
    from host_sim_metric import prepared, pack
    from host_ordinal import inputs,refs,invert,Compare,SEEDS as ORD_SEEDS
    from host_sim_metric import geometry
    ds=prepared(chrono=True)
    normalized=[]
    truth=[]
    for path in splits["val"]:
        with np.load(path) as d:
            stamps=d["elapsed_us"];targets=d["target"];v,m=packet_features(d);site=geometry(d)
        yorder=site[:,1].argsort()
        o=np.r_[yorder[:2][np.argsort(site[yorder[:2],0])],yorder[2:][np.argsort(site[yorder[2:],0])]]
        for j in np.flatnonzero(np.isfinite(targets).all(1)):
            seg=lookup[stamps[j]]
            if len(seg)<16 or not m[j-15:j+1].any(0).all():continue
            w=np.zeros((40,4,v.shape[-1]),'f');w[-len(seg):]=v[j-len(seg)+1:j+1,o,:]
            normalized.append((int(stamps[j]),"validation",False,targets[j,:2],w,site[o]))
            truth.append(targets[j,:2])
    valds=pack(normalized)
    both={k:(torch.cat((ds[k],valds[k])) if isinstance(ds[k],torch.Tensor) else np.concatenate((ds[k],valds[k]))) for k in ds}
    tr=np.flatnonzero((both["role"]=="train")&~both["pseudo"])
    ev=np.flatnonzero(both["role"]=="test");va=np.flatnonzero(both["role"]=="validation")
    features=inputs(both,tr);rxy=both["xy"][tr].numpy();w,_,_=refs(rxy,both["t"][tr])
    base=[]
    for seed in ORD_SEEDS:
        net=Compare(features.shape[-1])
        net.load_state_dict(torch.load(FIELD/"host-ordinal"/f"chronology-{seed}-200.pt",weights_only=True))
        base.append(invert(net,features,tr,np.r_[va,ev],rxy,w))
    pred=np.mean(base,axis=0)
    base={"val":pred[:len(va)],"test":pred[len(va):]}
    # The original blended ordinal has no stored chronological validation. Apply
    # the same fitted ordinal head alone in every arm as the common reference.
    with np.load(FIELD/"host-ordinal"/"chronology.npz") as f:
        np.testing.assert_allclose(base["test"],f["standalone"],atol=1e-5)
    epochs={"val":both["t"][va],"test":both["t"][ev]}
    refxy={"val":both["xy"][va].numpy(),"test":both["xy"][ev].numpy()}
    groups={k:labeled_windows(v,x,c,lookup) for k,v in epochs.items()}
    guesses={}
    for arm in ARMS:
        models=[run(arm,seed,x,c,seq,sup,groups) for seed in SEEDS]
        guesses[arm]={k:np.mean([m[k] for m in models],axis=0) for k in groups}
    # One common nonzero gain for comparing the three SSL arms. Select using
    # ONLY the original-training SSL control on chronological validation.
    gain=min((.25,.5,1.),key=lambda a:report(base["val"]+a*guesses["original"]["val"],refxy["val"])["median_tail_score"])
    candidates={}
    for cohort in ("val","test"):
        preds={"baseline":base[cohort],**{arm:base[cohort]+gain*guesses[arm][cohort] for arm in ARMS}}
        candidates[cohort]={arm:report(p,refxy[cohort]) for arm,p in preds.items()}
        np.savez_compressed(OUT/f"{cohort}.npz",epochs=epochs[cohort],truth=refxy[cohort],**preds)
    valbest=min(candidates["val"],key=lambda arm:candidates["val"][arm]["median_tail_score"])
    result=dict(original_windows=len(seq["original"]),additional_windows=len(seq["extra"]),
        extra_frames_used=int(len(torch.unique(seq["extra"]))), gain=gain, selected=valbest, metrics=candidates,
        split="chronological only", supervised_oof_targets="guarded blended ordinal residuals", reference="pure RF ordinal")
    (OUT/"chronology.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
