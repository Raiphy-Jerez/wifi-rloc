"""Compare 4, 11 and 20-frame RF inputs for ordinal decoding on the field splits."""
from collections import Counter
import json
import numpy as np
import torch
from torch.nn import functional as F

from host_sim_metric import FIELD, OUT as SYN, SEEDS as RF_SEEDS, Encoder, infer, train_epoch, prepared
from host_ordinal import Compare, SEEDS, refs, invert, report, OUT as ORD
from host_mixture import frozen_features

OUT=FIELD/"host-short-ordinal"
LENGTHS=(4,11,20)


def subwindow(d,n):
    w=torch.zeros_like(d["windows"])
    w[:,-n:]=d["windows"][:,-n:]
    return {**d,"windows":w}


def raw_codes(model,data,idx):
    p,h,s=infer(model,data,idx)
    return np.concatenate((p,h,s),axis=1)


def prime(synth,frames,seed):
    file=OUT/f"sim-{frames}-{seed}.pt"
    net=Encoder()
    if file.exists():
        net.load_state_dict(torch.load(file,weights_only=True));return net
    net.load_state_dict(torch.load(SYN/f"synthetic-seed-{seed}.pt",weights_only=True))
    train=np.flatnonzero(synth["role"]=="train")
    torch.manual_seed(seed+frames)
    rng=np.random.default_rng(seed+frames)
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.003)
    for _ in range(4):
        train_epoch(net,opt,synth,train,rng,sim=True)
    torch.save(net.state_dict(),file)
    return net


def normalize(x,train):
    q=np.percentile(x[train],[10,50,90],axis=0)
    return np.clip((x-q[1])/np.maximum((q[2]-q[0])/2.56,.05),-5,5).astype(np.float32)


def short_features(d,sim,frames,support):
    # Horizon-specific masked synthetic adaptation and field normalization.
    ds=subwindow(d,frames);ss=subwindow(sim,frames)
    xx=[]
    for seed in RF_SEEDS:
        net=prime(ss,frames,seed)
        xx.append(normalize(raw_codes(net,ds,np.arange(len(d["t"]))),support))
    x=np.concatenate(xx,axis=1)
    visible=ds["windows"].numpy()[:,-frames:,:,-1]>0
    return x,visible.any(axis=1).sum(1)


def fit_head(x,xy,t,idx,query):
    xx=torch.from_numpy(x)
    w,pairs,hard=refs(xy[idx],t[idx])
    outputs=[]
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        net=Compare(x.shape[1]); opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        for step in range(200):
            i=rng.choice(len(idx),192,p=w)
            j=np.array([rng.choice(hard[a] if n%2==0 and len(hard[a]) else pairs[a]) for n,a in enumerate(i)])
            source=xx[idx[np.r_[i,j]]]
            z=net.single(source+.035*torch.randn_like(source))
            sign,off,sd=net.compare(z[:len(i)],z[len(i):])
            delta=torch.from_numpy(xy[idx[i]]-xy[idx[j]])
            loss=F.binary_cross_entropy_with_logits(sign,(delta/.6).sigmoid())+.36*(torch.log(sd)+torch.log1p(.5*((delta-off)/sd)**2)).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        outputs.append(invert(net,xx,idx,query,xy[idx],w))
    return np.mean(outputs,axis=0)


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    sim=prepared(sim=True)
    for part,chrono in (("spatial",False),("chronology",True)):
        d=prepared(chrono=chrono)
        ts=d["t"];y=d["xy"].numpy()
        tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        va=np.flatnonzero(d["role"]=="validation")
        te=np.flatnonzero(d["role"]=="test")
        qr=np.r_[va,te]
        assert np.min(np.abs(ts[tr,None]-ts[qr]))>=1e6
        with np.load(ORD/(part+".npz")) as f:
            np.testing.assert_array_equal(f["epochs"],ts[te])
            base=f["pred"] if chrono else np.concatenate([f["val_pred"],f["pred"]])
        with np.load(FIELD/"host-domain"/("chrono-predictions.npz" if chrono else "spatial-predictions.npz")) as f:
            domain=f["pred"] if chrono else np.concatenate([f["val_pred"],f["pred"]])
        long=np.concatenate([normalize(b,tr) for b in frozen_features(d)],axis=1)
        candidates={"existing_40":base}
        standalone={}
        audit={}
        # Comparison uses a common one-second domain component, recorded separately
        # from each standalone short ordinal predictor.
        for frames in LENGTHS:
            arr,visible=short_features(d,sim,frames,tr)
            short=fit_head(arr,y,ts,tr,qr)
            name=f"last_{frames}"
            standalone[name]=short
            candidates[name]=.75*short+.25*domain
            audit[name]=dict(test_anchors_visible=dict(Counter(map(int,visible[te]))),
                             validation_anchors_visible=dict(Counter(map(int,visible[va]))))
            if frames==11:
                paired=fit_head(np.concatenate((long,arr),axis=1),y,ts,tr,qr)
                standalone["long_and_last_11"]=paired
                candidates["long_and_last_11"]=.75*paired+.25*domain
        if not chrono:
            validation={}
            options=[]
            for k,p in candidates.items():
                wm=(1.,) if k=="existing_40" else (.25,.5,1.)
                for w in wm:
                    vp=w*p[:len(va)]+(1-w)*base[:len(va)]
                    met=report(vp,y[va]);options.append((met["median_tail_score"],k,w,met))
            chosen=min(options,key=lambda c:c[0])
            _,mode,mix,vm=chosen
            (OUT/"selection.json").write_text(json.dumps(dict(mode=mode,mix=mix,validation=vm,
                        candidates=[dict(mode=k,mix=w,metrics=m) for _,k,w,m in options]),indent=2))
        primary=mix*candidates[mode]+(1-mix)*base
        test=report(primary[len(va):],y[te])
        summary=dict(test=test,selected_mode=mode,mix=mix,audit=audit,
                     baseline=report(base[len(va):],y[te]),
                     standalone_short={k:report(p[len(va):],y[te]) for k,p in standalone.items()},
                     with_domain={k:report(p[len(va):],y[te]) for k,p in candidates.items()})
        (OUT/(part+"-results.json")).write_text(json.dumps(summary,indent=2))
        np.savez_compressed(OUT/(part+"-predictions.npz"),pred=primary[len(va):],epochs=ts[te],truth=y[te],
                            val_pred=primary[:len(va)],val_epochs=ts[va],val_truth=y[va],**{k:p[len(va):] for k,p in candidates.items()})
        print(part,mode,mix,test,flush=True)


if __name__=="__main__":
    main()
