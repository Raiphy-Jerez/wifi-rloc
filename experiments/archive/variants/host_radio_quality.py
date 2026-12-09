"""Modulate received packet evidence by relative RF noise and delivery quality."""
import json

import numpy as np
import torch
from scipy.special import expit
from host_sim_metric import FIELD, prepared, Encoder, geometry, packet_features
from host_spectral import load_registry, FRAME
from host_ordinal import report

OUT=FIELD/"host-radio-quality"


def quality(part,data):
    wanted={int(t):i for i,t in enumerate(data["t"])}
    result=np.zeros((len(wanted),40,4,2),np.float32)
    for _,path in load_registry(part=="chrono")[1]:
        with np.load(path) as f:
            t=f["elapsed_us"]; meta=f["meta"][:,:4]; mask=f["mask"][:,:4]; s=geometry(f)
        ids=np.argsort(s[:,1]); order=np.r_[ids[:2][s[ids[:2],0].argsort()],ids[2:][s[ids[2:],0].argsort()]]
        for j,ti in enumerate(t):
            if int(ti) not in wanted: continue
            row=wanted[int(ti)]
            lo=max(0,j-39)
            gaps=np.flatnonzero(np.diff(t[lo:j+1])!=FRAME)
            if len(gaps): lo+=gaps[-1]+1
            sel=slice(lo,j+1); length=j-lo+1
            keep=mask[sel][:,order]
            rssi=100*meta[sel][:,order,0]
            noise=100*meta[sel][:,order,1]
            # Only local link margins and fading are observable. No absolute noise
            # baseline, time, receiver drift or capture identifier enters inference.
            snr=np.where(keep,rssi-noise,np.nan)
            prev=snr.copy()
            for a in range(4):
                # Reference each packet to the same channel in previous sweeps.
                for i in range(length):
                    if not keep[i,a]: continue
                    vals=snr[max(i-33,0):i+1,a]
                    older=vals[::-11];prev[i,a]=np.nanmedian(older)
            smooth=snr-prev
            weight=np.where(keep,expit((snr-13)/5)*expit((smooth+6)/3),0)
            result[row,-length:,:,0]=weight
            result[row,-length:,:,1]=keep
    np.testing.assert_array_equal(result[...,1]>0,data["windows"][...,-1].numpy()>0)
    return torch.from_numpy(result[...,0])


def random_split_indices(data):
    r=data["role"]
    return tuple(np.flatnonzero(r==s) for s in ("train","validation","test"))


def refit(data,weights,tag,option):
    from host_sim_metric import OUT as SYN, SEEDS, infer, train_epoch
    tr,va,te=random_split_indices(data)
    w=data["windows"].clone()
    w[...,-1]*=(1-option)+option*weights
    ds=dict(data,windows=w)
    predictions=[]
    for seed in SEEDS:
        torch.manual_seed(seed+644);rng=np.random.default_rng(seed+8259)
        m=Encoder();m.load_state_dict(torch.load(SYN/f"synthetic-seed-{seed}.pt",weights_only=True))
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.003)
        for _ in range(36): train_epoch(m,opt,ds,tr,rng)
        predictions.append(infer(m,ds,np.r_[va,te])[0])
    return np.mean(predictions,axis=0)


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    for part in ("spatial","chrono"):
        d=prepared(chrono=part=="chrono")
        tr,v,e=random_split_indices(d)
        q=quality(part,d)
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if part=="spatial" else "chronology.npz")) as f: baseline=dict(f)
        opts=(0.,.5,1.) if part=="spatial" else (recipe["option"],)
        choices=[]; fitted={}
        for opt in opts:
            p=refit(d,q,part,opt)
            fitted[opt]=p
            if part=="spatial":
                for weight in (0.,.35,.7,1.):
                    pv=weight*p[:len(v)]+(1-weight)*baseline["val_pred"]
                    choices.append(dict(option=opt,weight=weight,metrics=report(pv,baseline["val_truth"])))
        if part=="spatial":
            recipe=min(choices,key=lambda z:z["metrics"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(best=recipe,options=choices),indent=2))
        pred=recipe["weight"]*fitted[recipe["option"]][-len(e):]+(1-recipe["weight"])*baseline["pred"]
        np.testing.assert_array_equal(d["t"][e],baseline["epochs"])
        result=report(pred,baseline["truth"])
        np.savez_compressed(OUT/(part+".npz"),epochs=d["t"][e],truth=baseline["truth"],pred=pred)
        (OUT/(part+".json")).write_text(json.dumps(result,indent=2))
        print(part,recipe,result,flush=True)

if __name__=="__main__":
    main()
