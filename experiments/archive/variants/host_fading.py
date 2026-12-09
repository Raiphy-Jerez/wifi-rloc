"""Robust fading distribution summaries as a residual model on the host domain ensemble."""
from collections import Counter
import json
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch

from host_sim_metric import FIELD, SEEDS, Encoder, prepared, infer, evaluate, geometry
from host_sim_metric_replay import batch
from host_spectral import K,FRAME,load_registry

OUT=FIELD/"host-fading"
BASE=FIELD/"host-domain"
LAGS=(1,3,6,12,20)
OPTIONS=((None,0,0),("level",.5,1.3),("level",1.,1.3),("hop",.5,1.3),("hop",1.,1.3),
         ("both",.5,.85),("both",.5,1.3),("both",1.,1.3))


def packet_stats(raw,rssi):
    z=raw[...,1:256:2].astype(np.float32)+1j*raw[...,:256:2].astype(np.float32)
    h=z[...,64+K%64]
    energy=np.maximum(abs(h)**2,1.)
    mean=energy.mean(-1)
    norm=energy/mean[...,None]
    distribution=norm/norm.shape[-1]
    entropy=-(distribution*np.log(distribution)).sum(-1)/np.log(distribution.shape[-1])
    kurt=(norm**2).mean(-1)
    residual=rssi-10*np.log10(mean)
    mask=np.ones(mean.shape,bool)
    bw=np.full(mean.shape,20*.3125)
    for lag in LAGS:
        i=np.flatnonzero(np.isin(K+lag,K))
        a,b=h[...,i],h[...,np.searchsorted(K,K[i]+lag)]
        r=abs((a*b.conj()).sum(-1)) / np.maximum(np.sqrt((abs(a)**2).sum(-1)*(abs(b)**2).sum(-1)),1.)
        crossed=(r<.9)&mask
        bw[crossed]=lag*.3125
        mask &= ~crossed
    flat=np.exp(np.mean(np.log(norm),axis=-1))
    return np.stack((rssi,residual,entropy,kurt,bw,flat),axis=-1)


def fading(rs):
    # Log-scale the Rice/Nakagami moment estimates to bound near-constant windows.
    power=np.power(10.,(rs-np.median(rs))/10.)
    m=power.mean()**2 / max(power.var(),1e-5)
    m=np.clip(m,.2,40.)
    k=m-1+np.sqrt(m*max(m-1,0))
    return [np.log(m),np.log1p(max(k,0))]


def summarize(packet,seen,channels):
    level=[]
    hopped=[]
    for a in range(4):
        p=packet[seen[:,a],a]
        c=channels[seen[:,a]]
        if not len(p):
            raise ValueError("missing anchor before summarizing")
        sm=fading(p[:,0])
        med=np.median(p[:,1:],axis=0)
        q=np.quantile(p[:,1:],[.15,.85],axis=0)
        level.extend(sm)
        level.extend(med)
        level.extend(q[1]-q[0])
        # Three or four observations per hop. Partial pooling stabilizes moments.
        for ch in range(1,12):
            part=p[c==ch]
            n=len(part)
            if n:
                w=n/(n+3)
                window=fading(part[:,0])
                row=w*np.r_[np.array(window)-sm,np.median(part[:,1:],axis=0)-med]
            else:
                row=np.zeros(7)
            hopped.extend(row)
    return np.array(level),np.array(hopped)


def features(paths,stamps):
    block={}
    missing=set(stamps)
    for path in paths:
        with np.load(path) as a:
            ts=a["elapsed_us"]
            if not any(int(t) in missing for t in ts):
                continue
            order=np.lexsort((geometry(a)[:,0],geometry(a)[:,1]))
            order=np.r_[order[:2][np.argsort(geometry(a)[order[:2],0])],order[2:][np.argsort(geometry(a)[order[2:],0])]]
            raw=a["raw"][:,order,:256]; signal=np.rint(a["meta"][:,order,0]*100)
            valid=a["mask"][:,order]; channels=a["channel"]
        f=np.concatenate([packet_stats(raw[i:i+200],signal[i:i+200]) for i in range(0,len(ts),200)])
        for i,t in enumerate(ts):
            if int(t) not in missing:
                continue
            lo=max(i-39,0)
            gaps=np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
            if len(gaps):lo+=1+gaps[-1]
            span=slice(lo,i+1)
            block[int(t)]=summarize(f[span],valid[span],channels[span])
            missing.remove(int(t))
    assert not missing
    return {k:np.stack([block[int(t)][j] for t in stamps]) for j,k in enumerate(("level","hop"))}


def base(tag,data):
    nets=BASE/json.loads((BASE/"selection.json").read_text())["selected"]
    preds=[]
    idx=np.arange(len(data["role"]))
    for seed in SEEDS:
        net=Encoder();net.load_state_dict(torch.load(nets/f"{tag}-{seed}-model.pt",weights_only=True));net.eval()
        direct,emb,signal=infer(net,data,idx)
        cfg=json.loads((nets/f"{tag}-{seed}-selection.json").read_text())
        if cfg["method"]=="direct":
            preds.append(direct)
            continue
        with np.load(nets/f"{tag}-{seed}-readout.npz") as m:
            features=[np.clip((x-m[k+"_center"])/m[k+"_scale"],-5,5)*np.sqrt(w/x.shape[1])
                      for k,x,w in (("embedding",emb,.6),("signal",signal,.4))]
            z=np.concatenate(features,axis=1)
            preds.append(np.exp(-cdist(z,m["template"],"sqeuclidean")/3.92)@m["coef"]+m["trend"])
    return np.mean(preds,axis=0)


def run(tag):
    chrono=tag=="chrono"
    states=prepared(chrono=chrono)
    ts=states["t"]; roles=states["role"]; xy=states["xy"].numpy()
    tr,va,te=[np.flatnonzero(roles==k) for k in ("train","validation","test")]
    baseline=base(tag,states)
    with np.load(BASE/f"{tag}-predictions.npz") as old:
        np.testing.assert_array_equal(ts[te],old["epochs"])
        if not chrono:
            np.testing.assert_array_equal(ts[va],old["val_epochs"])
            np.testing.assert_allclose(baseline[va],old["val_pred"],rtol=0,atol=5e-5)
    paths=[f for _,f in load_registry(chrono)[1]]
    obs=features(paths,ts)
    d={}
    for k,x in obs.items():
        median=np.median(x[tr],axis=0)
        q=np.quantile(x[tr],[.15,.85],axis=0)
        z=np.clip((x-median)/np.maximum((q[1]-q[0])/2.07,.01),-6,6)/np.sqrt(x.shape[1])
        d[k]=cdist(z,z[tr],"sqeuclidean")
    d["both"]=(d["level"]+d["hop"])/2
    reg=np.where(states["pseudo"][tr],.35,1.)
    cells=list(map(tuple,np.floor(xy[tr]/2.)))
    counts=Counter(cells)
    reg=np.sqrt([counts[c] for c in cells])/reg
    residual=xy[tr]-baseline[tr]
    allowed=OPTIONS if not chrono else [tuple(json.loads((OUT/"selection.json").read_text())["winner"])]
    candidates=[]
    for name,alpha,width in allowed:
        if name:
            kernel=np.exp(-d[name]/(2*width**2))
            w=solve(kernel[tr]+np.diag(.12*reg),residual,assume_a="pos")
            pred=baseline+alpha*(kernel@w)
        else:
            pred=baseline
        metric=evaluate(pred[va],xy[va]) if len(va) else None
        candidates.append(((name,alpha,width),metric,pred))
    if not chrono:
        best=min(candidates,key=lambda r:r[1]["selection_score"])
        comparison=dict(winner=best[0],candidates=[dict(spec=r[0],val=r[1]) for r in candidates])
        (OUT/"selection.json").write_text(json.dumps(comparison,indent=2))
    else:
        best=candidates[0]
    with np.load(BASE/f"{tag}-predictions.npz") as old:
        np.testing.assert_allclose(baseline[te],old["pred"],rtol=0,atol=5e-5)
    pred=best[2]
    metrics=dict(base=evaluate(baseline[te],xy[te]),selected=evaluate(pred[te],xy[te]))
    (OUT/f"{tag}-results.json").write_text(json.dumps(metrics,indent=2))
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=ts[te],truth=xy[te],pred=pred[te],base=baseline[te],
                        val_epochs=ts[va],val_truth=xy[va],val_pred=pred[va])
    print(tag,best[0],metrics,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    run("spatial")
    run("chrono")
