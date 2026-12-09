"""Cross-anchor residual regression using only contemporaneous, passive packet snapshots."""
from collections import Counter
from itertools import combinations
import json

import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from host_sim_metric import FIELD, ROOT, OUT as BASE, SEEDS, Encoder, prepared, infer, fit_field
from host_sim_metric_replay import batch
from combined_history import evaluate

OUT=FIELD/"host-crossanchor"
PAIRS=list(combinations(range(4),2))


def cross_features(x):
    # Coordinates have already been canonically ordered by the surveyed site.
    mask=x[:,:,-1]>0
    ch=np.rint(x[:,:,1]*5+6).astype(int)
    out=[[],[],[]]
    for a,b in PAIRS:
        both=mask[:,a]&mask[:,b]
        ix=np.flatnonzero(both)
        for v in (out[0],out[1],out[2]):
            v.append(len(ix)/len(x))
        if not len(ix):
            out[0].extend(np.zeros(14));out[1].extend(np.zeros(20));out[2].extend(np.zeros(12));continue
        va=x[ix,a]; vb=x[ix,b]
        aa,bb=va[:,0],vb[:,0]
        d=aa-bb
        out[0].extend([*np.percentile(d,[15,50,85]),(d>0).mean(),(d==0).mean(),np.std(d)])
        for lo,hi in ((1,3),(4,6),(7,9),(10,11)):
            use=(ch[ix,a]>=lo)&(ch[ix,a]<=hi)
            out[0].extend((np.median(d[use])-np.median(d),np.mean(d[use]>0)) if use.any() else (0,.5))
        # Residual co-fading after within-window same-channel mean removal;
        # singleton channels carry zero residual. Include analog gain and CSI texture.
        channel=ch[ix,a]
        for column in (0,2,4,6,14):
            ya=va[:,column].copy();yb=vb[:,column].copy()
            for c in np.unique(channel):
                group=channel==c
                ya[group]-=ya[group].mean()
                yb[group]-=yb[group].mean()
            den=(np.mean(ya**2)*np.mean(yb**2))**.5
            out[1].extend([np.clip(np.mean(ya*yb)/max(den,.01),-1,1),np.mean(ya*yb),np.mean(abs(ya-yb)),np.mean((ya*yb)>0)])
        # Over a full 11-hop sweep the same Wi-Fi frequency returns.
        paired=both[11:]&both[:-11]
        for column in (0,2,4,14):
            ca=x[11:,a,column][paired]-x[:-11,a,column][paired]
            cb=x[11:,b,column][paired]-x[:-11,b,column][paired]
            out[2].extend([np.mean(ca*cb),np.mean(np.sign(ca)*np.sign(cb)),np.median(abs(ca-cb))] if len(ca) else [0,0,0])
    return out


def absolute_predict(data,chrono):
    train=np.flatnonzero(data["role"]=="train")
    idx=np.arange(len(data["t"]))
    preds=[]
    for s in SEEDS:
        cfg=json.loads((BASE/f"synthetic-{s}-selection.json").read_text())
        net=Encoder()
        net.load_state_dict(torch.load(BASE/f"synthetic-{'seed-' if chrono else ''}{s}.pt",weights_only=True))
        if chrono:
            fit_field(net,data,[cfg["epoch"]],s,True,cfg["method"])
        direct,emb,sig=infer(net,data,idx)
        if cfg["method"]=="direct":
            preds.append(direct)
            continue
        blocks=[]
        for f,w in ((emb,.6),(sig,.4)):
            lo,hi=np.quantile(f[train],[.1,.9],axis=0); scale=np.maximum((hi-lo)/2.563,.07)
            blocks.append(np.clip((f-np.median(f[train],axis=0))/scale,-5,5)*np.sqrt(w/f.shape[-1]))
        z=np.concatenate(blocks,axis=1); xy=data["xy"][train].numpy()
        kernel=np.exp(-cdist(z,z[train],"sqeuclidean")/(2*1.4**2))
        cell=list(map(tuple,np.floor(xy/2))); n=Counter(cell)
        weight=np.sqrt([n[c] for c in cell])/np.where(data["pseudo"][train],.35,1.)
        trend=xy.mean(0)
        coeff=solve(kernel[train]+np.diag(.02*weight),xy-trend,assume_a="pos")
        preds.append(kernel@coeff+trend)
    return np.mean(preds,axis=0)


def run(chrono):
    data=prepared(chrono=chrono)
    roles=data["role"]
    xy=data["xy"].numpy()
    ts=data["t"]
    windows=data["windows"].numpy()
    train,val,test=[np.flatnonzero(roles==r) for r in ("train","validation","test")]
    baseline=absolute_predict(data,chrono)
    with np.load(BASE/("synthetic-chrono-predictions.npz" if chrono else "synthetic-spatial-predictions.npz")) as check:
        np.testing.assert_array_equal(check["epochs"],ts[test])
        np.testing.assert_allclose(check["pred"],baseline[test],atol=.003,rtol=0)
    pair=[cross_features(x) for x in windows]
    blocks=[]
    feature_params={}
    for i in range(3):
        x=np.stack([p[i] for p in pair])
        lower,upper=np.percentile(x[train],[10,90],axis=0)
        center=np.median(x[train],axis=0); scale=np.maximum((upper-lower)/2.563,.04)
        blocks.append(np.clip((x-center)/scale,-6,6)/np.sqrt(x.shape[1]))
        feature_params[f"center_{i}"]=center;feature_params[f"scale_{i}"]=scale
    distances=[cdist(b,b[train],"sqeuclidean") for b in blocks]
    cells=[tuple(c) for c in np.floor(xy[train]/2)]
    count=Counter(cells)
    diag=np.sqrt([count[c] for c in cells])/np.where(data["pseudo"][train],.35,1.)
    residual=xy[train]-baseline[train]
    best=None
    if chrono:
        spec=json.loads((OUT/"selection.json").read_text())["config"]
        candidates=[(spec["weights"],spec["width"],spec["ridge"],spec["gain"])]
    else:
        candidates=[(weights,width,ridge,gain)
                    for weights in ([1.,0.,0.],[0.,1.,1.],[1.,.35,.35])
                    for width in (.85,1.5) for ridge in (.05,.3) for gain in (0,.33,.67,1.)]
    cache={}
    for w,width,ridge,gain in candidates:
        key=(tuple(w),width,ridge)
        if key not in cache:
            distance=sum(weights*d for weights,d in zip(w,distances))
            kernel=np.exp(-distance/(2*width**2))
            coefficients=solve(kernel[train]+np.diag(ridge*diag),residual,assume_a="pos")
            cache[key]=kernel@coefficients,coefficients
        correction,coefficients=cache[key]
        p=baseline+gain*correction
        metrics={} if chrono else evaluate(p[val],xy[val])
        score=0 if chrono else metrics["selection_score"]
        if best is None or score<best[0]:
            cfg=dict(weights=list(w),width=width,ridge=ridge,gain=gain)
            best=(score,cfg,p,coefficients,metrics)
    _,cfg,p,coef,valid=best
    prefix="chronology-" if chrono else ""
    (OUT/(prefix+"selection.json")).write_text(json.dumps(dict(config=cfg,validation=valid),indent=2))
    payload=dict(config=cfg,validation=valid,test=evaluate(p[test],xy[test]),baseline=evaluate(baseline[test],xy[test]))
    if not chrono:payload["base_validation"]=evaluate(baseline[val],xy[val])
    (OUT/(prefix+"results.json")).write_text(json.dumps(payload,indent=2))
    np.savez_compressed(OUT/(prefix+"predictions.npz"),epochs=ts[test],truth=xy[test],pred=p[test],base=baseline[test],
                        val_epochs=ts[val],val_truth=xy[val],val_pred=p[val])
    np.savez_compressed(OUT/(prefix+"model.npz"),**feature_params,**{f"templates_{i}":v[train] for i,v in enumerate(blocks)},
                        weights=cfg["weights"],coefficients=coef,width=cfg["width"],gain=cfg["gain"])
    print(json.dumps(payload,indent=2),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    run(False)
    run(True)
