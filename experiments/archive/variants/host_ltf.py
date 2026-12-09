"""Compare packet models with and without affine-invariant relative LTF spectra."""
import csv
import json

import numpy as np
import torch
from scipy.spatial.distance import cdist

from combined_history import ROOT, evaluate, reference
from combined_history_chronology import windows
from host_metric import packet_features, train_fit
from host_metric_bags import regress

OUT = ROOT / "host-ltf"
K = np.r_[np.arange(-26, 0), np.arange(2, 27)]
VALID_STEP = np.diff(K) == 1


def ltf_features(raw):
    z=raw[...,1:256:2].astype("f") + 1j*raw[...,:256:2].astype("f")
    ll=z[...,K%64]
    ht=z[...,64+K%64]
    return relative_features(ll,ht)


def relative_features(ll, ht):
    # Cross-spectrum cancels multipath common to the two fields, retaining their disagreement.
    # Fit and discard the constant phase and linear subcarrier phase in each individual packet.
    cross=ht*ll.conj()
    unit=cross/np.maximum(abs(cross),1e-9)
    weight=np.minimum(abs(ll),abs(ht))
    wp=(weight[...,1:] * weight[...,:-1])[...,VALID_STEP]
    step=(unit[...,1:] * unit[...,:-1].conj())[...,VALID_STEP]
    slope=np.angle((step*wp).sum(-1))
    rel=unit*np.exp(-1j*slope[...,None]*K)
    mean=np.angle((rel*weight).sum(-1))
    rel=rel*np.exp(-1j*mean[...,None])
    lr=np.log(np.maximum(abs(ht),1.))-np.log(np.maximum(abs(ll),1.))
    lr-=np.median(lr,axis=-1,keepdims=True)
    data=[]
    for section in np.array_split(np.arange(len(K)),8):
        ww=weight[...,section]
        denom=np.maximum(ww.sum(-1),1e-6)
        data.extend([(rel.imag[...,section]*ww).sum(-1)/denom,
                     ((1-rel.real[...,section])*ww).sum(-1)/denom,
                     (lr[...,section]*ww).sum(-1)/denom])
    return np.stack(data,axis=-1).astype("f")


def invariant_test():
    rng=np.random.default_rng(3541)
    a=rng.normal(size=(100,len(K)))+1j*rng.normal(size=(100,len(K)))
    b=a+.1*(rng.normal(size=a.shape)+1j*rng.normal(size=a.shape))
    phase=rng.uniform(-np.pi,np.pi,(len(a),1))
    slope=rng.uniform(-.3,.3,(len(a),1))
    diff=np.max(abs(relative_features(a,b)-relative_features(a,b*np.exp(1j*(phase+slope*K)))))
    assert diff<1e-5
    return float(diff)


def load(paths, sets):
    rows={int(t):(key,i) for key, epochs in sets.items() for i,t in enumerate(epochs)}
    spans={key:set() for key in sets}
    output={key:[None]*len(epochs) for key,epochs in sets.items()}
    for path in paths:
        with np.load(path) as d:
            ts=d["elapsed_us"]
            mask=d["mask"][:,:4]
            raw=d["raw"][:,:4,:256]
            length=d["length"][:,:4]
            rssi=np.rint(d["meta"][:,:4,0]*100)
            ch=d["channel"]
        assert np.all(length[mask]==256)
        values=[]
        for low in range(0,len(ts),256):
            s=slice(low,low+256)
            values.append(np.concatenate([packet_features(raw[s],rssi[s],ch[s],mask[s]),
                                          ltf_features(raw[s])],axis=-1))
        values=np.concatenate(values)
        for i,t in enumerate(ts):
            if t not in rows: continue
            key,n=rows[t]
            low=max(i-39,0)
            gaps=np.flatnonzero(np.diff(ts[low:i+1])!=25000)
            if len(gaps): low+=1+gaps[-1]
            window=slice(low,i+1)
            spans[key].update(ts[window])
            if key=='buffer': continue
            v=np.zeros((40,4,values.shape[-1]),'f')
            m=np.zeros((40,4),bool)
            c=np.zeros(40,int)
            count=i-low+1
            v[-count:]=values[window]
            m[-count:]=mask[window]
            c[-count:]=ch[window]
            assert count>=16 and m[-16:].any(0).all()
            output[key][n]=(v,m,c)
    for k in spans:
        for h in spans:
            if k!=h: assert spans[k].isdisjoint(spans[h])
    return {k:tuple(np.stack(a) for a in zip(*v)) for k,v in output.items() if k!="buffer"},spans


def aggregate(x,m,c):
    residual=x[...,-24:]
    agg=np.nansum(residual*m[...,None],axis=1)/np.maximum(m.sum(1)[...,None],1)
    bands=[]
    deviations=[]
    for ch in range(1,12):
        w=m & (c[...,None]==ch)
        n=w.sum(1)[...,None]
        total=(residual*w[...,None]).sum(1)
        mu=(total + agg)/(n+1)
        bands.append(mu-agg)
        sq=np.square(residual-mu[:,None]) * w[...,None]
        deviations.append(np.sqrt(np.maximum(sq.sum(1)/(n+1),0)))
    return dict(band=np.stack(bands,axis=2).reshape(len(x),-1),
                mean=agg.reshape(len(x),-1),variation=np.mean(deviations,axis=0).reshape(len(x),-1))


def distance(data):
    blocks={key:aggregate(*triple) for key,triple in data.items()}
    out={key:0 for key in blocks}
    for name,w in (("band",.4),("mean",.4),("variation",.2)):
        t=blocks["train"][name]
        center=np.median(t,axis=0)
        lo,hi=np.percentile(t,[10,90],axis=0)
        scale=np.maximum((hi-lo)/2.56,.002)
        norm=lambda x: np.clip((x-center)/scale,-6,6)/np.sqrt(x.shape[1])
        template=norm(t)
        for k,d in blocks.items(): out[k]+=w*cdist(norm(d[name]),template,"sqeuclidean")
    return out


def fit_and_test(data,xy,pseudo,base,opts,selection=None):
    tr,tm,_=data["train"]
    trd=distance(data)
    heldkeys=[k for k in data if k!="train"]
    fixed=dict(width=1.2,ridge=.07)
    train_t=selection["steps"] if selection else max(opts)
    points=[train_t] if selection else opts
    stacks={k:v[0] for k,v in data.items() if k!="train"}
    masks={k:v[1] for k,v in data.items() if k!="train"}
    preds=train_fit(tr,tm,xy,pseudo,np.concatenate(list(stacks.values())),np.concatenate(list(masks.values())),
                    "metric",train_t,points)
    estimates={}
    for key in heldkeys:
        offset=sum(len(stacks[k]) for k in heldkeys[:heldkeys.index(key)])
        bag=regress(trd["train"],trd[key],xy,pseudo,fixed["width"],fixed["ridge"])
        estimates[key]=dict(
            bag=bag, neural={i:r[offset:offset+len(stacks[key])] for i,r in preds.items()}, prior=base[key])
    return estimates


def combine(est,cfg):
    return ((1-cfg["n"]-cfg["b"])*est["prior"]+cfg["n"]*est["neural"][cfg["steps"]]+cfg["b"]*est["bag"])


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    delta=invariant_test()
    with (ROOT/"spatial-split.csv").open() as f: rows=list(csv.DictReader(f))
    with np.load(ROOT/"dense-training/training-labels.npz") as t:
        ts,xy,pseudo=t["epochs"],t["xy"],t["interpolated"]
    ids={k:np.array([int(r['elapsed_us']) for r in rows if r['role']==k]) for k in ['validation','test','buffer']}
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    data,spans=load(paths,{"train":ts,**ids})
    with np.load(ROOT/"host-metric/validation-predictions.npz") as d:
        np.testing.assert_array_equal(ids["validation"],d["epochs"])
        vp=d["pred"]
    with np.load(ROOT/"host-metric/predictions.npz") as d:
        np.testing.assert_array_equal(ids["test"],d["epochs"])
        tp=d["pred"]
        cp=d["chronology"]
        ct=d["chronology_epochs"]
    es=fit_and_test(data,xy,pseudo,dict(validation=vp,test=tp),[300,500,700])
    yt=reference(ids["validation"],"validation")
    best=None
    for steps in (300,500,700):
        for n,b in [(0.,0.),(.33,0),(.67,0),(1.,0),(0,.33),(0,.67),(.33,.33),(.67,.33)]:
            cfg=dict(n=n,b=b,steps=steps)
            e=evaluate(combine(es["validation"],cfg),yt)
            if best is None or e["selection_score"]<best[0]: best=e["selection_score"],cfg,e
    _,cfg,vr=best
    (OUT/"selection.json").write_text(json.dumps(dict(configuration=cfg,validation=vr),indent=2))
    pred=combine(es["test"],cfg)
    truth=reference(ids["test"],"test")
    splits=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    tr,fr=windows(splits["train"],True)
    te,fe=windows(splits["test"], False)
    assert fr.isdisjoint(fe)
    chrono,cs=load(splits["train"]+splits["test"],dict(train=[r[0] for r in tr],test=[r[0] for r in te]))
    np.testing.assert_array_equal(ct,[r[0] for r in te])
    ces=fit_and_test(chrono,np.stack([r[1] for r in tr]),np.array([r[2] for r in tr]),dict(test=cp),[cfg["steps"]],cfg)
    c_pred=combine(ces["test"],cfg); c_true=np.stack([r[1] for r in te])
    report=dict(configuration=cfg,validation=vr,baseline_validation=evaluate(vp,yt),test=evaluate(pred,truth),
        sanitized_neural_test=evaluate(es["test"]["neural"][cfg["steps"]],truth),relative_ltf_only_test=evaluate(es["test"]["bag"],truth),
        chronology=evaluate(c_pred,c_true),baseline_test=evaluate(tp,truth),baseline_chronology=evaluate(cp,c_true),
        invariant_max_absolute_error=delta,raw_frame_intersection=0)
    (OUT/"results.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(OUT/"predictions.npz",epochs=ids["test"],truth=truth,pred=pred,val_epochs=ids["validation"],
            val_pred=combine(es["validation"],cfg),val_truth=yt,chronology_epochs=ct,chronology_truth=c_true,chronology_pred=c_pred)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
