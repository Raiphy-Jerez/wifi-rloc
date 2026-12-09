"""Evaluate within-channel CSI decorrelation at fixed lags on guarded field windows."""

from collections import Counter
import json

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from combined_history import ROOT, load_sources, reference, evaluate, transform
from combined_history_chronology import windows

OUT = ROOT / "host-doppler"
LAGS = (11,22)
FRAME_US = 25000
K = np.r_[np.arange(32),np.arange(-32,0)]
VALID = (abs(K)>=2) & (abs(K)<=26)
BASE = {"signal":1., "fading":.35, "shape":.15}
ADDITIONS = [
    {"coherence":.1}, {"coherence":.4},
    {"changes":.1}, {"coherence":.15,"changes":.12},
    {"shift":.1,"coherence":.15,"changes":.12},
]


def pair_metrics(raw, signal, valid, times, channel, gap):
    """Estimate same-hop changes; matrix products cancel per-packet common phase."""
    pairs = np.full((len(raw),4,6), np.nan,np.float32)
    for offset in range(gap,len(raw),128):
        current=np.arange(offset,min(offset+128,len(raw)))
        prior=current-gap
        keep=valid[current] & valid[prior] & ((times[current]-times[prior])==FRAME_US*gap)[:,None]
        keep &= (channel[current]==channel[prior])[:,None]
        if not keep.any():
            continue
        def make_h(x):
            z=x[...,1::2].astype(np.float32)+1j*x[...,0::2]
            z=z.reshape(len(current),4,2,64)
            return np.where(VALID,z,0)
        hi,lo=make_h(raw[current]),make_h(raw[prior])
        cross=(hi * lo.conj()).sum(axis=2)
        norm=np.sqrt((abs(hi)**2).sum(axis=(2,3))*(abs(lo)**2).sum(axis=(2,3))).clip(1.)
        uncorrected=abs(cross.sum(-1))/norm
        # Fourier search maximizes this pair's correlation over an unknown linear phase slope.
        # The fitted slope can include packet alignment jumps and remains a nuisance parameter.
        response=abs(np.fft.fft(np.fft.fftshift(cross,axes=-1),n=256,axis=-1))
        idx=response.argmax(-1)
        best=np.take_along_axis(response,idx[...,None],axis=-1)[...,0]/norm
        shift=((idx+128)%256-128)/4
        m0 = np.sqrt((abs(lo[:,:,:,VALID])**2).mean(axis=2))
        m1 = np.sqrt((abs(hi[:,:,:,VALID])**2).mean(axis=2))
        gain=20*np.log10(np.maximum(m1,1.)/np.maximum(m0,1.))
        delta=signal[current]-signal[prior]
        d=np.stack((1-best,1-uncorrected,np.std(gain,axis=-1),abs(delta),shift,delta),axis=-1)
        pairs[current]=np.where(keep[...,None],d,np.nan)
    return pairs


def time_features(paths, stamps):
    out={}
    for path in paths:
        with np.load(path) as f:
            ts=f["elapsed_us"]
            ix=[i for i,t in enumerate(ts) if int(t) in stamps]
            if not ix:
                continue
            raw=f["raw"][:,:4,:256]
            valid=f["mask"][:,:4]
            signal=np.rint(f["meta"][:,:4,0]*100)
            channel=f["channel"]
        pair={lag:pair_metrics(raw,signal,valid,ts,channel,lag) for lag in LAGS}
        for i in ix:
            start=i
            while start>0 and i-start<39 and ts[start]-ts[start-1]==FRAME_US:
                start-=1
            values={k:[] for k in ("coherence","changes","shift")}
            for lag in LAGS:
                # Each side of every pair must be inside this window's own audited history.
                for a in range(4):
                    x=pair[lag][start+lag:i+1,a,:]
                    x=x[np.isfinite(x).all(axis=-1)]
                    if len(x):
                        lo,mid,high=np.quantile(x,[.15,.5,.85],axis=0)
                        coherence=np.r_[mid[:2],high[:2]]
                        changes=np.r_[mid[2:4],high[2:4],mid[5]]
                        shift=np.r_[mid[4],high[4]-lo[4]]
                    else:
                        coherence=np.full(4,np.nan)
                        changes=np.full(5,np.nan)
                        shift=np.full(2,np.nan)
                    for key,obs in zip(values,(coherence,changes,shift)):
                        values[key].extend(obs)
            out[int(ts[i])] = values
    assert len(out)==len(stamps)
    return out


def matrix(rows, dynamic, train):
    features={}
    for key in list(BASE)+["coherence","changes","shift"]:
        v=np.array([r[3][key] if key in BASE else dynamic[r[0]][key] for r in rows],float)
        center=np.nanmedian(v[train],axis=0)
        q=np.nanpercentile(v[train],[10,90],axis=0)
        floor={"shape":.025,"coherence":.003,"changes":.05,"shift":.20}.get(key,1.)
        scale=np.maximum((q[1]-q[0])/2.56,floor)
        if key=="signal":
            center,scale=0.,5.
        v=np.where(np.isfinite(v),v,center)
        features[key]=transform(v,center,scale,key)
    return features


def solve_model(distances,xy,reg,width,ridge,train):
    trend=xy.mean(0)
    k=np.exp(-distances/(2*width**2))
    weights=solve(k[train]+np.diag(ridge*reg),xy-trend,assume_a="pos")
    return k@weights+trend


def weights(xy, rows):
    cells=list(map(tuple,np.floor(xy/2)))
    count=Counter(cells)
    return np.sqrt([count[c] for c in cells])/np.where([r[2] for r in rows],.35,1.)


def main():
    OUT.mkdir(exist_ok=True)
    rows,targets,audit=load_sources()
    stamps=np.array([r[0] for r in rows])
    roles=np.array([r[1] for r in rows])
    train,val,test=[np.flatnonzero(roles==r) for r in ("train","validation","test")]
    xy=np.stack([targets[t] for t in stamps[train]])
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    dynamic=time_features(paths,set(stamps))
    v=matrix(rows,dynamic,train)
    reg=weights(xy,[rows[i] for i in train])
    valxy=reference(stamps[val],"validation")
    d2={key:cdist(block,block[train],"sqeuclidean") for key,block in v.items()}
    winners={}
    for family,variants in (("static",[BASE]),("dynamics",[dict(BASE,**extra) for extra in ADDITIONS])):
        best=None
        for mix in variants:
            d=sum(d2[k]*w for k,w in mix.items())
            for width in (.8,1.25,1.7):
                for ridge in (.015,.07,.25):
                    p=solve_model(d,xy,reg,width,ridge,train)
                    metric=evaluate(p[val],valxy)
                    if best is None or metric["selection_score"]<best[0]:
                        best=(metric["selection_score"],dict(mix=mix,width=width,ridge=ridge,validation=metric),p)
        winners[family]=best
    cfg={k:q[1] for k,q in winners.items()}
    (OUT/"selection.json").write_text(json.dumps(dict(audit=audit,families=cfg),indent=2))
    truth=reference(stamps[test],"test")
    stats={k:evaluate(q[2][test],truth) for k,q in winners.items()}
    (OUT/"results.json").write_text(json.dumps(stats,indent=2))
    outputs=dict(epochs=stamps[test],truth=truth,val_epochs=stamps[val],val_truth=valxy)
    for k,q in winners.items():
        outputs[k]=q[2][test]
        outputs["val_"+k]=q[2][val]
    np.savez_compressed(OUT/"predictions.npz",**outputs)
    print("spatial",json.dumps(stats),flush=True)
    chrono=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    t,tframes=windows(chrono["train"],True)
    e,eframes=windows(chrono["test"],False)
    assert tframes.isdisjoint(eframes)
    rows=t+e
    dynamic=time_features(chrono["train"]+chrono["test"],{int(r[0]) for r in rows})
    select=np.arange(len(t))
    v=matrix(rows,dynamic,select)
    d2={k:cdist(block,block[select],"sqeuclidean") for k,block in v.items()}
    xy=np.array([r[1] for r in t])
    reg=weights(xy,t)
    truth=np.array([r[1] for r in e])
    outputs={"epochs":np.array([r[0] for r in e]),"truth":truth}
    for k,recipe in cfg.items():
        d=sum(d2[key]*w for key,w in recipe["mix"].items())
        outputs[k]=solve_model(d,xy,reg,recipe["width"],recipe["ridge"],select)[len(t):]
    stats={k:evaluate(outputs[k],truth) for k in cfg}
    (OUT/"chronology-results.json").write_text(json.dumps(stats,indent=2))
    np.savez_compressed(OUT/"chronology-predictions.npz",**outputs)
    print("chrono",json.dumps(stats))

if __name__=="__main__":
    main()
