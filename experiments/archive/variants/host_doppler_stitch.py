"""Joint frequency profiles from overlapping channels, with per-packet nuisance rejection."""

from functools import lru_cache
import json
import numpy as np
from scipy.spatial.distance import cdist

from host_doppler import BASE, FRAME_US, OUT, weights, solve_model
from combined_history import ROOT, load_sources, reference, evaluate, transform
from combined_history_chronology import windows

KS=np.r_[np.arange(-26,-1),np.arange(2,27)]
ADJ=np.diff(KS)==1
OMEGA=np.pi*np.arange(1,6)/70


def channel_bases(ch,k):
    freq=(ch-6)*5+k*.3125
    basis=np.cos((freq[:,None]+35)*OMEGA)
    return basis-basis.mean(axis=0)


@lru_cache(maxsize=1)
def bases():
    amplitude=np.array([channel_bases(ch,KS) for ch in range(1,12)])
    phase=np.array([channel_bases(ch,KS[:-1][ADJ]+.5) for ch in range(1,12)])
    return amplitude,phase


def project(raw, mask, channels):
    amp,pha=bases()
    summaries=np.zeros((len(raw),4,2,5))
    for a in range(4):
        ix=np.flatnonzero(mask[:,a])
        if not len(ix):
            continue
        qi=raw[ix,a,:256]
        h=(qi[:,1::2].astype(np.float32)+1j*qi[:,::2]).reshape(len(ix),2,64)[:,:,KS%64]
        power=10*np.log10(np.maximum((abs(h)**2).mean(1),1.))
        power-=power.mean(1,keepdims=True)
        step=(h[:,:,1:]*h[:,:,:-1].conj())[:,:,ADJ].sum(1)
        unit=step/np.maximum(abs(step),1)
        # Common packet phase cancels in the product. The mean step then removes
        # a linear phase slope including sample tracking offsets; wrap on the circle.
        residual=np.angle(unit * unit.sum(1)[:,None].conj())
        c=channels[ix]-1
        for j,(basis,obs) in enumerate(((amp,power),(pha,residual))):
            summaries[ix,a,j] = np.einsum("ijk,ij->ik",basis[c],obs)/obs.shape[1]
    return summaries


def collect(paths,epochs):
    amplitudes,phases=bases()
    grams=np.array([b.transpose(0,2,1)@b / b.shape[1] for b in (amplitudes,phases)])
    todo=set(epochs)
    output={}
    for path in paths:
        with np.load(path) as d:
            ts=d["elapsed_us"]; ch=d["channel"]; valid=d["mask"][:,:4]; raw=d["raw"][:,:4,:256]
        y=np.concatenate([project(raw[i:i+256],valid[i:i+256],ch[i:i+256]) for i in range(0,len(ts),256)])
        for i,t in enumerate(ts):
            if t not in todo:
                continue
            start=i
            while start>0 and i-start<39 and ts[start]-ts[start-1]==FRAME_US:
                start-=1
            sl=slice(start,i+1)
            feat=np.zeros((2,4,5))
            for a in range(4):
                keep=valid[sl,a]
                n=np.bincount(ch[sl][keep]-1,minlength=11)
                gram=np.einsum("c,jckl->jkl",n,grams)+.2*np.eye(5)
                rhs=y[sl,a][keep].sum(0)
                feat[:,a]=np.linalg.solve(gram,rhs[...,None])[...,0]
            output[t]={"spectral":feat[0].ravel(),"phase_shape":feat[1].ravel()}
    assert todo==output.keys()
    return output


def features(rows,rf,train):
    blocks={}
    for key in list(BASE)+["spectral","phase_shape"]:
        z=np.array([r[3][key] if key in BASE else rf[r[0]][key] for r in rows])
        q=np.quantile(z[train],[.1,.9],axis=0)
        center=np.median(z[train],axis=0)
        scale=np.maximum((q[1]-q[0])/2.56,{"shape":.025,"spectral":.2,"phase_shape":.002}.get(key,1.))
        if key=="signal":
            center,scale=0.,5.
        blocks[key]=transform(z,center,scale,key)
    return {k:cdist(v,v[train],"sqeuclidean") for k,v in blocks.items()}


def main():
    OUT.mkdir(exist_ok=True)
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    rows,labels,audit=load_sources()
    t=np.array([r[0] for r in rows])
    train,val,test=[np.flatnonzero([r[1]==role for r in rows]) for role in ("train","validation","test")]
    xy=np.stack([labels[s] for s in t[train]])
    reg=weights(xy,[rows[i] for i in train])
    v=reference(t[val],"validation")
    d=features(rows,collect(paths,t),train)
    best=None
    for extra in ({"phase_shape":.15},{"spectral":.15},{"spectral":.12,"phase_shape":.08},{"spectral":.25,"phase_shape":.2}):
        mix=dict(BASE,**extra)
        d2=sum(d[k]*w for k,w in mix.items())
        for width in (.8,1.25,1.7):
            for ridge in (.015,.07,.25):
                pred=solve_model(d2,xy,reg,width,ridge,train)
                m=evaluate(pred[val],v)
                if best is None or m["selection_score"]<best[0]:
                    best=m["selection_score"],dict(mix=mix,width=width,ridge=ridge,validation=m),pred
    _,cfg,p=best
    (OUT/"stitch-selection.json").write_text(json.dumps(dict(cfg=cfg,audit=audit),indent=2))
    ref=reference(t[test],"test")
    metrics=evaluate(p[test],ref)
    (OUT/"stitch-results.json").write_text(json.dumps(metrics,indent=2))
    np.savez_compressed(OUT/"stitch-predictions.npz",epochs=t[test],truth=ref,pred=p[test],val_epochs=t[val],val_truth=v,val_pred=p[val])
    print(cfg,metrics,flush=True)
    sets=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    train,used=windows(sets["train"],True)
    test,held=windows(sets["test"],False)
    assert used.isdisjoint(held)
    rows=train+test
    idx=np.arange(len(train))
    d=features(rows,collect(sets["train"]+sets["test"],[r[0] for r in rows]),idx)
    xy=np.array([r[1] for r in train])
    pred=solve_model(sum(d[k]*w for k,w in cfg["mix"].items()),xy,weights(xy,train),cfg["width"],cfg["ridge"],idx)[len(train):]
    truth=np.array([r[1] for r in test])
    stats=evaluate(pred,truth)
    (OUT/"stitch-chronology-results.json").write_text(json.dumps(stats,indent=2))
    np.savez_compressed(OUT/"stitch-chronology-predictions.npz",epochs=[r[0] for r in test],truth=truth,pred=pred)
    print(stats)

if __name__=="__main__":
    main()
