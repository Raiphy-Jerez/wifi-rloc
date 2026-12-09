"""Estimate XY using kernel mean embeddings of channel-tagged packet distributions."""

import csv
import json
from collections import Counter

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from combined_history import ROOT, reference, evaluate, infer
from combined_history_chronology import windows
from host_metric import OUT, load


def fit_representation(x,m,indices,bandwidth):
    """Fixed random Fourier features implement a Gaussian packet kernel."""
    visible=x[indices][m[indices]]
    center=np.median(visible,axis=0)
    q=np.percentile(visible,[10,90],axis=0)
    scale=np.maximum((q[1]-q[0])/2.07,.025)
    rng=np.random.default_rng(818)
    dims=x.shape[-1]
    basis=rng.normal(0,1/np.sqrt(dims)/bandwidth,size=(dims,96)).astype('f')
    phase=rng.uniform(0,2*np.pi,size=96).astype('f')
    packets=[]
    for j in range(0,len(x),32):
        z=np.clip((x[j:j+32]-center)/scale,-6,6)
        activation=np.cos(z @ basis + phase)
        seen=m[j:j+32,...,None]
        mean=(activation*seen).sum(1)/seen.sum(1).clip(min=1)
        packets.append(mean.reshape(len(mean),-1))
    bag=np.concatenate(packets)
    med=np.median(bag[indices],axis=0)
    lo,hi=np.percentile(bag[indices],[10,90],axis=0)
    return (np.clip((bag-med)/np.maximum((hi-lo)/2.56,.02),-6,6)/np.sqrt(bag.shape[1])).astype('f')


def kernel(x,m,train,held,bandwidth):
    bag=fit_representation(x,m,train,bandwidth)
    return cdist(bag[train],bag[train],"sqeuclidean"),cdist(bag[held],bag[train],"sqeuclidean")


def regress(d2,other_d2,xy,interp,width,reg):
    cells=[tuple(c) for c in np.floor(xy/2)]
    counts=Counter(cells)
    diagonal=reg*np.sqrt([counts[c] for c in cells])/np.where(interp,.35,1)
    trend=xy.mean(0)
    weights=solve(np.exp(-d2/(2*width**2))+np.diag(diagonal),xy-trend,assume_a="pos")
    return trend+np.exp(-other_d2/(2*width**2))@weights


def main():
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    with np.load(ROOT/"dense-training/training-labels.npz") as s:
        train_t,xy,pseudo=s["epochs"],s["xy"],s["interpolated"]
    with (ROOT/"spatial-split.csv").open() as f:
        rows=list(csv.DictReader(f))
    def when(role):
        return np.array([int(r["elapsed_us"]) for r in rows if r["role"]==role])
    vt,tt=when("validation"),when("test")
    blocked=set().union(*(set(np.arange(t-39*25000,t+1,25000)) for t in np.r_[vt,tt,when("buffer")]))
    rx,rm,rf=load(paths,train_t,blocked)
    vx,vm,vf=load(paths,vt,rf)
    tx,tm,tf=load(paths,tt,rf|vf)
    x,m=np.concatenate([rx,vx,tx]),np.concatenate([rm,vm,tm])
    train=np.arange(len(rx)); val=len(rx)+np.arange(len(vx)); test=len(rx)+len(vx)+np.arange(len(tx))
    truthv=reference(vt,"validation")
    with np.load(ROOT/"combined-history/predictions.npz") as ref:
        np.testing.assert_array_equal(vt,ref["val_epochs"])
        np.testing.assert_array_equal(tt,ref["epochs"])
        kv,kt=ref["val_pred"],ref["pred"]
    best=None
    for bw in (.45,1.2,2.4):
        d2,vd2=kernel(x,m,train,val,bw)
        for width in (.8,1.6,2.6):
            for reg in (.02,.1):
                p=regress(d2,vd2,xy,pseudo,width,reg)
                for weight in (0.,.33,.67,1.):
                    pred=weight*p+(1-weight)*kv
                    rep=evaluate(pred,truthv)
                    if best is None or rep["selection_score"]<best["validation"]["selection_score"]:
                        best=dict(bandwidth=bw,width=width,reg=reg,weight=weight,validation=rep)
    (OUT/"bags-selection.json").write_text(json.dumps(best,indent=2)+"\n")
    def predict(x,m,train,held,xy,pseudo,base):
        d2,vd2=kernel(x,m,train,held,best["bandwidth"])
        p=regress(d2,vd2,xy,pseudo,best["width"],best["reg"])
        return best["weight"]*p+(1-best["weight"])*base
    pred=predict(x,m,train,test,xy,pseudo,kt)
    truth=reference(tt,"test")
    splits=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    tr,fr=windows(splits["train"],True); te,fe=windows(splits["test"],False)
    assert fr.isdisjoint(fe)
    cr,cm,cf=load(splits["train"],[r[0] for r in tr])
    er,em,ef=load(splits["test"],[r[0] for r in te],cf)
    stamps=np.array([r[0] for r in te])
    with np.load(ROOT/"combined-history/chronology-predictions.npz") as s:
        np.testing.assert_array_equal(stamps,s["epochs"])
        kc=s["pred"]
    cp=predict(np.concatenate([cr,er]),np.concatenate([cm,em]),np.arange(len(cr)),len(cr)+np.arange(len(er)),
               np.stack([r[1] for r in tr]),np.array([r[2] for r in tr]),kc)
    cxy=np.stack([r[1] for r in te])
    result=dict(selected=best,spatial=evaluate(pred,truth),chronology=evaluate(cp,cxy),shared_frames=0)
    (OUT/"bags-results.json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(OUT/"bags-predictions.npz",epochs=tt,truth=truth,pred=pred,
                        chronology_epochs=stamps,chronology_truth=cxy,chronology_pred=cp)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
