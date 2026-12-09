"""Predict a bounded local coordinate refinement from channel-specific RF after coarse localization."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.linalg import solve

from host_sim_metric import Encoder,prepared,infer,evaluate
from host_spectral import prepare as spectra_data
from combined_history import ROOT

OUT=ROOT/"host-coarse-to-fine"
MODELS=ROOT/"host-domain/region"


def embed(p):
    field=prepared(chrono=p=="chrono")
    selected=np.arange(len(field["t"]))
    outputs=[]
    signals=[]
    for seed in (31,73):
        m=Encoder()
        m.load_state_dict(torch.load(MODELS/f"{p}-{seed}-model.pt",weights_only=True))
        _,enc,sig=infer(m,field,selected)
        outputs.append(enc)
        signals.append(sig)
    return field,outputs+[signals[0]]


def normalized(x,train):
    mid=np.median(x[train],0)
    low,hi=np.quantile(x[train],[.1,.9],axis=0)
    return np.clip((x-mid)/np.maximum((hi-low)/2.563,.05),-6,6)/np.sqrt(x.shape[-1])


def dataset(p):
    field,emb=embed(p)
    tr=np.where(field["role"]=="train")[0]
    site=field["site"][0].numpy()
    paths=spectra_data(p=="chrono")
    assert all(int(r[0])==t for t,r in zip(field["t"],paths))
    assert len(paths)==len(field["t"])
    # Per-anchor spectra: don't average out gradients over overlapping channels.
    spectra=np.array([r[-1]["shape"] for r in paths])
    dims=spectra.shape
    spectral=normalized(spectra.reshape(dims[0],-1),tr)
    learned=np.concatenate([normalized(e,tr)*a for e,a in zip(emb,(.55,.55,.6))],1)
    return field,tr,spectral,learned


def weights(xy,aug):
    bins=list(map(tuple,np.floor(xy/2)))
    n=Counter(bins)
    return np.sqrt([n[b] for b in bins])/np.where(aug,.35,1.)


def predict(d,queries,base,radius,rf_length,step):
    f,train,spec,learn=d
    y=f["xy"][train].numpy()
    a=f["pseudo"][train]
    d2 = cdist(learn[queries],learn[train],"sqeuclidean") + .45*cdist(spec[queries],spec[train],"sqeuclidean")
    reg=weights(y,a)
    out=[]
    for x,dis in zip(base,d2):
        # Select a broad neighborhood based solely on the coarse RF prediction.
        space=((y-x)**2).sum(1)
        idx=np.argsort(space)[:min(200,len(y))]
        ww=np.exp(-(space[idx]/(2*radius**2) + dis[idx]/(2*rf_length**2)).clip(max=600))/reg[idx]
        ww/=max(ww.sum(),1e-200)
        c=ww @ y[idx]
        # Retain the coarse location's position along low-coverage training tracks
        # by shrinking the proposed shift and bounding it.
        delta=c-x
        out.append(x+step*delta/max(1,np.linalg.norm(delta)/3.))
    return np.array(out)


def run():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    results={}
    for part in ("spatial","chrono"):
        d=dataset(part)
        f=d[0]
        with np.load(ROOT/"host-domain"/(part+"-predictions.npz")) as a:
            base=dict(a)
        if part=="spatial":
            vi=np.where(f["role"]=="validation")[0]
            np.testing.assert_array_equal(f["t"][vi],base["val_epochs"])
            y=f["xy"][vi].numpy()
            choices=[]
            for width in (2.,4.,8.):
                for tau in (.18,.45,1.1):
                    for step in (0.,.4,.8):
                        vp=predict(d,vi,base["val_pred"],width,tau,step)
                        met=evaluate(vp,y)
                        choices.append((met["p50"]+.25*met["p95"],(width,tau,step),met))
            _,cfg,vm=min(choices,key=lambda r:r[0])
            (OUT/"selection.json").write_text(json.dumps(dict(recipe=cfg,validation=vm),indent=2))
        te=np.where(f["role"]=="test")[0]
        np.testing.assert_array_equal(f["t"][te],base["epochs"])
        xy=predict(d,te,base["pred"],*cfg)
        m=evaluate(xy,f["xy"][te].numpy())
        results[part]=m
        np.savez_compressed(OUT/(part+".npz"),epochs=base["epochs"],truth=base["truth"],pred=xy)
        (OUT/"results.json").write_text(json.dumps(results,indent=2))
        print(part,cfg,m,flush=True)


if __name__=="__main__":
    run()
