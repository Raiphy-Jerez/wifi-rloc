"""Learn repeatable RF features from stable position revisits in training captures."""
import json
import numpy as np
import torch
from scipy.linalg import eigh
from scipy.spatial.distance import cdist

from host_spectral import prepare, FIELD
from host_ordinal import report
from host_sim_metric import prepared
from host_ot import refs, inputs, load_net, SEEDS, weighted_invert

OUT=FIELD/"host-stable-subspace"


def raw_blocks(rows):
    vec=[]
    for group in ("level","shape","corr","signal"):
        x=np.stack([r[4][group] for r in rows])
        # Keep all eleven hops for envelope statistics. Average adjacent bins
        # in each channel to avoid fitting thousands of unknowns to few returns.
        if group in ("shape","corr","level"):
            y=x.reshape(len(x),4,11,-1)
            x=np.stack([a.mean(-1) for a in np.array_split(y,min(y.shape[-1],4),axis=-1)],axis=-1)
        vec.append(x.reshape(len(x),-1))
    return np.concatenate(vec,axis=1)


def projected(x,train,xy,t,keep):
    q=np.quantile(x[train],[.15,.5,.85],axis=0)
    z=np.clip((x-q[1])/np.maximum((q[2]-q[0])/2.07,.05),-6,6)
    _,sv,basis=np.linalg.svd(z[train],full_matrices=False)
    z=z@basis[:24].T/(sv[:24]/np.sqrt(len(train))+.2)
    posdist=cdist(xy,xy)
    lag=np.abs(t[:,None]-t)
    good=np.triu((posdist<1.)&(lag>10e6),1)
    a,b=np.where(good)
    # Sample different pairs balanced by the first endpoint's occupied cell.
    cells=np.floor(xy[a]/2)
    _,inverse,count=np.unique(cells,axis=0,return_inverse=True,return_counts=True)
    w=1/count[inverse]
    w/=w.sum()
    az=z[train[a]];bz=z[train[b]]
    deltas=az-bz
    within=deltas.T @ (w[:,None]*deltas)
    # Matched local directions contrast between moderately separated (4-10 m) places.
    a,b=np.where(np.triu((posdist>4)&(posdist<10)&(lag>10e6),1))
    cells=np.floor(xy[a]/2)
    _,ids,count=np.unique(cells,axis=0,return_counts=True,return_inverse=True)
    wm=1/count[ids];wm/=wm.sum()
    delta=z[train[a]]-z[train[b]]
    between=delta.T@(wm[:,None]*delta)
    floor=np.eye(len(within))*(.6+.15*np.trace(within)/len(within))
    eig,V=eigh(between+.1*np.eye(len(within)),within+floor)
    sub=z@V[:,-keep:]
    d=cdist(sub,sub[train],"sqeuclidean")
    scale=np.median(d[train])
    return d/max(scale,1e-6), dict(center=q[1], scale=np.maximum((q[2]-q[0])/2.07,.05),
                                  pca_basis=basis[:24], pca_scale=sv[:24]/np.sqrt(len(train))+.2,
                                  projection=V[:,-keep:], training_projection=sub[train], squared_distance_scale=scale)


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1)
    for tag in ("spatial","chrono"):
        chrono=tag=="chrono"
        ds=prepared(chrono=chrono);r=prepare(chrono);x=raw_blocks(r)
        np.testing.assert_array_equal(ds["t"],[s[0] for s in r])
        train=np.where((ds["role"]=="train")&~ds["pseudo"])[0]
        v,e=[np.flatnonzero(ds["role"]==s) for s in ("validation","test")]
        trxy=ds["xy"][train].numpy()
        t=ds["t"][train]
        w,_,_=refs(trxy,t)
        inx=inputs(ds,train)
        tag2="chronology" if chrono else tag
        with np.load(FIELD/"host-ordinal"/(tag2+".npz")) as f: base=dict(f)
        with np.load(FIELD/"host-domain"/(tag+"-predictions.npz")) as f: domain=dict(f)
        nets=[load_net(tag2,seed,inx.shape[1],0).eval() for seed in SEEDS]
        def estimate(d,who,kwidth,blend,dom):
            kern=np.exp(-np.minimum(d[who]/kwidth**2,80))*w
            kern/=kern.sum(1,keepdims=True)
            weights=(1-blend)*w+blend*kern
            return .75*np.mean([weighted_invert(n,inx,train,who,trxy,weights) for n in nets],axis=0)+.25*dom
        modes=(3,8,16) if not chrono else (cfg["dims"],)
        fits={k:projected(x,train,trxy,t,k) for k in modes}
        dist={k:spec[0] for k,spec in fits.items()}
        if not chrono:
            opts=[]
            for k,d in dist.items():
                for width in (.55,1.25):
                    for b in (0.,.5,1.):
                        pred=estimate(d,v,width,b,domain["val_pred"])
                        opts.append(dict(dims=k,width=width,frac=b,metrics=report(pred,base["val_truth"])))
            cfg=min(opts,key=lambda c:c["metrics"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(winner=cfg,choices=opts),indent=2))
        np.savez_compressed(OUT/(tag+"-normalizer.npz"),support_epochs=t,**fits[cfg["dims"]][1])
        p=estimate(dist[cfg["dims"]],e,cfg["width"],cfg["frac"],domain["pred"])
        met=report(p,base["truth"])
        (OUT/(tag+".json")).write_text(json.dumps(met,indent=2))
        np.savez_compressed(OUT/(tag+".npz"),epochs=ds["t"][e],truth=base["truth"],pred=p)
        print(tag,cfg,met,flush=True)

if __name__=="__main__": main()
