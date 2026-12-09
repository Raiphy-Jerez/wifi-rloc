"""Gradient-boosted pairwise coordinate offsets with independent support cells."""
from pathlib import Path
import json
import numpy as np

HERE=Path.cwd()
OUT=HERE/"spatial/host-boost-pairs"


def cache():
    from host_ordinal import inputs
    from host_sim_metric import prepared
    import torch
    torch.set_num_threads(2)
    for tag in ("spatial","chrono"):
        d=prepared(chrono=tag=="chrono")
        train=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        x=inputs(d,train).numpy()
        # Train PCA on a compressed, neuron-aligned representation.
        center=x[train].mean(0)
        _,sv,basis=np.linalg.svd(x[train]-center,full_matrices=False)
        z=(x-center)@basis[:24].T/(sv[:24]/np.sqrt(len(train))+.1)
        np.savez_compressed(OUT/(tag+"-features.npz"),z=z,t=d["t"],xy=d["xy"].numpy(),role=d["role"],pseudo=d["pseudo"])


def pairs(z,a,b):
    return np.column_stack((z[a]-z[b],(z[a]+z[b])/2,abs(z[a]-z[b])))


def solve(d,steps):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    rng=np.random.default_rng(8920)
    t,xy,z,role=d["t"],d["xy"],d["z"],d["role"]
    tr=np.flatnonzero((role=="train")&~d["pseudo"])
    cells=np.floor(xy[tr]/2)
    _,inv,counts=np.unique(cells,axis=0,return_inverse=True,return_counts=True)
    w=1/counts[inv];w/=w.sum()
    a=rng.choice(tr,28000,p=w)
    b=rng.choice(tr,28000,p=w)
    keep=(np.abs(t[a]-t[b])>=1.05e6)&(np.floor(xy[a]/2)!=np.floor(xy[b]/2)).any(1)
    a,b=a[keep],b[keep]
    # Keep orientation balanced by including the reverse comparison.
    a,b=np.r_[a,b],np.r_[b,a]
    feat=pairs(z,a,b)
    out=[]
    held=np.flatnonzero((role=="validation")|(role=="test"))
    i,j=np.meshgrid(held,tr,indexing="ij")
    vx=pairs(z,i.ravel(),j.ravel());rev=pairs(z,j.ravel(),i.ravel())
    with threadpool_limits(2):
        for k in range(2):
            model=HistGradientBoostingRegressor(loss="absolute_error",max_iter=steps,max_leaf_nodes=15,l2_regularization=2.,learning_rate=.1,min_samples_leaf=48,early_stopping=False,random_state=8920+k)
            model.fit(feat,xy[a,k]-xy[b,k])
            offset=(model.predict(vx)-model.predict(rev)).reshape(i.shape)*.5
            locations=offset+xy[tr,k]
            # Trim extreme pair offsets while keeping the one-vote-per-cell weighting.
            center=locations@w
            for _ in range(8):
                robust=w[None,:]/np.maximum(1,np.abs(locations-center[:,None])/1.5)
                center=np.sum(locations*robust,axis=1)/np.sum(robust,axis=1)
            out.append(center)
    return held,np.stack(out,axis=1)


def main():
    for tag in ("spatial","chrono"):
        with np.load(OUT/(tag+"-features.npz")) as f:d=dict(f)
        with np.load(HERE/"spatial/host-ordinal"/("spatial.npz" if tag=="spatial" else "chronology.npz")) as f: base=dict(f)
        best=None
        for n in ((40,110) if tag=="spatial" else (choice["steps"],)):
            held,est=solve(d,n)
            isval=d["role"][held]=="validation"
            if tag=="spatial":
                np.testing.assert_array_equal(d["t"][held[isval]],base["val_epochs"])
                for frac in (0.,.33,.67,1.):
                    p=est[isval]*frac+(1-frac)*base["val_pred"]
                    err=np.linalg.norm(p-base["val_truth"],axis=1)
                    val=float(np.median(err)+.25*np.quantile(err,.95))
                    if best is None or val<best[0]:
                        best=val,est[~isval],dict(steps=n,frac=frac,val=val)
            else: best=None,est[~isval],choice
        _,e,choice=best
        if tag=="spatial": (OUT/"selection.json").write_text(json.dumps(choice,indent=2))
        p=choice["frac"]*e+(1-choice["frac"])*base["pred"]
        np.testing.assert_array_equal(d["t"][held[~isval]],base["epochs"])
        err=np.linalg.norm(p-base["truth"],axis=1)
        met=dict(n=len(err),p50=float(np.median(err)),p95=float(np.quantile(err,.95)),p99=float(np.quantile(err,.99)),max=float(err.max()),rmse=float(np.sqrt(np.mean(err**2))))
        (OUT/(tag+".json")).write_text(json.dumps(met,indent=2))
        np.savez_compressed(OUT/(tag+".npz"),epochs=base["epochs"],truth=base["truth"],pred=p,pair_offset=e)
        print(tag,choice,met,flush=True)


if __name__=="__main__":
    import sys
    OUT.mkdir(exist_ok=True)
    if "--prepare" in sys.argv: cache()
    else: main()
