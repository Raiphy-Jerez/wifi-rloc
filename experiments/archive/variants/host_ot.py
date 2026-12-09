"""Condition ordinal pair reliability on the sliced Wasserstein distance of receiver packets."""
import json
import numpy as np
import torch
from scipy.spatial.distance import cdist

from host_ord_spectra import load_net
from host_ordinal import inputs,refs,invert,report,SEEDS,OUT as ORD
from host_spectral import K,FRAME,load_registry
from host_sim_metric import prepared,FIELD,geometry

OUT=FIELD/"host-ot"
REGIONS=(1.,3.5,6.,8.5,11.)
HOP_PENALTY=1.15
NDIRECTIONS=12
NQUANT=9
SEED=87655


def compact(raw,dbm):
    h=raw[...,1:256:2].astype(np.float32)+1j*raw[...,:256:2].astype(np.float32)
    h=h[...,64+K%64]
    mag=abs(h)
    unit=h/np.maximum(mag,1)
    step=(h[...,1:]*h[...,:-1].conj())[...,np.diff(K)==1].sum(-1)
    slope=np.angle(step)
    p=int(np.where(K==8)[0][0])
    z=unit*unit[...,p,None].conj()*np.exp(-1j*slope[...,None]*(K-8))
    rel=np.log(np.maximum(mag,1));rel-=rel.mean(axis=-1,keepdims=True)
    shape=[dbm,20*np.log10(np.maximum(mag.mean(-1),1.))]
    for ix in np.array_split(np.arange(len(K)),4):
        shape.extend([rel[...,ix].mean(-1),z[...,ix].mean(-1).real,z[...,ix].mean(-1).imag])
    return np.stack(shape,-1)


def load(ds,chrono):
    request={int(t):r for t,r,p in zip(ds["t"],ds["role"],ds["pseudo"]) if not p}
    out={};used={}
    for _,path in load_registry(chrono)[1]:
        with np.load(path) as d:
            t=d["elapsed_us"];ch=d["channel"];raw=d["raw"][:,:4,:256];sig=np.rint(d["meta"][:,:4,0]*100);mask=d["mask"][:,:4]
            s=geometry(d);yo=s[:,1].argsort()
            o=np.r_[yo[:2][np.argsort(s[yo[:2],0])],yo[2:][np.argsort(s[yo[2:],0])]]
        f=np.concatenate([compact(raw[j:j+256],sig[j:j+256]) for j in range(0,len(t),256)])[:,o]
        for i,stamp in enumerate(t):
            if stamp not in request:continue
            lo=max(0,i-39);gaps=np.flatnonzero(np.diff(t[lo:i+1])!=FRAME)
            if len(gaps):lo+=1+gaps[-1]
            span=slice(lo,i+1)
            used.setdefault(request[stamp],set()).update(t[span])
            out[int(stamp)]=[(f[span,a][mask[span,o[a]]],ch[span][mask[span,o[a]]]) for a in range(4)]
    for role in used:
        for alt in used:
            if alt!=role:assert used[role].isdisjoint(used[alt])
    source=[out[t] for t,r in request.items() if r=="train"]
    ref=np.concatenate([x for row in source for x,c in row])
    lo,mid,hi=np.quantile(ref,[.10,.5,.9],axis=0)
    scale=np.maximum((hi-lo)/2.56,.04);rng=np.random.default_rng(SEED)
    dim=len(mid);directions=rng.normal(0,1,(dim+1,NDIRECTIONS))
    directions[:,0]=0;directions[0,0]=1
    directions/=np.linalg.norm(directions,axis=0)
    quant=(np.arange(NQUANT)+.5)/NQUANT
    enc=np.stack([embed(out[k],mid,scale,directions,quant) for k in request])
    return np.array(list(request)),enc


def embed(row,center,scale,directions,quant):
    result=[]
    for measured,channel in row:
        assert len(measured)
        rf=np.clip((measured-center)/scale,-5,5)
        rf[:,0]*=2
        z=np.c_[rf,(channel-6)*HOP_PENALTY]@directions
        ix=np.argsort(z,axis=0)
        value=np.take_along_axis(z,ix,axis=0)
        # Channel-specific packet masses taper across adjacent hops. Each projection
        # retains the empirical distribution. Quantile matching approximates scalar OT.
        for region in REGIONS:
            mass=np.exp(-.5*((channel-region)/1.65)**2)
            sortw=mass[ix]
            cumulative=(np.cumsum(sortw,axis=0)-.5*sortw)/(mass.sum()+1e-20)
            result.extend([np.interp(quant,cumulative[:,j],value[:,j]) for j in range(value.shape[1])])
    return np.array(result,dtype=np.float32).ravel()


def weighted_invert(net,x,tr,held,xy,weight):
    # Identical discretization and loss to the unchanged comparator, query-specific reference weights.
    result=[]
    with torch.no_grad():
        z=net.single(x);refs=z[tr]
        grid=[np.arange(xy[:,k].min()-8,xy[:,k].max()+8,.05) for k in range(2)]
        for j,q in enumerate(held):
            sign,off,sd=net.compare(z[q].expand(len(tr),-1),refs)
            sign=sign.sigmoid().numpy();off=off.numpy();sd=sd.numpy()
            pos=[]
            for k,axis in enumerate(grid):
                delta=axis[:,None]-xy[:,k]
                expected=np.clip(1/(1+np.exp(-delta)),1e-7,1-1e-7)
                agreement=expected*sign[None,:,k]+(1-expected)*(1-sign[None,:,k])
                cost=-np.log(np.clip(agreement,.005,1)) + .22*np.log1p(.5*((delta-off[None,:,k])/sd[None,:,k].clip(.5,6))**2)
                pos.append(axis[np.argmin(cost@weight[j])])
            result.append(pos)
    return np.array(result)


def run(tag):
    chrono=tag=="chronology";d=prepared(chrono=chrono)
    tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"]);va=np.flatnonzero(d["role"]=="validation");te=np.flatnonzero(d["role"]=="test")
    xy=d["xy"].numpy()
    x=inputs(d,tr);w,_,_=refs(xy[tr],d["t"][tr])
    stamps,emb=load(d,chrono)
    ids={int(t):i for i,t in enumerate(stamps)}
    pidx=lambda j:np.array([ids[int(t)] for t in d["t"][j]],int)
    train=emb[pidx(tr)]
    train_d=cdist(train,train,"sqeuclidean")/train.shape[-1]
    bandwidth=float(np.median(train_d[~np.eye(len(tr),dtype=bool)]))
    with np.load(FIELD/"host-domain"/("chrono-predictions.npz" if chrono else "spatial-predictions.npz")) as f:dom=dict(f)
    with np.load(ORD/f"{tag}.npz") as f:old=dict(f)
    nets=[load_net(tag,seed,x.shape[1],0) for seed in SEEDS]
    def predict(idx,bw,frac,contrib):
        query=emb[pidx(idx)]
        distance=cdist(query,train,"sqeuclidean")/train.shape[-1]
        kernel=np.exp(-distance/max(1e-8,bandwidth*bw*bw))
        local=w[None]*kernel;local/=local.sum(1,keepdims=True)
        combined=(1-frac)*w[None]+frac*local
        return .75*np.mean([weighted_invert(n,x,tr,idx,xy[tr],combined) for n in nets],axis=0)+.25*contrib
    if not chrono:
        candidates=[];val_predictions={}
        for bw,frac in [(1.,0.),(.55,.25),(.55,.65),(.9,.25),(.9,.65),(1.35,.5)]:
            p=predict(va,bw,frac,dom["val_pred"]);val_predictions[bw,frac]=p
            candidates.append(dict(width=bw,frac=frac,validation=report(p,xy[va])))
        np.testing.assert_allclose(val_predictions[1.,0.],old["val_pred"],atol=1e-5,rtol=0)
        selected=min(candidates,key=lambda r:r["validation"]["median_tail_score"])
        active=min(candidates[1:],key=lambda r:r["validation"]["median_tail_score"])
        (OUT/"selection.json").write_text(json.dumps(dict(selected=selected,active=active,candidates=candidates,
            quantiles=NQUANT,directions=NDIRECTIONS,frequency_groups=REGIONS,hop_penalty=HOP_PENALTY,train_bandwidth=bandwidth),indent=2))
        vp=val_predictions[selected["width"],selected["frac"]]
    else:
        sel=json.loads((OUT/"selection.json").read_text());selected=sel["selected"];active=sel["active"]
        vp=np.zeros((0,2))
    zero=predict(te,1.,0.,dom["pred"])
    np.testing.assert_allclose(zero,old["pred"],atol=1e-5,rtol=0)
    alternative=predict(te,active["width"],active["frac"],dom["pred"])
    p=alternative if selected["frac"]>0 else zero
    m={k:report(z,xy[te]) for k,z in (("baseline",zero),("selected",p),("best_ot",alternative))}
    (OUT/f"{tag}-results.json").write_text(json.dumps(m,indent=2))
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=d["t"][te],truth=xy[te],pred=p,alternative=alternative,
                        val_epochs=d["t"][va],val_truth=xy[va],val_pred=vp)
    print(tag,selected["width"],selected["frac"],[(k,[round(v[s],3) for s in ("p50","position_rmse","p95","p99","max")]) for k,v in m.items()],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    run("spatial");run("chronology")
