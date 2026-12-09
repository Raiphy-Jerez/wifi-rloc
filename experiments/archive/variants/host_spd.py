"""Localize using per-anchor complex subcarrier covariance across repeat receptions."""
import json
import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from collections import Counter

from host_ordinal import inputs,refs,report,SEEDS,OUT as ORD
from host_ord_spectra import load_net
from host_ot import weighted_invert
from host_spectral import K,FRAME,load_registry
from host_sim_metric import FIELD,prepared,geometry

OUT=FIELD/"host-spd"
BANDS=(1.,3.5,6.,8.5,11.)
D=8
SHRINK=.35


def packets(qi):
    z=qi[...,1:256:2].astype(np.float32)+1j*qi[...,:256:2].astype(np.float32)
    h=z.reshape(*z.shape[:-1],2,64)[...,K%64]
    # Correct per-LTF packet common phase and linear timing slope independently.
    re=np.flatnonzero(K==8)[0]
    ref=h[...,re]
    step=h[...,1:]*h[...,:-1].conj()
    slope=np.angle(step[...,np.diff(K)==1].sum(-1))
    h=h*np.exp(-1j*(K-8)*slope[...,None])*(ref.conj()/np.maximum(abs(ref),1))[...,None]
    h/=np.maximum(np.sqrt(np.mean(abs(h)**2,axis=-1,keepdims=True)),1)
    # Compress 51 occupied subcarriers into eight complex observations before
    # estimating the entire 8 x 8 covariance over packets. Never average the LTFs in phase.
    return np.stack([h[...,ix].mean(-1) for ix in np.array_split(np.arange(len(K)),D)],axis=-1).astype(np.complex64)


def log_features(v):
    # v is Hermitian, positive definite after trace normalization and shrinkage.
    lam,U=np.linalg.eigh(v)
    S=(U*np.log(np.maximum(lam,1e-7))[...,None,:])@U.conj().swapaxes(-2,-1)
    tri=np.triu_indices(D,k=1)
    return np.concatenate((np.diagonal(S,axis1=-2,axis2=-1).real,np.sqrt(2)*S[...,tri[0],tri[1]].real,
                     np.sqrt(2)*S[...,tri[0],tri[1]].imag),axis=-1)


def covariance(reception,active,channel,centered):
    signatures=[]
    ident=np.eye(D,dtype=complex)
    for a in range(4):
        vec=reception[active[:,a],a]
        ch=channel[active[:,a]].astype(float)
        assert len(ch)
        # LTFs share a packet but have separate measurements. Both contribute.
        weight=np.exp(-.5*((np.array(BANDS)[:,None]-ch[None,:])/1.65)**2)
        weight=np.repeat(weight,2,axis=1)
        weight/=np.sum(weight,axis=1,keepdims=True)
        v=vec.reshape(-1,D)
        matrix=np.einsum("bn,ni,nj->bij",weight,v,v.conj(),optimize=True)
        if centered:
            mu=weight@v
            matrix-=mu[...,None]*mu[:,None,:].conj()
        matrix=matrix/np.maximum(np.trace(matrix,axis1=-2,axis2=-1).real[:,None,None]/D,1e-4)
        # Five overlapping frequency neighborhoods share few received packets.
        matrix=(1-SHRINK)*matrix+SHRINK*ident
        signatures.append(log_features(matrix))
    return np.stack(signatures)


def load(ds,chrono):
    targets={int(t):r for t,r,s in zip(ds["t"],ds["role"],ds["pseudo"]) if not s}
    records={};frames={}
    for _,path in load_registry(chrono)[1]:
        with np.load(path) as d:
            t=d["elapsed_us"];site=geometry(d);y=site[:,1].argsort()
            order=np.r_[y[:2][np.argsort(site[y[:2],0])],y[2:][np.argsort(site[y[2:],0])]]
            raw=d["raw"][:,order,:256];ch=d["channel"];seen=d["mask"][:,order]
        h=np.concatenate([packets(raw[j:j+256]) for j in range(0,len(t),256)])
        for i,ts in enumerate(t):
            role=targets.get(int(ts))
            if role is None:continue
            lo=max(0,i-39);gaps=np.flatnonzero(np.diff(t[lo:i+1])!=FRAME)
            if len(gaps):lo+=gaps[-1]+1
            span=slice(lo,i+1)
            frames.setdefault(role,set()).update(t[span])
            records[int(ts)]=[covariance(h[span],seen[span],ch[span],centered) for centered in (False,True)]
    for k in frames:
        for other in frames:
            if k!=other:assert frames[k].isdisjoint(frames[other])
    return np.array(list(targets)),np.stack([records[t] for t in targets])


def training_repeatability(dist,xy,ts):
    travel=cdist(xy,xy)
    separated=abs(ts[:,None]-ts)>10e6
    # Match repeat visits and distant comparisons within the same pair of measured windows.
    repeated=(travel<1)&separated
    far=(travel>=8)&separated
    half=np.triu(np.ones_like(separated),1).astype(bool)
    a=dist[repeated&half];b=dist[far&half]
    return dict(pairs_under_one_m=len(a),pairs_above_eight_m=len(b),
        median_log_covariance_distance_close=float(np.median(a)),median_log_covariance_distance_far=float(np.median(b)),
        spearman_on_time_separated_pairs=float(spearmanr(dist[half&separated],travel[half&separated]).statistic))


def run(tag):
    chrono=tag=="chronology";ds=prepared(chrono=chrono)
    tr,va,te=[np.flatnonzero((ds["role"]==p)&~ds["pseudo"]) for p in ("train","validation","test")]
    xy=ds["xy"].numpy()
    stamps,h=load(ds,chrono);table={t:i for i,t in enumerate(stamps)}
    row=lambda i:np.array([table[int(t)] for t in ds["t"][i]],int)
    U=row(tr)
    values={};diagnostics={}
    for v,kind in enumerate(("second_moment","centered_covariance")):
        feat=h[:,v].reshape(len(h),-1)
        dist=cdist(feat,feat[U],"sqeuclidean")/(len(BANDS)*4)
        diagnostics[kind]=training_repeatability(np.sqrt(dist[U]),xy[tr],ds["t"][tr])
        values[kind]=dist/np.maximum(np.median(dist[U]),1e-6)
    x=inputs(ds,tr)
    weight,_,_=refs(xy[tr],ds["t"][tr])
    net=[load_net(tag,s,x.shape[1],0) for s in SEEDS]
    with np.load(FIELD/"host-domain"/("chrono-predictions.npz" if chrono else "spatial-predictions.npz")) as f:domain=dict(f)
    with np.load(ORD/f"{tag}.npz") as f:orig=dict(f)
    cell=list(map(tuple,np.floor(xy[tr]/2)));n=Counter(cell)
    prior=np.sqrt([n[c] for c in cell])
    def forecast(ix,kind,mode,width,alpha,dom,baseline):
        if mode=="zero":return baseline
        distance=values[kind]
        ker=np.exp(-distance/width**2)
        if mode=="support":
            local=ker[row(ix)]*weight
            local/=local.sum(1,keepdims=True)
            rel=(1-alpha)*weight[None]+alpha*local
            return .75*np.mean([weighted_invert(model,x,tr,ix,xy[tr],rel) for model in net],axis=0)+.25*dom
        center=xy[tr].mean(0)
        w=solve(ker[U]+np.diag(.06*prior),xy[tr]-center,assume_a="pos")
        estimate=ker[row(ix)]@w+center
        return (1-alpha)*baseline+alpha*estimate
    choices=[("second_moment","zero",1.,0.)]
    for kind in values:
        choices.extend((kind,"support",width,.65) for width in (.55,1.))
        choices.extend((kind,"readout",width,alpha) for width in (.75,1.4) for alpha in (.15,.5,1))
    if not chrono:
        cfgs=[];points=[]
        for spec in choices:
            p=forecast(va,*spec,domain["val_pred"],orig["val_pred"]);points.append(p)
            cfgs.append(dict(recipe=spec,validation=report(p,xy[va])))
        sel=min(cfgs,key=lambda r:r["validation"]["median_tail_score"])
        active=min(cfgs[1:],key=lambda r:r["validation"]["median_tail_score"])
        pure=min((r for r in cfgs if r["recipe"][1]=="readout" and r["recipe"][3]==1),key=lambda r:r["validation"]["median_tail_score"])
        (OUT/"selection.json").write_text(json.dumps(dict(best=sel,active=active,pure=pure,choices=cfgs),indent=2))
        vpred=points[cfgs.index(sel)]
    else:
        cfg=json.loads((OUT/"selection.json").read_text());sel,active,pure=[cfg[k] for k in ("best","active","pure")]
        vpred=np.zeros((0,2))
    out=dict(epochs=ds["t"][te],truth=xy[te],val_epochs=ds["t"][va],val_truth=xy[va],val_pred=vpred)
    for name,recipe in (("pred",sel),("active",active),("pure",pure)):
        out[name]=forecast(te,*recipe["recipe"],domain["pred"],orig["pred"])
    reportset={k:report(out[k],xy[te]) for k in ("pred","active","pure")}
    (OUT/f"{tag}-results.json").write_text(json.dumps(dict(diagnostics=diagnostics,metrics=reportset),indent=2))
    np.savez_compressed(OUT/f"{tag}-predictions.npz",**out)
    print(tag,sel["recipe"],diagnostics,flush=True)
    for k,m in reportset.items():print(k,[round(m[s],3) for s in ("p50","position_rmse","p95","p99","max")])

if __name__=="__main__":
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1)
    run("spatial");run("chronology")
