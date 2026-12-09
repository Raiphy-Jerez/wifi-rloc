"""Estimate excess-delay signatures from overlap-calibrated wideband RF power."""
import json
from collections import Counter
import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from host_spectral import ROOT,FIELD,K,FRAME,load_registry,chrono_labels
from host_ordinal import report

OUT=FIELD/"host-cepstral"
DF=.3125e6
GLOBAL_K=np.arange(-26,187)
DELAY_NS=np.arange(15.,401.,5.)
C=299792458.


def descriptor(per_hop_db,counts):
    # Each frame hops by exactly 16 OFDM bins. At the same physical frequency,
    # offset terms across overlapping channel settings are estimable in dB.
    for_channel=K[None]+16*np.arange(11)[:,None]
    ng=len(GLOBAL_K)
    design=[];targets=[];weights=[]
    for c in range(11):
        if counts[c]==0:continue
        for cc in (c+1,c+2,c+3):
            if cc>=11 or counts[cc]==0:continue
            _,i,j=np.intersect1d(for_channel[c],for_channel[cc],return_indices=True)
            if len(i)<4:continue
            design.append(np.eye(11)[c]-np.eye(11)[cc])
            targets.append(np.median(per_hop_db[c,i]-per_hop_db[cc,j]))
            weights.append(min(counts[c],counts[cc])*len(i)/len(K))
    bias=np.zeros(11)
    if design:
        A=np.stack(design);b=np.array(targets);w=np.array(weights)
        bias=solve((A.T*w)@A+np.eye(11)*.15,(A.T*w)@b,assume_a="pos")
    merged=np.zeros(ng);coverage=np.zeros(ng)
    for c in range(11):
        index=for_channel[c]-GLOBAL_K[0]
        merged[index]+=counts[c]*(per_hop_db[c]-bias[c]);coverage[index]+=counts[c]
    ok=coverage>0
    x=GLOBAL_K[ok].astype(float)*DF
    if len(x)<30:return np.zeros(13),np.nan,0
    wt=np.minimum(coverage[ok],5);v=merged[ok]/coverage[ok]
    # Relative received power. The Fourier transform of power sees differences
    # among path delays. A common absolute delay vanishes identically.
    mean=np.average(v,weights=wt)
    power=10**(np.clip(v-mean,-15,15)/10)
    wt=wt*np.hanning(ng)[ok].clip(.05,1)
    taper=wt[None]
    freq=x-x.mean()
    dc=np.c_[np.ones(len(freq)),freq/(ng*DF)]
    trend=solve((dc.T*wt)@dc,dc.T@(wt*power),assume_a="pos")
    residual=power-dc@trend
    energy0=np.sum(wt*residual**2)
    phase=2*np.pi*DELAY_NS[:,None]*1e-9*freq[None]
    basis=np.stack([np.cos(phase),np.sin(phase)],-1)
    gram=np.einsum("dfl,f,dfk->dlk",basis,wt,basis)+np.eye(2)*.01
    amplitude=[];loc=[];scores=[]
    for _ in range(2):
        rhs=np.einsum("dfk,f->dk",basis,wt*residual)
        co=np.linalg.solve(gram,rhs[:,:,None])[:,:,0]
        explained=np.einsum("dk,dk->d",rhs,co)
        if loc:
            explained[np.abs(DELAY_NS-loc[0])<15]=-np.inf
        j=int(np.argmax(explained))
        loc.append(DELAY_NS[j]);amplitude.append(np.linalg.norm(co[j]))
        scores.append(max(0,float(explained[j]))/(energy0+.0001))
        residual-=basis[j]@co[j]
    fft=np.abs(np.exp(-1j*phase)@(wt*(power-dc@trend)))/(wt.sum()+1e-9)
    bands=[fft[(DELAY_NS>=a)&(DELAY_NS<b)].max() for a,b in ((15,35),(35,65),(65,110),(110,180),(180,280),(280,401))]
    feat=np.r_[np.log1p(loc),amplitude,scores,bands,ok.mean()]
    return feat,loc[0],scores[0]


def features(data):
    z=data["raw"][:,:4,1:256:2].astype(np.float32)+1j*data["raw"][:,:4,:256:2].astype(np.float32)
    z0=z[...,K%64]; z1=np.where((data["length"][:,:4]>=256)[...,None],z[...,64+K%64],z0)
    db=10*np.log10(np.maximum(.5*(abs(z0)**2+abs(z1)**2),1))
    db=db-db.mean(-1,keepdims=True)+np.rint(data["meta"][:,:4,0,None]*100)
    return db


def collect(chrono):
    reg,paths=load_registry(chrono);rows=[]
    for part,p in paths:
        with np.load(p) as d:
            times=d["elapsed_us"];seen=d["mask"][:,:4];ch=d["channel"]
            db=features(d)
            lookup=chrono_labels(times,d["target"],part) if chrono else reg
        for i,t in enumerate(times):
            if int(t) not in lookup:continue
            role,pseudo,truth=lookup[int(t)]
            if pseudo or role=="buffer":continue
            lo=max(i-39,0);gaps=np.flatnonzero(np.diff(times[lo:i+1])!=FRAME)
            if len(gaps):lo+=gaps[-1]+1
            if i-lo<15 or not seen[i-15:i+1].any(0).all():continue
            take=slice(lo,i+1);stats=[];delays=[];expl=[];signal=[]
            for a in range(4):
                spectrum=np.zeros((11,len(K)));counts=np.zeros(11)
                for c in range(11):
                    ok=(ch[take]==c+1)&seen[take,a]
                    counts[c]=ok.sum()
                    if ok.any():spectrum[c]=np.median(db[take,a][ok],axis=0)
                f,lag,conf=descriptor(spectrum,counts)
                stats.extend(f);delays.append(lag);expl.append(conf)
                signal.append(np.median(db[take,a][seen[take,a]].mean(-1)))
            sig=np.array(signal);sig=np.r_[sig-sig.mean(),sig.mean()*.4]
            rows.append((t,role,truth,sig,stats,delays,expl))
    return sorted(rows,key=lambda r:r[0])


def run(chrono,cfg=None):
    tag="chrono" if chrono else "spatial"
    rows=collect(chrono)
    ts=np.array([r[0] for r in rows]);roles=np.array([r[1] for r in rows]);xy=np.array([r[2] for r in rows])
    tr,va,te=[np.flatnonzero(roles==r) for r in ("train","validation","test")]
    assert np.abs(ts[tr,None]-ts[te]).min()>=1e6
    if len(va):assert np.abs(ts[tr,None]-ts[va]).min()>=1e6
    amp=np.array([r[4] for r in rows]);rss=np.array([r[3] for r in rows]);delay=np.array([r[5] for r in rows])
    site=np.array(json.loads((FIELD/"layout.json").read_text())["anchors"])[:,:2]
    geom=cdist(xy[tr],site)
    rho=[float(spearmanr(geom[:,a],delay[tr,a],nan_policy="omit").statistic) for a in range(4)]
    lo,hi=np.quantile(amp[tr],[.1,.9],axis=0);norm=np.clip((amp-np.median(amp[tr],axis=0))/np.maximum((hi-lo)/2.563,.04),-5,5)
    d2a=cdist(norm,norm[tr],"sqeuclidean")/norm.shape[-1]
    d2r=cdist(rss/5,rss[tr]/5,"sqeuclidean")/rss.shape[-1]
    cells=list(map(tuple,np.floor(xy[tr]/2)));cnt=Counter(cells)
    reg=np.sqrt([cnt[c] for c in cells])
    ord_file=FIELD/"host-ordinal"/("chronology.npz" if chrono else "spatial.npz")
    with np.load(ord_file) as f:
        bp=f["pred"];np.testing.assert_array_equal(ts[te],f["epochs"])
        if len(va):bv=f["val_pred"];np.testing.assert_array_equal(ts[va],f["val_epochs"])
    def estimate(opt):
        cw,rad=opt["cw"],opt["radius"]
        g=np.exp(-(d2r+cw*d2a)/(2*rad*rad));trend=xy[tr].mean(0)
        w=solve(g[tr]+np.diag(.04*reg),xy[tr]-trend,assume_a="pos")
        return g@w+trend
    if not chrono:
        choices=[]
        for c in (.3,1.,3.):
            for radius in (1.,2.):
                opt=dict(cw=c,radius=radius)
                p=estimate(opt)
                for beta in (0,.15,.4,1.):
                    metric=report((1-beta)*bv+beta*p[va],xy[va])
                    choices.append(dict(**opt,fraction=beta,validation=metric))
        cfg=min(choices,key=lambda r:r["validation"]["median_tail_score"])
        pure=min((z for z in choices if z["fraction"]==1),key=lambda r:r["validation"]["median_tail_score"])
        if cfg["fraction"]==0:cfg=dict(pure,fraction=0,validation=cfg["validation"])
        (OUT/"selection.json").write_text(json.dumps(dict(selected=cfg,best_cepstral=pure),indent=2))
    p=estimate(cfg);pred=(1-cfg["fraction"])*bp+cfg["fraction"]*p[te]
    extra={}
    if len(va):extra=dict(val_epochs=ts[va],val_truth=xy[va],val_pred=(1-cfg["fraction"])*bv+cfg["fraction"]*p[va])
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=ts[te],truth=xy[te],pred=pred,cepstral=p[te],**extra)
    res=dict(test=report(pred,xy[te]),cepstral_only=report(p[te],xy[te]),training_spearman_peak_lag_to_geometric_range=rho,
             nominal_synthetic_bandwidth_hz=float((GLOBAL_K.max()-GLOBAL_K.min())*DF),lag_grid_ns=[15,400,5],
             first_peak_training_median_ns=np.nanmedian(delay[tr],axis=0).tolist(),
             first_peak_variance_explained_training_median=np.median(np.array([r[6] for r in rows])[tr],axis=0).tolist())
    (OUT/f"{tag}-metrics.json").write_text(json.dumps(res,indent=2))
    print(tag,cfg,res,flush=True)
    return cfg


if __name__=="__main__":
    OUT.mkdir(exist_ok=True);cfg=run(False);run(True,cfg)
