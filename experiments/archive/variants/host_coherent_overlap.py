"""Test phase-consistent stitching of adjacent hopping packets on shared RF bins."""
import json
from collections import Counter
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from host_spectral import ROOT,FIELD,K,FRAME,load_registry,chrono_labels
from host_ordinal import report

OUT=FIELD/"host-coherent-overlap"
N=213
I=K[None]+16*np.arange(11)[:,None]+26
FREQ=np.arange(N)
LAG=np.arange(-8.,8.01,.125)
C=299792458.


def register(reference, moving, absolute):
    # Omit interleaved bins during fitting; measure coherence out-of-sample
    # on the unused bins to guard against an overfit overlap.
    train=np.arange(len(absolute))%4!=0
    x=absolute-absolute.mean()
    unit=reference*moving.conj()
    weights=np.sqrt(abs(reference)*abs(moving))
    weights=np.minimum(weights,np.quantile(weights,.75))
    normalized=unit/np.maximum(abs(unit),1e-9)
    phase=np.exp(-2j*np.pi*LAG[:,None]*x[None]/64.)
    score=abs(phase[:,train]@(weights[train]*normalized[train]))
    j=int(np.argmax(score));slope=LAG[j]*2*np.pi/64
    rotation=np.exp(1j*slope*x)
    gain=reference[train]@(moving[train]*rotation[train]).conj()/max(float((abs(moving[train])**2).sum()),1e-9)
    pred=gain*moving[~train]*rotation[~train];v=reference[~train]
    error=np.linalg.norm(pred-v)/max(np.linalg.norm(v),1e-7)
    coherence=abs(np.vdot(v,pred))/max(np.linalg.norm(v)*np.linalg.norm(pred),1e-9)
    return slope,gain,absolute.mean(),error,coherence


def stitch(h,channels):
    # A virtual band has an arbitrary packet reference phase and timing origin.
    # Never bridge disconnected non-overlapping hops with fabricated phase.
    sums=np.zeros(N,complex);n=np.zeros(N,int)
    errors=[];coherences=[];accepted=0
    for v,c in zip(h,channels):
        ix=I[c-1]; shared=n[ix]>0
        if n.any():
            if shared.sum()<12:continue
            ref=sums[ix[shared]]/n[ix[shared]]
            slope,gain,center,error,coherence=register(ref,v[shared],ix[shared])
            errors.append(error);coherences.append(coherence)
            if error>.40 or coherence<.94 or not .18<abs(gain)<5.5:continue
            v=gain*v*np.exp(1j*slope*(ix-center))
        sums[ix]+=v;n[ix]+=1;accepted+=1
    if not n.any():return None
    where=np.flatnonzero(n)
    if accepted<5 or where[-1]-where[0]<115:return None
    # Fill only small internal guards. The actual frequency span and acceptance are logged.
    h=sums[where]/n[where]
    ticks=np.arange(where[0],where[-1]+1)
    if np.diff(where).max()>6:return None
    assembled=np.interp(ticks,where,h.real)+1j*np.interp(ticks,where,h.imag)
    spectrum=np.zeros(512,complex)
    spectrum[ticks]=assembled*np.hanning(len(ticks))
    cir=abs(np.fft.ifft(spectrum))**2
    align=np.argmax(cir)
    idx=(align+np.arange(-18,19))%512
    prof=cir[idx]/max(cir.sum(),1.e-7)
    feat=np.r_[np.log(.001+prof),prof[18],accepted/11,len(ticks)/N,
               np.median(errors) if errors else 1,np.median(coherences) if coherences else 0]
    return feat,prof,np.array(errors),np.array(coherences),len(ticks)


def collect(chrono):
    registry,paths=load_registry(chrono)
    rows=[];stats=[]
    for role,path in paths:
        with np.load(path) as data:
            ts=data["elapsed_us"];ch=data["channel"];seen=data["mask"][:,:4];raw=data["raw"][:,:4,:256]
            length=data["length"][:,:4];target=data["target"]
            sig=data["meta"][:,:4,0]*100
            lookup=chrono_labels(ts,target,role) if chrono else registry
        z=raw[...,1::2].astype(np.float32)+1j*raw[...,::2].astype(np.float32)
        z=np.where((length>=256)[...,None],z[...,64+K%64],z[...,K%64])
        sweeps={}
        for i,t in enumerate(ts):
            if int(t) not in lookup:continue
            name,pseudo,xy=lookup[int(t)]
            if pseudo or name=="buffer":continue
            lo=max(i-39,0);gaps=np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
            if len(gaps):lo+=gaps[-1]+1
            if i-lo<15 or not seen[i-15:i+1].any(0).all():continue
            segments=[j for j in range(lo,i-9) if ch[j]==1 and ch[j+10]==11]
            feat=[];levels=[]
            for a in range(4):
                levels.append(np.median(sig[lo:i+1,a][seen[lo:i+1,a]]))
                retained=[];profiles=[];err=[];coh=[];span=[]
                for j in segments:
                    if (j,a) not in sweeps:
                        keep=seen[j:j+11,a]
                        sweeps[j,a]=stitch(z[j:j+11,a][keep],ch[j:j+11][keep])
                    out=sweeps[j,a]
                    if out is not None:
                        f,p,e,c,sp=out
                        retained.append(f);profiles.append(p);err.extend(e);coh.extend(c);span.append(sp)
                profile=np.median(retained,axis=0) if retained else np.full(42,np.nan)
                feat.extend(np.r_[profile,len(retained)/max(1,len(segments))])
                if name=="train":
                    stationary=np.linalg.norm(target[i,2:]) <= .2
                    for u,v in zip(profiles,profiles[1:]):
                        cosine=np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-9)
                        stats.append((stationary,float(cosine),np.median(err),np.median(coh),np.median(span),a,xy))
            rssi=np.array(levels);rows.append((int(t),name,xy,np.r_[rssi-rssi.mean(),rssi.mean()*.4],feat))
    return sorted(rows,key=lambda r:r[0]),stats


def run(chrono,config=None):
    rows,stats=collect(chrono);tag="chrono" if chrono else "spatial"
    ts=np.array([r[0] for r in rows]);role=np.array([r[1] for r in rows]);xy=np.array([r[2] for r in rows])
    tr,va,te=[np.flatnonzero(role==r) for r in ("train","validation","test")]
    assert abs(ts[tr,None]-ts[te]).min()>=1e6
    if len(va):assert abs(ts[tr,None]-ts[va]).min()>=1e6
    z=np.array([r[4] for r in rows])
    median=np.nanmedian(z[tr],axis=0);median=np.nan_to_num(median)
    q=np.nanquantile(z[tr],[.1,.9],axis=0)
    scale=np.maximum(np.nan_to_num((q[1]-q[0])/2.563),.04)
    v=np.clip(np.nan_to_num((z-median)/scale),-5,5)
    dv=cdist(v,v[tr],"sqeuclidean")/v.shape[1]
    levels=np.stack([r[3] for r in rows])/5
    dr=cdist(levels,levels[tr],"sqeuclidean")/5
    cell=list(map(tuple,np.floor(xy[tr]/2)));cnt=Counter(cell)
    reg=np.sqrt([cnt[c] for c in cell])
    def fit(c):
        g=np.exp(-(dr+c["weight"]*dv)/(2*c["width"]**2));trend=xy[tr].mean(0)
        return g@solve(g[tr]+np.diag(.04*reg),xy[tr]-trend,assume_a="pos")+trend
    with np.load(FIELD/"host-ordinal"/("chronology.npz" if chrono else "spatial.npz")) as ref:
        base=ref["pred"];np.testing.assert_array_equal(ref["epochs"],ts[te])
        if len(va):vb=ref["val_pred"];np.testing.assert_array_equal(ref["val_epochs"],ts[va])
    if not chrono:
        options=[]
        for weight in (.2,.6,1.4):
            for width in (1.,2.):
                p=fit(dict(weight=weight,width=width))
                for f in (0,.2,.5,1.):
                    q=report(f*p[va]+(1-f)*vb,xy[va])
                    options.append(dict(weight=weight,width=width,fraction=f,validation=q))
        config=min(options,key=lambda c:c["validation"]["median_tail_score"])
        standalone=min((o for o in options if o["fraction"]==1),key=lambda c:c["validation"]["median_tail_score"])
        if config["fraction"]==0:config=dict(standalone,fraction=0,validation=config["validation"])
        (OUT/"selection.json").write_text(json.dumps(dict(selected=config,standalone=standalone),indent=2))
    p=fit(config);f=config["fraction"];pred=(1-f)*base+f*p[te]
    audit={}
    # Matched repeatability control: same anchor and speed class, but an unrelated
    # training position. Re-extract aggregate profiles (the log bins cover -18..18).
    for speed,name in ((True,"stationary"),(False,"moving")):
        subset=[r for r in stats if r[0]==speed]
        audit[name]=dict(n=len(subset),consecutive_peak_aligned_profile_cosine=float(np.median([r[1] for r in subset])) if subset else None,
            median_overlap_validation_relative_error=float(np.median([r[2] for r in subset])) if subset else None,
            median_overlap_validation_coherence=float(np.median([r[3] for r in subset])) if subset else None,
            median_retained_span_MHz=float(np.median([r[4] for r in subset])*.3125) if subset else None)
    unrelated=[]
    for i in tr:
        for j in tr:
            if j<=i or np.linalg.norm(xy[j]-xy[i])<8:continue
            a=np.exp(z[i].reshape(4,43)[:,:37])-.001;b=np.exp(z[j].reshape(4,43)[:,:37])-.001
            sim=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-9)
            unrelated.extend(sim[np.isfinite(sim)])
    audit["distant_profile_cosine_median"]=float(np.median(unrelated))
    audit["per_anchor_coverage"]=np.mean(np.isfinite(z[tr].reshape(-1,4,43)[:,:,0]),axis=0).tolist()
    info=dict(test=report(pred,xy[te]),stitch_only=report(p[te],xy[te]),training_quality=audit)
    (OUT/f"{tag}-metrics.json").write_text(json.dumps(info,indent=2))
    extra={} if chrono else dict(val_epochs=ts[va],val_truth=xy[va],val_pred=f*p[va]+(1-f)*vb)
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=ts[te],truth=xy[te],pred=pred,stitched=p[te],**extra)
    print(tag,config,info,flush=True)
    return config


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    run(True,run(False))
