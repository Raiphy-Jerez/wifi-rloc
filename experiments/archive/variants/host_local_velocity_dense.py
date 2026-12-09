"""Fit a differential vector field on guarded training-only pseudo-displacements."""
import json
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.linalg import solve

from host_local_velocity import OUT,BASE,ORD,FIELD,pretrain,normalize,scores,report,prepared,coarse_positions
from host_overlap_flow import LAGS,K,load_registry,geometry,FRAME
from host_sim_metric import ROOT
from host_dense_epochs import assemble


def dense_flow(chrono,data):
    # Each requested 40-frame window was audited by the dense track constructor.
    request=set(data["t"]);items={};used={}
    for part,path in load_registry(chrono)[1]:
        with np.load(path) as f:
            ts=f["elapsed_us"];seen=f["mask"][:,:4];raw=f["raw"][:,:4,128:256];ch=f["channel"]
            h=raw[...,1::2].astype('f')+1j*raw[...,::2];s=np.rint(f["meta"][:,:4,0]*100)
            target=f["target"];an=geometry(f)
        yo=an[:,1].argsort();order=np.r_[yo[:2][np.argsort(an[yo[:2],0])],yo[2:][np.argsort(an[yo[2:],0])]]
        h=h[:,order];s=s[:,order];seen=seen[:,order]
        motion=[]
        for lag in LAGS:
            k=np.intersect1d(K,K-16*lag);a=h[lag:,:,k%64];b=h[:-lag,:,(k+lag*16)%64]
            ma=np.maximum(abs(a),1.);mb=np.maximum(abs(b),1.)
            d=20*np.log10(ma/mb);cv=a*b.conj()/(ma*mb)
            adj=np.diff(k)==1;tilt=np.angle((cv[...,1:]*cv[...,:-1].conj())[...,adj].sum(-1))
            cv*=np.exp(-1j*(k-k.mean())*tilt[...,None]);cv*=np.exp(-1j*np.angle(cv.sum(-1))[...,None])
            shift=np.median(d,axis=-1);dm=d-shift[...,None]
            g=10*np.diff(np.log10(ma)+np.log10(mb),axis=-1)[...,adj];mid=((dm[...,1:]+dm[...,:-1])/2)[...,adj]
            fwd=-(g*mid).mean(-1)/(.05+(g*g).mean(-1));rss=s[lag:]-s[:-lag]
            cue=np.stack([shift,np.median(abs(dm),axis=-1),np.sqrt((dm*dm).mean(-1)),1-abs(cv.mean(-1)),abs(np.angle(cv)).mean(-1),
                          fwd,abs(fwd),rss,abs(rss)],-1)
            valid=seen[lag:]&seen[:-lag]&((ch[lag:]-ch[:-lag])==lag)[:,None]&((ts[lag:]-ts[:-lag])==FRAME*lag)[:,None]
            motion.append(np.where(valid[...,None],cue,np.nan))
        anchors=np.flatnonzero(np.isfinite(target).all(1))
        for i,t in enumerate(ts):
            if t not in request:continue
            lo=max(0,i-39);g=np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
            if len(g):lo+=g[-1]+1
            z=[]
            for j,lag in enumerate(LAGS):
                sl=motion[j][lo:i-lag+1]
                q=np.nanquantile(sl,[.15,.5,.85],axis=0)
                z.extend(np.c_[q[1],q[2]-q[0]].ravel())
            if np.isfinite(target[i,-2:]).all():
                v=target[i,-2:]
            else:
                bracket=np.searchsorted(anchors,i)
                a,b=anchors[bracket-1:bracket+1]
                assert 0<(ts[b]-ts[a])/1e6<=1.05
                # Hermite derivative gives displacement over the next 25ms without any future test RF.
                dt=(ts[b]-ts[a])/1e6
                u=(t-ts[a]-5000)/(ts[b]-ts[a]);u2=min(1.,u+0.025/dt)
                def H(x):
                    return ((2*x**3-3*x*x+1)*target[a,:2]+(x**3-2*x*x+x)*dt*target[a,2:4]
                            +(-2*x**3+3*x*x)*target[b,:2]+(x**3-x*x)*dt*target[b,2:4])
                v=(H(u2)-H(u))/((u2-u)*dt)
            items[t]=z,v
    return np.stack([items[t][0] for t in data["t"]]),np.stack([items[t][1] for t in data["t"]])


def run(chrono,sim,choice=None):
    tag="chronology" if chrono else "spatial"
    data,pair,sub,curve,audit=assemble(chrono)
    keep=(pair<0)|(sub%8==0)
    data={k:v[keep] for k,v in data.items()};pair=pair[keep]
    tr,va,te=[np.flatnonzero(data["role"]==k) for k in ("train","validation","test")]
    orig=tr[pair[tr]<0]
    z,v=dense_flow(chrono,data);z=normalize(z,orig);t=data["t"];xy=data["xy"].numpy()
    # Get full cross-fitted RF XY from a graph fit using measured labels only.
    from host_mixture import frozen_features
    blocks=frozen_features(data)
    captures=np.full(len(t),-1)
    for j,path in enumerate(json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]):
        with np.load(path) as f:
            st=f["elapsed_us"];captures[(t>=st.min())&(t<=st.max())]=j
    pos=np.empty((len(t),2))
    for cap in np.unique(captures[tr]):
        xt=orig[captures[orig]!=cap];qi=tr[captures[tr]==cap]
        xs=[]
        for w,b in zip((.15,.3,.15,.3,.1),blocks):
            lim=np.percentile(b[xt],[10,50,90],axis=0)
            xs.append(np.clip((b-lim[1])/np.maximum((lim[2]-lim[0])/2.56,.07),-5,5)*np.sqrt(w/b.shape[1]))
        x=np.concatenate(xs,axis=1);trend=xy[xt].mean(0)
        kernel=lambda a,b:np.exp(-cdist(x[a],x[b],"sqeuclidean")/(2*1.4**2))
        pos[qi]=kernel(qi,xt)@solve(kernel(xt,xt)+.07*np.eye(len(xt)),xy[xt]-trend,assume_a="pos")+trend
    with np.load(ORD/f"{tag}.npz") as f:
        pos[te]=f["pred"]
        if len(va):pos[va]=f["val_pred"]
    with np.load(BASE/f"{tag}-predictions.npz") as f:
        base=f["velocity"];baseval=f["val_velocity"]
        np.testing.assert_array_equal(f["epochs"],t[te])
    with torch.no_grad():
        prime=sim(torch.tensor(z,dtype=torch.float32),torch.tensor(pos,dtype=torch.float32)).numpy()
    d=cdist(z,z[tr],"sqeuclidean")/z.shape[1];pd=cdist(pos,pos[tr],"sqeuclidean")
    pred={}
    for bw in (5.,12.,32.):
        for frac in (0,.4):
            g=np.exp(-d/(2*1.4**2))*(.15+.85*np.exp(-pd/(2*bw*bw)))
            y=v[tr]-frac*prime[tr]
            wt=np.where(pair[tr]<0,1.,.35/4)
            co=solve(g[tr]+np.diag(.16/wt),y-y.mean(0),assume_a="pos")
            pred[bw,frac]=g@co+y.mean(0)+frac*prime
    if not chrono:
        opts=[dict(bw=k[0],sim_fraction=k[1],fraction=alpha,validation=scores(alpha*p[va]+(1-alpha)*baseval,v[va])) for k,p in pred.items() for alpha in (0,.3,.7,1)]
        best=min(opts,key=lambda r:r["validation"]["vector_rmse"]);pure=min((r for r in opts if r["fraction"]==1),key=lambda r:r["validation"]["vector_rmse"])
        choice=dict(selected=best,standalone=pure)
        (OUT/"dense-selection.json").write_text(json.dumps(choice,indent=2))
    b=choice["selected"];p=choice["standalone"]
    vhat=(1-b["fraction"])*base+b["fraction"]*pred[b["bw"],b["sim_fraction"]][te]
    sv=pred[p["bw"],p["sim_fraction"]][te]
    result=dict(velocity_selected=scores(vhat,v[te]),pure=scores(sv,v[te]),unconditioned=scores(base,v[te]),
        original_labels=len(orig),supplemental=len(tr)-len(orig),training_intervals=len(np.unique(pair[tr][pair[tr]>=0])),RF_overlap=audit["shared_RF_frames"])
    (OUT/f"dense-{tag}-metrics.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(OUT/f"dense-{tag}-predictions.npz",epochs=t[te],velocity=vhat,pure=sv,truth_velocity=v[te],estimated_25ms_displacement=.025*vhat)
    print(tag,choice,result,flush=True)
    return choice


if __name__=="__main__":
    torch.set_num_threads(2);sim=pretrain(pairwise=True)
    c=run(False,sim);run(True,sim,c)
