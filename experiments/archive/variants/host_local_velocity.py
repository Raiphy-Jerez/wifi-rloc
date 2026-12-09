"""Estimate site-conditioned walking velocity from differential hopping Wi-Fi CSI."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from host_overlap_flow import load as field_flow,LAGS,K
from host_mixture import frozen_features
from host_sim_metric import ROOT,FIELD,prepared,geometry
from host_ordinal import report

OUT=FIELD/"host-local-velocity"
BASE=FIELD/"host-overlap-flow"
ORD=FIELD/"host-ordinal"


def simulated(pairwise=False):
    files=json.loads((ROOT/"synthetic-splits.json").read_text())["splits"]["train"]
    features=[];locations=[];velocity=[]
    for path in files:
        with np.load(path) as d:
            raw=d["raw"][:,:4,128:256];h=raw[...,1::2].astype('f')+1j*raw[...,::2]
            seen=d["mask"][:,:4];ch=d["channel"];rssi=np.rint(d["meta"][:,:4,0]*100)
            target=d["target"];site=geometry(d)
            assert (d["truth_source"]=="SIMULATED").all()
        order=site[:,1].argsort();order=np.r_[order[:2][site[order[:2],0].argsort()],order[2:][site[order[2:],0].argsort()]]
        h=h[:,order];seen=seen[:,order];rssi=rssi[:,order]
        block=[]
        for lag in LAGS:
            cur=np.intersect1d(K,K-16*lag)
            new=h[lag:,:,cur%64];old=h[:-lag,:,(cur+lag*16)%64]
            n=np.maximum(abs(new),1);o=np.maximum(abs(old),1);d0=20*np.log10(n/o)
            cross=new*old.conj()/(n*o)
            adj=np.diff(cur)==1
            tilt=np.angle((cross[...,1:]*cross[...,:-1].conj())[...,adj].sum(-1))
            cross*=np.exp(-1j*(cur-cur.mean())*tilt[...,None]);cross*=np.exp(-1j*np.angle(cross.sum(-1))[...,None])
            level=np.median(d0,axis=-1); dm=d0-level[...,None]
            g=10*np.diff(np.log10(n)+np.log10(o),axis=-1)[...,adj]
            mid=((dm[...,1:]+dm[...,:-1])/2)[...,adj]
            proj=-(g*mid).mean(-1)/(.05+(g*g).mean(-1))
            dr=rssi[lag:]-rssi[:-lag]
            vals=np.stack([level,np.median(abs(dm),axis=-1),np.sqrt((dm*dm).mean(-1)),1-abs(cross.mean(-1)),
                abs(np.angle(cross)).mean(-1),proj,abs(proj),dr,abs(dr)],axis=-1)
            eligible=seen[lag:]&seen[:-lag]&((ch[lag:]-ch[:-lag])==lag)[:,None]
            vals=np.where(eligible[...,None],vals,np.nan)
            block.append(vals)
        for i in range(39,len(target),12):
            vec=[]
            for j,lag in enumerate(LAGS):
                v=block[j][i-39:i-lag+1]
                q=np.nanquantile(v,[.15,.5,.85],axis=0)
                vec.extend(np.concatenate((q[1],q[2]-q[0]),axis=-1).ravel())
            features.append(vec);locations.append(target[i,:2]);velocity.append((target[i,:2]-target[i-1,:2])*40 if pairwise else target[i,2:4])
    return np.array(features),np.array(locations),np.array(velocity)


def normalize(x,train):
    q=np.nanquantile(x[train],[.1,.5,.9],axis=0)
    return np.clip((np.where(np.isfinite(x),x,q[1])-q[1])/np.maximum((q[2]-q[0])/2.56,.025),-5,5)


class VectorField(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.flow=nn.Sequential(nn.Linear(n,40),nn.LayerNorm(40),nn.SiLU(),nn.Linear(40,20),nn.SiLU())
        self.position=nn.Sequential(nn.Linear(2,20),nn.Tanh())
        self.vector=nn.Sequential(nn.Linear(42,24),nn.SiLU(),nn.Linear(24,2))
    def forward(self,x,p):
        z=self.flow(x);h=self.position((p-10)/7)
        return self.vector(torch.cat((z,z*h,(p-10)/7),-1))


def pretrain(pairwise=False):
    torch.manual_seed(934);rng=np.random.default_rng(411)
    x,xy,v=simulated(pairwise);x=torch.tensor(normalize(x,np.arange(len(x))),dtype=torch.float32)
    xy=torch.tensor(xy,dtype=torch.float32);v=torch.tensor(v,dtype=torch.float32)
    net=VectorField(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    for _ in range(24):
        for ids in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/96))):
            coarse=xy[ids]+torch.randn(len(ids),2)*3.
            loss=nn.functional.smooth_l1_loss(net(x[ids],coarse),v[ids],beta=.5)
            opt.zero_grad();loss.backward();opt.step()
    torch.save(net.state_dict(),OUT/("sim-pair-displacement.pt" if pairwise else "sim-motion.pt"))
    return net


def coarse_positions(ds,t,role):
    # Nested cross-fitting. No field holdout label or packet enters this coarse map.
    use=~ds["pseudo"];raw=[b[use] for b in frozen_features(ds)];xy=ds["xy"][use].numpy()
    paths=json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]
    folds=np.full(len(t),-1)
    for i,path in enumerate(paths):
        with np.load(path) as d:
            ts=d["elapsed_us"];folds[(t>=ts.min())&(t<=ts.max())]=i
    tr=np.flatnonzero(role=="train");out=np.empty((len(t),2))
    for group in [*np.unique(folds[tr]),-99]:
        ref=tr if group==-99 else tr[folds[tr]!=group]
        query=np.flatnonzero(role!="train") if group==-99 else tr[folds[tr]==group]
        z=[]
        for w,arr in zip((.15,.3,.15,.3,.1),raw):
            q=np.percentile(arr[ref],[10,50,90],axis=0)
            z.append(np.clip((arr-q[1])/np.maximum((q[2]-q[0])/2.56,.07),-5,5)*np.sqrt(w/arr.shape[1]))
        z=np.concatenate(z,axis=-1)
        kernel=lambda a,b:np.exp(-cdist(z[a],z[b],"sqeuclidean")/(2*1.4**2))
        trend=xy[ref].mean(0)
        weight=solve(kernel(ref,ref)+.07*np.eye(len(ref)),xy[ref]-trend,assume_a="pos")
        out[query]=kernel(query,ref)@weight+trend
    return out


def scores(p,truth):
    return dict(vector_rmse=float(np.mean(np.sum((p-truth)**2,axis=1))**.5),
                speed_rmse=float(np.mean((np.linalg.norm(p,axis=1)-np.linalg.norm(truth,axis=1))**2)**.5),
                axis_mae=np.abs(p-truth).mean(0).tolist(),bias=(p-truth).mean(0).tolist())


def run(tag,sim,cfg=None):
    chrono=tag=="chronology";ds=prepared(chrono)
    t,role,y,x,vel,audit=field_flow(chrono)
    tr,va,te=[np.flatnonzero(role==r) for r in ("train","validation","test")]
    pos=coarse_positions(ds,t,role)
    x=normalize(x,tr)
    assert abs(t[tr,None]-t[te]).min()>=1e6
    diag=dict(train_oof_coarse_median=float(np.median(np.linalg.norm(pos[tr]-y[tr],axis=-1))),
              test_independent_inputs=True,RF_overlap=audit,simulation_velocity_training_seed=934)
    with np.load(ORD/f"{tag}.npz") as a:
        ord_test=a["pred"];np.testing.assert_array_equal(t[te],a["epochs"])
        if not chrono:
            ord_val=a["val_pred"];np.testing.assert_array_equal(t[va],a["val_epochs"])
    # Use OOF coarse coordinates on training rows and true OOS ordinal estimates for inputs at evaluation.
    eval_position=pos.copy();eval_position[te]=ord_test
    if not chrono:eval_position[va]=ord_val
    with np.load(BASE/f"{tag}-predictions.npz") as prior:
        baseline_velocity=prior["velocity"];baseline_v=prior["val_velocity"]
    with torch.no_grad():
        vv=sim(torch.tensor(x,dtype=torch.float32),torch.tensor(eval_position,dtype=torch.float32)).numpy()
    dx=cdist(x,x[tr],"sqeuclidean")/x.shape[1]
    dp=cdist(eval_position,eval_position[tr],"sqeuclidean")
    tree={}
    for bw in (4.,8.,15.):
        for fw in (.85,1.6):
            k=np.exp(-dx/(2*fw**2))
            # Site-conditioned product kernel on flow and independently estimated site position.
            k*=.15+.85*np.exp(-dp/(2*bw**2))
            for smix in (0.,.5):
                residual=vel[tr]-smix*vv[tr]
                trend=residual.mean(0)
                weight=solve(k[tr]+.15*np.eye(len(tr)),residual-trend,assume_a="pos")
                tree[bw,fw,smix]=k@weight+trend+smix*vv
    if not chrono:
        choices=[]
        for key,p in tree.items():
            for alpha in (0.,.3,.65,1.):
                pred=(1-alpha)*baseline_v+alpha*p[va]
                choices.append(dict(params=list(key),fraction=alpha,error=scores(pred,vel[va])))
        best=min(choices,key=lambda c:c["error"]["vector_rmse"])
        pure=min((c for c in choices if c["fraction"]==1),key=lambda c:c["error"]["vector_rmse"])
        if best["fraction"]==0:best=dict(pure,fraction=0,error=best["error"])
        cv=tree[tuple(best["params"])][va]*best["fraction"]+baseline_v*(1-best["fraction"])
        latency=[dict(seconds=float(s),validation=report(ord_val+s*cv,y[va])) for s in (0.,.125,.25,.5)]
        shift=min(latency,key=lambda r:r["validation"]["median_tail_score"])["seconds"]
        cfg=dict(selected=best,pure=pure,latency_s=shift,velocity_candidates=choices,validation_position=latency)
        (OUT/"selection.json").write_text(json.dumps(cfg,indent=2))
    best=cfg["selected"];pure=tree[tuple(cfg["pure"]["params"])]
    fitted=tree[tuple(best["params"])]
    pred=best["fraction"]*fitted[te]+(1-best["fraction"])*baseline_velocity
    final_xy=ord_test+cfg["latency_s"]*pred
    metric=dict(velocity_selected=scores(pred,vel[te]),unconditioned=scores(baseline_velocity,vel[te]),
                velocity_pure=scores(pure[te],vel[te]),zero=scores(0*pred,vel[te]),position=report(final_xy,y[te]),audit=diag)
    extra={}
    if not chrono:extra.update(val_epochs=t[va],val_pred=ord_val+cfg["latency_s"]*cv,val_truth=y[va],val_velocity=cv,val_truth_velocity=vel[va])
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=t[te],pred=final_xy,truth=y[te],velocity=pred,truth_velocity=vel[te],
                        conditional_velocity=pure[te],estimated_25ms_displacement=pred*.025,**extra)
    (OUT/f"{tag}-metrics.json").write_text(json.dumps(metric,indent=2))
    print(tag,best,metric,flush=True)
    return cfg


if __name__=="__main__":
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    m=pretrain();cfg=run("spatial",m);run("chronology",m,cfg)
