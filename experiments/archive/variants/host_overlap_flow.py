"""Estimate motion cues from physical subcarriers shared by consecutive hopping frames."""
import json
from collections import Counter
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
import torch

from host_spectral import K,FRAME,load_registry
from host_sim_metric import FIELD,prepared,geometry
from host_ordinal import OUT as ORD,report
from host_mixture import frozen_features

OUT=FIELD/"host-overlap-flow"
LAGS=(1,2)
EPS=1e-8


def load(chrono,dense=False):
    ds=prepared(chrono)
    measured=~ds["pseudo"];ts_out=ds["t"][measured];roles=ds["role"][measured]
    tr=np.flatnonzero(roles=="train");lookup={int(t):r for t,r in zip(ts_out,roles)}
    survey=json.loads((FIELD/"survey-holds.json").read_text())
    surveyed=set()
    for hold in survey["holds"]:
        for _,lo,hi in hold["elapsed_spans_us"]:
            left,right = map(int, (lo,hi))
            surveyed.update(ts_out[(roles=="train")&(ts_out>=left)&(ts_out<right)])
    runs=[]; used={}; stat={}
    for _,path in load_registry(chrono)[1]:
        with np.load(path) as d:
            ts=d["elapsed_us"];site=geometry(d);yo=site[:,1].argsort()
            order=np.r_[yo[:2][np.argsort(site[yo[:2],0])],yo[2:][np.argsort(site[yo[2:],0])]]
            raw=d["raw"][:,order,128:256]; h=raw[...,1::2].astype("f")+1j*raw[...,::2]
            v=d["mask"][:,order];ch=d["channel"];rssi=np.rint(d["meta"][:,order,0]*100);truth=d["target"]
        entries=[]; stationary=set()
        for i,t in enumerate(ts):
            if t not in lookup:continue
            lo=max(0,i-39); gaps=np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
            if len(gaps):lo+=gaps[-1]+1
            entries.append((lo,i,t));used.setdefault(lookup[t],set()).update(ts[lo:i+1])
            if t in surveyed:stationary.update(range(lo+2,i+1))
        mask_station=np.array(sorted(stationary),int)
        pairs={}
        for lag in LAGS:
            # Current channel is higher by lag*5 MHz; new index k corresponds
            # to preceding k + lag*16. Keep only actually occupied bins at both ends.
            cur=np.intersect1d(K,K-lag*16)
            Hnew=h[lag:,:,cur%64];Hold=h[:-lag,:,(cur+lag*16)%64]
            norm_new=np.maximum(abs(Hnew),1);norm_old=np.maximum(abs(Hold),1)
            delta=20*np.log10(norm_new/norm_old)
            cross=Hnew*Hold.conj()/np.maximum(norm_new*norm_old,1.)
            adj=np.diff(cur)==1
            angle=np.angle((cross[...,1:]*cross[...,:-1].conj())[...,adj].sum(-1))
            cross*=np.exp(-1j*(cur-cur.mean())*angle[...,None])
            cross*=np.exp(-1j*np.angle(cross.sum(-1))[...,None])
            active=v[lag:]&v[:-lag]&((ch[lag:]-ch[:-lag])==lag)[:,None]&((ts[lag:]-ts[:-lag])==lag*FRAME)[:,None]
            a_db=20*np.log10(norm_new);b_db=20*np.log10(norm_old)
            step=rssi[lag:]-rssi[:-lag]
            pairs[lag]=(delta,cross,active,a_db,b_db,step,cur)
            for a in range(4):
                for c in range(1,12-lag):
                    idx=mask_station-lag
                    idx=idx[(ch[mask_station-lag]==c)&active[idx,a]]
                    if len(idx):stat.setdefault((lag,a,c),[]).append((delta[idx,a],cross[idx,a]))
        runs.append((ts,ch,entries,pairs,truth))
    for k in used:
        for b in used:
            if k!=b:assert used[k].isdisjoint(used[b])
    offsets={}
    for k,arr in stat.items():
        d=np.median(np.concatenate([v[0] for v in arr]),axis=0)
        p=np.concatenate([v[1] for v in arr]).sum(0);p/=np.maximum(abs(p),EPS)
        offsets[k]=(d,p)
    registered={}; audit_pairs={}; dense_rows={}
    for ts,ch,entries,pairs,truth in runs:
        complete={}
        for lag,(d,p,valid,db1,db0,delta_rssi,cur) in pairs.items():
            result=np.full((len(ts),4,9),np.nan)
            for c in range(1,12-lag):
                for a in range(4):
                    take=np.flatnonzero((ch[:-lag]==c)&valid[:,a]);base,pc=offsets.get((lag,a,c),(np.zeros(len(cur)),np.ones(len(cur))))
                    if not len(take):continue
                    dc=d[take,a]-base;lev=np.median(dc,axis=1)
                    dm=dc-lev[:,None];cp=p[take,a]*pc.conj()
                    mean_shift=delta_rssi[take,a]
                    # Estimate movement of dips along frequency, using the signed normalized inner product
                    # of temporal change with the local frequency gradient. Not a direct geometric velocity.
                    g=(np.diff(db1[take,a],axis=-1)+np.diff(db0[take,a],axis=-1))*.5
                    contiguous=np.diff(cur)==1
                    g=g[:,contiguous];mid=(dm[:,1:]+dm[:,:-1])[:,contiguous]*.5
                    projection=-(g*mid).mean(1)/(.05+np.mean(g*g,axis=1))
                    features=np.stack((lev,np.median(abs(dm),axis=1),np.sqrt(np.mean(dm**2,axis=1)),
                        1-abs(cp.mean(1)),abs(np.angle(cp)).mean(1),projection,np.abs(projection),
                        mean_shift,np.abs(mean_shift)),axis=1)
                    result[take+lag,a]=features
            complete[lag]=result
            audit_pairs[lag]=(len(cur),int(np.isfinite(result[...,0]).sum())+audit_pairs.get(lag,(0,0))[1])
        requests=[(lo,i,t,True,None) for lo,i,t in entries]
        if dense:
            for role in ("validation","test"):
                idx=np.flatnonzero(np.isin(ts,list(used.get(role,set()))))
                for run in np.split(idx,np.flatnonzero(np.diff(ts[idx])!=FRAME)+1):
                    if len(run)<16:continue
                    for i in run[15:]:
                        if (ts[i]//FRAME)%8!=7:continue
                        lo=max(run[0],i-39)
                        if not all(np.any(np.isfinite(complete[1][lo+1:i+1,a,0])) for a in range(4)):continue
                        requests.append((lo,i,ts[i],False,role))
        for lo,i,t,is_registered,role in requests:
            row=[]
            for lag in LAGS:
                for a in range(4):
                    ok=complete[lag][lo+lag:i+1,a]
                    obs=ok[np.isfinite(ok).all(1)]
                    if len(obs):
                        q=np.quantile(obs,[.15,.5,.85],axis=0)
                        f=np.r_[q[1],q[2]-q[0]]
                    else:f=np.full(18,np.nan)
                    row.extend(f)
            if is_registered:registered[t]=(row,truth[i,2:4])
            else:
                assert all(stamp in used[role] for stamp in ts[lo:i+1])
                dense_rows[t]=(role,ts[lo],row)
    audit=dict(static_train_epochs=len(surveyed),calibration_anchor_channel_lag_tuples=len(offsets),
               per_lag_shared_subcarriers_and_packets=audit_pairs,shared_cross_role_frames=0)
    z=np.stack([registered[t][0] for t in ts_out]); yvel=np.stack([registered[t][1] for t in ts_out])
    assert np.isfinite(yvel).all()
    outputs=ts_out,roles,ds["xy"][measured].numpy(),z,yvel,audit
    if not dense:return outputs
    times=sorted(dense_rows)
    extra=dict(epochs=np.asarray(times),roles=np.asarray([dense_rows[t][0] for t in times]),
               start=np.asarray([dense_rows[t][1] for t in times]),features=np.stack([dense_rows[t][2] for t in times]))
    return (*outputs,extra)


def run(tag):
    chrono=tag=="chronology";ts,roles,y,z,vel,audit,dense=load(chrono,dense=True)
    tr,val,test=[np.flatnonzero(roles==r) for r in ("train","validation","test")]
    with np.load(ORD/f"{tag}.npz") as d:ref=dict(d)
    np.testing.assert_array_equal(ref["epochs"],ts[test])
    np.testing.assert_allclose(ref["truth"],y[test])
    if not chrono:
        np.testing.assert_array_equal(ref["val_epochs"],ts[val])
        np.testing.assert_allclose(ref["val_truth"],y[val])
    lim=np.nanquantile(z[tr],[.1,.5,.9],axis=0)
    src=np.clip((np.where(np.isfinite(z),z,lim[1])-lim[1])/np.maximum((lim[2]-lim[0])/2.56,.025),-5,5)
    dist=cdist(src,src[tr],"sqeuclidean")/src.shape[1]
    cell=np.floor(y[tr]/2);count=Counter(map(tuple,cell));rw=np.sqrt([count[tuple(c)] for c in cell])
    speed=np.linalg.norm(vel,axis=1)
    train_speed_rho=[spearmanr(src[tr,j],speed[tr]).statistic if np.ptp(src[tr,j])>0 else 0 for j in range(src.shape[1])]
    audit["max_abs_training_speed_rho_across_all_features"]=float(max(abs(np.array(train_speed_rho))))
    audit["median_abs_training_speed_rho_across_all_features"]=float(np.median(abs(np.array(train_speed_rho))))
    families={}
    for width in (.75,1.4,2.25):
        k=np.exp(-dist/(2*width**2))
        for penalty in (.025,.12):
            target=np.c_[y[tr],vel[tr],speed[tr]]
            mu=target.mean(0);w=solve(k[tr]+np.diag(penalty*rw),target-mu,assume_a="pos")
            pred=k@w+mu
            families[width,penalty]=pred
    if not chrono:
        candidates=[];vout={}
        for (width,penalty),p in families.items():
            for weight in (0.,.1,.3,1.):
                pred=(1-weight)*ref["val_pred"]+weight*p[val,:2]
                m=report(pred,y[val])
                entry=dict(width=width,penalty=penalty,weight=weight,score=m)
                candidates.append(entry);vout[width,penalty,weight]=pred
        best=min(candidates,key=lambda c:c["score"]["median_tail_score"])
        active=min((c for c in candidates if c["weight"]>0),key=lambda c:c["score"]["median_tail_score"])
        velcfg=min(families,key=lambda spec:np.mean((families[spec][val,2:4]-vel[val])**2))
        speedcfg=min(families,key=lambda spec:np.mean((families[spec][val,4]-speed[val])**2))
        (OUT/"selection.json").write_text(json.dumps(dict(best=best,active=active,velocity=velcfg,speed=speedcfg,choices=candidates),indent=2))
        vp=vout[best["width"],best["penalty"],best["weight"]]
    else:
        cfg=json.loads((OUT/"selection.json").read_text());best,active,velcfg,speedcfg=cfg["best"],cfg["active"],cfg["velocity"],cfg["speed"];vp=np.zeros((0,2))
    base=ref["pred"]
    def loc(c):
        return (1-c["weight"])*base+c["weight"]*families[c["width"],c["penalty"]][test,:2]
    velp=families[tuple(velcfg)][test,2:4];speedp=families[tuple(speedcfg)][test,4].clip(min=0)
    foo=lambda p:float(np.sqrt(np.mean(np.sum((p-vel[test])**2,axis=1))))
    metric=dict(position={k:report(v,y[test]) for k,v in (("baseline",base),("selected",loc(best)),("best_active",loc(active)))},
                velocity_vector_rmse_mps=foo(velp),zero_vector_rmse_mps=foo(np.zeros_like(velp)),
                speed_rmse_mps=float(np.sqrt(np.mean((speedp-speed[test])**2))),
                training_mean_speed_rmse_mps=float(np.sqrt(np.mean((speed[tr].mean()-speed[test])**2))),audit=audit)
    metric["training_mean_vector_rmse_mps"]=foo(np.broadcast_to(vel[tr].mean(0),velp.shape))
    walking_train=speed[tr]>.35
    metric["training_walking_mean_speed_mps"]=float(speed[tr][walking_train].mean())
    metric["training_walking_constant_speed_rmse_mps"]=float(np.mean((speed[tr][walking_train].mean()-speed[test])**2)**.5)
    # Produce motion controls for sparse tracking trials on 5 Hz query epochs.
    # Each control reads a causal sub-window of the role's permitted RF frames.
    dz=dense.pop("features")
    dsrc=np.clip((np.where(np.isfinite(dz),dz,lim[1])-lim[1])/np.maximum((lim[2]-lim[0])/2.56,.025),-5,5)
    dtest=cdist(dsrc,src[tr],"sqeuclidean")/src.shape[1]
    def dense_head(config,target):
        width,penalty=config
        mu=target[tr].mean(axis=0)
        kernel=np.exp(-dist[tr]/(2*width**2))
        weights=solve(kernel+np.diag(penalty*rw),target[tr]-mu,assume_a="pos")
        return np.exp(-dtest/(2*width**2))@weights+mu
    dp=dense_head(velcfg,vel);dspeed=dense_head(speedcfg,speed).clip(min=0)
    np.savez_compressed(OUT/f"{tag}-5hz.npz",**dense,velocity=dp,speed=dspeed)
    audit["dense_role_rows"]=dict(Counter(dense["roles"]))
    metric["motion_control"]={}
    controls={}
    source=prepared(chrono);measured=~source['pseudo']
    np.testing.assert_array_equal(source['t'][measured],ts)
    static=np.column_stack([b[measured] for b in frozen_features(source)])
    sq=np.percentile(static[tr],[10,50,90],axis=0)
    static=np.clip((static-sq[1])/np.maximum((sq[2]-sq[0])/2.563,.05),-5,5)
    comparison_inputs={"static_rf_window":static}
    for name,fields in {"rssi_change":[7,8], "overlap_csi_only":list(range(7)),
                        "phase_coherence":[3,4], "all":list(range(9))}.items():
        comparison_inputs[name]=src[:,np.isin(np.arange(src.shape[1])%9,fields)]
    for comparison,subset in comparison_inputs.items():
        d=cdist(subset,subset[tr],"sqeuclidean")/subset.shape[1]
        target=np.c_[vel[tr],speed[tr]];mu=target.mean(0)
        models={}
        for width,penalty in families:
            kernel=np.exp(-d/(2*width**2))
            models[width,penalty]=kernel@solve(kernel[tr]+np.diag(penalty*rw),target-mu,assume_a="pos")+mu
        if not chrono:
            vcfg=min(models,key=lambda spec:np.mean((models[spec][val,:2]-vel[val])**2))
            scfg=min(models,key=lambda spec:np.mean((models[spec][val,2]-speed[val])**2))
            controls[comparison]=[vcfg,scfg]
        else:
            vcfg,scfg=json.loads((OUT/"motion-selection.json").read_text())[comparison]
        v=models[tuple(vcfg)][test,:2];s=models[tuple(scfg)][test,2].clip(min=0)
        moving=speed[test]>.35
        metric["motion_control"][comparison]=dict(vector_rmse=foo(v),speed_rmse=float(np.mean((s-speed[test])**2)**.5),
            speed_rho=float(spearmanr(s,speed[test]).statistic),
            moving_epochs=int(moving.sum()),walking_speed_rmse=float(np.mean((s[moving]-speed[test][moving])**2)**.5),
            walking_speed_rho=float(spearmanr(s[moving],speed[test][moving]).statistic))
    if not chrono:
        (OUT/"motion-selection.json").write_text(json.dumps(controls,indent=2))
    (OUT/f"{tag}-results.json").write_text(json.dumps(metric,indent=2))
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=ts[test],truth=y[test],pred=loc(best),active=loc(active),velocity=velp,speed=speedp,
                        val_epochs=ts[val],val_truth=y[val],val_pred=vp,truth_velocity=vel[test],val_truth_velocity=vel[val],
                        val_velocity=families[tuple(velcfg)][val,2:4],val_speed=families[tuple(speedcfg)][val,4].clip(min=0))
    print(tag,best["weight"],metric,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    run("spatial");run("chronology")
