"""Fuse split-isolated ordinal RF positions and overlap-subcarrier RF velocity causally."""
import json
from collections import Counter
import numpy as np
import torch
from scipy.optimize import minimize
from host_ordinal import Compare, OUT as ORD, SEEDS, report
from host_ordinal_replay import Models
from host_sim_metric import FIELD, Encoder, geometry, prepared, packet_features
from host_spectral import load_registry, FRAME

OUT=FIELD/"host-flow-track"
FLOW=FIELD/"host-overlap-flow"


def arrays(path):
    with np.load(path) as data:
        return dict(data)


def models(chrono):
    d=prepared(chrono);train=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
    site=d["site"][train[0]].numpy()
    model=Models(site)
    encoded=np.concatenate([model.features(d["windows"][p].numpy()) for p in np.array_split(train,max(1,len(train)//64))])
    q=np.percentile(encoded,[10,50,90],axis=0);scale=np.maximum((q[2]-q[0])/2.56,.05)
    y=d["xy"][train].numpy();cells=np.floor(y/2);counts=Counter(map(tuple,cells))
    w=np.array([1/counts[tuple(c)] for c in cells]);w/=w.sum()
    model.set_library(dict(xy=y,center=q[1],scale=scale,normalized_support=np.clip((encoded-q[1])/scale,-5,5).astype('f'),cell_weight=w))
    if chrono:
        model.comparators.clear()
        for seed in SEEDS:
            net=Compare(len(scale)).eval()
            net.load_state_dict(torch.load(ORD/f"chronology-{seed}-{model.cfg['step']}.pt",weights_only=True))
            with torch.no_grad():refs=net.single(torch.from_numpy(model.lib["normalized_support"]))
            model.comparators.append((net,refs))
        model.prior.clear()
        choice=json.loads((FIELD/"host-domain/selection.json").read_text())["selected"]
        folder=FIELD/"host-domain"/choice if choice!="zero" else FIELD/"host-sim-metric-extended"
        for seed in (31,73):
            enc=Encoder().eval();enc.load_state_dict(torch.load(folder/f"chrono-{seed}-model.pt",weights_only=True))
            store=arrays(folder/f"chrono-{seed}-readout.npz") if json.loads((folder/f"chrono-{seed}-selection.json").read_text())["method"]=="readout" else None
            model.prior.append((enc,store))
    return model


def observations(tag):
    chrono=tag=="chronology"
    velocity=arrays(FLOW/(tag+"-5hz.npz"));reg=arrays(FLOW/(tag+"-predictions.npz"));ordinal=arrays(ORD/(tag+".npz"))
    model=models(chrono)
    held={}
    for role,prefix in (("validation","val_"),("test","")):
        if chrono and prefix:continue
        for t,v,p,y in zip(reg[prefix+"epochs"],reg[prefix+"velocity"],ordinal[prefix+"pred"],ordinal[prefix+"truth"]):
            held[int(t)]=(role,v,p,y)
    requested={int(t):(int(a),role,v) for t,a,role,v in zip(velocity["epochs"],velocity["start"],velocity["roles"],velocity["velocity"])}
    result={}
    for _,path in load_registry(chrono)[1]:
        with np.load(path) as d:
            ts=d["elapsed_us"]; f,m=packet_features(d);site=geometry(d)
            byy=site[:,1].argsort();order=np.r_[byy[:2][np.argsort(site[byy[:2],0])],byy[2:][np.argsort(site[byy[2:],0])]]
        wanted={int(t):i for i,t in enumerate(ts) if t in requested or t in held}
        # Registered endpoints each own no more than one second, including their current frame.
        allowed={}
        for t,i in wanted.items():
            if t not in held:continue
            lo=max(0,i-39);breaks=np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
            if len(breaks):lo+=breaks[-1]+1
            role=held[t][0]
            for stamp in ts[lo:i+1]:
                assert allowed.get(stamp,role)==role
                allowed[stamp]=role
        windows=[];indices=[];meta=[]
        for t,i in wanted.items():
            if t in requested:
                start,role,v=requested[t];lo=np.searchsorted(ts,start);assert ts[lo]==start
            else:
                lo=max(0,i-39);role,v,_,_=held[t]
                while lo<i and allowed.get(ts[lo])!=role:lo+=1
            assert all(allowed.get(stamp)==role for stamp in ts[lo:i+1]) and np.all(np.diff(ts[lo:i+1])==FRAME)
            n=i-lo+1
            assert 16<=n<=40
            if not m[i-15:i+1].any(0).all():
                assert t not in held
                continue
            assert t not in result
            w=np.zeros((40,4,f.shape[-1]),'f');w[-n:]=f[lo:i+1,order]
            windows.append(w);indices.append(t)
            meta.append((role,n,(w[:,:,-1]>0).sum()/160.,v,start if t in requested else ts[lo]))
        for start_i in range(0,len(windows),24):
            pred,_=model.predict(windows[start_i:start_i+24])
            for j,p in enumerate(pred,start_i):
                t=indices[j];role,n,q,v,start=meta[j]
                if t in held:
                    assert held[t][0]==role
                    # Includes an independent check against the published original input model.
                    np.testing.assert_allclose(p,held[t][2],rtol=0,atol=2e-4)
                    p=held[t][2]
                result[t]=(role,n,q,v,start,p)
    assert set(held)<=set(result)
    t=np.array(sorted(result));role,n,q,v,lo,p=zip(*(result[s] for s in t))
    return dict(epochs=t,roles=np.asarray(role),nframe=np.asarray(n),packet_fraction=np.asarray(q),
                velocity=np.stack(v),raw_start=np.array(lo),position=np.stack(p),is_fix=np.isin(t,list(held)))


def calibrate():
    d=arrays(FLOW/"spatial-predictions.npz");o=arrays(ORD/"spatial.npz")
    x=o["val_pred"]-o["val_truth"];v=d["val_velocity"]-d["val_truth_velocity"]
    # Estimate second moments (include persistent bias) on the declared calibration partition.
    # Conservative scalar marginalization handles both coordinates symmetrically.
    return dict(position_m2=float(np.mean(x*x)),velocity_m2ps2=float(np.mean(v*v)),
                x_velocity_cross_m2ps=float(np.mean(x*v)))


def integrate_vel(t,v):
    # Positions and controls available through this query time can jointly estimate the past interval.
    # Trapezoid integration uses no samples after the requested output epoch.
    return np.vstack([np.zeros(2),np.cumsum(.5*(v[1:]+v[:-1])*np.diff(t)[:,None],axis=0)])


def causal(d,role,cfg,cal,control=True):
    arr=np.flatnonzero(d["roles"]==role);t=d["epochs"][arr];x=d["position"][arr];v=d["velocity"][arr].copy()
    if not control:v*=0
    idx=np.flatnonzero(d["is_fix"][arr]);fixes=t[idx]
    predicted=[];spread=[];nused=[]
    for k,i in enumerate(idx):
        # A radio pause, a role change, or an unscored second ends the run. The earliest
        # useful truncated short position/velocity in a cold start is >=375 ms after its first raw frame.
        j=k
        while j>0 and fixes[j]-fixes[j-1]==1_000_000:j-=1
        begin=np.searchsorted(t,max(fixes[j]-975000,t[i]-int(cfg["horizon_s"]*1e6)))
        gaps=np.flatnonzero(np.diff(t[begin:i+1])>210000)
        if len(gaps):begin+=gaps[-1]+1
        ids=np.arange(begin,i+1)
        obs=ids if cfg["cadence"]=="5hz" else ids[d["is_fix"][arr[ids]]]
        z=(t[ids]-t[i])/1e6
        integrated=integrate_vel(z,v[ids])
        proposal=x[obs]+integrated[-1]-integrated[obs-begin]
        if len(obs)==1:
            predicted.append(proposal[0]);spread.append(cal["position_m2"]);nused.append(1);continue
        zobs=(t[obs]-t[i])/1e6
        gap=abs(zobs[:,None]-zobs)
        qual=d["packet_fraction"][arr[obs]]
        # Shared snapshots produce strongly correlated fixes, even if 5 Hz updates are available.
        # A global bias floor remains. Capture-boundary shorter histories receive larger variance.
        weight=np.sqrt(40/d["nframe"][arr[obs]])*np.sqrt(np.clip(np.median(qual)/np.maximum(qual,.05),.75,1.5))
        covx=cal["position_m2"]*(.20+.80*np.exp(-gap/cfg["correlation_s"]))*weight[:,None]*weight[None,:]
        # Integrals of uncertain velocity share their youngest intervals. The centered OU kernel
        # accounts for the underlying partly overlapping velocity observations along each path.
        mid=(z[1:]+z[:-1])/2
        pieces=np.where(mid[None,:]>=zobs[:,None],np.diff(z)[None,:],0.)
        covv=cal["velocity_m2ps2"]*(.25+.75*np.exp(-abs(mid[:,None]-mid)/.75))
        cross=cal["x_velocity_cross_m2ps"]*np.exp(-abs(zobs[:,None]-mid)/.8)*weight[:,None]
        cov=covx+pieces@covv@pieces.T+cross@pieces.T+pieces@cross.T
        cov+=np.eye(len(obs))*(.005*cal["position_m2"]+max(0.,-np.linalg.eigvalsh(cov)[0]))
        # Conservative convex estimates prevent negative weights from amplifying opposite motion
        # when two adjacent RF fingerprints look nearly identical.
        initial=np.ones(len(obs))/len(obs)
        res=minimize(lambda w:(w@cov@w,2*cov@w),initial,jac=True,bounds=[(0.,1.)]*len(obs),
                     constraints=[dict(type="eq",fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
                     method="SLSQP",options=dict(ftol=1e-8,maxiter=100))
        assert res.success,res.message
        w=res.x;predicted.append(w@proposal);spread.append(w@cov@w);nused.append(int((w>1e-4).sum()))
    return np.stack(predicted),np.array(spread),np.array(nused)


def bootstrap_rmse(alternative,control,truth):
    # Circular contiguous observation blocks preserve short-term correlation. With a
    # single capture, this sensitivity cannot give an independent-visit interval.
    rng=np.random.default_rng(1950)
    n=len(truth)
    a=np.sum((alternative-truth)**2,axis=1);b=np.sum((control-truth)**2,axis=1)
    intervals={}
    for block in (5,10):
        starts=rng.integers(n,size=(3000,int(np.ceil(n/block))))
        draws=((starts[:,:,None]+np.arange(block))%n).reshape(len(starts),-1)[:,:n]
        diff=np.sqrt(a[draws].mean(1))-np.sqrt(b[draws].mean(1))
        intervals[block]=np.quantile(diff,[.025,.975]).tolist()
    return intervals


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    cal=calibrate()
    for tag in ("spatial","chronology"):
        d=observations(tag);np.savez_compressed(OUT/(tag+"-controls.npz"),**d)
        ref=arrays(ORD/(tag+".npz"))
        if tag=="spatial":
            cand=[]
            for cadence in ("endpoint","5hz"):
                for horizon in (1.,3.,6.):
                    for corr in (.35,1.5):
                        cfg=dict(cadence=cadence,horizon_s=horizon,correlation_s=corr)
                        p,_,_=causal(d,"validation",cfg,cal)
                        cand.append(dict(config=cfg,metrics=report(p,ref["val_truth"])))
            base=report(ref["val_pred"],ref["val_truth"])
            active=min(cand,key=lambda r:r["metrics"]["median_tail_score"])
            select=active["metrics"]["median_tail_score"]<base["median_tail_score"]
            (OUT/"selection.json").write_text(json.dumps(dict(calibration=cal,baseline=base,active=active,
                           selected_tracking=select,candidates=cand),indent=2))
        summary={};stored={}
        for role,key in ([("validation","val_"),("test","")] if tag=="spatial" else [("test","")]):
            mask=d["is_fix"]&(d["roles"]==role)
            np.testing.assert_array_equal(d["epochs"][mask],ref[key+"epochs"])
            p,var,n=causal(d,role,active["config"],cal)
            zero,_,_=causal(d,role,active["config"],cal,False)
            x=ref[key+"pred"];y=ref[key+"truth"];primary=p if select else x
            summary[role]=dict(selected=report(primary,y),active=report(p,y),baseline=report(x,y),
                               same_filter_zero_velocity=report(zero,y),
                               velocity_minus_zero_rmse_block_bootstrap_m=bootstrap_rmse(p,zero,y),
                               position_measurements_used=[int(n.min()),float(np.median(n)),int(n.max())],
                               radial_95_ellipse_coverage=float(np.mean(np.sum((p-y)**2,axis=1)<5.991*var)))
            stored.update({key+k:a for k,a in dict(epochs=ref[key+"epochs"],truth=y,pred=primary,active=p,smoothed_without_motion=zero,
                                          predicted_axis_variance=var,contributors=n).items()})
        np.savez_compressed(OUT/(tag+"-predictions.npz"),**stored)
        (OUT/(tag+"-results.json")).write_text(json.dumps(summary,indent=2))
        print(tag,active["config"],select,{k:[round(z[k2]["p50"],3) for k2 in ("selected","active","baseline","same_filter_zero_velocity")] for k,z in summary.items()},flush=True)


if __name__=="__main__":main()
