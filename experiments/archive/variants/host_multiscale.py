"""Fit a role-isolated, causal multiscale radio fingerprint to the field captures."""
import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from combined_history import ROOT, FRAME, descriptors, features, transform, evaluate

OUT=ROOT/"host-multiscale"
ROLES=("train","validation","test","buffer")
BASE={"signal":1.,"fading":.35,"shape":.15}
EXTRAS=[
    {},
    {"gain":.25},
    {"motion":.3},
    {"lag":.35},
    {"gain":.25,"lag":.35,"motion":.2},
    {"gain":.15,"lag":.65,"motion":.4},
]


def tags(paths, chrono):
    if chrono:
        return None
    with (ROOT/"spatial-split.csv").open() as s:
        labels={int(r["elapsed_us"]):(r["role"],False,[float(r["x_m"]),float(r["y_m"])]) for r in csv.DictReader(s)}
    with np.load(ROOT/"dense-training/training-labels.npz") as d:
        for t,xy in zip(d["epochs"][d["interpolated"]],d["xy"][d["interpolated"]]):
            labels[int(t)]=("train",True,xy)
    return labels


def chronological_labels(ts,target,role):
    fixed=np.flatnonzero(np.isfinite(target).all(1))
    labels={int(ts[i]):(role,False,target[i,:2]) for i in fixed}
    if role=="train":
        for i,j in zip(fixed,fixed[1:]):
            dt=(ts[j]-ts[i])/1e6
            if not 0<dt<=1.05:
                continue
            vel=(target[j,:2]-target[i,:2])/dt
            if max(np.linalg.norm(v) for v in (vel,target[i,2:],target[j,2:]))>3 or np.linalg.norm(vel-(target[i,2:]+target[j,2:])/2)>.8:
                continue
            for n in np.flatnonzero((ts>=ts[i]+155000)&(ts<ts[j]-95000))[::8]:
                xy=target[i,:2]+(ts[n]-ts[i]-5000)/1e6*vel
                labels[int(ts[n])]=(role,True,xy)
    return labels


def extra_features(dbm, valid, channel, power, shape, noise, now, new):
    # The remote training/holdout roles are absent from these inputs.
    current = slice(max(new,now-39),now+1)
    cut = np.arange(new,now+1)
    valid_count = (now-new+1)
    # Before longer history is available, the same first second feeds both summaries.
    oldest=cut[:min(40,valid_count)]
    med=np.array([np.median(dbm[current,a][valid[current,a]]) for a in range(4)])
    upper=np.array([np.percentile(dbm[current,a][valid[current,a]],85) for a in range(4)])
    gain=[]
    lag=[]
    motion=[]
    for a in range(4):
        seen=valid[current,a]
        powers=power[current,a][seen]
        noise_obs=noise[current,a][seen]
        gain.extend([*np.percentile(powers,[15,50,85]),np.median(dbm[current,a][seen]-powers),
                     np.median(noise_obs),seen.mean()])
        long_signal=dbm[cut,a][valid[cut,a]]
        old=dbm[oldest,a][valid[oldest,a]]
        today=np.median(shape[current,a][seen],axis=0)
        old_shape=shape[oldest,a][valid[oldest,a]]
        if not len(old):
            old=long_signal
            old_shape=shape[cut,a][valid[cut,a]]
        lag.extend(np.percentile(long_signal,[15,50,85]))
        motion.extend([med[a]-np.median(old),upper[a]-np.percentile(old,85)])
        # Four stable CSI spread/roughness channels changing across the window.
        motion.extend((today-np.median(old_shape,axis=0))[[0,2,4,6]])
    return dict(gain=gain,lag=lag,motion=motion)


def load(chrono=False):
    splits=json.loads(((ROOT.parent if chrono else ROOT)/"field-splits.json").read_text())["splits"]
    paths=[(p,{"val":"validation"}.get(r,r)) for r,ps in splits.items() for p in ps]
    labels=tags(paths,chrono)
    role_frames={r:set() for r in ROLES}
    rows=[]
    for path,part in paths:
        with np.load(path) as d:
            ts=d["elapsed_us"]
            seen=d["mask"][:,:4]
            meta=d["meta"][:,:4]
            dbm=np.rint(meta[:,:,0]*100)
            noise=np.rint(meta[:,:,1]*100)
            raw=d["raw"][:,:4,:256]
            channel=d["channel"]
            if chrono: labels=chronological_labels(ts,d["target"],part)
        starts=np.maximum.accumulate(np.where(np.r_[True,np.diff(ts)!=FRAME],np.arange(len(ts)),0))
        shape=np.concatenate([descriptors(raw[i:i+256]) for i in range(0,len(ts),256)])
        # ADC magnitude after commodity AGC in dBFS units up to a constant.
        power=10*np.log10(np.maximum(np.mean(np.square(raw,dtype=np.float32),axis=-1),.01))
        owner=np.full(len(ts),-1,dtype=np.int8)
        if chrono:
            owner[:]=ROLES.index(part)
        eligible=[]
        for i,t in enumerate(ts):
            if int(t) not in labels: continue
            role,interp,xy=labels[int(t)]
            first=max(starts[i],i-39)
            if i-first+1<16 or not seen[i-15:i+1].any(0).all():
                continue
            eligible.append((i,first,role,interp,xy))
            owns=owner[first:i+1]
            assert ((owns==-1)|(owns==ROLES.index(role))).all()
            owns[:]=ROLES.index(role)
        own_start=np.maximum.accumulate(np.where(
            np.r_[True,(np.diff(owner)!=0)|(np.diff(ts)!=FRAME)],np.arange(len(ts)),0))
        for i,first,role,interp,xy in eligible:
            r=ROLES.index(role)
            assert i-first+1>0 and first>=own_start[i]
            if role=="buffer":
                role_frames[role].update(ts[first:i+1])
                continue
            base=features(dbm[first:i+1],seen[first:i+1],channel[first:i+1],shape[first:i+1])
            if base is None: continue
            extras={}
            spans={}
            for length in (40,80,160,240):
                a=max(i-length+1,own_start[i])
                assert (owner[a:i+1]==r).all()
                role_frames[role].update(ts[a:i+1])
                spans[length]=int(i-a+1)
                extras[length]=extra_features(dbm,seen,channel,power,shape,noise,i,a)
            rows.append(dict(time=int(ts[i]),role=role,interp=interp,xy=xy,base=base,extras=extras,spans=spans))
    assert all(role_frames[a].isdisjoint(role_frames[b]) for a,b in combinations(ROLES,2))
    rows.sort(key=lambda v:v["time"])
    return rows,{r:len(frames) for r,frames in role_frames.items()}


def fit(chrono=False):
    rows,audit=load(chrono)
    epochs=np.array([r["time"] for r in rows])
    role=np.array([r["role"] for r in rows])
    train,val,test=[np.flatnonzero(role==r) for r in ROLES[:3]]
    xy=np.asarray([r["xy"] for r in rows])
    cell=[tuple(c) for c in np.floor(xy[train]/2)]
    counts=Counter(cell)
    diag=np.sqrt([counts[c] for c in cell])/np.where([rows[i]["interp"] for i in train],.35,1.)
    trend=xy[train].mean(0)
    def distance(key,length):
        array=np.array([r["base"][key] if key in BASE else r["extras"][length][key] for r in rows])
        if key=="signal":
            center,scale=0.,5.
        else:
            q=np.percentile(array[train],[10,90],axis=0)
            center=np.median(array[train],axis=0)
            floor=.025 if key=="shape" else (.05 if key=="motion" else .5)
            scale=np.maximum((q[1]-q[0])/2.56,floor)
        z=transform(array,center,scale,key)
        return cdist(z,z[train],"sqeuclidean"),center,scale,z
    base={k:distance(k,40) for k in BASE}
    base_d=sum(w*base[k][0] for k,w in BASE.items())
    best=None
    frozen=json.loads((OUT/"selection.json").read_text())["config"] if chrono else None
    for length in ([frozen["length"]] if frozen else (40,80,160,240)):
        extra={k:distance(k,length) for k in ("lag","motion","gain")}
        for mix in ([frozen["mix"]] if frozen else EXTRAS):
            if not chrono and length>40 and not ("motion" in mix or "lag" in mix):
                continue
            if not chrono and length==40 and "motion" in mix:
                continue
            d=base_d+sum(w*extra[k][0] for k,w in mix.items())
            for width in ([frozen["width"]] if frozen else (1.25,1.7)):
                k=np.exp(-d/(2*width**2))
                for ridge in ([frozen["ridge"]] if frozen else (.015,.06)):
                    coef=solve(k[train]+np.diag(ridge*diag),xy[train]-trend,assume_a="pos")
                    v=trend+k[val]@coef
                    met=evaluate(v,xy[val])
                    if best is None or met["selection_score"]<best[0]:
                        cfg=dict(length=length,mix=mix,width=width,ridge=ridge)
                        scales={**base,**extra}
                        names={**BASE,**mix}
                        model=dict(names=list(names),weights=list(names.values()),width=width,trend=trend,
                                   coefficients=coef,reference=np.concatenate([scales[b][3][train]*np.sqrt(w) for b,w in names.items()],axis=1),
                                   **{name+"_center":scales[name][1] for name in names},**{name+"_scale":scales[name][2] for name in names})
                        best=(met["selection_score"],cfg,met,v,k,coef,model)
    _,cfg,vmet,v,k,coef,model=best
    prefix="chronology-" if chrono else ""
    spans={r:{str(l):int(sum(v["spans"][l]>=l for v in rows if v["role"]==r)) for l in (40,80,160,240)} for r in ROLES[:3]}
    audit=dict(disjoint_raw_frames=audit,cross_role_intersections=0,full_window_counts=spans)
    (OUT/(prefix+"selection.json")).write_text(json.dumps(dict(audit=audit,config=cfg,validation=vmet),indent=2))
    pred=trend+k[test]@coef
    if chrono:
        with np.load(ROOT.parent/"field-comparison-predictions.npz") as check: np.testing.assert_array_equal(epochs[test],check["elapsed_us"])
    else:
        with np.load(ROOT/"predictions.npz") as check: np.testing.assert_array_equal(epochs[test],check["epochs"])
    results=dict(config=cfg,audit=audit,validation=vmet,test=evaluate(pred,xy[test]))
    (OUT/(prefix+"results.json")).write_text(json.dumps(results,indent=2))
    np.savez_compressed(OUT/(prefix+"model.npz"),**model)
    np.savez_compressed(OUT/(prefix+"predictions.npz"),epochs=epochs[test],truth=xy[test],pred=pred,
                        val_epochs=epochs[val],val_truth=xy[val],val_pred=v)
    print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    fit()
    fit(True)
