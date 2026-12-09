"""Order-sensitive second-level radio path signatures on repeated and adjacent hops."""
from collections import Counter
from itertools import combinations
import json
import warnings
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch

from host_ordinal import report
from host_sim_metric import FIELD,prepared
from host_mixture import frozen_features

OUT=FIELD/"host-path-signature"
PAIRS=list(combinations(range(4),2))
COLUMNS=[0,2,3,4,14]
MIX=.4
RIDGE=.09


def norm_train(x,ix,floor):
    limits=np.nanquantile(x[ix],[.1,.5,.9],axis=0)
    mid=np.nan_to_num(limits[1])
    scale=np.maximum(np.nan_to_num(limits[2]-limits[0])/2.56,floor)
    return np.clip((np.where(np.isfinite(x),x,mid)-mid)/scale,-5,5),mid,scale


def packet_norm(w,tr):
    h=np.take(w,COLUMNS,axis=-1).astype(float)
    mask=w[...,-1]>0;h[~mask]=np.nan
    channel=np.rint(w[...,1]*5+6)
    params=[]
    for ch in range(1,12):
        ok=(channel==ch)&mask
        sample=np.where(ok[tr,...,None],h[tr],np.nan)
        q=np.nanquantile(sample,[.1,.5,.9],axis=(0,1))
        center=q[1];scale=np.maximum((q[2]-q[0])/2.56,.085)
        h=np.where(ok[...,None],np.clip((h-center)/scale,-5,5),h)
        params.append((center,scale))
    return h,channel,np.asarray(params)


def area(x,y):
    # Close the path by its chord. The shoelace formula is exactly invariant
    # to starting vertex and translation and changes sign on reversal.
    return .5*(x*np.roll(y,-1,axis=0)-y*np.roll(x,-1,axis=0)).sum(axis=0)


def aggregate(values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.r_[np.nanmedian(values,axis=0),np.nanmean(values,axis=0)]


def signatures(h,ch):
    # Discard all time and frequency IDs from the output. Summarize the
    # same-channel triangle areas across every repeated frequency in a window.
    dims=h.shape[-1]
    out=[];energy=[];shuffled=[];support=[]
    # Fixed independent per-window seed enables replay without packet timestamps.
    gen=np.random.default_rng(2231)
    for a,b in PAIRS:
        valid=np.isfinite(h[:,a,0])&np.isfinite(h[:,b,0])
        raw=h[:,[a,b]]
        def path(sel):
            x,y=raw[sel].transpose(1,0,2)
            ordered=area(x,y)
            perm=gen.permutation(len(sel))
            return ordered,area(x[perm],y[perm])
        by=[];controls=[]
        for c in range(1,12):
            idx=np.flatnonzero(valid&(ch[:,a]==c))
            if len(idx)<3:continue
            v,r=path(idx)
            by.append(v);controls.append(r)
        support.append(len(by))
        if not by:by=[np.full(dims,np.nan)];controls=by
        z=np.stack(by);s=np.stack(controls)
        same,same_abs,same_shuffle=aggregate(z),aggregate(abs(z)),aggregate(s)
        # Aggregate rolling adjacent-channel polygons at 4, 11 and 22 frames
        # without tying a contribution to a particular sweep start.
        ordered=[same];magnitude=[same_abs];control=[same_shuffle]
        for span in (4,11,22):
            vals=[];cs=[]
            for lo in range(len(h)-span+1):
                use=np.flatnonzero(valid[lo:lo+span])+lo
                if len(use)<max(3,int(.55*span)):continue
                v,r=path(use);vals.append(v/(len(use)-2));cs.append(r/(len(use)-2))
            if not vals:vals=[np.full(dims,np.nan)];cs=vals
            vals=np.array(vals);cs=np.array(cs)
            ordered.append(aggregate(vals));magnitude.append(aggregate(abs(vals)));control.append(aggregate(cs))
        out.extend(np.concatenate(ordered));energy.extend(np.concatenate(magnitude));shuffled.extend(np.concatenate(control))
    return out,energy,shuffled,support


def summary(features,tr,xy):
    cells=[tuple(c) for c in np.floor(xy[tr]/2)];ct=Counter(cells)
    penalty=np.sqrt([ct[c] for c in cells])
    blocks=[]
    for f,w in zip(features,(.15,.3,.15,.3,.1)):
        z=norm_train(f,tr,.07)[0]
        blocks.append(w*cdist(z,z[tr],"sqeuclidean")/z.shape[1])
    k=np.exp(-sum(blocks)/(2*1.4**2))
    def pred(kernel):
        trend=np.mean(xy[tr],axis=0)
        return kernel@solve(kernel[tr]+RIDGE*np.diag(penalty),xy[tr]-trend,assume_a="pos")+trend
    return k,pred


def main(chrono,config=None):
    tag="chronology" if chrono else "spatial";d=prepared(chrono)
    u=~d['pseudo'];d={k:v[u] for k,v in d.items()};stamps=d["t"];xy=d["xy"].numpy()
    tr,va,te=[np.flatnonzero(d["role"]==k) for k in ("train","validation","test")]
    gap=np.abs(stamps[tr,None]-stamps[np.r_[va,te]]).min()/1e6
    assert gap>=1.
    h,ch,params=packet_norm(d["windows"].numpy(),tr)
    sig,mag,shuf,supp=map(np.asarray,zip(*(signatures(x,y) for x,y in zip(h,ch))))
    k,decode=summary(frozen_features(d),tr,xy);base=decode(k)
    cache={};arrays={}
    for name,val in (("signed",sig),("unsigned",mag),("shuffled",shuf)):
        z,mid,scale=norm_train(val,tr,.09)
        distance=cdist(z,z[tr],"sqeuclidean")/z.shape[1]
        mixed=(1-MIX)*k+MIX*(.35+.65*k)*np.exp(-distance/(2*1.2**2))
        cache[name]=decode(mixed)-base
        arrays[name+"_centers"]=mid;arrays[name+"_scales"]=scale
    with np.load(FIELD/"host-motion-experts"/f"{tag}.npz") as ref:
        np.testing.assert_array_equal(stamps[te],ref["epochs"])
        prev=ref["pred"]
        if len(va):
            np.testing.assert_array_equal(stamps[va],ref["val_epochs"]);prev=np.r_[ref["val_pred"],prev]
    hold=np.r_[va,te]
    proposals={"unchanged":prev}
    for key in cache:
        for alpha in (.5,1.):
            proposals[f"{key}-{alpha}"]=prev+alpha*cache[key][hold]
    if not chrono:
        metrics={k:report(v[:len(va)],xy[va]) for k,v in proposals.items()}
        config=min(metrics,key=lambda k:metrics[k]["median_tail_score"])
        (OUT/'selection.json').write_text(json.dumps(dict(winner=config,validation=metrics),indent=2))
    scores={k:report(v[len(va):],xy[te]) for k,v in proposals.items()}
    audit=dict(number_train=len(tr),held=len(te),minimum_gap_s=gap,
        median_same_channel_polygons_per_anchor_pair=np.median(supp[tr],axis=0).tolist(),features=sig.shape[1])
    (OUT/f'{tag}-metrics.json').write_text(json.dumps(dict(selected=config,metrics=scores,audit=audit),indent=2))
    np.savez_compressed(OUT/f'{tag}-predictions.npz',epochs=stamps[te],truth=xy[te],pred=proposals[config][len(va):],
                        val_epochs=stamps[va],val_truth=xy[va],val_pred=proposals[config][:len(va)],
                        **{k:v[len(va):] for k,v in proposals.items()})
    np.savez_compressed(OUT/f'{tag}-normalization.npz',train_epochs=stamps[tr],packet_parameters=params,**arrays)
    print(tag,config,{k:round(v["p50"],3) for k,v in scores.items()},audit,flush=True)
    return config


if __name__=="__main__":
    sample=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    assert area(*sample.T)==1 and area(*sample[::-1].T)==-1
    assert area(*np.roll(sample,2,axis=0).T)==1
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    cfg=main(False);main(True,cfg)
