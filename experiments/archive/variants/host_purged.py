"""Compare full four- and eight-second causal radio histories against matched one-second controls."""

import argparse
import csv
import json
from collections import Counter
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from combined_history import ROOT, FRAME, descriptors, features, transform, evaluate
from host_multiscale import tags, chronological_labels

OUT=ROOT/"host-purged"
LENGTHS=(40,160,320)
MIX={"signal":1.,"shape":.15,"fading":.35}


def physics(signal,valid,shape):
    low,median,hi=np.nanpercentile(np.where(valid,signal,np.nan),[15,50,85],axis=0)
    return np.r_[median-median.mean(),.4*median.mean(),hi-hi.mean(),.4*hi.mean(),hi-low,
                 *[np.mean(shape[valid[:,a],a,:],axis=0) for a in range(4)]]


def read_rows(part):
    spatial=part=="spatial"
    if spatial:
        split=json.loads((ROOT/"field-splits.json").read_text())["splits"]
        labels=tags([],False)
    else:
        split=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    rows=[]
    for role,paths in split.items():
        for path in paths:
            with np.load(path) as data:
                ts=data["elapsed_us"]; seen=data["mask"][:,:4]
                signal=np.rint(data["meta"][:,:4,0]*100); raw=data["raw"][:,:4]; ch=data["channel"]
                if not spatial:
                    labels=chronological_labels(ts,data["target"],"validation" if role=="val" else role)
            csi=np.concatenate([descriptors(raw[i:i+256]) for i in range(0,len(ts),256)])
            starts=np.maximum.accumulate(np.where(np.r_[True,np.diff(ts)!=FRAME],np.arange(len(ts)),0))
            for i,t in enumerate(ts):
                if t not in labels:
                    continue
                r,interp,xy=labels[t]
                if not seen[max(0,i-15):i+1].any(0).all() or i-starts[i]+1<16:
                    continue
                row=dict(t=int(t),r=r,interp=interp,xy=xy,span={})
                for length in LENGTHS:
                    start=max(i-length+1,starts[i])
                    row["span"][length]=(int(ts[start]),int(t))
                    sl=slice(start,i+1)
                    if length==40:
                        row["short"]=features(signal[sl],seen[sl],ch[sl],csi[sl])
                    else:
                        long=physics(signal[sl],seen[sl],csi[sl])
                        row[length]=long
                        first_start=max(start,i-length+1)
                        first_end=min(i+1,first_start+40)
                        if not seen[first_start:first_end].any(0).all():
                            early=long
                        else:
                            a=slice(first_start,first_end)
                            early=physics(signal[a],seen[a],csi[a])
                        row[-length]=physics(signal[max(start,i-39):i+1],seen[max(start,i-39):i+1],
                                              csi[max(start,i-39):i+1])-early
                rows.append(row)
    return sorted(rows,key=lambda row:row["t"])


def inside_overlapping(rows,group,size,forbidden):
    keep=[]
    for i in group:
        a,b=rows[i]["span"][size]
        if not any(start<=b and a<=end for start,end in forbidden):
            keep.append(i)
    return np.asarray(keep,dtype=int)


def frames(rows,which,length):
    union=set()
    for i in which:
        a,b=rows[i]["span"][length]
        union.update(range(a,b+1,FRAME))
    return union


def run(part):
    rows=read_rows(part)
    roles=np.array([r["r"] for r in rows])
    train0,val0,test,buffer=[np.flatnonzero(roles==role) for role in ("train","validation","test","buffer")]
    hold=set(np.r_[val0,test,buffer])
    # Validation must not see any frame used by a test prediction. Reserve the largest
    # test history and use the same remaining validation epochs to select all candidates.
    blocked_test=[rows[i]["span"][320] for i in test]
    val=inside_overlapping(rows,val0,320,blocked_test)
    assert len(val)>=5
    if part=="chronology":
        assert len(val)==28
    xytrain=np.empty((len(rows),2))
    xytrain[:]=np.nan
    for i in np.r_[train0,val]:
        xytrain[i]=rows[i]["xy"]
    audit={}
    selected={}
    # Purging is done independently per maximum history, so the matched one-second
    # control experiences exactly the same reduction in training labels.
    for length in LENGTHS[1:]:
        forbidden=[rows[i]["span"][length] for i in hold]
        train=inside_overlapping(rows,train0,length,forbidden)
        used_train=frames(rows,train,length)
        used_eval=frames(rows,hold,length)
        assert used_train.isdisjoint(used_eval)
        assert frames(rows,val,length).isdisjoint(frames(rows,test,length))
        # No interpolation-derived endpoint ever comes from a validation/test role.
        counts=Counter(tuple(c) for c in np.floor(xytrain[train]/2))
        diag=np.sqrt([counts[tuple(c)] for c in np.floor(xytrain[train]/2)])/np.where(
            [rows[i]["interp"] for i in train],.35,1.)
        short=np.empty((len(rows),len(train)));short.fill(0)
        def dist(values,block):
            values=np.asarray(values)
            if block=="signal":
                c,s=0.,5.
            else:
                c=np.median(values[train],axis=0)
                lo,hi=np.percentile(values[train],[10,90],axis=0)
                floor=.02 if block=="shape" else .06
                s=np.maximum((hi-lo)/2.56,floor)
            z=transform(values,c,s,block)
            return cdist(z,z[train],"sqeuclidean")
        for block,w in MIX.items():
            short+=w*dist([r["short"][block] for r in rows],block)
        long=dist([r[length] for r in rows],"long")
        trend=dist([r[-length] for r in rows],"change")
        span=lambda i:(rows[i]["t"]-rows[i]["span"][length][0])//FRAME+1
        audit[length]=dict(training=int(len(train)),measured_training=int(sum(not rows[i]["interp"] for i in train)),
                           val_used=len(val),val_excluded=len(val0)-len(val),test=int(len(test)),
                           train_eval_shared=0,val_test_shared=0,train_frames=len(used_train),
                           held_frames=len(used_eval),val_full=sum(span(i)==length for i in val),
                           test_full=sum(span(i)==length for i in test), min_test_frames=min(span(i) for i in test))
        for name,ls,ms in (("short",0,0),("long",.4,0),("long",.5,.2),("long",1.,.4)):
            D=short+ls*long+ms*trend
            for width in (.85,1.7):
                gram=np.exp(-D/(2*width**2))
                for ridge in (.02,.12):
                    avg=xytrain[train].mean(0)
                    weights=solve(gram[train]+np.diag(ridge*diag),xytrain[train]-avg,assume_a="pos")
                    v=gram[val]@weights+avg
                    metric=evaluate(v,xytrain[val])
                    key=(length,name)
                    if key not in selected or metric["selection_score"] < selected[key][0]:
                        cfg=dict(history=length,features=name,long_weight=ls,trend_weight=ms,width=width,ridge=ridge)
                        selected[key]=(metric["selection_score"],cfg,metric,v,gram[test]@weights+avg)
    winner=min((val for (k,n),val in selected.items() if n=="long"),key=lambda v:v[0])
    report=dict(audit=audit,selection=winner[1],validation=winner[2],val_epochs=[rows[i]["t"] for i in val])
    OUT.mkdir(exist_ok=True)
    (OUT/f"{part}-selection.json").write_text(json.dumps(report,indent=2))
    truth=np.array([rows[i]["xy"] for i in test])
    t=np.array([rows[i]["t"] for i in test])
    assert len(test)==(38 if part=="spatial" else 59)
    all_results={}
    for (length,name),(_,cfg,metrics,v,p) in selected.items():
        all_results[f"{length//40}s_{name}"]=dict(cfg=cfg,validation=metrics,test=evaluate(p,truth))
    key=(winner[1]["history"],"short")
    report.update(test=evaluate(winner[-1],truth),matched_one_second=evaluate(selected[key][-1],truth),
                  comparisons=all_results)
    (OUT/f"{part}-results.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(OUT/f"{part}-predictions.npz",epochs=t,truth=truth,pred=winner[-1],
                        baseline=selected[key][-1],val_epochs=report["val_epochs"],val_pred=winner[-2],val_truth=xytrain[val])
    print(json.dumps({k:report[k] for k in ("selection","audit","test","matched_one_second")},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("partition",choices=("spatial","chronology"))
    run(p.parse_args().partition)
