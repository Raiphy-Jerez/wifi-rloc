"""Estimate a geometry-matched survey/walking RF nuisance transform and test it."""
import csv
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
import torch

from host_mixture import frozen_features
from host_ordinal import Compare, SEEDS, refs, invert, report
from host_sim_metric import FIELD, prepared

OUT = FIELD/"host-handling-transport"
QUANTILES = [.15,.5,.85]
# Native packet descriptor columns. Retain channel and packet presence unmodified.
COLS = np.r_[0, 2:18]


def observations(data):
    t=data["t"]
    xy=data["xy"].numpy();site=data["site"][0].numpy()
    truth={}
    for path in (FIELD/"field-blocks").glob("*/truth.csv"):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                truth[int(row["elapsed_us"])]=[float(row[k]) for k in ("z_m","vx_mps","vy_mps")]
    # Limit auxiliary relative height, speed, and marker data to measured training fixes.
    tr=np.flatnonzero(data["role"]=="train")
    aux=np.full((len(t),3),np.nan)
    for i in tr:
        epoch=int(round(t[i]/1e6))*1_000_000
        assert abs(epoch-t[i])<15000
        aux[i]=truth[epoch]
    survey=np.zeros(len(t),bool)
    holds=json.loads((FIELD/"survey-holds.json").read_text())["holds"]
    for hold in holds:
        for _,lo,hi in hold["elapsed_spans_us"]:
            a,b = map(int, (lo,hi))
            survey[tr]|=(t[tr]>=a)&(t[tr]<b)
    speed=np.linalg.norm(aux[:,1:],axis=1)
    moves=np.flatnonzero(speed>.5);stat=np.flatnonzero(survey)
    dist=cdist(xy[moves],xy[stat])
    dist[np.abs(t[moves,None]-t[stat])<1.05e6]=np.inf
    ok=dist.min(1)<=2
    a=moves[ok];b=stat[dist[ok].argmin(1)]
    area=cdist(xy[b],site).argmin(1)
    near=(np.abs(t[a]-t[b])<12e6)
    dz=aux[a,0]-aux[b,0]
    def height(idx):
        return dict(count=int(sum(idx)),up_difference_p10_p50_p90=np.quantile(dz[idx],QUANTILES_H).tolist() if np.any(idx) else [])
    audit=dict(matched_moving=len(a),unique_surveys=len(np.unique(b)),matched_per_corner=np.bincount(area,minlength=4).tolist(),
        nearest_distance_m=np.quantile(dist[ok].min(1),QUANTILES).tolist(),height=height(np.ones(len(a),bool)),
        near_transition=height(near),separated=height(~near))
    return a,b,area,aux,survey,audit


QUANTILES_H = [.1,.5,.9]


def motion_cues(w):
    # Compare same-channel packets one sweep apart. Aggregate across radios to
    # prevent the classifier from identifying a particular nearby anchor by its RSSI.
    a,b=w[:,11:,:,:],w[:,:-11,:,:]
    pairs=(a[..., -1]*b[..., -1]>0)&(abs(a[...,1]-b[...,1])<.01)
    diff=np.abs(a[...,COLS]-b[...,COLS])
    groups=[diff[...,0],diff[...,1:3].mean(-1),diff[...,3:5].mean(-1),
            diff[...,5:13].mean(-1),diff[...,13:].mean(-1)]
    desc=[]
    for g in groups:
        g=np.where(pairs,g,np.nan)
        for q in (.25,.5,.8):
            # Summarize variability independently per anchor before pooling.
            stat=np.nanquantile(g,q,axis=1)
            desc.append(np.nanmedian(stat,axis=1))
    return np.stack(desc,axis=1)


def classify(x,a,b):
    # Equal total weight per moving fix; repeated survey templates carry the
    # multiplicity of the moving fixes they match.
    ix=np.r_[a,b]; y=np.r_[np.ones(len(a)),np.zeros(len(b))]
    q=np.nanquantile(x[ix],[.15,.5,.85],axis=0)
    x=np.clip(np.nan_to_num((x-q[1])/np.maximum(q[2]-q[0],.025)), -4,4)
    x=np.c_[np.ones(len(x)),x];design=x[ix]
    def f(co):
        h=design@co
        loss=-np.mean(y*log_expit(h)+(1-y)*log_expit(-h))+.055*sum(co[1:]**2)
        g=design.T@(expit(h)-y)/len(y)
        g[1:]+=.11*co[1:]
        return loss,g
    weights=minimize(f,np.zeros(x.shape[1]),jac=True).x
    return expit(x@weights), (q,weights)


def distance_neutral(w,xy,site):
    # Restrict calibration to distant links and remove an assumed n=2 trend
    # when estimating the transport. Keep actual RSSI for direction and inference.
    out=w.copy()
    d=np.maximum(cdist(xy,site),1.)
    # Convert the RSSI back to its native feature units (10 dB per unit)
    out[...,0]+=2*np.log10(d)[:,None,:]
    return out,d


def sample_grid(w,xy,site,a,b):
    """Fit per-hop, receiver-pool quantiles from matched near-position far-anchor links."""
    dr,dist=distance_neutral(w,xy,site)
    grids=[]
    for ch in range(1,12):
        z=[[],[]];z_rssi=[[],[]]
        for i,j in zip(a,b):
            for anc in np.flatnonzero(np.minimum(dist[i],dist[j])>=4.):
                sets=[]
                for row in (i,j):
                    ok=(w[row,:,anc,-1]>0)&(abs(w[row,:,anc,1]-(ch-6)/5)<.01)
                    sets.append(ok)
                if not all(np.any(idx) for idx in sets):continue
                for k,(row,ok) in enumerate(zip((i,j),sets)):
                    # Each link/visit has equal weight independently of packet loss.
                    seg=dr[row,ok,anc][:,COLS]
                    z[k].append(np.quantile(seg,QUANTILES,axis=0))
                    z_rssi[k].append(np.quantile(w[row,ok,anc,0],QUANTILES))
        phase=np.quantile(np.stack(z),QUANTILES,axis=(1,2)).transpose(1,0,2)
        native=np.quantile(np.stack(z_rssi),QUANTILES,axis=(1,2)).T
        delta=phase[0]-phase[1]
        phase[...,0]=native
        grids.append((phase,delta))
    return grids


def transform(w,p,grids):
    out=w.copy()
    for ch,(phase,du) in enumerate(grids,1):
        mask=(w[...,-1]>0)&(abs(w[...,1]-(ch-6)/5)<.01)
        cols=np.nonzero(mask);matrix=w[mask];motion=p[cols[0]]
        for j,col in enumerate(COLS):
            # Approximate barycenter transport at the packet's observed quantile
            # under each domain; gate with only past RF. Shrink sparse-grid shifts.
            diff=np.clip(du[:,j],-.8,.8)
            from_static=np.interp(matrix[:,col],phase[1,:,j],diff)
            from_moving=np.interp(matrix[:,col],phase[0,:,j],diff)
            out[...,col][mask]+=.5*((1-motion)*from_static-motion*from_moving)
    return out


def contrasts(w,xy,site,a,b):
    scaled,dist=distance_neutral(w,xy,site)
    contrasts=[]
    for i,j in zip(a,b):
        diffs=[]
        for anc in np.flatnonzero(np.minimum(dist[i],dist[j])>=4.):
            vals=[]
            for row in (i,j):
                vals.append(np.median(scaled[row,scaled[row,:,anc,-1]>0,anc][:,COLS],axis=0))
            diffs.append(vals[0]-vals[1])
        contrasts.append(np.median(diffs,axis=0))
    return np.stack(contrasts)


def auc(m,s):
    ranks=rankdata(np.r_[m,s]);n=len(m)
    return float((ranks[:n].sum()-n*(n+1)/2)/(n*len(s)))


def diagnostic(w,xy,site,cues,a,b,corners):
    raw=contrasts(w,xy,site,a,b)
    report={};corrected=[];orig=[];p1=[];p0=[]
    for g in np.unique(corners):
        test=corners==g;train=~test
        p,_=classify(cues,a[train],b[train])
        transport=sample_grid(w,xy,site,a[train],b[train])
        result=contrasts(transform(w,p,transport),xy,site,a[test],b[test])
        avg_or=np.median(raw[test],axis=0);avg_new=np.median(result,axis=0)
        predicted=np.median(raw[train],axis=0)
        strong=abs(predicted)>.025
        report[str(g)]=dict(count=int(sum(test)),rssi_diff_db=float(10*avg_or[0]),
            corrected_diff_db=float(10*avg_new[0]),feature_shift_sign_agreement=float(np.mean((avg_or[strong]*predicted[strong])>0)) if strong.any() else None,
            gate_auc=auc(p[a[test]],p[b[test]]))
        corrected.append(avg_new);orig.append(avg_or);p1.extend(p[a[test]]);p0.extend(p[b[test]])
    return dict(leave_corner_out=report,held_corner_pooled_gate_auc=auc(p1,p0),
        mean_abs_native_descriptor_contrast=float(np.mean(abs(np.array(orig)))),
        mean_abs_after_out_of_corner_transport=float(np.mean(abs(np.array(corrected)))))


def evaluate(chrono,best=None):
    tag="chronology" if chrono else "spatial"
    d=prepared(chrono);valid=~d["pseudo"];d={k:v[valid] for k,v in d.items()}
    w=d["windows"].numpy();xy=d["xy"].numpy();site=d["site"][0].numpy();t=d["t"]
    tr,va,te=[np.flatnonzero(d["role"]==key) for key in ("train","validation","test")]
    a,b,corner,aux,survey,audit=observations(d)
    cues=motion_cues(w);p,(pquant,pcoeff)=classify(cues,a,b)
    # Diagnostic ground truth is training only, including internal leave-corner-out.
    # Supply only calibration pairs' true coordinates to the path trend estimator.
    xcal=np.zeros_like(xy);xcal[tr]=xy[tr]
    diag=diagnostic(w,xcal,site,cues,a,b,corner)
    grids=sample_grid(w,xcal,site,a,b)
    new=transform(w,p,grids)
    np.savez_compressed(OUT/f"{tag}-transport.npz",phase=np.stack([m for m,_ in grids]),
        delta=np.stack([v for _,v in grids]),gate_quantiles=pquant,gate_weights=pcoeff,train_epochs=t[tr],pair_epochs=t[np.c_[a,b]])
    (OUT/f"{tag}-diagnostic.json").write_text(json.dumps(dict(**audit,**diag),indent=2)+"\n")
    held=np.r_[va,te];weights,_,_=refs(xy[tr],t[tr])
    gap=np.abs(t[tr,None]-t[held]).min()/1e6
    assert gap>=1
    raw=frozen_features(d)
    quant=[np.percentile(z[tr],[10,50,90],axis=0) for z in raw]
    def ordinal(v):
        parts=[]
        for z,q in zip(v,quant):
            parts.append(np.clip((z-q[1])/np.maximum((q[2]-q[0])/2.56,.05),-5,5))
        stacked=torch.tensor(np.concatenate(parts,-1),dtype=torch.float32)
        positions=[]
        for seed in SEEDS:
            net=Compare(stacked.shape[-1])
            net.load_state_dict(torch.load(FIELD/"host-motion-experts"/f"{tag}-{seed}-all.pt",weights_only=True))
            net.eval();positions.append(invert(net,stacked,tr,held,xy[tr],weights))
        return np.mean(positions,axis=0)
    original=ordinal(raw);changed=ordinal(frozen_features(dict(d,windows=torch.tensor(new))))
    with np.load(FIELD/"host-motion-experts"/f"{tag}.npz") as prior:
        np.testing.assert_array_equal(t[te],prior["epochs"])
        pred=prior["pred"]
        if len(va):
            np.testing.assert_array_equal(t[va],prior["val_epochs"])
            pred=np.r_[prior["val_pred"],pred]
    opts={f:pred+.75*f*(changed-original) for f in (0.,.4,1.)}
    if not chrono:
        scores={k:report(v[:len(va)],xy[va]) for k,v in opts.items()}
        best=min(scores,key=lambda k:scores[k]["median_tail_score"])
        (OUT/"selection.json").write_text(json.dumps(dict(weight=best,scores=scores),indent=2)+"\n")
    by={k:report(v[len(va):],xy[te]) for k,v in opts.items()}
    (OUT/f"{tag}-metrics.json").write_text(json.dumps(dict(selected=best,coverage=len(te),
        minimum_support_to_held_gap_s=float(gap),metrics=by),indent=2)+"\n")
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=t[te],truth=xy[te],pred=opts[best][len(va):],gate=p[te],
                        val_epochs=t[va],val_truth=xy[va],val_pred=opts[best][:len(va)],full=opts[1.][len(va):])
    print(tag,best,{f:r['p50'] for f,r in by.items()},audit,diag,flush=True)
    return best


if __name__=="__main__":
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    best=evaluate(False);evaluate(True,best)
