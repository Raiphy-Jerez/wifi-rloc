"""Independent RF exterior detector with location-cell and contiguous-time cross-fitting."""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from scipy.stats import rankdata
import torch

from host_sim_metric import FIELD, prepared
from host_mixture import frozen_features
from host_ordinal import fit as ordinal_fit, report as pose_report

OUT = FIELD / "host-exterior-detector"
METHODS = ("logit_signal","logit_physical","logit_all","kernel_all","coarse_edge","coarse_radius")
SIMPLE = METHODS[:4]
GEOM = METHODS[4:]
SCHEMES = ("cell","contiguous")
SITE = np.array(json.loads((FIELD/"layout.json").read_text())["anchors"])[:,:2]
EDGES = ConvexHull(SITE).equations
MID = SITE.mean(0)


def js(path, x):
    path.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def protocol():
    return dict(purpose="Classification of crossing the surveyed convex hull from a passive 1 s RF window.",
        labels="Positive iff exact surveyed convex hull is crossed. Labels within 0.3 m are separately counted.",
        training="Measured training RTK only. Fixed synthetic encoders. Separate training-only OOF predictions "
                 "for four shuffled whole 2 m cell folds (seed 84757; 1.05 s purge) and four contiguous chronological quarters (5 s purge).",
        classifier_selection="Among four RF-only discriminants minimize Brier on the 29 spatial validation fixes. Report both geometric baselines.",
        calibration="Positive-slope logistic calibration. Train OOF diagnostics calibrate on other OOF folds of same scheme. "
                    "Final calibration uses pooled OOF predictions from training labels, equally weighting schemes.",
        threshold="Maximize balanced accuracy of pooled training OOF classification, midpoint default 0.5 on ties.",
        correction_gate="For both training OOF schemes and spatial validation the selected RF model must beat both the "
                        "coarse signed-edge baseline and prevalence on average precision and Brier. A candidate must then improve "
                        "the 29-pose validation median and p95. No alternative gates after checking held tests.",
        outward_correction="Above training-only probability threshold, select nearest coarse-predicted edge and add outward correction "
                           "equal to median nonnegative signed error on OOF positives assigned to that edge; cap at training p90 exterior depth.",
        strata=["all including boundary","reliability bins","same measured labels as prior 38/59 tests"])


def geometry(xy):
    edges = xy @ EDGES[:,:2].T + EDGES[:,-1]
    return edges.max(1), edges.argmax(1)


def auc_pr(y, p):
    idx = np.argsort(-p, kind="stable")
    y, p = y[idx], p[idx]
    end = np.flatnonzero(np.r_[p[1:]!=p[:-1], True])
    tp = np.cumsum(y)[end]
    return float(np.sum((tp/(end+1))*np.diff(np.r_[0,tp]))/y.sum()) if y.any() else None


def performance(y,p,threshold):
    y = np.asarray(y, bool); p = np.clip(p, 1e-6, 1-1e-6); est = p>=threshold
    tp, fp, tn, fn = [int(np.sum(m)) for m in (y&est,~y&est,~y&~est,y&~est)]
    npos, nneg = int(y.sum()), int((~y).sum())
    memberships = np.minimum((p*5).astype(int),4)
    bins = [dict(count=int(m.sum()),predicted=float(p[m].mean()),observed=float(y[m].mean()))
            if m.any() else dict(count=0) for m in [memberships==i for i in range(5)]]
    auc = (rankdata(p)[y].sum()-npos*(npos+1)/2)/(npos*nneg) if npos*nneg else None
    return dict(n=len(y), positives=npos, negatives=nneg, prevalence=float(y.mean()),
        average_precision=auc_pr(y,p),roc_auc=float(auc) if auc is not None else None,
        brier=float(np.mean((y-p)**2)),logloss=float(-np.mean(np.where(y,np.log(p),np.log1p(-p)))),
        ece_5=float(sum(b["count"]*abs(b["predicted"]-b["observed"]) for b in bins if b["count"])/len(y)),
        threshold=float(threshold),TP=tp,FP=fp,TN=tn,FN=fn,
        balanced_accuracy=.5*(tp/npos+tn/nneg) if npos*nneg else None,reliability=bins)


def best_threshold(y,p):
    candidates = np.unique(np.r_[0.,.5,p,(np.unique(p)[1:]+np.unique(p)[:-1])/2,1.])
    def key(th):
        good = .5*(np.mean(p[y]>=th)+np.mean(p[~y]<th))
        return -good, abs(th-.5)
    return min(candidates,key=key)


def logistic(x, y, w, lam, positive=False):
    def objective(theta):
        z = x @ theta[:-1] + theta[-1];prob = expit(z)
        return (np.sum(w*(np.logaddexp(0,z)-y*z))+.5*lam*np.dot(theta[:-1],theta[:-1]),
                np.r_[x.T@(w*(prob-y))+lam*theta[:-1],np.sum(w*(prob-y))])
    bounds = [(0.,None),(None,None)] if positive else None
    out = minimize(objective, np.zeros(x.shape[1]+1), jac=True,method="L-BFGS-B",
                   bounds=bounds,options=dict(maxiter=120, ftol=1e-12))
    if not out.success:
        raise RuntimeError(out.message)
    return out.x


def make_features(ds):
    w = ds["windows"].numpy()
    mask = w[...,-1]>0
    physical, signal = [], []
    for a in range(4):
        valid = mask[:,:,a]
        data = w[:,:,a,:-1].copy()
        data[~valid] = np.nan
        for q in (.1,.5,.9):
            anchor = np.nanquantile(data,q,axis=1)
            signal.append(anchor[:,0,None])
            physical.append(np.delete(anchor,1,axis=1)) # exclude hop ID and routing information
        for channel in range(1,12):
            selected = valid & (np.rint(w[:,:,a,1]*5+6)==channel)
            baseline = np.nanmedian(data[:,:,0],axis=1)
            count = selected.sum(1)
            signal.append(((np.sum(w[:,:,a,0]*selected,axis=1)+1.5*baseline)/(count+1.5))[:,None])
    signal = np.concatenate(signal, axis=1)
    physical = np.c_[signal,np.concatenate(physical,axis=1)]
    frozen = np.concatenate(frozen_features(ds),axis=1)
    return dict(signal=signal, physical=physical, all=np.c_[physical, frozen])


def folds(times, xy, scheme, count=4):
    if scheme=="cell":
        _, label = np.unique(np.floor(xy/2).astype(int),axis=0,return_inverse=True)
        groups = np.array_split(np.random.default_rng(84757).permutation(label.max()+1),count)
        test = [np.flatnonzero(np.isin(label,g)) for g in groups]
        gap = 1050000
    else:
        test = np.array_split(np.argsort(times),count)
        gap = 5000000
    for q in test:
        tr = np.flatnonzero(np.min(abs(times[:,None]-times[q]),axis=1)>=gap)
        if scheme=="cell": assert not set(label[tr]) & set(label[q])
        yield tr,q


def calibrated(src, y, target):
    median = np.median(src); unit=max(np.std(src), .01)
    z=np.clip((src-median)/unit,-10,10)
    theta=logistic(z[:,None],y,np.ones(len(y))/len(y),.015,positive=True)
    return expit(np.clip((target-median)/unit,-10,10)*theta[0]+theta[1])


def classifiers(features, y, xy, tr, query):
    _, labels, nc = np.unique(np.floor(xy[tr]/2),axis=0,return_inverse=True,return_counts=True)
    w=1/np.sqrt(nc[labels])
    w=np.where(y[tr], w/(w*y[tr]).sum(), w/(w*~y[tr]).sum())*.5
    assert y[tr].any() and not y[tr].all()
    pred = {}
    for group, arr in features.items():
        lo, mid, hi = np.quantile(arr[tr],[.1,.5,.9],axis=0)
        z = np.clip((arr-mid)/np.maximum((hi-lo)/2.56,.05),-5,5)
        theta=logistic(z[tr],y[tr],w,.15)
        pred["logit_"+group] = z[query]@theta[:-1] + theta[-1]
        if group=="all":
            distance=cdist(z[tr],z[tr],"sqeuclidean")/z.shape[1]
            bw=np.median(distance[~np.eye(len(tr),dtype=bool)])
            gram=np.exp(-distance/(2*max(bw,.001)))
            coeff=solve(gram+np.diag(.12/(w*len(w))),2*y[tr].astype(float)-1,assume_a="pos")
            pred["kernel_all"]=np.exp(-cdist(z[query],z[tr],"sqeuclidean")/(2*max(bw,.001)*z.shape[1]))@coeff
    return pred


def coarse(ds, train, query, tag, fold):
    cache=OUT/f"coarse-{tag}-{fold}.npz"
    if cache.exists():
        with np.load(cache) as f:
            np.testing.assert_array_equal(f["train"],ds["t"][train])
            np.testing.assert_array_equal(f["queries"],ds["t"][query])
            return f["pred"]
    indices=np.sort(np.r_[train,query])
    sub={k:v[indices] for k,v in ds.items()}
    qt=np.flatnonzero(np.isin(indices,query))
    sub["role"]=np.where(np.isin(indices,query),"test","train")
    assert (indices[qt]==query).all()
    pred=ordinal_fit(sub,qt,[200])[200]
    np.savez_compressed(cache, train=ds["t"][train], queries=ds["t"][query], pred=pred)
    return pred


def scores(ds,feat,xy,out,ti,qi,tag,fold):
    pred=classifiers(feat,out,xy,ti,qi)
    coarse_xy=coarse(ds,ti,qi,tag,fold)
    pred["coarse_edge"]=geometry(coarse_xy)[0]
    pred["coarse_radius"]=np.linalg.norm(coarse_xy-MID,axis=1)
    return pred,coarse_xy


def setup(tag):
    orig=prepared(chrono=tag=="chronology")
    take=~orig["pseudo"] & np.isin(orig["role"],["train","validation","test"])
    ds={k:v[take] for k,v in orig.items()}
    xy=ds["xy"].numpy()
    depth,edge=geometry(xy);out=depth>1e-8
    feat=make_features(ds)
    tr=np.flatnonzero(ds["role"]=="train")
    return ds,xy,depth,edge,out,feat,tr


def training(tag):
    ds,xy,depth,edge,out,feat,tr=setup(tag)
    target=out[tr]
    bank={}
    audits={}
    for scheme in SCHEMES:
        oof={m:np.full(len(tr),np.nan) for m in METHODS}
        coarse_xy=np.empty((len(tr),2))
        fold_ids=np.full(len(tr),-1)
        audit=[]
        for fold,(train,q) in enumerate(folds(ds["t"][tr],xy[tr],scheme)):
            pred,coarse_xy[q]=scores(ds,feat,xy,out,tr[train],tr[q],tag,f"{scheme}-{fold}")
            for k in METHODS:oof[k][q]=pred[k]
            fold_ids[q]=fold
            audit.append(dict(training=len(train),held=len(q),training_outside=int(target[train].sum()),
                 held_outside=int(target[q].sum()),min_label_gap_s=float(np.abs(ds["t"][tr[train],None]-ds["t"][tr[q]]).min())/1e6))
        assert np.all(fold_ids>=0) and all(np.isfinite(z).all() for z in oof.values())
        for i,k in enumerate(METHODS):
            p=np.empty(len(tr))
            for f in range(4):
                fit=fold_ids!=f
                p[~fit]=calibrated(oof[k][fit],target[fit],oof[k][~fit])
            bank[scheme+"_"+k]=oof[k]
            bank[scheme+"_prob_"+k]=p
        base=np.zeros(len(tr))
        for f in range(4):
            fit=fold_ids!=f;base[~fit]=target[fit].mean()
        bank[scheme+"_prevalence"]=base
        bank[scheme+"_ids"]=fold_ids
        bank[scheme+"_coarse"]=coarse_xy
        audits[scheme]=audit
    np.savez_compressed(OUT/f"{tag}-oof.npz", epochs=ds["t"][tr], xy=xy[tr],out=target, depth=depth[tr], **bank)
    js(OUT/f"{tag}-audits.json",audits)
    print(tag,"done cross-fits",flush=True)


def strict_calibration(tag):
    # Each outer fold's calibration examples and both levels of estimators exclude its labels.
    ds,xy,depth,edge,out,feat,tr=setup(tag)
    with np.load(OUT/f"{tag}-oof.npz") as f:
        oof=dict(f)
    for scheme in SCHEMES:
        folds_outer=folds(ds["t"][tr],xy[tr],scheme)
        for outer_id,(train,q) in enumerate(folds_outer):
            inner_raw={k:np.full(len(train),np.nan) for k in METHODS}
            folds_inner=folds(ds["t"][tr[train]],xy[tr[train]],scheme,count=2)
            for inner_id,(local,cal) in enumerate(folds_inner):
                src=tr[train[local]]
                obs=tr[train[cal]]
                assert not np.intersect1d(tr[q],np.r_[src,obs]).size
                pred,_=scores(ds,feat,xy,out,src,obs,tag,f"{scheme}-{outer_id}-inner-{inner_id}")
                for k in METHODS: inner_raw[k][cal]=pred[k]
            for k in METHODS:
                assert np.isfinite(inner_raw[k]).all()
                oof[scheme+"_prob_"+k][q]=calibrated(inner_raw[k],out[tr[train]],oof[scheme+"_"+k][q])
            oof[scheme+"_prevalence"][q]=out[tr[train]].mean()
        print(tag,"nested calibration complete",scheme,flush=True)
    np.savez_compressed(OUT/f"{tag}-nested.npz",**oof)


def stats(y,p,th):
    info=performance(y,p,th)
    return str((round(info["average_precision"],3),round(info["brier"],3),[info[k] for k in ("TP","FP","TN","FN")]))


def outer(tag):
    ds,xy,depth,edge,out,feat,tr=setup(tag)
    with np.load(OUT/f"{tag}-nested.npz") as f:oof=dict(f)
    np.testing.assert_array_equal(oof["epochs"],ds["t"][tr])
    y=out[tr]
    idx=np.flatnonzero(ds["role"]!="train")
    rs,coarse_xy=scores(ds,feat,xy,out,tr,idx,tag,"all")
    with np.load(FIELD/"host-ordinal"/f"{tag}.npz") as o:
        test=ds["role"][idx]=="test"
        np.testing.assert_array_equal(ds["t"][idx[test]],o["epochs"])
        np.testing.assert_allclose(coarse_xy[test],o["standalone"],atol=1e-5)
    calibrated_probs={};threshold={};audit={}
    labels=np.tile(y,len(SCHEMES))
    for k in METHODS:
        src=np.concatenate([oof[n+"_"+k] for n in SCHEMES])
        probs=np.concatenate([oof[n+"_prob_"+k] for n in SCHEMES])
        calibrated_probs[k]=calibrated(src,labels,rs[k])
        threshold[k]=best_threshold(labels,probs)
    for n in SCHEMES:
        audit[n]={k:performance(y,oof[n+"_prob_"+k],threshold[k]) for k in METHODS}
        audit[n]["prevalence"]=performance(y,oof[n+"_prevalence"],.5)
    calibrated_probs["prevalence"]=np.full(len(idx),y.mean())
    threshold["prevalence"]=.5
    neg=(depth[tr]>1e-8)&(depth[tr]<.3)
    audit["support"]=dict(measured=len(y),positives=int(y.sum()),positive_under_30cm=int(neg.sum()),
                          depths_quantiles=np.quantile(depth[tr][y],[0,.5,.9,1]).tolist())
    oofs_out=[]
    for n in SCHEMES:
        cx=oof[n+"_coarse"];sd,side=geometry(cx)
        fix=(xy[tr]-cx)*EDGES[side,:2]
        oofs_out.append((side,fix.sum(1)))
    # Fixed adjustment from independent training-only coarse pose errors; applied only after gating criteria.
    count=np.tile(y,len(SCHEMES))
    sides=np.concatenate([v[0] for v in oofs_out]); shift=np.maximum(0,np.concatenate([v[1] for v in oofs_out]))
    limit=np.quantile(depth[tr][y],.90)
    shifts=np.array([min(limit,np.median(shift[count&(sides==s)])) if np.any(count&(sides==s)) else 0 for s in range(4)])
    with np.load(FIELD/"host-motion-experts"/f"{tag}.npz") as prev:
        prev_ix={int(t):v for t,v in zip(prev["epochs"],prev["pred"])}
        if tag=="spatial":
            prev_ix.update({int(t):v for t,v in zip(prev["val_epochs"],prev["val_pred"])})
        base=np.asarray([prev_ix[int(t)] for t in ds["t"][idx]])
    depth_pred,side=geometry(base)
    pieces={}
    for role in ("validation","test"):
        which=ds["role"][idx]==role
        if not which.any():continue
        pieces[role]={k:performance(out[idx[which]],p[which],threshold[k]) for k,p in calibrated_probs.items()}
    if tag=="spatial":
        va=pieces["validation"]
        selected=min(SIMPLE,key=lambda k:va[k]["brier"])
        checks={}
        for name,table in [(n,audit[n]) for n in SCHEMES]+[("validation",va)]:
            checks[name]=all(table[selected]["brier"]<table[c]["brier"] and
                        table[selected]["average_precision"]>table[c]["average_precision"]
                        for c in ("coarse_edge","prevalence"))
        screening=all(checks.values())
        selection=dict(selected=selected,checks=checks,passes_training_validation_detector_gate=screening)
        if screening:
            mask=(ds["role"][idx]=="validation")
            high=calibrated_probs[selected]>=threshold[selected]
            corrected=base+EDGES[side,:2]*(shifts[side]*high)[:,None]
            pm=pose_report(base[mask],xy[idx][mask]); fm=pose_report(corrected[mask],xy[idx][mask])
            selection["passes_position_gate"]=fm["p50"]<pm["p50"] and fm["p95"]<pm["p95"]
            selection["correction_validation"]=dict(base=pm,corrected=fm)
        else: selection["passes_position_gate"]=False
        js(OUT/"selection.json",selection)
    else: selection=json.loads((OUT/"selection.json").read_text())
    selected=selection["selected"]
    if selection["passes_position_gate"]:
        high=calibrated_probs[selected]>=threshold[selected]
        applied=base+EDGES[side,:2]*(shifts[side]*high)[:,None]
    else: applied=base.copy()
    testmask=ds["role"][idx]=="test"
    result=dict(training=audit,evaluation=pieces,selection=selection,threshold=threshold[selected],
                selected_test_pose=pose_report(applied[testmask],xy[idx][testmask]),training_outward_shift=shifts.tolist())
    js(OUT/f"{tag}-results.json",result)
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=ds["t"][idx],role=ds["role"][idx],truth=xy[idx],
            outside=out[idx],signed_depth=depth[idx],coarse=coarse_xy,position=applied,base=base, **calibrated_probs)
    print(tag,selected,threshold[selected],[(k,stats(out[idx[testmask]],calibrated_probs[k][testmask],threshold[k])) for k in (selected,"coarse_edge","coarse_radius","prevalence")],flush=True)


def publish():
    results={name:json.loads((OUT/f"{name}-results.json").read_text()) for name in ("spatial","chronology")}
    chosen=results["spatial"]["selection"]["selected"]
    labels={"logit_signal":"RSSI discriminant","logit_physical":"RF summary discriminant",
            "logit_all":"RF summary + synthetic embedding discriminant","kernel_all":"nonlinear RF discriminant",
            "coarse_edge":"signed hull distance of coarse position","coarse_radius":"radius of coarse position","prevalence":"training prevalence"}
    lines=["# Can passive radio detect an exterior rover?", "",
        "Each prediction consumes a causal one-second four-anchor window. Fit and calibration use measured training positions only. Four candidates compare class-balanced linear models on RSSI, broader measured RF summaries, and summaries with frozen synthetic embeddings, plus a nonlinear ridge classifier using those combined features. Candidate selection minimizes Brier score on the 29 spatial validation fixes. The reference position is a separate synthetic-feature ordinal model with its field head refitted from scratch for each fold. Two independent geometric baselines use the signed boundary distance or radius of its estimate. Each gets its own training-only probability calibration and decision threshold. No receiver position, speed, clock, route, or run ID enters the classifiers.", "",
        "Training checks hold out entire 2 m cells or contiguous quarters of the training stream. A purge of at least 1.05 s between queries for the cell folds and 5 s for the contiguous folds excludes shared RF histories. Within each outer training fold two inner folds of the same type provide the calibration set; the outer labels are hidden from field fitting and calibration. The final outer probability model calibrates on the pooled cell and contiguous OOF scores with equal scheme weights. Thresholds maximize balanced accuracy on the pooled nested training predictions. Full held-set reliability bin counts are in each results JSON.", "",
        f"Validation selected **{labels[chosen]}**. The table shows average precision (step-integrated precision–recall area), Brier, five-bin calibration error, and confusion at that method’s own training-only threshold. The prevalence baseline is constant on each external set. Counts are epochs from one field outing.", "",
        "| Data | Model | n | Out | PR area | ROC area | Brier | ECE | Gate | TP | FP | TN | FN |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag,d in results.items():
        for split,table in [(s,d["training"][s]) for s in SCHEMES]+list(d["evaluation"].items()):
            for k in (chosen,"coarse_edge","coarse_radius","prevalence"):
                t=table[k]
                lines.append(f"| {tag} {split} | {labels[k]} | {t['n']} | {t['positives']} | {t['average_precision']:.3f} | {t['roc_auc']:.3f} | {t['brier']:.3f} | {t['ece_5']:.3f} | {t['threshold']:.3f} | {t['TP']} | {t['FP']} | {t['TN']} | {t['FN']} |")
    select=results["spatial"]["selection"]
    gate="The outward correction was enabled." if select["passes_position_gate"] else (
        "The detector failed the grouped training criteria. The predeclared rule therefore retained all original fixes and skipped fitting a position correction.")
    lines += ["",gate,""]
    for name,d in results.items():
        a=d["training"]["support"]
        lines.append(f"- {name.capitalize()} calibration contains {a['positives']} exterior fixes out of {a['measured']}. Of those, {a['positive_under_30cm']} lie within 0.30 m of a surveyed edge. The deepest exterior training point is {a['depths_quantiles'][-1]:.3f} m outside; the median exterior depth is {a['depths_quantiles'][1]:.3f} m.")
    lines+=["","The boundary follows the surveyed antenna positions, whose phase-center offsets were not measured; centimeter-scale signs on that boundary are particularly uncertain. The chronological calibration has minimal training coverage of the exterior distances seen later. Suspected boundary signs were retained in every score.", "",
        "Reproduce from the archive workspace with the prepared archive.", "", "~~~sh", "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2",
        "driver=$ARCHIVE/variants/host_exterior_detector.py",
        "for tag in spatial chronology; do",
        '  python "$driver" training "$tag"', '  python "$driver" nested "$tag"',
        '  python "$driver" outer "$tag"', "done",
        'python "$driver" report spatial',"~~~",""]
    (OUT/"README.md").write_text("\n".join(lines))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["declare","training","nested","outer","report"])
    parser.add_argument("tag",choices=["spatial","chronology"])
    args=parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    p=OUT/"protocol.json"
    if p.exists():assert json.loads(p.read_text())==protocol()
    else:js(p,protocol())
    strict_spec = {"decision_before_outer_evaluation":"Strict nested probability calibration replaces the original calibration fit. Each held fold excludes all its labels from the fitted classification, coarse location and calibration models. Within each outer training fold two further same-scheme folds provide calibration examples. The held-out spatial/chronological predictions and their scores have not been accessed by this experiment when specifying this refinement."}
    sp=OUT/"nested-calibration-protocol.json"
    if sp.exists():assert json.loads(sp.read_text())==strict_spec
    else:js(sp,strict_spec)
    if args.mode=="training":training(args.tag)
    if args.mode=="nested":strict_calibration(args.tag)
    if args.mode=="outer":outer(args.tag)
    if args.mode=="report":publish()


if __name__=="__main__":
    main()
