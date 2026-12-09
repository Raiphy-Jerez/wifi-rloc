"""Four frozen, field-refit matched walk blocks for the RF/location density-ratio update."""
import argparse
from hashlib import sha256
from itertools import product
import json

import numpy as np
import torch

import host_domain_capture
import host_location_ratio as ratio
import host_link_erasures as erasure
import host_walk_folds as walks
from host_sim_metric import FIELD, pack
from host_ordinal import inputs, report

OUT=FIELD/"host-location-ratio-walk"


def locked():
    protocol=walks.declare()
    rpath=FIELD/"host-location-ratio/selection.json"
    epath=FIELD/"host-link-erasures/selection.json"
    sel=json.loads(rpath.read_text())["selected"]
    esel=json.loads(epath.read_text())["selected"]
    assert (sel["step"],sel["gain"],esel["width"],esel["gain"])==(700,2.,4.,1.5)
    rules=dict(bounds_source=str((walks.OUT/"protocol.json").relative_to(FIELD)), train_purge_us=walks.GAP,
        ratio_selection_sha256=sha256(rpath.read_bytes()).hexdigest(),
        erasure_selection_sha256=sha256(epath.read_bytes()).hexdigest(),
        walk_selection_sha256=sha256((walks.OUT/"protocol.json").read_bytes()).hexdigest(),
        ratio_step=700,ratio_gain=2.,erasure_width_m=4.,erasure_gain=1.5,
        source="Original four independent fold-exclusive domain, ordinal, reference transport and ordinal-continuation refits.",
        test="All 180 consecutive held walk epochs, split into four 45-s blocks; no split or model selection.",
        secondary="Report all predeclared walk strata including inside/outside and epochs absent from both prior test registries.",
        paired_uncertainty="Exact enumeration of 4^4 paired bootstrap resamples of whole 45 s blocks for p50, mean, RMSE, p95, p99 and maximum. Also report leave-one-block-out changes and paired win count. Intervals are descriptive across four blocks of one outing.",
        model_inputs="Per-query radio history and surveyed geometry. Held labels are replaced by NaN before field fitting or inference. Absolute time is consumed only for the known hop schedule, training pair exclusions, split auditing and joins.")
    file=OUT/"protocol.json"
    if file.exists():assert json.loads(file.read_text())==rules
    else:walks.save_json(file,rules)
    return protocol,sel,esel


def fit_blocks(blocks):
    protocol,sel,esel=locked()
    # The immutable archive uses measured positions only to build the fitting registry.
    # A future test fix has no effect on a training label that passes walks.parts' strict time guards.
    captures=host_domain_capture.fileset()
    for b in blocks:
        cap,trcap=walks.parts(captures,b,protocol)
        rows=sorted(cap["rows"]+trcap["rows"],key=lambda r:r[0])
        ds=pack(rows)
        tr=np.flatnonzero((ds["role"]=="train") & ~ds["pseudo"])
        q=np.flatnonzero(ds["role"]=="test")
        times=ds["t"][q]
        with np.load(walks.OUT/f"block{b}/predictions.npz") as dm, np.load(walks.OUT/f"block{b}/ordinal_predictions.npz") as o:
            np.testing.assert_array_equal(dm["epochs"],times)
            np.testing.assert_array_equal(o["epochs"],times)
            base=.75*(o["transported"]+o["continued"]-o["original"])+.25*dm["pred"]
        with np.load(walks.OUT/"predictions.npz") as old:
            ix=old["block"]==b
            np.testing.assert_array_equal(old["epochs"][ix],times)
            np.testing.assert_allclose(old["active"][ix],base,atol=1e-8,rtol=0)
        # Prevent arbitrary downstream accesses from silently consuming held positions.
        ds["xy"][q]=float("nan")
        n,k,l=erasure.prepare(ds)
        sy,w,prob,coef=erasure.train_support(ds,tr,n,k,l)
        prior=erasure.predict(sy,w,prob,tr,q,n,k,base,esel["width"])[esel["gain"]]
        grid,ll=ratio.fit(f"block{b}",ds,tr,inputs(ds,tr),q,(sel["step"],),ds["site"][tr[0]],output=OUT)
        pred=ratio.estimate(grid,ll[sel["step"]],prior,sel["gain"])
        assert np.isfinite(pred).all()
        np.savez_compressed(OUT/f"block{b}.npz",epochs=times,prior=base,erasure=prior,pred=pred,training_epochs=ds["t"][tr],coef=coef)
        print("completed block",b,len(q),len(tr),flush=True)


def metric_vectors(error):
    return np.array([np.median(error),error.mean(),np.sqrt((error**2).mean()),*np.quantile(error,[.95,.99]),error.max()])


def aggregate():
    locked()
    banks=[]
    for b in range(4):
        with np.load(OUT/f"block{b}.npz") as f:banks.append(dict(f))
    times=np.concatenate([z["epochs"] for z in banks])
    pred,prior,er=[np.concatenate([z[k] for z in banks]) for k in ("pred","prior","erasure")]
    with np.load(walks.OUT/"predictions.npz") as orig:
        np.testing.assert_array_equal(times,orig["epochs"])
        np.testing.assert_allclose(prior,orig["active"])
        truth,fold,inside,speed,fresh=[orig[k] for k in ("truth","block","inside","speed","distinct_test")]
    assert len(times)==len(set(times))==180
    np.savez_compressed(OUT/"predictions.npz",epochs=times,truth=truth,base=prior,erasure=er,pred=pred,block=fold,
                        inside=inside,speed=speed,outside_both_registries=fresh)
    groups=dict(full=np.ones(180,dtype=bool),outside_prior_test_registries=fresh,
                inside_anchors=inside,outside_anchors=~inside,under_0p25=speed<.25,
                speed_0p25_to_1=(speed>=.25)&(speed<1),speed_at_least_1=speed>=1)
    groups.update({f"block{b+1}":fold==b for b in range(4)})
    results={}
    for label,g in groups.items():
        e0,e1=[np.linalg.norm(p[g]-truth[g],axis=1) for p in (prior,pred)]
        results[label]=dict(count=int(g.sum()),base=report(prior[g],truth[g]),erasure=report(er[g],truth[g]),
                            new=report(pred[g],truth[g]),paired_wins=int((e1<e0).sum()),paired_ties=int((e1==e0).sum()))
    e0,e1=[np.linalg.norm(p-truth,axis=1) for p in (prior,pred)]
    names=("p50","mean","rmse","p95","p99","max")
    permutations=list(product(range(4),repeat=4))
    def delta(idx):return metric_vectors(e1[idx])-metric_vectors(e0[idx])
    dd=np.array([delta(np.concatenate([np.flatnonzero(fold==j) for j in cells])) for cells in permutations])
    lod=np.array([delta(fold!=b) for b in range(4)])
    all_delta=delta(np.arange(len(fold)))
    interval={name:dict(full=float(all_delta[j]),paired_block_percentile_95=np.quantile(dd[:,j],[.025,.975]).tolist(),
                        leave_one_block_out=lod[:,j].tolist()) for j,name in enumerate(names)}
    walks.save_json(OUT/"results.json",dict(groups=results,paired_change_new_minus_old=interval))
    lines=["# Frozen location-ratio update on four held walk blocks","",
        "This checks four consecutive 45 s parts of the marked field walk. Each part uses its own previously refitted ordinal/domain estimate as a prior, a separately refitted training-only scheduled-packet erasure likelihood, and two newly trained field ratio models. All settings come verbatim from the spatial validation choices (700 updates, gain 2.0, erasure width 4 m and gain 1.5). The two additional layers use only measured training fixes. Position labels for the held part are replaced with NaN before the fit. Only the scoring step uses those positions as targets. Each fold preserves the preceding study’s label/clock exclusions. A sample’s features contain at most one second of causal RF. The ensemble uses no route or speed input.","",
        "Metric entries below are metres. Win counts compare the new final location-ratio estimates to the previous 1.81 m spatial model. The JSON also reports the intervening erasure-only model.", "",
        "| Cohort | n | Earlier p50 | New p50 | Earlier p95 | New p95 | Earlier p99 | New p99 | Earlier max | New max | Earlier RMSE | New RMSE | New wins |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,z in results.items():
        vals=[z[k][m] for m in ("p50","p95","p99","max","position_rmse") for k in ("base","new")]
        lines.append(f"| {name.replace('_',' ')} | {z['count']} | "+" | ".join(f"{v:.3f}" for v in vals)+f" | {z['paired_wins']} |")
    lines+=["","Negative changes favor the location-ratio update. The 95% ranges enumerate all 256 paired resamplings of four whole 45 s blocks; four blocks from one walk give limited precision and no independent-day replication.", "",
        "| Metric | Change | 95% paired-block range | Omit one block, range |","|---|---:|---:|---:|"]
    for name,z in interval.items():
        ci=z['paired_block_percentile_95']; leave=z['leave_one_block_out']
        lines.append(f"| {name} | {z['full']:+.3f} | {ci[0]:+.3f} to {ci[1]:+.3f} | {min(leave):+.3f} to {max(leave):+.3f} |")
    lines+=["","The four fits use the five other captures and time-separated portions of the same walk. This is a within-outing transfer diagnostic. It complements the 38 held location-cell epochs and 59 strictly later epochs. It does not represent a new field session or a forward-only online calibration of the entire walk.","",
        "Reproduce from the archive workspace with all upstream field and walk-fold artifacts present.","","~~~sh",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2",
        "driver=$ARCHIVE/variants/host_location_ratio_walk.py",
        'python "$driver" fit','python "$driver" report',"~~~",""]
    (OUT/"README.md").write_text("\n".join(lines))
    print("Full walk",results["full"],"paired uncertainty",interval,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["fit","report","declare"])
    p.add_argument("--folds",type=int,nargs="+",default=range(4))
    args=p.parse_args();torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    if args.mode=="fit":fit_blocks(args.folds)
    elif args.mode=="report":aggregate()
    else:locked()
