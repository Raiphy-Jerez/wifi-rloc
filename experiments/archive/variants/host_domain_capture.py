"""Six independent whole-capture refits of the frozen two-seed domain recipe."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch

import host_sim_metric_extend as extend
from host_domain import OUT,SEEDS,summarize,corrections,adapt
from host_sim_metric import FIELD,Encoder,fit_field,prepared,pack,packet_features,geometry,train_epoch,evaluate
from host_spectral import chrono_labels

WORK=OUT/"whole-capture"


def fileset():
    paths=json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]
    captures=[]
    for path in paths:
        with np.load(path) as d:
            ts=d["elapsed_us"]; target=d["target"]; feat,seen=packet_features(d)
            anchors=geometry(d)
        name=Path(path).parent.name
        mapping=chrono_labels(ts,target,"train")
        yorder=anchors[:,1].argsort()
        order=np.r_[yorder[:2][np.argsort(anchors[yorder[:2],0])],yorder[2:][np.argsort(anchors[yorder[2:],0])]]
        allrows=[]
        for i,t in enumerate(ts):
            if int(t) not in mapping: continue
            lo=max(i-39,0); gaps=np.flatnonzero(np.diff(ts[lo:i+1])!=25000)
            if len(gaps): lo+=gaps[-1]+1
            if i-lo<15 or not seen[i-15:i+1].any(0).all(): continue
            _,interp,xy=mapping[int(t)]
            w=np.zeros((40,4,feat.shape[-1]),np.float32)
            w[-(i-lo+1):]=feat[lo:i+1][:,order]
            allrows.append((int(t),"train",interp,xy,w,anchors[order]))
        captures.append(dict(name=name,rows=allrows,ts=set(ts)))
    return captures


def fit_k(k,captures,sim,big,sim_stats):
    cap=captures[k]
    dst=WORK/cap["name"]; dst.mkdir(parents=True,exist_ok=True)
    train=[r for j,c in enumerate(captures) if j!=k for r in c["rows"]]
    test=[(t,"test",pseudo,xy,w,a) for t,_,pseudo,xy,w,a in cap["rows"] if not pseudo]
    tr_frames=set.union(*(c["ts"] for j,c in enumerate(captures) if j!=k))
    assert not (tr_frames & cap["ts"])
    data=pack(sorted(train+test,key=lambda r:r[0]))
    te=np.flatnonzero(data["role"]=="test")
    if (dst/"predictions.npz").exists():
        return
    field_stats,fr=summarize(data,field=True)
    transform=corrections(sim_stats,field_stats)
    np.savez_compressed(dst/"conditional-transform.npz",channel=transform[0],ranges=transform[1],region=transform[2])
    preds=[]
    for seed in SEEDS:
        cfg=json.loads((OUT/"region"/f"spatial-{seed}-selection.json").read_text())
        # Every field-dependent global checkpoint starts from a random init on this fold.
        extend.OUT=dst
        net=extend.pretrain_partition(big,data,seed,"fold")
        torch.manual_seed(seed)
        augmented=adapt(sim,transform,"region",seed)
        opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.002)
        ids=np.arange(len(augmented["role"]))
        rng=np.random.default_rng(934+seed)
        for _ in range(6):train_epoch(net,opt,augmented,ids,rng)
        ep,method,state,_,_,pred=fit_field(net,data,[cfg["epoch"]],seed,True,cfg["method"])
        torch.save(state,dst/f"fold-{seed}-model.pt")
        if method=="readout":extend.pack_readout(net,data,seed,"fold")
        preds.append(pred)
    truth=data["xy"][te].numpy()
    pred=np.mean(preds,axis=0)
    res=dict(held_out_capture=cap["name"],training_captures=[c["name"] for j,c in enumerate(captures) if j!=k],
             training_observed=sum(not r[2] for r in train),training_interpolated=sum(r[2] for r in train),
             test_count=len(te),global_calibration_training_windows=len(train),
             conditional_calibration_measured_only=sum(not r[2] for r in train),shared_raw_frames=0,
             training_capture_frames=len(tr_frames),held_out_capture_frames=len(cap["ts"]),
             test=evaluate(pred,truth))
    np.savez_compressed(dst/"predictions.npz",epochs=data["t"][te],truth=truth,pred=pred,pred_seeds=np.stack(preds))
    (dst/"metrics.json").write_text(json.dumps(res,indent=2))
    print(cap["name"],res,flush=True)


def aggregate(captures):
    folds=[];pred=[];truth=[];times=[];names=[]
    for c in captures:
        folder=WORK/c["name"]
        folds.append(json.loads((folder/"metrics.json").read_text()))
        with np.load(folder/"predictions.npz") as f:
            pred.extend(f["pred"]); truth.extend(f["truth"]); times.extend(f["epochs"])
            names.extend([c["name"]]*len(f["epochs"]))
    idx=np.argsort(times); times=np.array(times)[idx];names=np.array(names)[idx]
    truth=np.array(truth)[idx]; pred=np.array(pred)[idx]
    assert len(times)==len(set(times))==352
    with np.load(FIELD/"combined-history/whole-capture-predictions.npz") as ref:
        j=np.argsort(ref["epochs"])
        np.testing.assert_array_equal(times,ref["epochs"][j]);np.testing.assert_array_equal(names,ref["fold"][j])
        np.testing.assert_allclose(truth,ref["truth"][j])
    selection=OUT/"selection.json"
    result=dict(selected=json.loads(selection.read_text())["selected"],selection_sha256=sha256(selection.read_bytes()).hexdigest(),
                note="Each fold retrains both synthetic initializations with calibration derived only from five other captures. The surveyed site geometry is shared. Recipe selected on previously studied location split in same outing.",
                pooled=evaluate(pred,truth),longest=max(folds,key=lambda entry:entry["test_count"]),folds=folds)
    np.savez_compressed(OUT/"whole-capture-predictions.npz",epochs=times,truth=truth,pred=pred,fold=names)
    (OUT/"whole-capture-results.json").write_text(json.dumps(result,indent=2))
    print("POOLED",result["pooled"],"LONGEST",result["longest"]["test"],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folds",nargs="*",type=int,default=list(range(6)))
    p.add_argument("--aggregate-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    captures=fileset()
    if not args.aggregate_only:
        sim=prepared(sim=True)
        big=extend.extended_sim()
        sim_stats,_=summarize(sim)
        for k in args.folds:
            fit_k(k,captures,sim,big,sim_stats)
    if all((WORK/c["name"]/"metrics.json").exists() for c in captures):
        aggregate(captures)


if __name__=="__main__":
    main()
