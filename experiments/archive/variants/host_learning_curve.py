"""Location-cell learning curve for the frozen 200-step field ordinal estimator."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

import host_ordinal as ordinal
from host_sim_metric import FIELD,prepared
from host_mixture import frozen_features

OUT=FIELD/"host-learning-curve"
SEEDS=(17,1021,2909,7919)
FRACTIONS=(.25,.5,.75,1.)
NAMES=("p50","position_rmse","p95","p99","max")


def nested_cells(xy,seed):
    cells=np.unique(np.floor(xy/2).astype(int),axis=0)
    # Rotate among four geographic quadrants in proportion to the available cells.
    center=np.median(cells,axis=0)
    strata=(cells[:,0]>=center[0]).astype(int)+2*(cells[:,1]>=center[1])
    rng=np.random.default_rng(seed)
    groups=[rng.permutation(cells[strata==q],axis=0) for q in range(4)]
    totals=np.array(list(map(len,groups)))
    used=np.zeros(4,int)
    order=[]
    for n in range(len(cells)):
        deficit=(n+1)*totals/totals.sum()-used
        deficit[used==totals]=-np.inf
        q=rng.choice(np.flatnonzero(deficit==deficit.max()))
        order.append(tuple(groups[q][used[q]]));used[q]+=1
    return order


def run(part):
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    data=prepared(chrono=(part=="chronology"))
    eligible=np.flatnonzero((data["role"]=="train")&~data["pseudo"])
    test=np.flatnonzero(data["role"]=="test")
    val=np.flatnonzero(data["role"]=="validation")
    evals={"temporal_test" if part=="chronology" else "spatial_test":test}
    if len(val):evals["spatial_validation"]=val
    query=np.concatenate(list(evals.values()))
    xy=data["xy"].numpy()
    positions=xy[eligible]
    cell_list=list(map(tuple,np.floor(positions/2).astype(int)))
    # Precompute outputs of the two synthetic-only frozen encoders. No field-fitted
    # preprocessing is cached: the original fit recomputes it on each subset.
    blocks=frozen_features(data)
    ordinal.frozen_features=lambda _data:blocks
    result=[]
    for seed in SEEDS:
        order=nested_cells(positions,seed)
        old=set()
        for fraction in FRACTIONS:
            if fraction==1 and seed!=SEEDS[0]:continue
            n=round(len(order)*fraction)
            cells=set(order[:n])
            assert old<=cells
            old=cells
            tr=eligible[[c in cells for c in cell_list]]
            altered=dict(data)
            altered["role"]=data["role"].copy()
            altered["role"][eligible]="dropped"
            altered["role"][tr]="train"
            assert abs(data["t"][tr,None]-data["t"][query]).min()>=1e6
            with np.load(ordinal.OUT/f"{part}.npz") as original:
                np.testing.assert_array_equal(data["t"][test],original["epochs"])
            pred=ordinal.fit(altered,query,(200,))[200]
            if fraction==1:
                with np.load(ordinal.OUT/f"{part}.npz") as original:
                    np.testing.assert_allclose(pred[:len(test)],original["standalone"],atol=.0001,rtol=0)
            summaries={}
            p=0
            for label,indices in evals.items():
                pts=pred[p:p+len(indices)]
                dist=cdist(xy[indices],xy[tr]).min(1)
                scores=ordinal.report(pts,xy[indices]);scores["median_nearest_train_m"]=float(np.median(dist))
                summaries[label]=scores
                p+=len(indices)
            item=dict(seed=seed,fraction=fraction,train_epochs=len(tr),train_cells=len(cells),
                      train_hull_m2=float(ConvexHull(positions[[c in cells for c in cell_list]]).volume),
                      chosen_cells=[list(map(int,c)) for c in sorted(cells)],metrics=summaries)
            np.savez_compressed(OUT/f"{part}-{seed}-{n}.npz",epochs=data["t"][query],truth=xy[query],pred=pred,
                                train_epochs=data["t"][tr])
            result.append(item)
            print(part,seed,fraction,len(tr),[(k,round(v["p50"],2)) for k,v in summaries.items()],flush=True)
    (OUT/f"{part}.json").write_text(json.dumps(result,indent=2)+"\n")


def summary():
    runs={p:json.loads((OUT/f"{p}.json").read_text()) for p in ("spatial","chronology")}
    records=[]
    for part,results in runs.items():
        for split in results[0]["metrics"]:
            for fraction in FRACTIONS:
                pool=[item for item in results if item["fraction"]==fraction]
                def collect(key):
                    return [v[key] if key in v else v["metrics"][split][key] for v in pool]
                metrics={}
                for field in ["train_epochs","train_cells","train_hull_m2","median_nearest_train_m",*NAMES]:
                    arr=np.asarray(collect(field))
                    metrics[field]=dict(median=float(np.median(arr)),min=float(arr.min()),max=float(arr.max()))
                records.append(dict(part=part,split=split,fraction=fraction,runs=len(pool),metrics=metrics))
    gain={}
    for p,results in runs.items():
        for split in results[0]["metrics"]:
            baseline=next(r for r in results if r["fraction"]==1)["metrics"][split]
            prev=[r for r in results if r["fraction"]==.75]
            gain[split]={key:[r["metrics"][split][key]-baseline[key] for r in prev] for key in NAMES}
    res=dict(steps=200,training_seeds=ordinal.SEEDS,subset_seeds=SEEDS,estimator="two-seed standalone ordinal",
             summary=records,paired_error_decrease_from_75_to_100_percent_m=gain)
    (OUT/"summary.json").write_text(json.dumps(res,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=["spatial","chronology","summary"])
    args=parser.parse_args()
    if args.part=="summary":summary()
    else:run(args.part)
