"""Evaluate additional local-meter fixed-reference labels against frozen split guards."""
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from combined_history import ROOT,OUT as BASE,features,descriptors,transform,load_sources,evaluate,reference
from combined_history_chronology import windows

OUT=ROOT/"host-extra-labels"


def scan():
    with (ROOT/"spatial-split.csv").open() as stream:
        labels={int(r["elapsed_us"]):r for r in csv.DictReader(stream)}
    protected=[r for r in labels.values() if r["role"]!="train"]
    banned_xy=np.asarray([[float(r["x_m"]),float(r["y_m"])] for r in protected])
    banned_frames=set().union(*(set(range(int(r["elapsed_us"])-975000,int(r["elapsed_us"])+1,25000)) for r in protected))
    cells={(int(r["cell_x"]),int(r["cell_y"])) for r in labels.values() if r["role"]=="train"}
    candidates=[]
    counts=Counter()
    for episode in sorted((ROOT/"field-blocks").glob("*/episode.npz")):
        run = episode.parent.name
        with np.load(episode) as d:
            ts,raw,mask=d["elapsed_us"],d["raw"][:,:4],d["mask"][:,:4]
            ch,signal=d["channel"],np.rint(d["meta"][:,:4,0]*100)
        with episode.with_name("supplemental-fixes.csv").open() as stream:
            fixes = list(csv.DictReader(stream))
        for fix in fixes:
            if int(fix["fix"]) != 4:
                continue
            t = int(fix["elapsed_us"]) - 5000
            xy = np.array([float(fix["x_m"]), float(fix["y_m"])])
            if t in labels:
                counts["already_in_frozen_assignment"]+=1
                continue
            j=np.searchsorted(ts,t)
            if j<15 or j==len(ts) or ts[j]!=t:
                counts["outside_eligible_recorded_RF_time"]+=1
                continue
            low=max(0,j-39)
            gaps=np.flatnonzero(np.diff(ts[low:j+1])!=25000)
            if len(gaps): low+=1+gaps[-1]
            if j-low+1<16 or not mask[j-15:j+1].any(0).all():
                counts["insufficient_RF_history"]+=1
                continue
            s=slice(low,j+1)
            guard=float(np.min(np.linalg.norm(banned_xy-xy,axis=1)))
            if tuple(np.floor(xy/2).astype(int)) not in cells or guard < .65 or not set(ts[s]).isdisjoint(banned_frames):
                counts["frozen_split_guard"]+=1
                continue
            v=features(signal[s],mask[s],ch[s],descriptors(raw[s]))
            assert v is not None
            candidates.append((int(t),xy,False,v,run,guard))
            counts["extra_fixed_training"]+=1
    report=dict(fixed_disposition=counts,
                recovered=[dict(rf_elapsed_us=r[0],site_xy_m=r[1].tolist(),run=r[4],
                                spatial_guard_to_protected_m=r[5]) for r in candidates])
    return candidates,report


def predict(train,test,recipe):
    xy=np.stack([t[1] for t in train])
    aug=np.array([t[2] for t in train])
    cells=list(map(tuple,np.floor(xy/2)))
    n=Counter(cells)
    penalty=np.sqrt([n[c] for c in cells])/np.where(aug,.35,1.)
    blocks=[]
    for k,w in recipe["mix"].items():
        v=np.stack([r[3][k] for r in train+test]); tr=v[:len(train)]
        center=np.median(tr,axis=0)
        lo,hi=np.percentile(tr,[10,90],axis=0)
        scale=np.maximum((hi-lo)/2.56,.025 if k=="shape" else 1.)
        if k=="signal": center,scale=0.,5.
        blocks.append(transform(v,center,scale,k)*np.sqrt(w))
    x=np.concatenate(blocks,axis=1)
    kernel=np.exp(-cdist(x,x[:len(train)],"sqeuclidean")/(2*recipe["width"]**2))
    trend=xy.mean(axis=0)
    co=solve(kernel[:len(train)]+np.diag(recipe["ridge"]*penalty),xy-trend,assume_a="pos")
    return kernel[len(train):]@co+trend


def main():
    OUT.mkdir(exist_ok=True)
    extra,report=scan()
    recipe=json.loads((BASE/"selection.json").read_text())["selection"]
    rows,coords,audit=load_sources()
    tr=[(r[0],coords[r[0]],r[2],r[3]) for r in rows if r[1]=="train"]
    held=[r for r in rows if r[1]=="test"]
    test=[(r[0],None,False,r[3]) for r in held]
    with np.load(BASE/"predictions.npz") as s:
        truth=s["truth"]; old=s["fingerprint_rssi"] if "fingerprint_rssi" in s else s["pred"]
        np.testing.assert_array_equal(s["epochs"],[r[0] for r in test])
    reproducible=predict(tr,test,recipe)
    np.testing.assert_allclose(reproducible,old,rtol=0,atol=1e-5)
    pred=predict(tr+[r[:4] for r in extra],test,recipe)
    report['spatial']=dict(baseline=evaluate(old,truth),augmented=evaluate(pred,truth),new_labels=len(extra))
    splits=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    chrono,tframes=windows(splits["train"],True)
    holdout,hframes=windows(splits["test"],False)
    assert tframes.isdisjoint(hframes)
    train_times=set()
    for p in splits["train"]:
        with np.load(p) as f:train_times.update(f["elapsed_us"])
    legit=[r[:4] for r in extra if r[0] in train_times]
    for r in legit:
        assert all(t in train_times for t in range(r[0]-975000,r[0]+1,25000))
    with np.load(BASE/"chronology-predictions.npz") as s:
        ctrue=s["truth"]; cold=s["pred"]
        np.testing.assert_array_equal(s["epochs"],[r[0] for r in holdout])
    np.testing.assert_allclose(predict(chrono,holdout,recipe),cold,rtol=0,atol=1e-5)
    cp=predict(chrono+legit,holdout,recipe)
    report['chronology']=dict(baseline=evaluate(cold,ctrue),augmented=evaluate(cp,ctrue),new_labels=len(legit))
    (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(OUT/"predictions.npz",epochs=[r[0] for r in test],truth=truth,pred=pred,
            chronology_epochs=[r[0] for r in holdout],chronology_truth=ctrue,chronology_pred=cp)
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
