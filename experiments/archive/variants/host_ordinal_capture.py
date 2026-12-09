"""Refit the frozen ordinal recipe for each complete field capture."""

import json
from hashlib import sha256

import numpy as np
import torch

from host_domain_capture import fileset
from host_ordinal import OUT,FIELD,SEEDS,fit,report as score
from host_sim_metric import pack


def matched(blended,ordinary,ordinal,truth):
    return dict(blend=score(blended,truth),conditional_calibration=score(ordinary,truth),ordinal=score(ordinal,truth),
                closer=int((np.linalg.norm(blended-truth,axis=1)<np.linalg.norm(ordinary-truth,axis=1)).sum()))


def main():
    torch.set_num_threads(2)
    selection=OUT/"selection.json";recipe=json.loads(selection.read_text())["selected"]
    step,frac=recipe["step"],recipe["ordinal_fraction"]
    assert step==200 and frac==.75
    captures=fileset()
    baseline=FIELD/"host-domain/whole-capture-predictions.npz"
    with np.load(baseline) as s:
        truth=s["truth"];t=s["epochs"];fold=s["fold"];prior=s["pred"]
    assert len(t)==len(set(t))==352
    full=np.empty_like(prior,dtype=float); records=[]
    for k,cap in enumerate(captures):
        tr=[r for j,other in enumerate(captures) if j!=k for r in other["rows"] if not r[2]]
        te=[(ts,"test",False,xy,w,a) for ts,_,pseudo,xy,w,a in cap["rows"] if not pseudo]
        training_ts=set.union(*(other["ts"] for j,other in enumerate(captures) if j!=k))
        assert training_ts.isdisjoint(cap["ts"])
        data=pack(sorted(tr+te,key=lambda r:r[0]))
        h=np.flatnonzero(data["role"]=="test")
        ix=np.flatnonzero(fold==cap["name"])
        np.testing.assert_array_equal(data["t"][h],t[ix]);np.testing.assert_allclose(data["xy"][h].numpy(),truth[ix])
        p=fit(data,h,[step])[step]
        full[ix]=p
        blend=frac*p+(1-frac)*prior[ix]
        row=dict(fold=cap["name"],held_count=len(ix),support=len(tr),shared_rf_frames=0,**matched(blend,prior[ix],p,truth[ix]))
        records.append(row);print(cap["name"],len(ix),row["blend"]["p50"],flush=True)
    blend=frac*full+(1-frac)*prior
    report=dict(steps=step,ordinal_fraction=frac,seeds=SEEDS,selection_sha256=sha256(selection.read_bytes()).hexdigest(),
                domain_baseline_sha256=sha256(baseline.read_bytes()).hexdigest(),folds=records,
                pooled=matched(blend,prior,full,truth))
    (OUT/"whole-capture.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(OUT/"whole-capture.npz",epochs=t,fold=fold,truth=truth,pred=blend,ordinal=full,baseline=prior)
    print(json.dumps(report["pooled"],indent=2))


if __name__=="__main__":
    main()
