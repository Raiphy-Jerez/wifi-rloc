"""Evaluate whether five saved model families contain complementary spatial information."""
from pathlib import Path
import json

import numpy as np
from scipy.spatial import ConvexHull, QhullError

HERE=(Path.cwd() / "analysis")
SITE=Path.cwd() / "spatial"

# These represent different fitted families, fixed for all three evaluations.
MODELS={
    "packet": ("host-sim-metric/synthetic-spatial-predictions.npz","host-sim-metric/synthetic-chrono-predictions.npz"),
    "calibrated": ("host-domain/spatial-predictions.npz","host-domain/chrono-predictions.npz"),
    "ordinal": ("host-ordinal/spatial.npz","host-ordinal/chronology.npz"),
    "balanced": ("host-geometric-loss/spatial.npz","host-geometric-loss/chrono.npz"),
    "masked_rf": ("host-pretrain/pretrained-spatial.npz","host-pretrain/pretrained-chronology.npz"),
}


def xy_hull_distance(points,target):
    try:
        hull=ConvexHull(points)
        if np.max(hull.equations[:,:2]@target+hull.equations[:,2]) <= 0:
            return 0.
        points=points[hull.vertices]
    except QhullError:
        pass
    segments=np.roll(points,-1,axis=0)-points
    t=np.clip(((target-points)*segments).sum(axis=1)/np.maximum((segments*segments).sum(1),1e-12),0,1)
    return float(np.linalg.norm(target-points-t[:,None]*segments,axis=1).min())


def metrics(e):
    return dict(n=len(e),median=float(np.median(e)),p95=float(np.percentile(e,95)),
                p99=float(np.percentile(e,99)),max=float(e.max()),within_1m=int((e<=1).sum()))


def main():
    records={}
    for j,tag in enumerate(("spatial","chrono")):
        ps={}
        epoch,truth=None,None
        for label,files in MODELS.items():
            with np.load(SITE/files[j]) as f:
                e,xy,p=f["epochs"],f["truth"],f["pred"]
                if epoch is None: epoch,truth=e.copy(),xy.copy()
                np.testing.assert_array_equal(epoch,e)
                np.testing.assert_allclose(truth,xy,atol=1e-5)
                ps[label]=p
        v=np.stack(list(ps.values()))
        errs=np.linalg.norm(v-truth[None],axis=-1)
        center=np.mean(v,axis=0)
        spread=np.sqrt(np.mean(np.sum((v-center[None])**2,axis=2),axis=0))
        hull=np.array([xy_hull_distance(x,y) for x,y in zip(v.transpose(1,0,2),truth)])
        records[tag]=dict(
            individual={k:metrics(e) for k,e in zip(ps,errs)},
            actual_unweighted_mean=metrics(np.linalg.norm(truth-center,axis=1)),
            oracle_selecting_best_per_fix=metrics(errs.min(0)),
            oracle_convex_weights_per_fix=metrics(hull),
            median_model_spread=float(np.median(spread)))
    out=dict(caution="The two oracle rows use the true position to choose a different answer for each fix. They describe a limit of these particular saved predictions. They are not localization scores.",partitions=records)
    (HERE/"model-disagreement.json").write_text(json.dumps(out,indent=2)+"\n")
    for k,v in records.items():
        print(k,{m:v[m] for m in ("actual_unweighted_mean","oracle_selecting_best_per_fix","oracle_convex_weights_per_fix")})


if __name__=="__main__": main()
