"""Fit spatial RF signatures and invert them on the frozen field location split."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from location_fit import ROOT, NAMES, collect, encode, evaluate


def kernel(d2, sigma):
    return np.exp(-d2 / (2 * sigma**2))


def fit_surface(train_xy, train_rf, grid, sigma, ridge):
    prior = np.median(train_rf, axis=0)
    gain = solve(kernel(cdist(train_xy, train_xy, "sqeuclidean"), sigma)
                 + ridge * np.eye(len(train_xy)), train_rf - prior, assume_a="pos")
    return kernel(cdist(grid, train_xy, "sqeuclidean"), sigma) @ gain + prior


def infer(observed, surface, grid, width):
    score = cdist(observed, surface, "sqeuclidean")
    if width == 0:
        return grid[np.argmin(score, axis=1)]
    weight = np.exp(-(score-score.min(axis=1,keepdims=True)) / (2 * width**2))
    return weight @ grid / weight.sum(axis=1,keepdims=True)


def main():
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    windows=collect(paths)
    xy=np.asarray([r["xy"] for r in windows])
    times=np.asarray([r["time"] for r in windows])
    with (ROOT/"spatial-split.csv").open() as stream:
        role={int(r["elapsed_us"]):r["role"] for r in csv.DictReader(stream)}
    pieces={n:np.flatnonzero([role[t]==n for t in times]) for n in NAMES}
    train,val,test=[pieces[n] for n in NAMES]
    encoded=encode(windows,train)
    xs=[np.arange(xy[train,i].min()-1,xy[train,i].max()+1.01,.25) for i in range(2)]
    grid=np.stack(np.meshgrid(*xs),-1).reshape(-1,2)
    # Limit inference to the sampled footprint plus a small margin. This is a
    # same-site model whose survey is allowed to define its operating region.
    grid=grid[cdist(grid, xy[train]).min(1)<3.0]
    fits={}
    for name, cases in {
        "surface_rssi":[("anchor RSSI",{"rssi":1}),("anchor and hop RSSI",{"rssi":1,"hop":.3})],
        "surface_csi":[("anchor RSSI and CSI shape",{"rssi":1,"shape":.4}),
                       ("anchor/hop RSSI and CSI shape",{"rssi":1,"hop":.3,"shape":.4}),
                       ("CSI shape",{"shape":1})],
    }.items():
        best=None
        for variant,blocks in cases:
            feat=np.concatenate([encoded[b]*np.sqrt(w) for b,w in blocks.items()],axis=1)
            for sigma in (1.2,2.2,3.8,6):
                for ridge in (.08,.3,1):
                    surface=fit_surface(xy[train],feat[train],grid,sigma,ridge)
                    for width in (0,.13,.25,.45):
                        pred=infer(feat[val],surface,grid,width)
                        metric=evaluate(pred,xy[val])
                        score=metric["selection_score"]
                        if best is None or score<best[0]:
                            best=(score,feat,surface,dict(variant=variant,sigma=sigma,
                                                       ridge=ridge,width=width,validation=metric))
        fits[name]=best
    results={}
    pred={}
    for name,(_, feat,surface,details) in fits.items():
        pred[name]=infer(feat[test],surface,grid,details["width"])
        results[name]=dict(details,test=evaluate(pred[name],xy[test]))
    (ROOT/"surface-results.json").write_text(json.dumps(results,indent=2)+"\n")
    np.savez_compressed(ROOT/"surface-predictions.npz",epochs=times[test],truth=xy[test],**pred)
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
