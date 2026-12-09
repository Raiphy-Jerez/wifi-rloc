"""Infer position from RF by integrating a learned spatial signature over unknown course."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from combined_history import ROOT, OUT as BASE, load_sources, transform, reference, evaluate

OUT = ROOT / "host-direction"
ANGLES = np.arange(12) * (2 * np.pi / 12)
COURSE = np.vstack([np.c_[np.cos(ANGLES), np.sin(ANGLES)], [0, 0]])
PRIOR = np.r_[np.full(12, .8 / 12), .2]


def training_velocity(times, interp, paths):
    # Only access velocity for times explicitly selected for model training.
    times = np.asarray(times)
    measured = set(times[~interp])
    velocity = {}
    for path in paths:
        with np.load(path) as episode:
            t = episode["elapsed_us"]
            i = np.flatnonzero(np.isin(t, list(measured)))
            rows = episode["target"][i]
        for epoch, row in zip(t[i], rows):
            velocity[int(epoch)] = row[2:]
    stamps = np.array(sorted(velocity))
    out = []
    for t, extra in zip(times, interp):
        if not extra:
            out.append(velocity[t])
            continue
        j = np.searchsorted(stamps, t)
        left, right = stamps[j-1], stamps[j]
        assert 0 < (right-left) <= 1050000 and left < t < right
        fraction = (t - left - 5000) / (right-left)
        out.append((1-fraction)*velocity[left]+fraction*velocity[right])
    vel = np.stack(out)
    # Slow walking is a weak heading observation and supplies mostly static RF context.
    speed = np.linalg.norm(vel, axis=1)
    return vel / np.maximum(speed, .45)[:, None] * np.clip((speed[:, None]-.10)/.35,0,1)


def frequency_scaling(train, others):
    blocks = {"signal":1., "fading":.35, "shape":.15}
    all_rf = [r[3] for r in train+others]
    result, slices = [], {}
    start = 0
    for key, weight in blocks.items():
        block = np.stack([r[key] for r in all_rf])
        sample = block[:len(train)]
        lower, upper = np.quantile(sample, [.1,.9],axis=0)
        median, scale = np.median(sample, axis=0), np.maximum((upper - lower)/2.56, .025 if key=="shape" else 1.)
        if key == "signal":
            median,scale=0.,5.
        result.append(np.sqrt(weight) * transform(block,median,scale,key))
        stop = start + block.shape[1]
        slices[key] = slice(start,stop)
        start = stop
    return np.concatenate(result,axis=1), slices


def build_surface(train_xy, motion, rf, grid, occupancy, params):
    width, direction, ridge = params
    trend = np.average(rf, axis=0, weights=1/occupancy)
    dspace = cdist(train_xy,train_xy,"sqeuclidean")
    spatial = np.exp(-dspace/(2*width**2))
    # Cosine and sine of walking course, plus 2nd angular harmonic of the dipole pattern.
    def harmonics(u):
        c,s = u.T
        return np.c_[c,s,.7*(c*c-s*s),1.4*c*s]
    basis = harmonics(motion)
    gram = spatial * (1 + direction*(basis @ basis.T))
    weights = solve(gram + np.diag(ridge * occupancy), rf-trend, assume_a="pos")
    grid_kernel = np.exp(-cdist(grid,train_xy,"sqeuclidean")/(2*width**2))
    coefficients = np.vstack([np.ones(len(basis)), basis.T * direction])
    # Precompute linear combinations at each candidate coordinate, then combine for each heading.
    maps = np.array([grid_kernel @ (w[:,None]*weights) for w in coefficients])
    queries = np.c_[np.ones(len(COURSE)), harmonics(COURSE)]
    return (np.einsum('ok,kgf->gof', queries,maps) + trend).astype(np.float32)


def grid_mean(observations, grid, model, noise, prior, prior_sigma):
    flat = model.reshape(-1, model.shape[-1])
    costs = cdist(observations, flat, 'sqeuclidean').reshape(len(observations),len(grid),len(COURSE))
    ll = logsumexp(-costs/(2*noise*noise) + np.log(PRIOR), axis=2)
    if prior_sigma:
        ll -= cdist(prior,grid,'sqeuclidean')/(2*prior_sigma**2)
    p = np.exp(ll - ll.max(axis=1, keepdims=True))
    return (p @ grid) / p.sum(axis=1,keepdims=True)


def main():
    OUT.mkdir(exist_ok=True)
    rows, coords, audit = load_sources()
    train = [r for r in rows if r[1] == "train"]
    val = [r for r in rows if r[1] == "validation"]
    test = [r for r in rows if r[1] == "test"]
    stamps = np.array([r[0] for r in train])
    xy = np.stack([coords[t] for t in stamps])
    interp = np.array([r[2] for r in train])
    files = json.loads((ROOT / "field-splits.json").read_text())["splits"]["all"]
    motion = training_velocity(stamps,interp,files)
    x, _ = frequency_scaling(train, val+test)
    z, zv, zt = np.split(x,[len(train),len(train)+len(val)])
    cells = [tuple(c) for c in np.floor(xy/2)]
    counts = Counter(cells)
    penalty = np.sqrt([counts[c] for c in cells])/np.where(interp,.35,1.)
    axes = [np.arange(v.min()-1,v.max()+1,.50) for v in xy.T]
    grid = np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
    grid = grid[cdist(grid,xy).min(axis=1)<=3.]
    tval = np.array([r[0] for r in val])
    ttest = np.array([r[0] for r in test])
    valid_xy = reference(tval,"validation")
    with np.load(BASE / "predictions.npz") as previous:
        np.testing.assert_array_equal(previous["val_epochs"],tval)
        np.testing.assert_array_equal(previous["epochs"],ttest)
        priorv, priort = previous["val_pred"],previous["pred"]
    best = None
    for width in (1.5,3.,5.):
        for direction in (0.,.7,2.):
            for ridge in (.08,.4):
                params=(width,direction,ridge)
                surf=build_surface(xy,motion,z,grid,penalty,params)
                for noise in (.11,.22,.4):
                    for prior_sigma in (0,2,4):
                        p = grid_mean(zv,grid,surf,noise,priorv,prior_sigma)
                        metrics = evaluate(p,valid_xy)
                        if best is None or metrics["selection_score"] < best[0]:
                            best = metrics["selection_score"], dict(width_m=width,course_weight=direction,
                                ridge=ridge,rf_noise=noise,base_prior_sigma_m=prior_sigma), metrics, p, surf
    _,cfg,metrics,pv,surf = best
    (OUT/"selection.json").write_text(json.dumps(dict(configuration=cfg,validation=metrics),indent=2))
    p=grid_mean(zt,grid,surf,cfg["rf_noise"],priort,cfg["base_prior_sigma_m"])
    truth=reference(ttest,"test")
    stats=evaluate(p,truth)
    np.savez_compressed(OUT/"predictions.npz",epochs=ttest,pred=p,truth=truth,val_epochs=tval,val_pred=pv,val_truth=valid_xy)
    (OUT/"results.json").write_text(json.dumps(dict(configuration=cfg,validation=metrics,test=stats,
        training=len(train), moving_train=int((np.linalg.norm(motion,axis=1)>.8).sum()),audit=audit),indent=2))
    print(cfg,metrics,stats)


if __name__=="__main__":
    main()
