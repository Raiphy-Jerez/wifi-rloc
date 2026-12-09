"""One-site fingerprint experiment with position bins reserved before model fitting."""

import csv
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from calibrate_rssi import (ACTIVE, FRAMES, K, fit, predict, evaluate, windows,
                            position_metrics)

ROOT = Path.cwd() / "spatial"
SOURCE = ROOT
WIDTH = 2.0
GAP = 0.65
SEED = 37
NAMES = ("train", "validation", "test")


def collect(paths):
    """Read the known-position histories and derive compact frequency fingerprints."""
    rssi_windows = windows(paths)
    by_time = {row["time"]: row for row in rssi_windows}
    for path in paths:
        with np.load(path) as data:
            for t in np.flatnonzero(np.isfinite(data["target"]).all(1)):
                row = by_time.get(int(data["elapsed_us"][t]))
                if row is None:
                    continue
                start = t - FRAMES + 1
                sl = slice(start, t + 1)
                rssi = data["meta"][sl, :4, 0] * 100
                seen = data["mask"][sl, :4]
                if not seen.any(axis=0).all():
                    continue
                channel = row["ch"]
                medians = np.array([np.median(rssi[seen[:, a], a]) for a in range(4)])
                residuals = np.zeros((4, 11))
                raw = data["raw"][sl, :4, :256].astype(float)
                h = raw[..., 1::2] + 1j * raw[..., ::2]
                # Remove receiver gain and affine phase before using spectral shape.
                spectral = []
                for b, indices in enumerate(ACTIVE):
                    active = h[..., indices + 64 * b]
                    magn = np.abs(active)
                    rel = np.log(np.maximum(magn / np.maximum(magn.mean(-1, keepdims=True), 1), .025))
                    groups = [part.mean(-1) for part in np.array_split(rel, 6, axis=-1)]
                    valid = (np.diff(K[indices])[:-1] == 1) & (np.diff(K[indices])[1:] == 1)
                    unit = active / np.maximum(magn, 1)
                    curvature = unit[..., 2:] * unit[..., :-2] * unit[..., 1:-1].conj() ** 2
                    extra = np.abs(1 - curvature[..., valid]).mean(-1)
                    spectral.extend(groups + [extra])
                shape = np.stack(spectral, axis=-1)
                channel_shape = np.zeros((4, 11, shape.shape[-1]))
                median_shape = np.stack([np.median(shape[seen[:, a], a], axis=0) for a in range(4)])
                for a in range(4):
                    for c in range(11):
                        present = (channel == c) & seen[:, a]
                        if present.any():
                            residuals[a, c] = np.median(rssi[present, a]) - medians[a]
                            channel_shape[a, c] = np.median(shape[present, a], axis=0) - median_shape[a]
                row.update(rssi=medians, channel_rssi=residuals.ravel(), shape=median_shape.ravel(),
                           channel_shape=channel_shape.ravel())
    return [row for row in rssi_windows if "shape" in row]


def reserve(rows, anchors):
    xy = np.array([r["xy"] for r in rows])
    cells = np.floor(xy / WIDTH).astype(int)
    unique, counts = np.unique(cells, axis=0, return_counts=True)
    rng = np.random.default_rng(SEED)
    # Reserve only observed cells; anchor and center neighborhoods supply calibration.
    fixed_sites = np.vstack((anchors, anchors.mean(0)))
    forced = {tuple(cell) for cell in unique if
              np.min(cdist(xy[(cells == cell).all(1)], fixed_sites)) < 1.0}
    survey = json.loads((SOURCE / "survey-holds.json").read_text())
    for h in survey["holds"]:
        for _, lo, hi in h["elapsed_spans_us"]:
            a,b = map(int, (lo,hi))
            forced.update(tuple(cells[i]) for i,w in enumerate(rows) if a <= w["time"] < b)
    labels = np.zeros(len(rows), dtype=int)
    # Stratify by region, then balance occupied cells across the two evaluation roles.
    median = np.median(xy, axis=0)
    mid = (unique + .5) * WIDTH
    region = (mid[:, 0] >= median[0]).astype(int) + 2 * (mid[:, 1] >= median[1])
    for quadrant in range(4):
        options = [i for i in np.flatnonzero(region == quadrant)
                   if tuple(unique[i]) not in forced]
        opts = rng.permutation(options)
        n = max(1, round(len(options) * .17))
        for label, indexes in [(1, opts[:n]), (2, opts[n:2*n])]:
            for i in indexes:
                labels[(cells == unique[i]).all(1)] = label
    distances = cdist(xy, xy)
    # Keep all reserved test-cell observations. Buffer other roles around them
    # and around validation positions to avoid near-duplicate windows at cell edges.
    labels[(labels == 1) & (distances[:, labels == 2].min(1) < GAP)] = -1
    protected = (labels == 1) | (labels == 2)
    labels[(labels == 0) & (distances[:, protected].min(1) < GAP)] = -1
    plan = {name:np.flatnonzero(labels==i) for i,name in enumerate(NAMES)}
    assert all(len(indices)>10 for indices in plan.values())
    for j, subset in enumerate(plan.values()):
        for other in list(plan.values())[j+1:]:
            assert distances[np.ix_(subset,other)].min() >= GAP - 1e-6
            assert not ({tuple(cells[i]) for i in subset} & {tuple(cells[i]) for i in other})
            ts = np.array([row["time"] for row in rows])
            assert np.abs(ts[subset, None]-ts[other]).min() >= FRAMES * 25000
    return plan, labels, cells


def encode(rows, train):
    rssi = np.array([w["rssi"] for w in rows])
    centered = rssi - rssi.mean(axis=1, keepdims=True)
    blocks = {
        "rssi": np.c_[centered, .4*rssi.mean(1)] / 5,
        "hop": np.array([w["channel_rssi"] for w in rows]),
        "shape": np.array([w["shape"] for w in rows]),
        "channel_shape": np.array([w["channel_shape"] for w in rows]),
    }
    for name in ("hop", "shape", "channel_shape"):
        x = blocks[name]
        lower,upper=np.quantile(x[train],[.05,.95],axis=0)
        scales = np.maximum((upper-lower)/3.29, .005 if name!="hop" else 1.0)
        blocks[name] = np.clip((x-np.median(x[train],axis=0))/scales,-6,6)
    return {name:feat / np.sqrt(feat.shape[1]) for name,feat in blocks.items()}


def model_fit(truth, dist, cells, train, radius, alpha):
    kernel = np.exp(-dist[np.ix_(train,train)]/(2*radius**2))
    count = Counter(map(tuple,cells[train]))
    weight = np.sqrt([count[tuple(cells[i])] for i in train])
    trend = truth[train].mean(0)
    w = solve(kernel+np.diag(alpha*weight), truth[train]-trend, assume_a="pos")
    return trend, w


def prediction(dist, points, train, radius, model):
    trend, alpha = model
    return np.exp(-dist[np.ix_(points,train)]/(2*radius**2)) @ alpha + trend


def select(rows, truth, cells, plan, anchors):
    train, val = [plan[k] for k in NAMES[:2]]
    feats = encode(rows, train)
    terms = {name:cdist(v,v,"sqeuclidean") for name,v in feats.items()}
    choices = {
        "fingerprint_rssi": [("rssi_per_anchor",{"rssi":1}),
                             ("rssi_with_hops",{"rssi":1,"hop":.5})],
        "fingerprint_csi": [("csi_magnitude_and_curvature",{"shape":1}),
                            ("rssi_and_csi",{"rssi":1,"shape":.5}),
                            ("rssi_hop_and_csi",{"rssi":1,"hop":.5,"shape":.5,"channel_shape":.25})],
    }
    tuning = {}
    for family, configs in choices.items():
        candidates = []
        for name, weights in configs:
            distances = sum(terms[key]*w for key,w in weights.items())
            for radius in (.45,.75,1.1,1.7,2.5):
                for penalty in (.025,.12,.5):
                    model = model_fit(truth,distances,cells,train,radius,penalty)
                    predicted = prediction(distances,val,train,radius,model)
                    score = evaluate(predicted,truth[val])
                    candidates.append((score["selection_score"],name,weights,radius,penalty,score))
        tuning[family] = min(candidates,key=lambda item:item[0])
    grid = np.stack(np.meshgrid(*[np.arange(anchors[:,i].min()-3,anchors[:,i].max()+3.01,.25)
                                 for i in range(2)]),-1).reshape(-1,2)
    pick = []
    for height in (.75,1.5,2.5):
        for family in ("exponent","anchor","channel"):
            param = fit([rows[i] for i in train],anchors,height,family,4)
            rule = dict(height=height,family=family,parameters=param)
            p = predict([rows[i] for i in val],grid,anchors,rule)
            pick.append((evaluate(p,truth[val])["selection_score"],rule))
    return tuning, terms, grid, min(pick,key=lambda row:row[0])[1]


def main():
    paths = json.loads((ROOT / "field-splits.json").read_text())["splits"]["all"]
    anchors=np.array(json.loads((ROOT/"layout.json").read_text())["anchors"])[:,:2]
    rows = collect(paths)
    truth = np.array([r["xy"] for r in rows])
    registry = ROOT / "spatial-split.csv"
    if registry.exists():
        # Preserve released assignments, including cells close to a rounding boundary.
        with registry.open() as stream:
            saved = {int(r["elapsed_us"]): r for r in csv.DictReader(stream)}
        if len(saved) != len(rows) or set(saved) != {r["time"] for r in rows}:
            raise ValueError("Spatial registry and eligible RF windows differ")
        matched = [saved[r["time"]] for r in rows]
        np.testing.assert_allclose(truth, [[float(r["x_m"]), float(r["y_m"])] for r in matched])
        codes = {"buffer": -1, **{name: i for i, name in enumerate(NAMES)}}
        labels = np.array([codes[r["role"]] for r in matched])
        cells = np.array([[int(r["cell_x"]), int(r["cell_y"])] for r in matched])
        plan = {name: np.flatnonzero(labels == i) for i, name in enumerate(NAMES)}
    else:
        plan, labels, cells = reserve(rows, anchors)
        with registry.open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_us","x_m","y_m","cell_x","cell_y","role"])
            writer.writerows((r["time"], *r["xy"], *cell, "buffer" if label == -1 else NAMES[label])
                             for r, cell, label in zip(rows, cells, labels))
    counts = {k:len(v) for k,v in plan.items()}
    print(counts,"buffer",int((labels==-1).sum()),flush=True)
    tuning, terms, grid, physical_plan = select(rows,truth,cells,plan,anchors)
    train,test = plan["train"],plan["test"]
    pred={}
    models={}
    for name,(_,variant,weights,radius,penalty,validation) in tuning.items():
        distances=sum(terms[key]*w for key,w in weights.items())
        model=model_fit(truth,distances,cells,train,radius,penalty)
        pred[name]=prediction(distances,test,train,radius,model)
        models[name]=dict(variant=variant,feature_weights=weights,radius=radius,penalty=penalty,validation=validation)
        if name == "fingerprint_rssi" and tuple(weights) == ("rssi",):
            # The selected estimator can be applied to four anchor medians without the dataset.
            template = encode(rows, train)["rssi"][train]
            np.savez_compressed(ROOT/"rssi-fingerprint-model.npz", train_features=template,
                                trend=model[0], weights=model[1], radius=radius,
                                anchor_names=["blue","green","red","yellow"],
                                raw_dbm_scale=5*np.sqrt(template.shape[-1]))
    pred["path_loss"]=predict([rows[i] for i in test],grid,anchors,physical_plan)
    pred["centroid"]=np.broadcast_to(anchors.mean(0),truth[test].shape)
    distances=cdist(truth[test],truth[train])
    test_metrics={name:evaluate(points,truth[test]) for name,points in pred.items()}
    report=dict(counts=counts,buffer=int((labels==-1).sum()),cell_width_m=WIDTH,buffer_m=GAP,seed=SEED,
                test_to_training_distance=dict(min=float(distances.min()),median=float(np.median(distances.min(1))),
                                               p90=float(np.percentile(distances.min(1),90)),max=float(distances.min(1).max())),
                occupied_cells={k:len(set(map(tuple,cells[v]))) for k,v in plan.items()},
                path_loss={**physical_plan,"parameters":physical_plan["parameters"].tolist()},
                models=models,test=test_metrics)
    (ROOT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(ROOT/"predictions.npz",epochs=np.array([rows[i]["time"] for i in test]),truth=truth[test],**pred)
    fig, ax=plt.subplots(1,2,figsize=(10.6,5),layout="constrained")
    for i,(name,idx) in enumerate(plan.items()):
        ax[0].scatter(*truth[idx].T,s=14,alpha=.7,label=name.capitalize(),
                      color=("#8ea9ce","#b98209","#af4e76")[i])
    ax[0].scatter(*anchors.T,s=57,marker="^",color="#273b58",label="Anchors")
    ax[0].set(title="Whole location bins",xlabel="Site X (m)",ylabel="Site Y (m)",aspect="equal")
    for name,points in pred.items():
        err=np.sort(np.linalg.norm(points-truth[test],axis=1))
        ax[1].step(err,np.arange(1,len(err)+1)/len(err),where="post",
            label={"fingerprint_rssi":"RSSI fingerprint","fingerprint_csi":"CSI fingerprint",
                   "centroid":"Centroid","path_loss":"Calibrated path loss"}[name])
    ax[1].set(title="Held-out location errors",xlabel="2-D error (m)",ylabel="Fraction of test epochs")
    for axis in ax:
        axis.grid(alpha=.22)
        axis.legend()
    fig.savefig(ROOT/"comparison.png",dpi=170)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
