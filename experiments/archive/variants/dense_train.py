"""Fit a 16-frame fingerprint using guarded interpolation of field training fixes."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve
from scipy.spatial.distance import cdist

from calibrate_rssi import FRAMES, descriptors, evaluate

FIELD = Path.cwd() / "spatial"
OUT = FIELD / "dense-training"
FRAME_US = 25_000
WIDTH = 2.0
GUARD = .65


def segment_allowed(left, right, cells, protected):
    """Check every crossed cell and the continuous segment's closest guard distance."""
    delta = right - left
    crossings = [0., 1.]
    for dim in range(2):
        if abs(delta[dim]) < 1e-9:
            continue
        lo, hi = sorted([left[dim], right[dim]])
        lines = np.arange(np.floor(lo/WIDTH)+1, np.ceil(hi/WIDTH)) * WIDTH
        crossings.extend((lines - left[dim]) / delta[dim])
    crossings = np.sort(crossings)
    probes = np.r_[crossings, (crossings[:-1] + crossings[1:]) / 2]
    if any(tuple(cell) not in cells for cell in np.floor((left + probes[:,None] * delta) / WIDTH).astype(int)):
        return False
    t = np.clip((protected - left) @ delta / max(delta @ delta, 1e-15), 0, 1)
    return np.linalg.norm(left + t[:,None] * delta - protected, axis=1).min() >= GUARD


def rf_window(indices, rssi, seen, descriptor, channels):
    seen = seen[indices]
    if not seen.any(axis=0).all():
        return None
    signal, desc, hop = rssi[indices], descriptor[indices], channels[indices]
    anchor_med, shape, spread, band = [], [], [], []
    for a in range(4):
        s = signal[seen[:,a], a]
        med = np.median(s)
        anchor_med.append(med)
        shape.extend(np.median(desc[seen[:,a],a], axis=0))
        spread.extend(np.percentile(s, [10,90]) - med)
        for lo,hi in ((1,4),(5,7),(8,11)):
            use = (hop >= lo) & (hop <= hi) & seen[:,a]
            band.append(np.median(signal[use,a]) - med if use.any() else 0.)
    anchor_med = np.array(anchor_med)
    return dict(signal=np.r_[anchor_med - anchor_med.mean(), .4 * anchor_med.mean()],
                shape=shape, spread=spread, band=band)


def prepare():
    with (FIELD / "spatial-split.csv").open() as f:
        rows = list(csv.DictReader(f))
    roles = {int(row["elapsed_us"]):row["role"] for row in rows}
    train_cells = {(int(row["cell_x"]), int(row["cell_y"])) for row in rows if row["role"] == "train"}
    protected = np.array([[float(row["x_m"]), float(row["y_m"])] for row in rows if row["role"] != "train"])
    protected_ts = np.array([ts for ts, role in roles.items() if role != "train"])
    eval_xy = np.array([[float(row["x_m"]), float(row["y_m"])] for row in rows if row["role"] in ("test", "validation")])
    eval_ts = np.array([ts for ts, role in roles.items() if role in ("test", "validation")])
    all_rows = []
    seg_count = 0
    rejected = Counter()
    paths = json.loads((FIELD / "field-splits.json").read_text())["splits"]["all"]
    for name in paths:
        path = Path(name)
        with np.load(path) as data:
            times, raw = data["elapsed_us"], data["raw"]
            seen, signal = data["mask"][:,:4], data["meta"][:,:4,0] * 100.
            channels = data["channel"]
        descriptor = np.concatenate([descriptors(raw[i:i+256,:4]) for i in range(0,len(raw),256)])
        idx = {int(t):i for i,t in enumerate(times)}
        fix = []
        with path.with_name("truth.csv").open() as f:
            for row in csv.DictReader(f):
                epoch = int(row["elapsed_us"])
                xy = np.array([float(row[k]) for k in ("x_m","y_m")])
                velocity = np.array([float(row[k]) for k in ("vx_mps","vy_mps")])
                near = int(np.argmin(np.abs(times - epoch)))
                rf_epoch = int(times[near])
                valid = row["source"] == "RTK_FIXED" and int(row["fix"]) == 4 and abs(rf_epoch-epoch) < 12_500
                role = roles.get(rf_epoch, "missing") if valid else "missing"
                fix.append((epoch, xy, velocity, role))
        samples = {int(t):(np.array([float(row["x_m"]),float(row["y_m"])]), roles[t],False)
                   for row in rows if (t:=int(row["elapsed_us"])) in idx and roles[t]!="buffer"}
        for (lo, start, v0, role0),(hi,end,v1,role1) in zip(fix,fix[1:]):
            dt = (hi - lo) / 1e6
            if role0 != "train" or role1 != "train" or not 0 < dt <= 1.05:
                rejected["roles_or_gap"] += 1
                continue
            speed = np.linalg.norm(end-start)/dt
            if max(speed,np.linalg.norm(v0),np.linalg.norm(v1)) > 3.0 or np.linalg.norm((end-start)/dt - (v1+v0)/2) > .8:
                rejected["speed_or_velocity_mismatch"] += 1
                continue
            if not segment_allowed(start, end, train_cells, protected):
                rejected["whole_segment_spatial_guard"] += 1
                continue
            # 5 Hz supplementary windows. Original field fixes still have their own rows.
            indexes = np.flatnonzero((times >= lo + 150_000) & (times < hi - 100_000))[::8]
            accepted = 0
            for t in times[indexes]:
                if np.min(np.abs(protected_ts - t)) < FRAMES * FRAME_US:
                    rejected["history_overlap"] += 1
                    continue
                xy = start + ((t-lo)/(hi-lo)) * (end-start)
                samples[int(t)] = (xy, "train", True)
                accepted += 1
            seg_count += int(accepted>0)
        for ts, (xy,role,pseudo) in samples.items():
            i = idx[ts]
            start = i - FRAMES + 1
            if start < 0 or times[i]-times[start] != (FRAMES - 1) * FRAME_US:
                continue
            feature = rf_window(slice(start,i+1), signal, seen, descriptor, channels)
            if feature:
                all_rows.append(dict(ts=ts,xy=xy,role=role,pseudo=pseudo,features=feature))
    all_rows.sort(key=lambda r:r["ts"])
    dense = [r for r in all_rows if r["pseudo"]]
    gap = np.abs(np.array([r["ts"] for r in dense])[:,None] - eval_ts).min()
    mind = float(cdist([r["xy"] for r in dense],eval_xy).min())
    assert mind >= GUARD and gap >= FRAME_US * FRAMES
    assert all(tuple(np.floor(r["xy"]/WIDTH).astype(int)) in train_cells for r in dense)
    count = Counter(r["role"] for r in all_rows if not r["pseudo"])
    assert count == {"train":278,"validation":29,"test":38}
    return all_rows, dict(original=count, added_windows=len(dense), eligible_segments=seg_count,
                          rejection_counts=rejected,min_dense_to_evaluation_m=mind,
                          min_dense_to_evaluation_seconds=float(gap)/1e6)


def observed_fix_control(rows, train, val, test, chosen):
    """Use the selected dense model settings on measured training windows alone."""
    xy = np.asarray([row["xy"] for row in rows])
    blocks = []
    for key, weight in chosen["weights"].items():
        z = np.array([row["features"][key] for row in rows])
        if key == "signal":
            scaled = z / 5.
        else:
            q1, q9 = np.percentile(z[train], [10,90],axis=0)
            scale = np.maximum((q9-q1)/2.56, .02 if key == "shape" else 1.)
            scaled = np.clip((z-np.median(z[train],axis=0))/scale,-6,6)
        blocks.append(scaled*np.sqrt(weight/z.shape[1]))
    features = np.concatenate(blocks,axis=1)
    d2 = cdist(features,features[train],"sqeuclidean")
    similarity = np.exp(-d2/(2*chosen["radius"]**2))
    labels = [tuple(cell) for cell in np.floor(xy[train]/WIDTH).astype(int)]
    cnt = Counter(labels)
    diagonal = chosen["penalty"] * np.sqrt([cnt[label] for label in labels])
    trend = xy[train].mean(0)
    coefs = solve(similarity[train] + np.diag(diagonal), xy[train]-trend, assume_a="pos")
    pred = similarity @ coefs + trend
    return dict(validation=evaluate(pred[val],xy[val]),test=evaluate(pred[test],xy[test]))


def main():
    data, audit = prepare()
    OUT.mkdir(exist_ok=True)
    xy = np.array([r["xy"] for r in data])
    ts = np.array([r["ts"] for r in data])
    roles = np.array([r["role"] for r in data])
    train, val, test = [np.flatnonzero(roles == role) for role in ("train","validation","test")]
    dense = np.array([r["pseudo"] for r in data])
    np.savez_compressed(OUT/"training-labels.npz",epochs=ts[train],xy=xy[train],interpolated=dense[train])
    blocks = {}
    encoding = {}
    for key in data[0]["features"]:
        z = np.asarray([r["features"][key] for r in data], dtype=float)
        if key == "signal":
            center, scale = np.zeros(z.shape[1]), np.full(z.shape[1], 5.)
        else:
            center = np.median(z[train], axis=0)
            q1,q9 = np.percentile(z[train], [10,90], axis=0)
            scale = np.maximum((q9-q1)/2.56, .02 if key == "shape" else 1.)
        features = np.clip((z-center)/scale,-6,6) if key != "signal" else (z-center)/scale
        blocks[key] = features / np.sqrt(z.shape[1])
        encoding[key] = (center,scale)
    cell = np.floor(xy[train]/WIDTH).astype(int)
    count = Counter(map(tuple,cell))
    reg = np.sqrt([count[tuple(c)] for c in cell])
    features = {
        "RSSI": {"signal":1.},
        "RSSI, frequency bands and spread": {"signal":1., "spread":.15,"band":.3},
        "RSSI and CSI": {"signal":1., "shape":.4},
        "RSSI, frequency bands and CSI": {"signal":1., "shape":.4, "spread":.15,"band":.3}
    }
    # Whiten the diagonal ridge weights once per fold so every penalty uses the same decomposition.
    best = None
    for variant, weights in features.items():
        z = np.concatenate([blocks[key]*np.sqrt(weight) for key,weight in weights.items()],axis=1)
        train_d2 = cdist(z[train],z[train],"sqeuclidean")
        validation_d2 = cdist(z[val],z[train],"sqeuclidean")
        trend = xy[train].mean(axis=0)
        for additional_weight in (.35, 1.):
            norm = 1 / np.sqrt(reg / np.where(dense[train],additional_weight,1.))
            y = norm[:,None] * (xy[train] - trend)
            for radius in (.6,1.1,1.8):
                k = np.exp(-train_d2/(2*radius**2))
                eigen, U = eigh(k * norm[:,None] * norm, check_finite=False)
                right = U.T @ y
                vk = np.exp(-validation_d2/(2*radius**2))
                for penalty in (.005,.03,.15):
                    coefs = norm[:,None] * (U @ (right/(eigen[:,None] + penalty)))
                    pred = trend + vk @ coefs
                    metric = evaluate(pred,xy[val])
                    score = metric["selection_score"]
                    if best is None or score < best[0]:
                        params = dict(variant=variant, weights=weights, extra_weight=additional_weight,
                                      radius=radius, penalty=penalty,validation=metric)
                        best = (score,params,z[train],coefs,trend)
    _, chosen, template,coefs,trend = best
    # Record the choice before opening held-out predictions.
    (OUT/"selection.json").write_text(json.dumps(dict(audit=audit,chosen=chosen),indent=2)+"\n")
    used = chosen["weights"]
    z = np.concatenate([blocks[k][test]*np.sqrt(w) for k,w in used.items()],axis=1)
    pred = trend + np.exp(-cdist(z,template,"sqeuclidean")/(2*chosen["radius"]**2)) @ coefs
    with np.load(FIELD/"predictions.npz") as fixed:
        np.testing.assert_array_equal(ts[test],fixed["epochs"])
        np.testing.assert_allclose(xy[test],fixed["truth"],atol=2e-6)
    val_z = np.concatenate([blocks[k][val]*np.sqrt(w) for k,w in used.items()],axis=1)
    validation_pred = trend + np.exp(-cdist(val_z,template,"sqeuclidean")/(2*chosen["radius"]**2)) @ coefs
    np.savez_compressed(OUT/"validation-predictions.npz",epochs=ts[val],truth=xy[val],pred=validation_pred)
    control = observed_fix_control(data,train[~dense[train]],val,test,chosen)
    result = dict(audit=audit,chosen=chosen,test=evaluate(pred,xy[test]),matched_observed_only=control)
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(OUT/"model.npz",train_features=template, coefficients=coefs,trend=trend,
                        radius=chosen["radius"], block_names=list(used),block_weights=list(used.values()),
                        **{f"{k}_{tag}":encoding[k][i] for k in used for i,tag in enumerate(("center","scale"))})
    np.savez_compressed(OUT/"predictions.npz",epochs=ts[test],truth=xy[test],pred=pred)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
