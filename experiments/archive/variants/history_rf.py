"""Use 0.4 to 1 second of causal radio measurements on the frozen field split."""

import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from radio_metrics import position_metrics


ROOT = Path.cwd() / "spatial"
OUTPUT = ROOT / "history-rf"
DAY_SPLIT = ROOT / "spatial-split.csv"
NAMES = ("blue", "green", "red", "yellow")
FRAMES = (16, 28, 40)
PAIRS = [(i, j) for i in range(4) for j in range(i)]
CHANNELS = range(1, 12)
CONFIGS = {
    "signal": {"level": 1},
    "signal-and-fading": {"level": 1, "upper": .4, "spread": .15},
    "signal-and-spectrum": {"level": 1, "upper": .4, "spread": .15, "spectrum": .35},
    "signal-and-change": {"level": 1, "upper": .4, "trend": .45, "pairs": .4},
    "signal-and-reception": {"level": 1, "upper": .4, "reception": .3},
    "combined": {"level": 1, "upper": .4, "spread": .15, "spectrum": .35, "trend": .3,
                 "pairs": .3, "reception": .15},
}


def signal_features(dbm):
    return np.r_[dbm - np.mean(dbm), .4 * np.mean(dbm)]


def fingerprint(rssi, channel):
    """Extract robust per-anchor, channel and coincident-pair RSSI statistics."""
    visible = np.isfinite(rssi)
    quantile = np.nanquantile(rssi, [.15, .5, .85], axis=0)
    low, middle, high = quantile
    latest = np.nanmedian(rssi[-16:], axis=0)
    before = rssi[:max(1, len(rssi) - 16)]
    trend = np.array([latest[a] - np.median(x[np.isfinite(x)]) if np.any(np.isfinite(x)) else 0
                      for a, x in enumerate(before.T)])
    pairs = []
    for a, b in PAIRS:
        keep = visible[:, a] & visible[:, b]
        pairs.append(np.median(rssi[keep, a] - rssi[keep, b]) if keep.any() else middle[a] - middle[b])
    spectrum = []
    for a in range(4):
        for c in CHANNELS:
            samples = rssi[(channel == c) & visible[:, a], a]
            # Empty channels use the packet-median prior. Shrink singletons toward it.
            spectrum.append((np.median(samples) - middle[a]) * len(samples) / (len(samples)+1)
                            if len(samples) else 0.)
    return dict(level=signal_features(middle), upper=signal_features(high), spread=high-low,
                trend=trend, spectrum=spectrum, pairs=pairs, reception=visible.mean(axis=0))


def read_roles():
    with DAY_SPLIT.open() as f:
        return {int(r["elapsed_us"]): r["role"] for r in csv.DictReader(f)}


def labels(epochs, role):
    with DAY_SPLIT.open() as f:
        points = {int(r["elapsed_us"]): (float(r["x_m"]), float(r["y_m"]))
                  for r in csv.DictReader(f) if r["role"] == role}
    return np.array([points[t] for t in epochs])


def collect():
    roles = read_roles()
    paths = json.loads((ROOT / "field-splits.json").read_text())["splits"]["all"]
    used = {name: set() for name in set(roles.values())}
    features = []
    for path in paths:
        with np.load(path) as archive:
            times = archive["elapsed_us"]
            rssi = np.where(archive["mask"][:, :4], archive["meta"][:, :4, 0] * 100, np.nan)
            channel = archive["channel"]
        for i, stamp in enumerate(times):
            role = roles.get(stamp)
            if role is None:
                continue
            start = i
            while start > 0 and i-start+1 < max(FRAMES) and times[start]-times[start-1] == 25000:
                start -= 1
            assert i - start + 1 >= 16
            used[role].update(times[start:i+1])
            if role == "buffer":
                continue
            feature = {}
            for frame_count in FRAMES:
                begin = max(start, i-frame_count+1)
                feature[frame_count] = fingerprint(rssi[begin:i+1], channel[begin:i+1])
            features.append((stamp, feature, i-start+1))
    for a in used:
        for b in used:
            if a != b:
                assert used[a].isdisjoint(used[b]), "overlapping raw radio frames across roles"
    features.sort(key=lambda item: item[0])
    stamps = np.array([v[0] for v in features])
    role_vector = np.array([roles[t] for t in stamps])
    frame_counts = np.array([v[2] for v in features])
    audit = {name: dict(raw_frames=len(used[name]), full_second_histories=int(np.sum(
        (role_vector == name) & (frame_counts == 40)))) for name in used}
    return stamps, role_vector, [v[1] for v in features], audit


def feature_blocks(records, frames, train):
    blocks, scaler = {}, {}
    for block in records[0][frames]:
        values = np.asarray([row[frames][block] for row in records])
        if block in {"level", "upper", "pairs"}:
            center, scale = 0., 5.
        else:
            center = np.median(values[train], axis=0)
            limits = np.quantile(values[train], [.1, .9], axis=0)
            scale = np.maximum((limits[1]-limits[0])/2.563, .08 if block == "reception" else 1)
        scaler[block] = (center, scale)
        blocks[block] = np.clip((values-center)/scale, -8, 8) if block not in {"level","upper","pairs"} else (values-center)/scale
        blocks[block] /= np.sqrt(values.shape[1])
    return blocks, scaler


def fit(train_distance, truth, cell_weight, radius, ridge):
    trend = truth.mean(axis=0)
    gram = np.exp(-train_distance/(2*radius**2)) + np.diag(ridge*cell_weight)
    weights = solve(gram, truth-trend, assume_a="pos")
    return trend, weights


def infer(distance, trend, weights, radius):
    return np.exp(-distance/(2*radius**2)) @ weights + trend


def main():
    OUTPUT.mkdir(exist_ok=True)
    stamps, roles, records, audit = collect()
    train, val, test = [np.where(roles == r)[0] for r in ("train", "validation", "test")]
    ytrain, yval = labels(stamps[train], "train"), labels(stamps[val], "validation")
    cells = [tuple(row) for row in np.floor(ytrain / 2.)]
    counts = Counter(cells)
    cell_weight = np.sqrt([counts[c] for c in cells])
    best = None
    for frames in FRAMES:
        blocks, scaler = feature_blocks(records, frames, train)
        sq_distances = {name: cdist(block, block[train], "sqeuclidean") for name, block in blocks.items()}
        for name, coefficients in CONFIGS.items():
            distances = sum(sq_distances[key]*value for key,value in coefficients.items())
            for radius in (.75, 1.1, 1.7):
                for ridge in (.025, .12, .5):
                    trend, weights = fit(distances[train], ytrain, cell_weight, radius, ridge)
                    pred = infer(distances[val], trend, weights, radius)
                    metrics = position_metrics(pred, yval)
                    score = metrics["position_rmse"] + .25 * metrics["p95"]
                    if best is None or score < best[0]:
                        config = dict(frames=frames, features=name, coefficients=coefficients,
                                      radius=radius, ridge=ridge)
                        model = dict(trend=trend, weights=weights, radius=radius,
                                     frames=frames, block_names=list(coefficients), anchor_names=NAMES)
                        for block, coef in coefficients.items():
                            model[f"template_{block}"] = blocks[block][train]
                            model[f"center_{block}"], model[f"scale_{block}"] = scaler[block]
                            model[f"coef_{block}"] = coef
                        best = (score, config, metrics, model, distances, pred)
    score, config, validation, model, distances, val_pred = best
    selection = dict(score=score, config=config, validation=validation,
                     split_sha256=sha256(DAY_SPLIT.read_bytes()).hexdigest(), disjoint_role_audit=audit)
    (OUTPUT / "selection.json").write_text(json.dumps(selection, indent=2))
    np.savez_compressed(OUTPUT / "model.npz", **model)
    prediction = infer(distances[test], model["trend"], model["weights"], model["radius"])
    ytest = labels(stamps[test], "test")
    results = dict(selection, test=position_metrics(prediction, ytest))
    (OUTPUT / "results.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(OUTPUT / "predictions.npz", epochs=stamps[test], truth=ytest, pred=prediction,
                        val_epochs=stamps[val], val_pred=val_pred, val_truth=yval)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
