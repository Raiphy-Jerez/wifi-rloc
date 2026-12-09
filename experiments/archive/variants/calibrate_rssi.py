"""Fit field RSSI path loss, then test a small CSI correction on identical epochs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve

from radio_metrics import LEFT, RIGHT, position_metrics

ROOT = Path.cwd()
FRAMES = 16
STEP = 0.25
K = np.r_[np.arange(32), np.arange(-32, 0)]
ACTIVE = [np.flatnonzero((abs(K) <= edge) & (K != 0)) for edge in (26, 28)]
ACTIVE = [order[np.argsort(K[order])] for order in ACTIVE]
FEATURES = [
    "LLTF magnitude spread", "LLTF magnitude tilt", "LLTF magnitude roughness",
    "LLTF phase curvature", "HT magnitude spread", "HT magnitude tilt",
    "HT magnitude roughness", "HT phase curvature", "LTF magnitude differences",
]


def descriptors(raw):
    """Power-normalized shape and phase curvature per LTF, without packet phase/slope."""
    z = raw[..., :256].astype(np.float32)
    z = z[..., 1::2] + 1j * z[..., ::2]
    result = []
    shared = (abs(K) <= 26) & (K != 0) & (K != 1)
    blocks = (z[..., :64], z[..., 64:])
    for i, (h, indices) in enumerate(zip(blocks, ACTIVE)):
        # Consistently exclude bin +1 in LLTF when comparing boards.
        if i == 0:
            indices = indices[K[indices] != 1]
        h = h[..., indices]
        k = K[indices]
        mag = np.abs(h)
        mag = np.log(np.maximum(mag / np.maximum(mag.mean(-1, keepdims=True), 1), .02))
        delta = np.diff(mag, axis=-1)[..., np.diff(k) == 1]
        adjacent_triple = (np.diff(k)[:-1] == 1) & (np.diff(k)[1:] == 1)
        u = h / np.maximum(np.abs(h), 1)
        curvature = u[..., 2:] * u[..., :-2] * u[..., 1:-1].conj() ** 2
        result.extend([mag.std(-1), (mag * (k / 28)).mean(-1), np.median(np.abs(delta), axis=-1),
                       np.mean(np.abs(1 - curvature[..., adjacent_triple]), axis=-1)])
    a, b = (np.abs(h[..., shared]) for h in blocks)
    result.append(np.mean(np.abs(a / np.maximum(a.mean(-1, keepdims=True), 1)
                                 - b / np.maximum(b.mean(-1, keepdims=True), 1)), axis=-1))
    return np.stack(result, axis=-1)


def windows(paths):
    data = []
    for path in paths:
        with np.load(path) as d:
            for t in np.flatnonzero(np.isfinite(d["target"]).all(axis=1)):
                if t < FRAMES - 1:
                    continue
                take = slice(t - FRAMES + 1, t + 1)
                if not np.all(np.diff(d["elapsed_us"][take]) == 25000):
                    continue
                meta = d["meta"][take, :4]
                seen = d["mask"][take, :4]
                keep = seen[:, LEFT] & seen[:, RIGHT]
                signal = meta[..., 0] * 100
                features = descriptors(d["raw"][take, :4])
                x = features[:, LEFT] - features[:, RIGHT]
                data.append(dict(time=int(d["elapsed_us"][t]), xy=d["target"][t, :2],
                                 ch=d["channel"][take] - 1, keep=keep,
                                 delta=signal[:, LEFT]-signal[:, RIGHT], csi=x))
    return sorted(data, key=lambda w: w["time"])


def physical(xy, anchors, height):
    delta = xy[..., None, :] - anchors
    logged = .5 * np.log10(np.sum(delta**2, axis=-1) + height**2)
    return -10 * (logged[..., LEFT] - logged[..., RIGHT])


def regress(x, y, sample_weight, penalty, exponent=False):
    """Iteratively reweighted soft-L1 fit, 4 dB transition."""
    beta = np.zeros(x.shape[1])
    if exponent:
        beta[0] = 2.0
    for _ in range(24):
        w = sample_weight / np.sqrt(1 + ((y - x @ beta) / 4.0) ** 2)
        gram = x.T @ (w[:, None] * x) + np.diag(penalty)
        target = x.T @ (w * y)
        beta = solve(gram, target, assume_a="pos")
        if exponent and not .5 <= beta[0] <= 6:
            beta[0] = np.clip(beta[0], .5, 6)
            if len(beta) > 1:
                beta[1:] = solve(gram[1:, 1:], target[1:] - gram[1:, 0] * beta[0], assume_a="pos")
    return beta


def anchor_features(window, family):
    pair_encoding = np.eye(4)[LEFT, 1:] - np.eye(4)[RIGHT, 1:]
    if family == "exponent":
        return np.empty((*window["keep"].shape, 0))
    base = np.broadcast_to(pair_encoding, (FRAMES, len(LEFT), 3))
    if family == "anchor":
        return base
    ch_encoding = np.eye(11)[window["ch"], :10] - (window["ch"] == 10)[:, None]
    channel = (base[..., None] * ch_encoding[:, None, None, :]).reshape(FRAMES, len(LEFT), 30)
    return np.concatenate((base, channel), axis=-1)


def fit(train, anchors, height, family, channel_penalty=1):
    xs, ys, ws = [], [], []
    for window in train:
        keep = window["keep"]
        distances = physical(window["xy"], anchors, height)
        spatial = np.broadcast_to(distances, keep.shape)[..., None]
        x = np.concatenate((spatial, anchor_features(window, family)), axis=-1)
        xs.append(x[keep])
        ys.append(window["delta"][keep])
        ws.append(np.full(int(keep.sum()), 1 / max(keep.sum(), 1)))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    penalty = np.full(x.shape[1], .0001)
    if family == "channel":
        penalty[4:] = channel_penalty
    return regress(x, y, w, penalty, exponent=True)


def predict(windows, grid, anchors, plan, correction=None):
    expected = physical(grid, anchors, plan["height"]) * plan["parameters"][0]
    predictions = []
    for win in windows:
        keep = win["keep"]
        use = keep.any(0)
        if np.unique(np.r_[LEFT[use], RIGHT[use]]).size < 3:
            predictions.append([np.nan, np.nan])
            continue
        bias = anchor_features(win, plan["family"]) @ plan["parameters"][1:]
        corrected = win["delta"] - bias
        if correction:
            corrected -= win["csi"] / correction["scale"] @ correction["coefficients"]
        observed = np.asarray([np.median(corrected[keep[:, j], j]) for j in np.flatnonzero(use)])
        errors = expected[:, use] - observed
        cost = np.sqrt(1 + (errors / 4) ** 2).sum(1)
        predictions.append(grid[np.argmin(cost)])
    return np.array(predictions)


def csi_fit(train, anchors, plan, ridge):
    features, response, weight = [], [], []
    for win in train:
        keep = win["keep"]
        baseline = (physical(win["xy"], anchors, plan["height"]) * plan["parameters"][0]
                    + anchor_features(win, plan["family"]) @ plan["parameters"][1:])
        features.append(win["csi"][keep])
        response.append((win["delta"] - baseline)[keep])
        weight.append(np.full(int(keep.sum()), 1 / max(keep.sum(), 1)))
    x, y, w = np.concatenate(features), np.concatenate(response), np.concatenate(weight)
    scale = np.maximum(x.std(0), .015)
    coef = regress(x / scale, y, w, np.full(x.shape[1], ridge))
    return dict(scale=scale, coefficients=coef, ridge=ridge)


def evaluate(pred, truth):
    available = np.isfinite(pred).all(1)
    result = position_metrics(pred[available], truth[available])
    result["coverage"] = float(available.mean())
    result["selection_score"] = result["position_rmse"] + .25 * result["p95"]
    return result


def plain(item):
    if isinstance(item, np.ndarray):
        return item.tolist()
    raise TypeError(str(type(item)))


def main():
    from training.dataset import load_splits

    splits = load_splits(ROOT / "field-splits.json")
    site = json.loads((ROOT / "layout.json").read_text())
    anchors = np.asarray(site["anchors"])[:, :2]
    coordinates = [np.arange(anchors[:, i].min()-3, anchors[:, i].max()+3.01, STEP) for i in range(2)]
    grid = np.stack(np.meshgrid(*coordinates), -1).reshape(-1, 2)
    train, val = [windows(splits[key]) for key in ("train", "val")]
    val_truth = np.asarray([w["xy"] for w in val])
    candidates = []
    for height in (.75, 1.5, 2.5):
        choices = [("exponent", 0), ("anchor", 0), ("channel", 2), ("channel", 10)]
        for family, penalty in choices:
            params = fit(train, anchors, height, family, penalty)
            plan = dict(height=height, family=family, penalty=penalty, parameters=params)
            pred = predict(val, grid, anchors, plan)
            candidates.append(dict(plan=plan, validation=evaluate(pred, val_truth)))
    best = min(candidates, key=lambda r: r["validation"]["selection_score"])
    calibration = best["plan"]
    csi_candidates = []
    for ridge in (.5, 2, 8, 32):
        correction = csi_fit(train, anchors, calibration, ridge)
        pred = predict(val, grid, anchors, calibration, correction)
        csi_candidates.append(dict(correction=correction, validation=evaluate(pred, val_truth)))
    csi = min(csi_candidates, key=lambda r: r["validation"]["selection_score"])
    # Model ranks are fixed before reading this already-scored comparison block.
    test = windows(splits["test"])
    test_truth = np.asarray([w["xy"] for w in test])
    times = np.asarray([w["time"] for w in test])
    previous = np.load(ROOT / "field-comparison-predictions.npz")
    np.testing.assert_array_equal(times, previous["elapsed_us"])
    np.testing.assert_allclose(test_truth, previous["truth"])
    exponent = json.loads((ROOT / "synthetic-calibration.json").read_text())["path_loss_exponent"]
    frozen = dict(height=2.5, family="exponent", parameters=np.array([float(exponent)]))
    preds = {
        "simulation_rssi": predict(test, grid, anchors, frozen),
        "field_rssi": predict(test, grid, anchors, calibration),
        "field_rssi_plus_csi": predict(test, grid, anchors, calibration, csi["correction"]),
        "finetuned_network": previous["pretrained_finetuned"],
    }
    # The prior grid loop can choose a different point only for exact ties.
    np.testing.assert_allclose(preds["simulation_rssi"], previous["rssi_path_loss"], atol=1e-5)
    report = dict(
        counts={"train":len(train), "validation":len(val),"test":len(test)},
        test_scope="previously scored later block of the same field walk",
        calibration_candidates=candidates, selected=best, csi_features=FEATURES,
        csi_candidates=csi_candidates, selected_csi=csi,
        test={name:evaluate(pred,test_truth) for name,pred in preds.items()},
    )
    out = ROOT / "rssi-calibration"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, default=plain, indent=2) + "\n")
    np.savez_compressed(out / "predictions.npz", elapsed_us=times, truth=test_truth, anchors=anchors, **preds)
    print(json.dumps({"counts":report["counts"],"selected":best,
                      "selected_csi":csi,"test":report["test"]},default=plain,indent=2))
    fig, (ax, cx) = plt.subplots(1,2, figsize=(11.5,4.9), layout="constrained")
    ax.plot(*test_truth.T, color="#202832", lw=2.3, label="RTK FIXED")
    ax.scatter(*anchors.T, marker="^", s=35, c=["#2874d0","#168450","#c73b36","#bb870d"])
    names = ("Synthetic RSSI", "Field-calibrated RSSI", "Field RSSI + CSI", "Fine-tuned neural model")
    shades = ("#9e663a","#225cba","#2e8875","#86587c")
    for (key,pred),name,color in zip(preds.items(),names,shades):
        if key in ("field_rssi", "field_rssi_plus_csi"):
            ax.plot(*pred.T,color=color,alpha=.85,label=name)
        errors = np.linalg.norm(pred-test_truth,axis=1)
        cx.step(np.sort(errors),np.arange(1,len(errors)+1)/len(errors),
                where="post",color=color,label=name)
    ax.set(xlabel="Site X (m)", ylabel="Site Y (m)",title="Predictions on the field walk")
    ax.set_aspect("equal")
    cx.set(xlabel="Horizontal error (m)",ylabel="Fraction of test epochs",title="Same 59 test epochs")
    for axis in (ax,cx):
        axis.grid(alpha=.21)
        axis.legend(fontsize=8)
    fig.savefig(out / "comparison.png", dpi=160)


if __name__ == "__main__":
    main()
