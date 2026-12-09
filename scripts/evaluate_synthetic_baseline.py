"""Replay a frozen synthetic test split and fit a train-only RSSI baseline."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import torch
from scipy.optimize import least_squares

from training.checkpoint import load_checkpoint
from training.dataset import Windows, load_splits
from training.validate import metrics, validate

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PAIRS = list(combinations(range(4), 2))
LEFT, RIGHT = np.asarray(PAIRS).T


def path_loss_differences(xy, anchors):
    # Same height prior for every rover. The anchor state carries its height.
    distances = np.sqrt(
        np.square(xy[..., None, :] - anchors[..., :2]).sum(-1)
        + np.square(2.5 - anchors[..., 2])
    )
    log = np.log10(np.maximum(0.3, distances))
    return log[..., LEFT] - log[..., RIGHT]


def fit_exponent(paths):
    factors, observations = [], []
    for path in paths:
        with np.load(path) as episode:
            state = episode["meta"][::8, :4]
            seen = episode["mask"][::8, :4]
            position = episode["target"][::8, :2]
            rssi = 100 * state[..., 0]
            valid = seen[:, LEFT] & seen[:, RIGHT]
            factors.extend(
                (-10 * path_loss_differences(position, state[..., 5:8] * 20))[valid]
            )
            observations.extend((rssi[:, LEFT] - rssi[:, RIGHT])[valid])
    design = np.asarray(factors)
    samples = np.asarray(observations)
    fit = least_squares(
        lambda exponent: design * exponent[0] - samples,
        [2.0],
        loss="soft_l1",
        f_scale=4,
        bounds=(1.0, 4.0),
    )
    return float(fit.x[0]), len(samples)


def position_metrics(xy, truth):
    delta = xy - truth
    error = np.linalg.norm(delta, axis=1)
    return {
        "count": len(error),
        "position_rmse": float(np.sqrt(np.mean(error**2))),
        "mean": float(np.mean(error)),
        **{f"p{q}": float(np.percentile(error, q)) for q in [50, 90, 95, 99]},
        "max": float(np.max(error)),
        "axis_mae": np.abs(delta).mean(0).tolist(),
        "axis_bias": delta.mean(0).tolist(),
    }


def rssi_prediction(episode, frame, exponent, grid, channel_history=16):
    start = frame - channel_history + 1
    seen = episode["mask"][start : frame + 1]
    if not seen[-1].any():
        return np.full(2, np.nan)
    state = episode["meta"][start : frame + 1]
    anchors = state[-1, :, 5:8] * 20
    rssi = state[:, :, 0] * 100
    pairs = seen[:, LEFT] & seen[:, RIGHT]
    use = pairs.any(axis=0)
    if np.unique(np.asarray(PAIRS)[use]).size < 3:
        return np.full(2, np.nan)
    differences = rssi[:, LEFT] - rssi[:, RIGHT]
    observed = np.array(
        [np.median(differences[pairs[:, j], j]) for j in np.flatnonzero(use)]
    )
    expected = -10 * exponent * path_loss_differences(grid, anchors)[:, use]
    # Soft L1 limits the effect of dropout, shadowing and deep fades.
    residual = (expected - observed) / 4
    cost = np.sqrt(1 + residual**2).sum(axis=1)
    return grid[np.argmin(cost)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", default="artifacts/v2/full_splits.json")
    parser.add_argument("--checkpoint", default="artifacts/v2/train/full/best.pt")
    parser.add_argument("--out", default="results/evaluation")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    splits = load_splits(args.splits)
    dataset = Windows(splits["test"], stride=4, anchors=4)
    model, _ = load_checkpoint(args.checkpoint)
    summary = validate(model, dataset, out / "model_v2")
    exponent, pair_count = fit_exponent(splits["train"])
    east, north = np.meshgrid(np.arange(-4, 24.01, 0.25), np.arange(-4, 24.01, 0.25))
    grid = np.stack((east.ravel(), north.ravel()), axis=-1)
    rssi = np.array(
        [
            rssi_prediction(dataset.episodes[e], t, exponent, grid)
            for e, t in dataset.index
        ]
    )
    with np.load(out / "model_v2/predictions.npz") as predictions:
        pred, truth = predictions["pred"], predictions["truth"]
        epochs, sessions = predictions["utc_us"], predictions["session"]
    current = np.array([dataset.episodes[e]["mask"][t].any() for e, t in dataset.index])
    finite = np.isfinite(pred).all(axis=1)
    eligible = current & finite
    baseline_available = np.isfinite(rssi).all(axis=1)
    common = eligible & baseline_available
    packet_mask = np.concatenate([e["mask"] for e in dataset.episodes])
    result = {
        "scope": "simulation only",
        "sessions": len(dataset.episodes),
        "all_decision_windows": len(dataset),
        "all_window_model_metrics": summary,
        "availability": {
            "model_proxy_count": int(eligible.sum()),
            "model_proxy_fraction": float(eligible.mean()),
            "rssi_count": int(baseline_available.sum()),
            "rssi_fraction": float(baseline_available.mean()),
            "common_count": int(common.sum()),
            "simulated_slots_received_fraction": float(packet_mask.mean()),
            "model_proxy_definition": "Finite model output and >=1 anchor packet in decision frame, after dataset warmup and causal sensor eligibility. This proxy excludes unavailable physical clock, SD and deadline measurements.",
        },
        "model_proxy_metrics": metrics(pred[eligible], truth[eligible]),
        "common_window_model_metrics": metrics(pred[common], truth[common]),
        "rssi": {
            "rule": "Robust RSSI-difference grid search, 16-frame causal history, 0.25 m grid, fixed 2.5 m rover height prior, requires at least three anchors contributing valid pairs, no CSI/IMU inputs",
            "exponent_calibrated_on_train_only": exponent,
            "train_pair_count": pair_count,
            "common_window_position_metrics": position_metrics(
                rssi[common], truth[common, :2]
            ),
        },
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        out / "rssi_predictions.npz",
        xy=rssi,
        truth=truth,
        utc_us=epochs,
        session=sessions,
        common_valid=common,
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.0), layout="constrained")
    for label, xy, color in [
        ("CSI + IMU (v2)", pred[:, :2], "#087f83"),
        ("RSSI path loss", rssi, "#bb6535"),
    ]:
        error = np.sort(np.linalg.norm(xy[common] - truth[common, :2], axis=1))
        ax.plot(
            error,
            100 * (np.arange(len(error)) + 1) / len(error),
            lw=2.4,
            label=label,
            color=color,
        )
    ax.set(
        xlabel="Horizontal error (m)",
        ylabel="Decision windows (%)",
        title="Same held-out windows · simulation only",
        ylim=(0, 101),
    )
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out / "error_cdf_common.png", dpi=220)
    fig.savefig(out / "error_cdf_common.svg")
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
