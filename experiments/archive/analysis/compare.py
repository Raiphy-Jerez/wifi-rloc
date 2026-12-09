"""Compare two frozen field fingerprint models and the six whole-capture folds."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEST = (Path.cwd() / "analysis")
FIELD = Path.cwd() / "spatial"
MODEL = FIELD / "combined-history"


def errors(predictions, truth):
    return np.linalg.norm(predictions - truth, axis=1)


def plot_cdf(axis, data, label, color):
    ordered = np.r_[0, np.sort(data)]
    axis.step(ordered, np.arange(len(ordered)) / len(data), where="post", label=label, color=color)


def main():
    with np.load(FIELD / "predictions.npz") as base, np.load(MODEL / "predictions.npz") as fit:
        np.testing.assert_array_equal(base["epochs"], fit["epochs"])
        np.testing.assert_allclose(base["truth"], fit["truth"])
        old = errors(base["fingerprint_rssi"], fit["truth"])
        new = errors(fit["pred"], fit["truth"])
        epochs = fit["epochs"]
    with (FIELD / "spatial-split.csv").open() as stream:
        cells = {int(row["elapsed_us"]): (int(row["cell_x"]), int(row["cell_y"]))
                 for row in csv.DictReader(stream) if row["role"] == "test"}
    regions = np.array([cells[t] for t in epochs])
    groups = [np.flatnonzero((regions == row).all(axis=1)) for row in np.unique(regions, axis=0)]
    with np.load(MODEL / "whole-capture-predictions.npz") as folds:
        all_errors = errors(folds["pred"], folds["truth"])
        names = np.unique(folds["fold"])
        block_errors = [all_errors[folds["fold"] == name] for name in names]
    info = dict(matched_epochs=len(epochs), improved_epochs=int(np.sum(new < old)),
                improved_cells=sum(int(np.median(old[g] - new[g]) > 0) for g in groups),
                total_cells=len(groups), median_paired_error_reduction_m=float(np.median(old - new)),
                below_1m=int(np.sum(new < 1)), below_50cm=int(np.sum(new < .50)))
    (DEST / "matched-comparison.json").write_text(json.dumps(info, indent=2) + "\n")

    fig, (ax, folds_ax) = plt.subplots(1, 2, figsize=(10.9, 4.45), layout="constrained")
    plot_cdf(ax, old, "400 ms RSSI fingerprint", "#667480")
    plot_cdf(ax, new, "1 s RSSI + CSI fingerprint", "#006a74")
    ax.set(title="Same 38 held-out field fixes", xlabel="Horizontal error (m)",
           ylabel="Fraction of fixes", xlim=(0, 12), ylim=(0, 1.035))
    ax.legend(loc="lower right", frameon=False)
    x = np.arange(len(names))
    p50 = [np.median(e) for e in block_errors]
    p95 = [np.percentile(e, 95) for e in block_errors]
    folds_ax.vlines(x, p50, p95, color="#9aaab2")
    folds_ax.scatter(x, p50, color="#006a74", label="Median", s=33, zorder=3)
    folds_ax.scatter(x, p95, color="#a45324", marker="D", label="P95", s=27, zorder=3)
    folds_ax.set_xticks(x, [f"{i+1}\n(n={len(e)})" for i, e in enumerate(block_errors)])
    folds_ax.set(title="One entire capture held out at a time", xlabel="Capture in recording order",
                 ylabel="Horizontal error (m)", ylim=(0, 15))
    folds_ax.legend(frameon=False, loc="upper left")
    for axis in (ax, folds_ax):
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(DEST / "field-accuracy.png", dpi=175)


if __name__ == "__main__":
    main()
