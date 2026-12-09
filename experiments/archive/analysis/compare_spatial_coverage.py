"""Compare fixed models on the original spatial and chronological evaluations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull


HERE = (Path.cwd() / "analysis")
EXPERIMENT = Path.cwd() / "spatial"
MODELS = {
    "Missed beacons and RF references": "host-link-erasures",
    "RF/location likelihood ratio": "host-location-ratio",
}


def distribution(error):
    q = np.percentile(error, [50, 95, 99, 100])
    return dict(n=len(error), median=float(q[0]), p95=float(q[1]), p99=float(q[2]),
                maximum=float(q[3]), within_one_m=int(np.sum(error <= 1)))


def main():
    anchors = np.array(json.loads((EXPERIMENT/"layout.json").read_text())["anchors"])[:, :2]
    hull = ConvexHull(anchors)
    boundary = anchors[np.r_[hull.vertices, hull.vertices[0]]]
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(9, 8), layout="constrained")
    numbers = {}
    for col, (part, heading) in enumerate((("spatial", "38 spatial fixes"), ("chronology", "59 later walking fixes"))):
        numbers[part] = {}
        expected = None
        for row, (model, directory) in enumerate(MODELS.items()):
            with np.load(EXPERIMENT/directory/(part+".npz")) as data:
                t, truth, pred = data["epochs"], data["truth"], data["pred"]
            if expected is not None:
                np.testing.assert_array_equal(expected[0], t)
                np.testing.assert_allclose(expected[1], truth, atol=1.e-6)
            expected = t.copy(), truth.copy()
            faces = truth@hull.equations[:, :2].T + hull.equations[:, 2]
            outside = faces.max(1) > 1.e-5
            err = np.linalg.norm(pred-truth, axis=1)
            numbers[part][model] = {name: distribution(err[mask]) for name, mask in
                                    (("all", np.ones(len(t), bool)), ("inside", ~outside), ("outside", outside))}
            ax = axes[row, col]
            ax.plot(*boundary.T, color="#49625a", lw=1, ls="--", label="Anchor perimeter")
            for a, b, ext in zip(truth, pred, outside):
                ax.plot([a[0], b[0]], [a[1], b[1]], color="#a75022" if ext else "#748b9c", alpha=.52, lw=1)
            ax.scatter(*pred.T, s=14, marker="x", label="RF estimate", color="#1f597c")
            ax.scatter(*truth.T, s=17, marker="o", label="RTK fix", facecolor="white", edgecolor="#282e36", lw=.9)
            ax.scatter(*anchors.T, marker="^", s=35, c=["#276cb5","#23884f","#ad3841","#c38a07"])
            ax.set_title(f"{heading}  ·  median {np.median(err):.2f} m")
            ax.set_aspect("equal")
            ax.grid(alpha=.15)
            if col == 0:
                ax.set_ylabel(f"{model}\nSite Y (m)")
            if row == 1:
                ax.set_xlabel("Site X (m)")
    axes[0, 1].legend(loc="best", fontsize=8)
    fig.savefig(HERE/"spatial-and-walk-comparison.png", dpi=165)
    (HERE/"spatial-and-walk-comparison.json").write_text(json.dumps(numbers, indent=2)+"\n")


if __name__ == "__main__":
    main()
