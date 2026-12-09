"""Render the fixed field partition and the matched held-out comparison."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd() / "spatial"


def main():
    with (ROOT / "spatial-split.csv").open() as stream:
        split = list(csv.DictReader(stream))
    anchors = np.array(json.loads((ROOT / "layout.json").read_text())["anchors"])[:, :2]
    with np.load(ROOT / "predictions.npz") as saved:
        epochs, truth = saved["epochs"], saved["truth"]
        predictions = {
            "RSSI fingerprint": saved["fingerprint_rssi"],
            "RSSI + CSI fingerprint": saved["fingerprint_csi"],
            "Calibrated path loss": saved["path_loss"],
        }
    for file, name in (
        ("tracking-predictions.npz", "RF walk tracker"),
        ("pretrained-finetuned/spatial-test/predictions.npz", "Fine-tuned neural net"),
    ):
        with np.load(ROOT / file) as saved:
            stamp, position = ("epochs", "track") if name == "RF walk tracker" else ("elapsed_us", "pred")
            np.testing.assert_array_equal(saved[stamp], epochs)
            predictions[name] = saved[position][:, :2]

    fig, (site, match, cdf) = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    fig.suptitle("field passive Wi-Fi localization | held-out locations in one outing", fontsize=15)
    for role, color in (("train", "#8397a9"), ("validation", "#996000"), ("test", "#96366b")):
        xy = np.array([(float(r["x_m"]), float(r["y_m"])) for r in split if r["role"] == role])
        site.scatter(*xy.T, s=13, color=color, alpha=.75, label=f"{role.capitalize()} ({len(xy)})")
    pred = predictions["RSSI fingerprint"]
    for a, b in zip(truth, pred):
        match.plot([a[0], b[0]], [a[1], b[1]], linewidth=.65, color="#8995a0", alpha=.55)
    match.scatter(*truth.T, label="RTK fixed", color="#96366b", s=19)
    match.scatter(*pred.T, label="RSSI estimate", color="#165b8a", s=18)
    for axis in (site, match):
        axis.scatter(*anchors.T, marker="^", s=40, color=["#2874d0", "#168450", "#c73b36", "#bb870d"],
                     edgecolors="#26313a", linewidths=.45, label="Anchors")
        axis.set(xlabel="Site X (m)", ylabel="Site Y (m)", aspect="equal")
        axis.set_xlim(-3, 23)
        axis.set_ylim(-3, 22)
    site.set_title("Train, validation and test locations")
    match.set_title("Truth to RSSI estimates")
    for (label, guess), color in zip(predictions.items(), ("#165b8a", "#168450", "#a96834", "#633f83", "#67717b")):
        error = np.sort(np.linalg.norm(guess - truth, axis=1))
        cdf.step(np.r_[0, error], np.arange(len(error) + 1) / len(error), where="post",
                 label=label, color=color, linewidth=1.8)
    cdf.set(title="Error across 38 held-out labels", xlabel="2-D error (m)", ylabel="Fraction of test labels",
            xlim=(0, 19), ylim=(0, 1.025))
    for axis in (site, match,cdf):
        axis.legend(fontsize=8, loc="lower right")
        axis.grid(alpha=.22)
    fig.savefig(ROOT / "held-out-location-results.png", dpi=175)


if __name__ == "__main__":
    main()
