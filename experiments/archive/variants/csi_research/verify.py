"""Check the saved CSI model against the held-out predictions from the fit."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

folder = (Path.cwd() / "csi_research")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csi_research import SPLIT, collect

with SPLIT.open() as stream:
    rows = [row for row in csv.DictReader(stream) if row["role"] == "test"]
sources = json.loads((folder.parent / "spatial/field-splits.json").read_text())["splits"]["all"]
settings = json.loads((folder / "selection.json").read_text())
features = collect(rows, sources)
with np.load(folder / "model.npz") as model:
    dims = {k: weight * settings["balance"] for k, weight in settings["weights"].items()}
    dims["rssi"] = 1
    distances = 0
    for k, weight in dims.items():
        feature = np.clip((features[k] - model[k + "_median"]) / model[k + "_scale"], -8, 8)
        feature /= np.sqrt(feature.shape[1])
        distances += weight * ((feature[:, None] - model[k + "_train"][None])**2).sum(-1)
    estimate = np.exp(-distances/(2 * settings["width"]**2)) @ model["weights"] + model["trend"]
with np.load(folder / "predictions.npz") as original:
    np.testing.assert_array_equal(original["epochs"], [int(r["elapsed_us"]) for r in rows])
    np.testing.assert_allclose(estimate, original["pred"], rtol=1e-9, atol=1e-9)
    print(f"{len(estimate)} predictions verified; maximum coordinate delta {abs(estimate-original['pred']).max():.2e} m")
