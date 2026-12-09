"""Blend the four fixed estimators using validation-only convex regression."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from calibrate_rssi import evaluate

ROOT = Path.cwd()
SPATIAL = ROOT / "spatial"
OUT = ROOT / "csi_research_fusion"
NAMES = ("prior_rssi", "history", "dense", "wideband_csi")
PATHS = (
    SPATIAL / "rssi-fingerprint-model.npz", SPATIAL / "history-rf/predictions.npz",
    SPATIAL / "dense-training/predictions.npz", ROOT / "csi_research/predictions.npz",
)
MODELS = (
    SPATIAL / "rssi-fingerprint-model.npz", SPATIAL / "history-rf/model.npz",
    SPATIAL / "dense-training/model.npz", ROOT / "csi_research/model.npz",
)
PENALTY = 2.


def prior_rssi(epochs):
    from csi_research import collect
    rows = [{"elapsed_us": t} for t in epochs]
    files = json.loads((SPATIAL / "field-splits.json").read_text())["splits"]["all"]
    x = collect(rows, files)["rssi"] / np.sqrt(5)
    with np.load(MODELS[0]) as model:
        d2 = ((x[:,None] - model["train_features"])**2).sum(-1)
        return np.exp(-d2 / (2 * model["radius"]**2)) @ model["weights"] + model["trend"]


def predictions(role, epochs):
    pieces = []
    for name, path in zip(NAMES, PATHS):
        if name == "prior_rssi":
            pieces.append(prior_rssi(epochs))
            continue
        if name == "dense" and role == "validation":
            path = path.with_name("validation-predictions.npz")
        with np.load(path) as archive:
            if role == "validation" and name != "dense":
                key = "validation" if name == "wideband_csi" else "val"
                stamp, pred = f"{key}_epochs", f"{key}_pred"
            else:
                stamp, pred = "epochs", "pred"
            np.testing.assert_array_equal(archive[stamp], epochs)
            pieces.append(archive[pred])
    result = np.stack(pieces, axis=1)
    assert np.isfinite(result).all()
    return result


def audit(rows):
    # Union of inputs across the branches. A short dense training window
    # must not intersect the added 0.6 s of any held-out history.
    protected = np.array([int(r["elapsed_us"]) for r in rows if r["role"] in ("test", "validation")])
    with np.load(SPATIAL / "dense-training/training-labels.npz") as archive:
        dense = archive["epochs"][archive["interpolated"]]
    delta = dense[:,None] - protected
    overlaps = int(np.sum((delta >= -975000) & (delta <= 375000)))
    assert overlaps == 0, f"{overlaps} mixed-model train/test history overlaps"
    return dict(dense_count=len(dense), cross_family_training_window_overlaps=overlaps)


def blend(values, weights):
    return np.einsum("npc,p->nc", values, weights)


def main():
    OUT.mkdir(exist_ok=True)
    split = SPATIAL / "spatial-split.csv"
    with split.open() as stream:
        rows = list(csv.DictReader(stream))
    split_audit = audit(rows)
    def targets(role):
        selected = [r for r in rows if r["role"] == role]
        return (np.array([int(r["elapsed_us"]) for r in selected]),
                np.array([[float(r[c]) for c in ("x_m","y_m")] for r in selected]))
    val, target = targets("validation")
    preds = predictions("validation", val)
    uniform = np.full(len(NAMES), 1/len(NAMES))
    def objective(weights):
        error = blend(preds, weights) - target
        return np.mean(np.sum(error**2, axis=1)) + PENALTY * np.sum((weights-uniform)**2)
    opt = minimize(objective, uniform, method="SLSQP", bounds=[(0,1)]*len(NAMES),
                   constraints=[dict(type="eq",fun=lambda w:w.sum()-1)],
                   options=dict(ftol=1e-11,maxiter=100))
    if not opt.success:
        raise RuntimeError(opt.message)
    weights = np.maximum(opt.x, 0)
    weights = weights / weights.sum()
    validation = evaluate(blend(preds,weights), target)
    recipe = dict(frame=0, order=NAMES, weights=weights.tolist(), penalty_m2=PENALTY,
                  validation=validation, split_sha256=sha256(split.read_bytes()).hexdigest(),
                  model_sha256={name:sha256(path.read_bytes()).hexdigest() for name,path in zip(NAMES,MODELS)},
                  models={name:str(path.relative_to(ROOT)) for name,path in zip(NAMES,MODELS)},
                  audit=split_audit)
    (OUT / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    test, truth = targets("test")
    pred = blend(predictions("test", test), weights)
    result = dict(recipe, test=evaluate(pred, truth))
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(OUT / "predictions.npz", epochs=test, truth=truth, pred=pred,
                        val_epochs=val, val_pred=blend(preds, weights), val_truth=target)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
