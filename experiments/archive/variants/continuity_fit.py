"""Evaluate causal radio-map tracking on the frozen held-out location bins."""

import csv
import json

import numpy as np
from scipy.spatial.distance import cdist

from location_fit import ROOT, NAMES, collect, encode, evaluate
from surface_fit import fit_surface


def track(costs, epochs, grid, rf_width, motion_scale, reset_seconds):
    """Return a causal estimate using only RF measurements and elapsed time."""
    posterior = np.full(len(grid), 1 / len(grid))
    estimates = np.empty((len(epochs), 2))
    step_squared = cdist(grid, grid, "sqeuclidean")
    log_likelihoods = -(costs - costs.min(axis=1, keepdims=True)) / (2 * rf_width**2)
    transitions = {}
    updates = 0
    for index, log_likelihood in enumerate(log_likelihoods):
        elapsed = float(epochs[index] - epochs[index - 1]) / 1e6 if index else 0.0
        if 0 < elapsed <= reset_seconds:
            # Round the timestep for reuse. A 25 ms minimum matches a radio frame.
            stride = max(1, round(elapsed / .025))
            transition = transitions.get(stride)
            if transition is None:
                variance = (.35 * motion_scale)**2 + (stride * .025 * motion_scale)**2
                transition = np.exp(-step_squared / (2 * variance))
                transition /= transition.sum(axis=1, keepdims=True)
                transitions[stride] = transition
            posterior = posterior @ transition
            updates += 1
        else:
            posterior.fill(1 / len(grid))
        log_posterior = np.log(np.maximum(posterior, np.finfo(float).tiny)) + log_likelihood
        posterior = np.exp(log_posterior - log_posterior.max())
        posterior /= posterior.sum()
        estimates[index] = posterior @ grid
    return estimates, updates


def main():
    paths = json.loads((ROOT / "field-splits.json").read_text())["splits"]["all"]
    rows = collect(paths)
    xy = np.asarray([row["xy"] for row in rows])
    epochs = np.asarray([row["time"] for row in rows])
    with (ROOT / "spatial-split.csv").open() as stream:
        roles = {int(row["elapsed_us"]): row["role"] for row in csv.DictReader(stream)}
    train, validation, test = [np.flatnonzero([roles[t] == role for t in epochs]) for role in NAMES]
    features = encode(rows, train)

    axes = [np.arange(positions.min() - 1, positions.max() + 1.01, .75) for positions in xy[train].T]
    grid = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    grid = grid[cdist(grid, xy[train]).min(axis=1) < 3.0]
    surface_models = json.loads((ROOT / "surface-results.json").read_text())
    variants = {
        "anchor RSSI": {"rssi": 1},
        "anchor and hop RSSI": {"rssi": 1, "hop": .3},
        "anchor RSSI and CSI shape": {"rssi": 1, "shape": .4},
        "anchor/hop RSSI and CSI shape": {"rssi": 1, "hop": .3, "shape": .4},
        "CSI shape": {"shape": 1},
    }
    best = None
    for params in surface_models.values():
        blocks = variants[params["variant"]]
        vector = np.concatenate([features[name] * np.sqrt(weight) for name, weight in blocks.items()], axis=1)
        surface = fit_surface(xy[train], vector[train], grid, params["sigma"], params["ridge"])
        val_cost = cdist(vector[validation], surface, "sqeuclidean")
        for width in (.13, .25, .45, .60):
            for motion_scale in (.55, 1, 1.7):
                pred, updates = track(val_cost, epochs[validation], grid, width, motion_scale, 2.5)
                metric = evaluate(pred, xy[validation])
                if best is None or metric["selection_score"] < best[0]:
                    best = (metric["selection_score"], vector, surface, dict(
                        variant=params["variant"], rf_width=width, motion_scale=motion_scale,
                        reset_seconds=2.5, validation=metric, validation_motion_updates=updates))
    _, vector, surface, report = best
    cost = cdist(vector[test], surface, "sqeuclidean")
    pred, updates = track(cost, epochs[test], grid, report["rf_width"], report["motion_scale"], 2.5)
    report.update(test=evaluate(pred, xy[test]), test_motion_updates=updates)
    (ROOT / "tracking-results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(ROOT / "tracking-predictions.npz", epochs=epochs[test], truth=xy[test], track=pred)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
