"""Replay the two primary synthetic comparisons against the saved predictions."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "simulation"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DATA))
from prepare_training import training_arrays


def replay_models(suite, episodes, rows, saved):
    import torch
    from torch.utils.data import DataLoader
    from training.dataset import Windows
    from load_model import load_model

    torch.set_num_threads(2)
    names = ("rf_subset",) if suite == "rf_subset" else ("v2_stage_4", "legacy_33")
    models = {name: load_model(name) for name in names}
    stride = {"stage_4": 4, "historical_33": 1, "rf_subset": 8}[suite]
    maxima = dict.fromkeys(models, 0.0)
    count = 0
    with TemporaryDirectory() as work, torch.inference_mode():
        path = Path(work) / "episode.npz"
        for episode in episodes:
            arrays = training_arrays(DATA / "episodes" / (episode + ".npz"), rows[episode])
            np.savez(path, **arrays)
            dataset = Windows([path], stride=stride, anchors=4, rf_only=suite == "rf_subset")
            selected = np.flatnonzero(saved["episode_number"] == int(episode.split("_")[-1]))
            np.testing.assert_array_equal(saved["frame"][selected], [t for _, t in dataset.index])
            offset = 0
            for rf, meta, mask, sensor, target in DataLoader(dataset, batch_size=8):
                indices = selected[offset:offset + len(target)]
                np.testing.assert_array_equal(target.numpy(), saved["truth"][indices])
                for name, model in models.items():
                    if model.version == 1:
                        pred, attention, _ = model(rf[..., :14], meta[..., :37], mask, sensor[..., :33])
                    else:
                        pred, attention, _ = model(rf, meta, mask, sensor)
                    expected = saved[name][indices]
                    np.testing.assert_allclose(pred.numpy(), expected, atol=1e-4, rtol=1e-5)
                    np.testing.assert_allclose(attention.numpy(), saved[name + "_attention"][indices],
                                               atol=1e-5, rtol=1e-5)
                    maxima[name] = max(maxima[name], float(np.max(np.abs(pred.numpy() - expected))))
                offset += len(target)
            count += offset
    print(suite, count, "windows. Maximum absolute prediction differences", maxima)


LEFT, RIGHT = np.array(list(combinations(range(4), 2))).T


def log_distance_pairs(xy, anchors):
    distances = np.sqrt(((xy[..., None, :] - anchors[..., :2]) ** 2).sum(-1)
                        + (2.5 - anchors[..., 2]) ** 2)
    log_distances = np.log10(np.maximum(0.3, distances))
    return log_distances[..., LEFT] - log_distances[..., RIGHT]


def rssi_values(data):
    # Match float32 normalization at the training interface.
    return (data["rssi_dbm"].astype(np.float64) / 100).astype(np.float32) * 100


def replay_rssi(splits, episodes, saved):
    from scipy.optimize import least_squares

    factors, observations = [], []
    for episode in splits["train"]:
        with np.load(DATA / "episodes" / (episode + ".npz"), allow_pickle=False) as d:
            seen = d["received"][::8]
            valid = seen[:, LEFT] & seen[:, RIGHT]
            distance_pairs = log_distance_pairs(d["target"][::8, :2], d["anchor_xyz_m"].astype(np.float32))
            rssi = rssi_values(d)[::8]
            factors.extend((-10 * distance_pairs)[valid])
            observations.extend((rssi[:, LEFT] - rssi[:, RIGHT])[valid])
    design, obs = np.asarray(factors), np.asarray(observations)
    fit = least_squares(lambda exponent: design * exponent[0] - obs, [2.0],
                        loss="soft_l1", f_scale=4, bounds=(1.0, 4.0))
    exponent = float(fit.x[0])
    report = json.loads((HERE / "metrics.json").read_text())["stage_4"]
    assert len(obs) == report["rssi_fitting_pairs"]
    np.testing.assert_allclose(exponent, report["rssi_exponent"], rtol=1e-6)
    axis = np.arange(-4, 24.01, 0.25)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    count = valid_count = 0
    for episode in episodes:
        with np.load(DATA / "episodes" / (episode + ".npz"), allow_pickle=False) as d:
            expected = -10 * exponent * log_distance_pairs(grid, d["anchor_xyz_m"].astype(np.float32))
            seen = d["received"]
            rssi = rssi_values(d)
            diffs = rssi[:, LEFT] - rssi[:, RIGHT]
            pairs = seen[:, LEFT] & seen[:, RIGHT]
        for row in np.flatnonzero(saved["episode_number"] == int(episode.split("_")[-1])):
            end = int(saved["frame"][row])
            history = slice(end - 15, end + 1)
            usable = pairs[history].any(axis=0)
            current = seen[end].any()
            valid = current and len(set(LEFT[usable]) | set(RIGHT[usable])) >= 3
            assert valid == saved["common_valid"][row]
            if valid:
                obs = np.array([np.median(diffs[history, j][pairs[history, j]]) for j in np.flatnonzero(usable)])
                residual = (expected[:, usable] - obs) / 4
                xy = grid[np.argmin(np.sqrt(1 + residual**2).sum(axis=1))]
                np.testing.assert_array_equal(xy, saved["rssi_xy_m"][row])
                valid_count += 1
            else:
                assert np.isnan(saved["rssi_xy_m"][row]).all()
            count += 1
    print("RSSI", valid_count, "eligible of", count, "windows. Fitted exponent", exponent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["stage_4", "historical_33", "rf_subset"], default="stage_4")
    parser.add_argument("--method", choices=["models", "rssi", "both"], default="models")
    parser.add_argument("--first-episode", action="store_true", help="check one held-out episode")
    args = parser.parse_args()
    if args.method != "models" and args.suite != "stage_4":
        parser.error("RSSI predictions are available for stage_4")
    splits = json.loads((DATA / "splits" / (args.suite + ".json")).read_text())
    with (DATA / "episodes.csv").open() as stream:
        rows = {r["episode"]: r for r in csv.DictReader(stream)}
    with np.load(HERE / (args.suite + "_windows.npz"), allow_pickle=False) as results:
        saved = {k: results[k] for k in results.files}
    episodes = splits["test"][:1] if args.first_episode else splits["test"]
    if args.method in ("rssi", "both"):
        replay_rssi(splits, episodes, saved)
    if args.method in ("models", "both"):
        replay_models(args.suite, episodes, rows, saved)


if __name__ == "__main__":
    main()
