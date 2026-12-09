"""Apply the frozen spatial-validation recipe to the earlier chronological split."""

from collections import Counter
from pathlib import Path
import json

import numpy as np
from scipy.spatial.distance import cdist
from radio_metrics import position_metrics
from history_rf import OUTPUT, feature_blocks, fit, infer, fingerprint


def windows(paths, frames):
    features, positions, used, epochs = [], [], set(), []
    for path in paths:
        with np.load(path) as d:
            times = d["elapsed_us"]
            valid = d["mask"][:, :4]
            dbm = np.where(valid, d["meta"][:, :4, 0] * 100, np.nan)
            channel = d["channel"]
            truth = d["target"]
        for end in np.flatnonzero(np.isfinite(truth).all(1)):
            start = end
            while start > 0 and end-start+1 < frames and times[start]-times[start-1] == 25000:
                start -= 1
            if end-start+1 < 16 or not valid[end-15:end+1].any(0).all():
                continue
            keep = slice(start,end+1)
            features.append({frames:fingerprint(dbm[keep], channel[keep])})
            epochs.append(times[end])
            positions.append(truth[end,:2])
            used.update(times[keep])
    return features, np.array(positions), used, np.array(epochs)


def main():
    config = json.loads((OUTPUT / "selection.json").read_text())["config"]
    recipe = json.loads((Path.cwd() / "field-splits.json").read_text())["splits"]
    training, ytrain, observation_train, _ = windows(recipe["train"], config["frames"])
    testing, ytest, observation_test, epochs = windows(recipe["test"], config["frames"])
    assert observation_train.isdisjoint(observation_test)
    indices = np.arange(len(training))
    blocks, _ = feature_blocks(training+testing, config["frames"], indices)
    distances = sum(cdist(blocks[key], blocks[key][indices], "sqeuclidean") * weight
                    for key, weight in config["coefficients"].items())
    cells = [tuple(row) for row in np.floor(ytrain/2)]
    counts = Counter(cells)
    cell_weight = np.sqrt([counts[cell] for cell in cells])
    trend, weights = fit(distances[indices], ytrain, cell_weight, config["radius"], config["ridge"])
    guess = infer(distances[len(indices):], trend, weights, config["radius"])
    results = dict(training_labels=len(indices), test=position_metrics(guess, ytest),
                   note="Recipe previously selected on overlapping spatial partition of same raw archive.")
    np.savez_compressed(OUTPUT/"chronology-predictions.npz", epochs=epochs, truth=ytest, pred=guess)
    (OUTPUT/"chronology-results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
