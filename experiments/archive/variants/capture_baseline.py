"""Refit the previous short RSSI model on identical whole-capture folds."""

import json
from collections import Counter

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from combined_history import ROOT, OUT, evaluate
from history_rf import signal_features


def capture_features(path):
    with np.load(path) as data:
        epochs = data["elapsed_us"]
        rssi = data["meta"][:, :4, 0] * 100.
        mask = data["mask"][:, :4]
        target = data["target"]
    xs, ys, ts = [], [], []
    for i in np.where(np.isfinite(target).all(axis=1))[0]:
        start = i - 15
        if start < 0 or np.any(np.diff(epochs[start:i+1]) != 25000):
            continue
        seen = mask[start:i+1]
        if not seen.any(axis=0).all():
            continue
        medians = np.array([np.median(rssi[start:i+1, a][seen[:, a]]) for a in range(4)])
        xs.append(signal_features(medians) / (5 * np.sqrt(5)))
        ys.append(target[i, :2])
        ts.append(epochs[i])
    return np.array(xs), np.array(ys), np.array(ts)


def main():
    paths = json.loads((ROOT / "field-splits.json").read_text())["splits"]["all"]
    config = json.loads((ROOT / "results.json").read_text())["models"]["fingerprint_rssi"]
    assert config["variant"] == "rssi_per_anchor"
    data = [capture_features(path) for path in paths]
    predictions = []
    times = []
    for i, (x_test, _, t_test) in enumerate(data):
        train = [d for j,d in enumerate(data) if j != i]
        x_train = np.concatenate([d[0] for d in train])
        y_train = np.concatenate([d[1] for d in train])
        times.append(t_test)
        cells = list(map(tuple,np.floor(y_train / 2.)))
        counts = Counter(cells)
        reg = config["penalty"] * np.sqrt([counts[cell] for cell in cells])
        length = 2 * config["radius"]**2
        gram = np.exp(-cdist(x_train,x_train,"sqeuclidean") / length)
        trend = y_train.mean(axis=0)
        weights = solve(gram + np.diag(reg), y_train - trend, assume_a="pos")
        pred = np.exp(-cdist(x_test,x_train,"sqeuclidean") / length) @ weights + trend
        predictions.append(pred)
    with np.load(OUT / "whole-capture-predictions.npz") as field:
        np.testing.assert_array_equal(field["epochs"],np.concatenate(times))
        truth = np.concatenate([row[1] for row in data])
        np.testing.assert_allclose(field["truth"],truth)
        old = np.concatenate(predictions)
        report = dict(baseline=evaluate(old, truth), combined=evaluate(field["pred"],truth),
                      closer_fixes=int(np.sum(np.linalg.norm(field["pred"]-truth,axis=1)<np.linalg.norm(old-truth,axis=1))))
        field_name = str(field["fold"][-1])
        for name in np.unique(field["fold"]):
            m = field["fold"] == name
            report[name] = dict(baseline=evaluate(old[m], truth[m]), combined=evaluate(field["pred"][m],truth[m]))
        np.savez_compressed(OUT / "whole-capture-baseline.npz", epochs=field["epochs"], pred=old)
    (OUT / "whole-capture-comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    for key in ("baseline","combined"):
        print(key,*(report[key][metric] for metric in ("p50","position_rmse","p95","p99","max")))
    print("closer",report["closer_fixes"])
    print("last baseline", report[field_name]["baseline"])


if __name__=="__main__":
    main()
