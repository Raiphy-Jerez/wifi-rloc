"""Recompute matched RF-only point errors and training-cell-cluster uncertainty."""
import json
from pathlib import Path
import csv

import numpy as np

HERE = (Path.cwd() / "analysis")
EXP = Path.cwd() / "spatial"


def metrics(values):
    med, p95, p99, worst = np.percentile(values, [50, 95, 99, 100])
    return dict(fixes=len(values), median=float(med), p95=float(p95), p99=float(p99),
                maximum=float(worst), within_one_m=int(sum(values <= 1)), rmse=float(np.mean(values**2)**.5))


def bootstrap(by_group, reference, errors):
    rng = np.random.default_rng(83712)
    groups = list(by_group.values())
    diff, absolute = [], []
    for sample in rng.integers(len(groups), size=(5000, len(groups))):
        indices = np.concatenate([groups[g] for g in sample])
        estimate = np.median(errors[indices])
        absolute.append(estimate)
        diff.append(estimate - np.median(reference[indices]))
    return dict(groups=len(groups), spatial_median_percentiles=np.percentile(absolute, [2.5, 50, 97.5]).tolist(),
                candidate_minus_reference_median_percentiles=np.percentile(diff, [2.5, 50, 97.5]).tolist())


def main():
    methods = ("host-motion-experts", "host-link-erasures", "host-location-ratio")
    with (EXP/"spatial-split.csv").open() as f:
        labels = {int(r["elapsed_us"]):(int(r["cell_x"]),int(r["cell_y"])) for r in csv.DictReader(f) if r["role"]=="test"}
    output = {}
    for part,n in (("spatial",38),("chronology",59)):
        errors, held, truth = {}, None, None
        for index, method in enumerate(methods):
            with np.load(EXP/method/(part+".npz")) as f:
                epochs, xy, predicted = f["epochs"], f["truth"], f["pred"]
            assert len(np.unique(epochs)) == len(epochs) == n
            assert np.isfinite(predicted).all() and np.isfinite(xy).all()
            if index:
                np.testing.assert_array_equal(epochs, held)
                np.testing.assert_allclose(xy, truth, atol=1.e-6)
            held,truth = epochs,xy
            errors[method] = np.linalg.norm(predicted-xy,axis=1)
        output[part] = {method:metrics(error) for method,error in errors.items()}
        if part == "spatial":
            assert set(labels) == set(held)
            by_group = {}
            for i, t in enumerate(held):
                by_group.setdefault(labels[t],[]).append(i)
            for m in methods[1:]:
                output[part][m]["cell_bootstrap_versus_further_trained"] = bootstrap(by_group,errors[methods[0]],errors[m])
        for m in methods[1:]:
            output[part][m]["closer_than_further_trained"] = int(sum(errors[m]<errors[methods[0]]))
    (HERE/"verified-host-benchmarks.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__ == "__main__":
    main()
