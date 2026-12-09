"""Audit paired errors on the frozen cells, with uncertainty from resampling cells."""
from pathlib import Path
import argparse
import csv
import json

import numpy as np

def load_pairs(directory):
    with (directory / "fixes.csv").open() as stream:
        fixes = [r for r in csv.DictReader(stream) if r["spatial_role"] == "test"]
    ids = [int(r["fix_id"]) for r in fixes]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Expected distinct held-out fix IDs")
    methods = {"rf_fingerprint": {}, "pair_comparison": {}}
    with (directory / "predictions.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["evaluation"] != "reserved38" or row["method"] not in methods:
                continue
            by_id = methods[row["method"]]
            key = int(row["fix_id"])
            if key in by_id:
                raise ValueError(f"Duplicate prediction for fix {key}")
            by_id[key] = [float(row["pred_x_m"]), float(row["pred_y_m"])]
    if any(set(by_id) != set(ids) for by_id in methods.values()):
        raise ValueError("Each method must predict exactly the held-out fixes")
    original, newest = (np.array([by_id[i] for i in ids]) for by_id in methods.values())
    truth = np.array([[float(r["truth_x_m"]), float(r["truth_y_m"])] for r in fixes])
    coords = [(int(r["cell_x"]), int(r["cell_y"])) for r in fixes]
    return original, newest, truth, coords


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[3] / "results" / "field")
    parser.add_argument("--output", type=Path, help="Optional JSON report")
    args = parser.parse_args()
    original, newest, truth, coords = load_pairs(args.results)
    loss = np.linalg.norm(np.stack((original, newest)) - truth, axis=2)
    by_cell = {c: np.array([i for i, cell in enumerate(coords) if cell == c])
               for c in sorted(set(coords))}
    rng = np.random.default_rng(92164)
    clusters = list(by_cell.values())
    delta = []
    medians = []
    for sample in rng.integers(len(clusters),size=(5000,len(clusters))):
        idx = np.concatenate([clusters[i] for i in sample])
        a,b = np.median(loss[:,idx], axis=1)
        delta.append(a-b)
        medians.append(b)
    cell_details=[]
    for c,ids in by_cell.items():
        e=loss[:,ids]
        cell_details.append(dict(cell=list(c),count=len(ids),original_m=float(np.median(e[0])),
                                 compared_m=float(np.median(e[1]))))
    result = dict(
        n=len(coords), cells=len(clusters), n_closer=int((loss[1] < loss[0]).sum()),
        n_cells_median_improved=sum(r["compared_m"] < r["original_m"] for r in cell_details),
        n_within_1m=int((loss[1] <= 1.).sum()),
        n_between_1_and_2m=int(((loss[1]>1.) & (loss[1]<=2.)).sum()),
        median_m=float(np.median(loss[1])),
        cell_bootstrap_p025_p975_m=np.quantile(medians,[.025,.975]).tolist(),
        median_gain_cell_bootstrap_p025_p975_m=np.quantile(delta,[.025,.975]).tolist(),
        basis="Resample all 14 assigned cells with replacement, retaining all fixes per chosen cell. This describes within-outing sensitivity and excludes uncertainty from model selection, temporal dependence across cells, and transfer to new outings.",
        by_cell=cell_details
    )
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n")
    print(report)


if __name__=="__main__":
    main()
