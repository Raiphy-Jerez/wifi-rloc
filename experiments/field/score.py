"""Recompute horizontal errors and coverage from the public tables."""

import argparse
import csv
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import Delaunay
from tables import RESULTS, positions, read_rows


def metrics(error):
    if not len(error) or not np.isfinite(error).all():
        raise ValueError("Expected a finite horizontal error for every registered fix")
    return [
        len(error),
        error.mean(),
        np.sqrt(np.mean(error**2)),
        *np.percentile(error, [50, 90, 95, 99]),
        error.max(),
        int((error <= 0.5).sum()),
        int((error <= 1).sum()),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", help="Filter the CSV output by model name.")
    args = parser.parse_args()
    fixes = read_rows(RESULTS / "fixes.csv")
    reg = {int(r["fix_id"]): r for r in fixes}
    assert len(reg) == len(fixes) == 352
    truth = {i: p for i, p in zip(reg, positions(fixes, "truth"))}
    plans = {
        name: {i for i, r in reg.items() if r[col] == role}
        for name, col, role in [
            ("reserved38", "spatial_role", "test"),
            ("validation29", "spatial_role", "validation"),
            ("later59", "chronological_role", "test"),
            ("chronological_validation28", "chronological_role", "validation"),
        ]
    }
    blocks = [
        {i for i, r in reg.items() if r[f"walk_fold_{b}_role"] == "test"}
        for b in range(1, 5)
    ]
    plans["walk180"] = set.union(*blocks)
    plans["capture352"] = set(reg)
    groups = defaultdict(dict)
    for row in read_rows(RESULTS / "predictions.csv"):
        method, part = row["method"], row["evaluation"]
        if args.method and method != args.method:
            continue
        obs = int(row["fix_id"])
        group = groups[method, part]
        if obs in group:
            raise ValueError(f"Duplicate prediction {method} {part} {obs}")
        pred = np.array([float(row["pred_x_m"]), float(row["pred_y_m"])])
        group[obs] = np.linalg.norm(pred - truth[obs])
    if not groups:
        parser.error("Unknown method")
    anchors = np.array(
        [[float(a["x_m"]), float(a["y_m"])] for a in read_rows(RESULTS / "anchors.csv")]
    )
    hull = Delaunay(anchors)
    inside = {i for i in reg if hull.find_simplex(truth[i], tol=1e-8) >= 0}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "method",
            "evaluation",
            "subset",
            "count",
            "mean_m",
            "rmse_m",
            "median_m",
            "p90_m",
            "p95_m",
            "p99_m",
            "maximum_m",
            "within_half_m",
            "within_one_m",
        ]
    )
    for (method, part), group in sorted(groups.items()):
        if set(group) != plans[part]:
            raise ValueError(f"Incomplete registry {method} {part}")
        subsets = {"all": sorted(group)}
        if part == "walk180":
            subsets.update({f"block_{j}": sorted(b) for j, b in enumerate(blocks, 1)})
            subsets.update(
                inside=sorted(set(group) & inside),
                outside=sorted(set(group) - inside),
                outside_prior_tests=sorted(
                    set(group) - plans["reserved38"] - plans["later59"]
                ),
            )
        if part == "capture352":
            subsets.update(
                {
                    f"capture_{j}": [i for i in group if int(reg[i]["capture_id"]) == j]
                    for j in range(1, 7)
                }
            )
        for label, ids in subsets.items():
            writer.writerow(
                [method, part, label, *metrics(np.array([group[i] for i in ids]))]
            )


if __name__ == "__main__":
    main()
