"""Read the public field release tables."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results" / "field"


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def positions(rows, prefix):
    return np.array(
        [[float(row[f"{prefix}_x_m"]), float(row[f"{prefix}_y_m"])] for row in rows]
    )


def estimates(method, evaluation):
    rows = [
        r
        for r in read_rows(RESULTS / "predictions.csv")
        if r["method"] == method and r["evaluation"] == evaluation
    ]
    return {
        int(row["fix_id"]): point for row, point in zip(rows, positions(rows, "pred"))
    }
