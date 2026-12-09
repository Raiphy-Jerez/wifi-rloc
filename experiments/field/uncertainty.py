"""Within-outing sensitivity to resampling complete held cells and time blocks."""

import csv
import itertools
import sys

import numpy as np
from tables import RESULTS, estimates, positions, read_rows


def main():
    registry = read_rows(RESULTS / "fixes.csv")
    rng = np.random.default_rng(73)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "evaluation",
            "clusters",
            "draws",
            "median_low_m",
            "median_high_m",
            "paired_score_change_low_m",
            "paired_score_change_high_m",
        ]
    )
    for part in ("validation29", "reserved38", "later59", "walk180"):
        primary = estimates("missed_beacon", part)
        prior = estimates("continued_comparison", part)
        rows = [r for r in registry if int(r["fix_id"]) in primary]
        ids = [int(r["fix_id"]) for r in rows]
        true = positions(rows, "truth")
        errors = np.array(
            [
                np.linalg.norm(np.stack([p[i] for i in ids]) - true, axis=1)
                for p in (primary, prior)
            ]
        )
        if part in ("validation29", "reserved38"):
            keys = [(r["cell_x"], r["cell_y"]) for r in rows]
        elif part == "later59":
            keys = [
                (int(r["decision_elapsed_us"]) - int(rows[0]["decision_elapsed_us"]))
                // 15000000
                for r in rows
            ]
        else:
            keys = [
                next(b for b in range(1, 5) if r[f"walk_fold_{b}_role"] == "test")
                for r in rows
            ]
        groups = [
            [i for i, key in enumerate(keys) if key == group]
            for group in sorted(set(keys))
        ]
        n = len(groups)
        draws = (
            itertools.product(range(n), repeat=n)
            if n == 4
            else rng.integers(n, size=(4000, n))
        )
        values = []
        for draw in draws:
            e = errors[:, np.concatenate([groups[g] for g in draw])]
            median, p95 = np.percentile(e, [50, 95], axis=1)
            score = median + 0.25 * p95
            values.append([median[0], score[0] - score[1]])
        intervals = np.percentile(values, [2.5, 97.5], axis=0)
        writer.writerow([part, n, len(values), *intervals.T.flatten()])


if __name__ == "__main__":
    main()
