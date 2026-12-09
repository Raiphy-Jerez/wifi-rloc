"""Rebuild buffered location roles and audit measured walk and chronology membership."""

from collections import Counter

import numpy as np
from scipy.spatial.distance import cdist
from tables import RESULTS, positions, read_rows


def main():
    rows = read_rows(RESULTS / "fixes.csv")
    cells = read_rows(RESULTS / "spatial_cells.csv")
    assignment = {
        (int(c["cell_x"]), int(c["cell_y"])): c["initial_role"] for c in cells
    }
    xy = positions(rows, "truth")
    cell_id = np.floor(xy / 2).astype(int)
    role = np.array([assignment[tuple(c)] for c in cell_id], dtype=object)
    distance = cdist(xy, xy)
    role[(role == "validation") & (distance[:, role == "test"].min(1) < 0.65)] = (
        "buffer"
    )
    protected = np.isin(role, ["validation", "test"])
    role[(role == "train") & (distance[:, protected].min(1) < 0.65)] = "buffer"
    np.testing.assert_array_equal(role, [r["spatial_role"] for r in rows])
    assert Counter(role) == {"train": 278, "validation": 29, "test": 38, "buffer": 7}
    chronological = [r["chronological_role"] for r in rows]
    assert Counter(chronological) == {
        "train": 259,
        "validation": 28,
        "test": 59,
        "guard": 6,
    }
    assert max(i for i, r in enumerate(chronological) if r == "train") < min(
        i for i, r in enumerate(chronological) if r == "test"
    )
    elapsed = np.array([int(r["decision_elapsed_us"]) for r in rows])
    assert np.all(np.diff(elapsed) > 0)
    np.testing.assert_array_equal(
        elapsed + 5000, [int(r["solution_elapsed_us"]) for r in rows]
    )
    extra = read_rows(RESULTS / "walk_interpolated.csv")
    endpoints = {int(r["fix_id"]): int(r["solution_elapsed_us"]) for r in rows}
    walks = set()
    for b in range(1, 5):
        roles = [r[f"walk_fold_{b}_role"] for r in rows]
        held = {i for i, v in enumerate(roles) if v == "test"}
        assert len(held) == 45 and not walks.intersection(held)
        start, stop = elapsed[min(held)], elapsed[max(held)]
        np.testing.assert_array_equal(
            elapsed[sorted(held)], np.arange(start, stop + 1, 1000000)
        )
        keep = (elapsed < start - 5000000) | (elapsed > stop + 5000000)
        expected = np.where(keep, "train", "guard")
        expected[sorted(held)] = "test"
        np.testing.assert_array_equal(roles, expected)
        for r in extra:
            t = int(r["decision_elapsed_us"])
            active = t < start - 5000000 or t > stop + 5000000
            assert (r[f"walk_fold_{b}_role"] == "train") == active
            left, right = (int(r[key]) for key in ("left_fix_id", "right_fix_id"))
            assert (
                endpoints[left] < t < endpoints[right]
                and endpoints[right] - endpoints[left] == 1000000
            )
            if active:
                assert rows[left - 1][f"walk_fold_{b}_role"] != "test"
                assert rows[right - 1][f"walk_fold_{b}_role"] != "test"
        walks.update(held)
    assert len(walks) == 180
    print(
        "Verified spatial assignment, chronological ordering and four disjoint test blocks."
    )


if __name__ == "__main__":
    main()
