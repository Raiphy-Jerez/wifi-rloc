"""Refit a one-second RSSI/CSI kernel fingerprint on measured and interpolated windows."""

from collections import Counter

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from tables import HERE, estimates, read_rows


def fit_predict(train, query):
    rows = train + query
    blocks = []
    for name, dim, weight in (
        ("signal", 5, 1),
        ("fading", 9, 0.35),
        ("shape", 36, 0.15),
    ):
        values = np.array(
            [[float(r[f"{name}_{i + 1}"]) for i in range(dim)] for r in rows]
        )
        if name == "signal":
            scaled = values / 5
        else:
            calibration = values[: len(train)]
            lo, hi = np.percentile(calibration, [10, 90], axis=0)
            scale = np.maximum((hi - lo) / 2.56, 0.025 if name == "shape" else 1.0)
            scaled = np.clip((values - np.median(calibration, axis=0)) / scale, -6, 6)
        blocks.append(scaled * np.sqrt(weight / dim))
    features = np.column_stack(blocks)
    kernel = np.exp(
        -cdist(features, features[: len(train)], "sqeuclidean") / (2 * 1.7**2)
    )
    labels = np.array(
        [[float(r["x_m"]), float(r["y_m"])] for r in train], dtype=np.float32
    )
    cells = list(map(tuple, np.floor(labels / 2)))
    sizes = Counter(cells)
    penalty = [
        np.sqrt(sizes[c]) / (0.35 if r["left_fix_id"] else 1.0)
        for c, r in zip(cells, train)
    ]
    center = labels.mean(0)
    coef = solve(
        kernel[: len(train)] + np.diag(0.015 * np.array(penalty)),
        labels - center,
        assume_a="pos",
    )
    return kernel[len(train) :] @ coef + center


def main():
    rows = read_rows(HERE / "inputs/fingerprint_windows.csv")
    for part in ("spatial", "chronological"):
        train = [r for r in rows if r["partition"] == part and r["role"] == "train"]
        query = [r for r in rows if r["partition"] == part and r["role"] != "train"]
        pred = fit_predict(train, query)
        ref = estimates(
            "rf_fingerprint", "later59" if part == "chronological" else "reserved38"
        )
        if part == "spatial":
            ref.update(estimates("rf_fingerprint", "validation29"))
        assert len(query) == len(ref)
        target = np.stack([ref[int(r["fix_id"])] for r in query])
        np.testing.assert_allclose(pred, target, rtol=0, atol=0.00001)
        print(
            f"{part}: {len(train)} training windows, {len(query)} queries, max coordinate difference {abs(pred - target).max():.8f} m"
        )


if __name__ == "__main__":
    main()
