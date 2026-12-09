"""Anchor pairs and error statistics from the project course evaluator."""
from itertools import combinations

import numpy as np

PAIRS = list(combinations(range(4), 2))
LEFT, RIGHT = np.asarray(PAIRS).T


def position_metrics(xy, truth):
    delta = xy - truth
    error = np.linalg.norm(delta, axis=1)
    return {
        "count": len(error),
        "position_rmse": float(np.sqrt(np.mean(error**2))),
        "mean": float(np.mean(error)),
        **{f"p{q}": float(np.percentile(error, q)) for q in [50, 90, 95, 99]},
        "max": float(np.max(error)),
        "axis_mae": np.abs(delta).mean(0).tolist(),
        "axis_bias": delta.mean(0).tolist(),
    }
