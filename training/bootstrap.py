"""Paired whole-session bootstrap, never random packet resampling."""

from pathlib import Path
import argparse, json
import numpy as np
from .dataset import Windows, load_splits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=400)
    p.add_argument("--seed", type=int, default=103)
    p.add_argument("--legacy-splits", help="optional second suite used for campaign evaluation")
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    result = {}
    suites = [("full_v2", "artifacts/v2/full_splits.json", 4)]
    if a.legacy_splits:
        suites.append(("legacy_v1", a.legacy_splits, 1))
    for suite, splits, stride in suites:
        errors = []
        session = epochs = None
        for label in ("v1", "v2"):
            path = Path(f"artifacts/v2/comparison/{suite}/{label}/predictions.npz")
            with np.load(path) as predictions:
                if "session" in predictions and "utc_us" in predictions:
                    ids, times = predictions["session"], predictions["utc_us"]
                else:
                    # Older predictions stored only the ordered multimodal windows.
                    d = Windows(load_splits(splits)["test"], stride=stride, anchors=4,
                                precompute=False, rf_only=False)
                    ids = np.array([str(d.episodes[e]["session"].item()) for e, t in d.index])
                    times = np.array([d.episodes[e]["utc_us"][t] for e, t in d.index])
                err = np.linalg.norm(predictions["pred"][:, :2] - predictions["truth"][:, :2], axis=1)
                if len(ids) != len(err) or len(times) != len(err):
                    raise ValueError("prediction count differs from the window identifiers")
                if session is not None and (
                    not np.array_equal(session, ids) or not np.array_equal(epochs, times)
                ):
                    raise ValueError("paired bootstrap requires predictions on identical windows")
                session, epochs = ids, times
                errors.append(err)
        groups = [np.flatnonzero(session == sid) for sid in dict.fromkeys(session)]
        changes = []
        for _ in range(a.samples):
            index = np.concatenate(
                [groups[j] for j in rng.integers(0, len(groups), len(groups))]
            )
            changes.append(np.median(errors[1][index]) - np.median(errors[0][index]))
        result[suite] = {
            "sessions": len(groups),
            "bootstrap_samples": a.samples,
            "seed": a.seed,
            "v2_minus_v1_median_error_ci95_m": np.percentile(
                changes, [2.5, 97.5]
            ).tolist(),
        }
    Path("artifacts/v2/bootstrap.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
