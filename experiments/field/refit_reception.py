"""Refit the missed-beacon likelihood from each partition's measured training fixes."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from tables import HERE, RESULTS, estimates, positions, read_rows


def reception_stats(rows):
    tags = [f"a{a}_b{b}" for a in range(4) for b in range(1, 4)]
    return tuple(
        np.array([[float(r[f"{name}_{tag}"]) for tag in tags] for r in rows])
        for name in ("eligible", "received", "power")
    )


def power_features(level):
    u = np.clip(level, -3, 3)
    return np.stack([np.ones_like(u), u, u * u], axis=-1)


def fit(xy, n, k, level):
    _, inv, freq = np.unique(
        np.floor(xy / 2), axis=0, return_inverse=True, return_counts=True
    )
    weights = freq[inv] ** -0.75
    weights *= len(weights) / weights.sum()
    features = power_features(level)
    coefficients = []
    for j in range(12):
        x = features[:, j]

        def loss(beta, x=x, j=j):
            logits = x @ beta
            value = np.sum(
                weights * (n[:, j] * np.logaddexp(0, logits) - k[:, j] * logits)
            ) + 0.65 * (beta @ beta)
            gradient = (
                x.T @ (weights * (n[:, j] * expit(logits) - k[:, j])) + 1.3 * beta
            )
            return value, gradient

        coefficients.append(
            minimize(
                loss, np.zeros(3), jac=True, method="BFGS", options={"gtol": 0.0001}
            ).x
        )
    coef = np.stack(coefficients)
    base = expit(np.einsum("nkd,kd->nk", features, coef))
    axes = [np.arange(c.min() - 9, c.max() + 9, 0.35) for c in xy.T]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    kernel = np.exp(-cdist(grid, xy, "sqeuclidean") / (2 * 4.0**2)) * weights
    total = kernel @ n
    observed = (kernel @ k + 6) / (total + 12)
    expected = (kernel @ (base * n) + 6) / (total + 12)
    return coef, grid, np.clip(logit(observed) - logit(expected), -2.5, 2.5)


def correct(model, priors, n, k, level):
    coef, grid, shift = model
    base = expit(np.einsum("nkd,kd->nk", power_features(level), coef))
    for prior, total, hits, p0 in zip(priors, n, k, base, strict=True):
        p = expit(logit(p0.clip(0.005, 0.995)) + shift)
        ll = (
            (np.log(p) @ hits + np.log1p(-p) @ (total - hits))
            * 50
            / max(1, total.sum())
        )
        score = 1.5 * ll - np.sum((grid - prior) ** 2, axis=1) / 8
        posterior = np.exp(score - score.max())
        yield posterior @ grid / posterior.sum()


def main():
    rows = read_rows(RESULTS / "fixes.csv")
    rf = read_rows(HERE / "inputs/reception.csv")
    for evaluation, role in [
        ("reserved38", "spatial_role"),
        ("later59", "chronological_role"),
        *(("walk180", f"walk_fold_{i}_role") for i in range(1, 5)),
    ]:
        partition = "earlier_later" if evaluation == "later59" else "whole_capture"
        data = {int(r["fix_id"]): r for r in rf if r["histories"] == partition}
        train = [r for r in rows if r[role] == "train"]
        test = [int(r["fix_id"]) for r in rows if r[role] == "test"]
        model = fit(
            positions(train, "truth").astype(np.float32),
            *reception_stats([data[int(r["fix_id"])] for r in train]),
        )
        prior = estimates("continued_comparison", evaluation)
        ref = estimates("missed_beacon", evaluation)
        pred = np.stack(
            list(
                correct(
                    model,
                    [prior[i] for i in test],
                    *reception_stats([data[i] for i in test]),
                )
            )
        )
        target = np.stack([ref[i] for i in test])
        np.testing.assert_allclose(pred, target, rtol=0, atol=2e-5)
        print(
            f"{role}: {len(train)} measured training fixes, {len(test)} queries, max coordinate difference {abs(pred - target).max():.8f} m"
        )


if __name__ == "__main__":
    main()
