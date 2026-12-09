"""Leave out each complete capture with the preselected combined RF recipe."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from combined_history import ROOT, OUT, DEPTH, FRAME, transform, evaluate
from combined_history_chronology import windows


def fit_predict(train, test, recipe):
    xy = np.array([row[1] for row in train])
    supplemental = np.array([row[2] for row in train])
    cells = list(map(tuple, np.floor(xy / 2)))
    count = Counter(cells)
    penalty = np.sqrt([count[cell] for cell in cells]) / np.where(supplemental, .35, 1.)
    parts = []
    for key, weight in recipe["mix"].items():
        vectors = np.stack([row[3][key] for row in train + test])
        sample = vectors[:len(train)]
        q10, q90 = np.percentile(sample, [10, 90], axis=0)
        center = np.median(sample, axis=0)
        scale = np.maximum((q90 - q10) / 2.56, .025 if key == "shape" else 1.)
        if key == "signal":
            center, scale = 0., 5.
        parts.append(transform(vectors, center, scale, key) * np.sqrt(weight))
    features = np.concatenate(parts, axis=1)
    train_features = features[:len(train)]
    distances = cdist(features, train_features, "sqeuclidean")
    kernel = np.exp(-distances / (2 * recipe["width"]**2))
    trend = xy.mean(axis=0)
    weights = solve(kernel[:len(train)] + np.diag(recipe["ridge"] * penalty), xy - trend, assume_a="pos")
    return kernel[len(train):] @ weights + trend


def main():
    paths = json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    frozen = OUT/"selection.json"
    recipe = json.loads(frozen.read_text())["selection"]
    captures = []
    for filename in paths:
        path = Path(filename)
        with np.load(path) as data:
            times = data["elapsed_us"]
            target = data["target"]
        rows, frames = windows([filename], augment=True)
        measured = [r for r in rows if not r[2]]
        assert len(set(times)) == len(times)
        assert frames <= set(times)
        measured_source = times[np.isfinite(target).all(axis=1)]
        supplemental_epochs = np.array([r[0] for r in rows if r[2]])
        j = np.searchsorted(measured_source, supplemental_epochs)
        assert ((j >= 1) & (j < len(measured_source))).all()
        assert ((measured_source[j]-measured_source[j-1]) <= 1_050_000).all()
        # Audit even sources for which a label fell inside the cold-start window.
        sources = set(measured_source)
        frames_test = set()
        for r in measured:
            i = np.searchsorted(times, r[0])
            start = i
            while start > 0 and i - start + 1 < DEPTH and times[start] - times[start-1] == FRAME:
                start -= 1
            assert i - start + 1 >= 16
            frames_test.update(times[start:i+1])
        captures.append(dict(label=path.parent.name, rows=rows, times=set(times), sources=sources,
                             train_frames=frames, test_frames=frames_test, test=measured))
    predictions, references, epochs, folds, stats = [], [], [], [], []
    for k, data in enumerate(captures):
        others = [d for n,d in enumerate(captures) if n != k]
        train = [r for d in others for r in d['rows']]
        test = data['test']
        train_frames = set.union(*(d["train_frames"] for d in others))
        train_sources = set.union(*(d["sources"] for d in others))
        assert train_frames.isdisjoint(data['times'])
        assert train_sources.isdisjoint(data['times'])
        assert set.union(*(d['times'] for d in others)).isdisjoint(data['times'])
        pred = fit_predict(train, test, recipe)
        truth = np.stack([r[1] for r in test])
        e = np.array([r[0] for r in test])
        interp = sum(r[2] for r in train)
        stats.append(dict(capture=data['label'], train=len(train), train_measured=len(train)-interp,
                          train_interpolated=interp, test_measured=len(test),
                          source_truth_rows_before_cold_start=len(data['sources']),
                          train_frames=len(train_frames), test_frames=len(data['test_frames']),
                          shared_train_test_frames=0, shared_train_source_epochs_and_test_frames=0,
                          test=evaluate(pred,truth)))
        predictions.append(pred)
        references.append(truth)
        epochs.append(e)
        folds.extend([data['label']]*len(e))
    pred = np.concatenate(predictions)
    truth = np.concatenate(references)
    indices = np.concatenate(epochs)
    assert len(indices) == len(set(indices))
    report = dict(recipe={k:recipe[k] for k in ("mix", "width", "ridge")},
                  frozen_selection_sha256=sha256(frozen.read_bytes()).hexdigest(),
                  protocol="Six complete captures in one outing. Kernel weights and scalers fit within fold; original spatial validation used data from this outing. Shared coordinate basis is fixed from anchor surveys. Evaluation covers capture-to-capture transfer; no independent day or site.",
                  pooled=evaluate(pred,truth), folds=stats)
    (OUT/"whole-capture-results.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(OUT/"whole-capture-predictions.npz",epochs=indices,fold=np.array(folds),truth=truth,pred=pred)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
