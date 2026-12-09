"""Continuous 10 Hz RF-only nowcasting on the field chronological partition."""

import json
from pathlib import Path

import numpy as np

from combined_history import DEPTH, FRAME, ROOT, OUT, descriptors, features, infer
from radio_metrics import position_metrics


DEST = OUT / "continuous-tracking"


def radio_estimates(paths, model):
    """Read only radio arrays, resetting at the edges of each continuous capture."""
    sequences = []
    for path in paths:
        with np.load(path) as archive:
            times = archive["elapsed_us"]
            seen = archive["mask"][:, :4]
            dbm = np.rint(archive["meta"][:, :4, 0] * 100)
            channel = archive["channel"]
            raw = archive["raw"][:, :4]
        shape = np.concatenate([descriptors(raw[i:i+128]) for i in range(0, len(raw), 128)])
        for segment in np.split(np.arange(len(times)), np.where(np.diff(times) != FRAME)[0] + 1):
            epochs, obs = [], []
            for end in segment:
                if (times[end] // FRAME) % 4 != 3:
                    continue
                begin = max(segment[0], end - DEPTH + 1)
                if end - begin + 1 < 16 or not seen[end-15:end+1].any(0).all():
                    continue
                w = slice(begin, end+1)
                vector = features(dbm[w], seen[w], channel[w], shape[w])
                if vector is not None:
                    epochs.append(times[end])
                    obs.append(vector)
            if obs:
                sequences.append((np.array(epochs), infer(model, obs)))
    return sequences


def labeled(paths):
    epochs, truth = [], []
    for path in paths:
        with np.load(path) as archive:
            pos = archive["target"]
            valid = np.isfinite(pos).all(1)
            epochs.extend(archive["elapsed_us"][valid])
            truth.extend(pos[valid, :2])
    return np.array(epochs), np.asarray(truth)


def track(t, observed, smooth, velocity_gain, half_life, clip_speed):
    """Alpha-beta tracker with velocity decay and optional innovation clipping."""
    pos = observed[0].copy()
    velocity = np.zeros(2)
    output = [pos.copy()]
    for i in range(1, len(t)):
        dt = (t[i]-t[i-1]) * 1e-6
        if dt > 1.5 or smooth == 0.:
            velocity[:] = 0.
            pos = observed[i].copy()
        else:
            velocity *= 2**(-dt / half_life)
            pos += velocity * dt
            delta = observed[i] - pos
            length = np.linalg.norm(delta)
            if length > clip_speed:
                delta *= clip_speed / length
            alpha = -np.expm1(-dt/smooth)
            pos += alpha * delta
            velocity += velocity_gain * alpha**2 * delta / dt
        output.append(pos.copy())
    return np.array(output)


def predict(sequences, config):
    all_t, all_p = [], []
    for t, observed in sequences:
        all_t.extend(t)
        all_p.extend(track(t, observed, **config))
    return np.asarray(all_t), np.asarray(all_p)


def align(epochs, positions, labels):
    indices = np.searchsorted(epochs, labels)
    np.testing.assert_array_equal(epochs[indices], labels)
    return positions[indices]


def main():
    DEST.mkdir(exist_ok=True)
    split = json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    with np.load(OUT/"chronology-model.npz") as archive:
        model = dict(archive)
    val_sequences = radio_estimates(split["val"], model)
    val_t, validation = labeled(split["val"])
    assert len(val_t) == 28
    base_cfg = dict(smooth=0., velocity_gain=0., half_life=1., clip_speed=100.)
    configs = [base_cfg] + [dict(smooth=s, velocity_gain=g, half_life=h, clip_speed=c)
                            for s in (.2, .5, 1, 2, 4) for g,h in ((0., 1.), (.15, .8), (.35, 1.6))
                            for c in (3., 100.)]
    best = None
    for cfg in configs:
        all_t, predicted = predict(val_sequences, cfg)
        matched = align(all_t, predicted, val_t)
        metrics = position_metrics(matched, validation)
        score = metrics["position_rmse"] + .25*metrics["p95"]
        if best is None or score < best[0]:
            best = (score, cfg, metrics)
    _, winner, val_metrics = best
    (DEST/"selection.json").write_text(json.dumps(dict(config=winner,validation=val_metrics), indent=2))
    test_sequences = radio_estimates(split["test"], model)
    ticks, pred = predict(test_sequences, winner)
    raw_ticks, raw = predict(test_sequences, base_cfg)
    np.testing.assert_array_equal(ticks, raw_ticks)
    test_t, truth = labeled(split["test"])
    matched = align(ticks, pred, test_t)
    raw_matched = align(ticks, raw, test_t)
    assert len(matched) == 59
    with np.load(OUT/"chronology-predictions.npz") as prior:
        np.testing.assert_array_equal(test_t, prior["epochs"])
        np.testing.assert_allclose(raw_matched, prior["pred"], atol=1e-5, rtol=0)
    report = dict(config=winner, validation=val_metrics, raw_test=position_metrics(raw_matched,truth),
                  test=position_metrics(matched, truth), validation_radio_updates=len(all_t),
                  test_radio_updates=len(ticks), validation_segments=len(val_sequences),
                  test_segments=len(test_sequences), training_partitions=split["train"])
    np.savez_compressed(DEST/"predictions.npz", epochs=test_t, pred=matched, truth=truth,
                        raw=raw_matched, all_epochs=ticks, all_pred=pred, all_raw=raw)
    (DEST/"results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
