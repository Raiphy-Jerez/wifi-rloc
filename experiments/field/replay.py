"""Run the spatial field estimator from the public frame and received-packet tables."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from model import Correction, Model, compact, counts, packet_features
from tables import HERE, RESULTS, estimates, read_rows


def capture_features(folder, cid, frames):
    channels = np.array([int(f["channel"]) for f in frames])
    indices = np.array([int(f["frame_index"]) for f in frames])
    # The four nullable row pointers select the same packet used during fitting.
    row = np.array(
        [
            [int(f[f"{color}_row"]) for color in ("blue", "green", "red", "yellow")]
            for f in frames
        ]
    )
    present = row >= 0
    with np.load(folder / f"capture_{cid:02d}" / "rf.npz", allow_pickle=False) as rf:
        packets = row[present]
        np.testing.assert_array_equal(rf["anchor_id"][packets], np.where(present)[1])
        np.testing.assert_array_equal(
            rf["frame_index"][packets], indices[np.where(present)[0]]
        )
        np.testing.assert_array_equal(
            rf["channel"][packets], channels[np.where(present)[0]]
        )
        raw = np.zeros((*row.shape, 256), dtype=np.int8)
        raw[present] = rf["csi_qi"][packets].reshape(-1, 256)
        signal = np.zeros(row.shape, dtype=np.float32)
        signal[present] = rf["rssi_dbm"][packets]
    features = []
    shapes = []
    for start in range(0, len(row), 256):
        p = slice(start, start + 256)
        features.append(packet_features(raw[p], signal[p], present[p], channels[p])[0])
        shapes.append(compact(raw[p], signal[p]))
    return (
        indices,
        channels,
        present,
        signal,
        np.concatenate(features),
        np.concatenate(shapes),
    )


def predictions(folder, registrations):
    model = Model()
    correction = Correction()
    captures = defaultdict(list)
    for row in read_rows(folder / "frames.csv"):
        captures[int(row["capture_id"])].append(row)
    for cid, frames in sorted(captures.items()):
        indices, channel, seen, dbm, vec, shape = capture_features(folder, cid, frames)
        segment_start = 0
        batch = []

        def predict(batch):
            priors = model.predict([v[1] for v in batch], [v[2] for v in batch])[0]
            for (key, _, _, stats), prior in zip(batch, priors, strict=True):
                yield key, correction.predict(prior, *stats)

        for i, frame in enumerate(indices):
            if i and frame != indices[i - 1] + 1:
                segment_start = i
            key = (cid, int(frame))
            if registrations is not None and key not in registrations:
                continue
            if i - segment_start < 15 or not seen[i - 15 : i + 1].any(0).all():
                continue
            lo = max(segment_start, i - 39)
            part = slice(lo, i + 1)
            window = np.zeros((40, 4, 19), np.float32)
            window[-(i - lo + 1) :] = vec[part]
            packets = [
                (shape[part, a][seen[part, a]], channel[part][seen[part, a]])
                for a in range(4)
            ]
            power = np.where(seen[part], (dbm[part] + 60) / 10, np.nan)
            batch.append(
                (key, window, model.transport(packets), counts(power, channel[part]))
            )
            if len(batch) == 8:
                yield from predict(batch)
                batch.clear()
        if batch:
            yield from predict(batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--field-data", type=Path, default=HERE.parents[1] / "data/field"
    )
    parser.add_argument(
        "--all-frames",
        action="store_true",
        help="Decode all eligible frames across six captures.",
    )
    parser.add_argument(
        "--check", action="store_true", help="Check archived outputs after inference."
    )
    opts = parser.parse_args()
    torch.set_num_threads(1)
    fixes = read_rows(RESULTS / "fixes.csv")
    reserved = {
        (int(r["capture_id"]), int(r["frame_index"])): int(r["fix_id"])
        for r in fixes
        if r["spatial_role"] in ("validation", "test")
    }
    predictions_by_frame = dict(
        predictions(opts.field_data, None if opts.all_frames else reserved)
    )
    if opts.check:
        if opts.all_frames:
            ref = {
                (int(r["capture_id"]), int(r["frame_index"])): [
                    float(r["pred_x_m"]),
                    float(r["pred_y_m"]),
                ]
                for r in read_rows(RESULTS / "spatial_model_replay.csv")
            }
        else:
            held = estimates("missed_beacon", "reserved38") | estimates(
                "missed_beacon", "validation29"
            )
            ref = {k: held[fid] for k, fid in reserved.items()}
        assert predictions_by_frame.keys() == ref.keys()
        points = np.stack(list(predictions_by_frame.values()))
        target = np.stack([ref[k] for k in predictions_by_frame])
        np.testing.assert_allclose(points, target, rtol=0, atol=3e-5)
        print(
            f"Verified {len(target)} estimates. Maximum coordinate difference {abs(points - target).max():.8f} m."
        )
    else:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["capture_id", "frame_index", "pred_x_m", "pred_y_m"])
        for key, xy in predictions_by_frame.items():
            writer.writerow([*key, *xy])


if __name__ == "__main__":
    main()
