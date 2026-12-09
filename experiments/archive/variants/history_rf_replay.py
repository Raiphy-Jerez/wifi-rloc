"""Replay the field's calibrated one-second RSSI fingerprint on passive Wi-Fi logs."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from replay_inputs import frame_packets
from replay_fingerprint import ANCHOR_NAMES, FRAME_US, MODEL_FRAME_ID, OUTPUT_OFFSET_US, ROOT


def read_frames(path):
    """Read only validated RF records, keeping the last sequence from each anchor per frame."""
    packets = frame_packets(path)
    return packets


def estimate(matrix, model):
    if not np.isfinite(matrix).any(axis=0).all():
        return None
    low, med, upper = np.nanquantile(matrix, [.15, .5, .85], axis=0)
    observations = {
        "level": np.r_[med - med.mean(), .4 * med.mean()],
        "upper": np.r_[upper - upper.mean(), .4 * upper.mean()],
        "spread": upper - low,
    }
    squared = np.zeros(len(model["weights"]))
    for block in model["block_names"]:
        values = (observations[block] - model["center_" + block]) / model["scale_" + block]
        if block == "spread":
            values = np.clip(values, -8, 8)
        values /= np.sqrt(len(values))
        squared += model["coef_" + block] * ((values-model["template_" + block])**2).sum(axis=1)
    return np.exp(-squared/(2*model["radius"]**2)) @ model["weights"] + model["trend"]


def estimates(path, model):
    packets = read_frames(path)
    length = int(model["frames"])
    history = np.full((length, 4), np.nan)
    # Frame ticks continue through packet loss inside a connected recording.
    observed = np.array(sorted(packets))
    segments = np.split(observed, np.flatnonzero(np.diff(observed) > 16) + 1)
    for segment in segments:
        if not len(segment):
            continue
        history.fill(np.nan)
        for frame in range(segment[0], segment[-1] + 1):
            history[frame % length] = np.nan
            for a, (_, dbm, _) in packets.get(frame, {}).items():
                history[frame % length, a] = dbm
            if frame - segment[0] + 1 < 16:
                continue
            xy = estimate(history, model)
            if xy is not None:
                yield frame*FRAME_US + OUTPUT_OFFSET_US, MODEL_FRAME_ID, *xy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT/"history-rf/model.npz")
    args = parser.parse_args()
    with np.load(args.model) as archive:
        model = dict(archive)
    if tuple(model["anchor_names"]) != ANCHOR_NAMES or set(model["block_names"]) != {"level","upper","spread"}:
        raise ValueError("select the field one-second signal-and-fading fingerprint model")
    writer = csv.writer(sys.stdout)
    writer.writerow(("elapsed_us","coordinate_frame_id","x_m","y_m"))
    for path in args.logs:
        writer.writerows(estimates(path, model))


if __name__ == "__main__":
    main()
