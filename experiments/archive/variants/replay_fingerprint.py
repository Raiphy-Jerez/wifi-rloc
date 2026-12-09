"""Replay passive field RF logs into local XY without opening a truth stream."""

import argparse
from collections import deque
import csv
from pathlib import Path
import sys

import numpy as np

from replay_inputs import frame_packets

ROOT = Path.cwd() / "spatial"
FRAME_US = 25_000
OUTPUT_OFFSET_US = 20_000
HISTORY = 16
ANCHOR_NAMES = ("blue", "green", "red", "yellow")
MODEL_FRAME_ID = 0


def estimates(path, model):
    """Yield predictions for causal windows with all four anchors represented."""
    frames = frame_packets(path)
    history = deque(maxlen=HISTORY)
    previous = None
    for frame, packets in sorted(frames.items()):
        if previous is not None:
            gap = frame - previous
            if gap > HISTORY:
                history.clear()
            else:
                history.extend([{}] * (gap - 1))
        previous = frame
        history.append(packets)
        if len(history) < HISTORY:
            continue
        observations = [[p[anchor][1] for p in history if anchor in p] for anchor in range(len(ANCHOR_NAMES))]
        if not all(observations):
            continue
        rssi = np.array([np.median(anchor_values) for anchor_values in observations])
        average = rssi.mean()
        features = np.r_[rssi - average, .4 * average] / model["raw_dbm_scale"]
        squared = ((model["train_features"] - features)**2).sum(axis=1)
        position = np.exp(-squared / (2 * model["radius"]**2)) @ model["weights"] + model["trend"]
        # The episode format timestamps model outputs at the processing slot.
        yield frame * FRAME_US + OUTPUT_OFFSET_US, MODEL_FRAME_ID, *position


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="screened RF episode paths")
    parser.add_argument("--model", type=Path, default=ROOT / "rssi-fingerprint-model.npz")
    args = parser.parse_args()
    with np.load(args.model) as archive:
        model = dict(archive)
    if tuple(model["anchor_names"]) != ANCHOR_NAMES:
        raise ValueError("unexpected model anchor order")
    writer = csv.writer(sys.stdout)
    writer.writerow(("elapsed_us", "coordinate_frame_id", "x_m", "y_m"))
    for log in args.logs:
        writer.writerows(estimates(log, model))


if __name__ == "__main__":
    main()
