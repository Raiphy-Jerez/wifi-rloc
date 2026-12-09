"""Apply the frozen ensemble to screened RF episodes without opening truth."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

from replay_inputs import frame_packets, hop_channel
from csi_research import feature_vector
from csi_research_fusion import ROOT, OUT
from history_rf_replay import estimates as history_estimates
from replay_dense import replay as dense_estimates


def wideband(path, model, settings):
    by_frame = frame_packets(path)
    observed = np.array(sorted(by_frame), dtype=np.int64)
    mix = {"rssi":1, **{k: v * settings["balance"] for k,v in settings["weights"].items()}}
    for segment in np.split(observed, np.flatnonzero(np.diff(observed) > 16) + 1):
        if len(segment) == 0:
            continue
        frames = np.arange(segment[0], segment[-1] + 1)
        exists = np.zeros((len(frames),4), bool)
        raw = np.zeros((len(frames),4,256), np.int8)
        length = np.zeros((len(frames),4), int)
        signal = np.zeros((len(frames),4))
        channel = hop_channel(frames)
        for i, frame in enumerate(frames):
            for anchor, (_, dbm, qi) in by_frame.get(frame, {}).items():
                raw[i,anchor,:len(qi)] = qi
                length[i,anchor] = len(qi)
                signal[i,anchor] = dbm
                exists[i,anchor] = True
        for start in range(15,len(frames),128):
            batch = []
            times = []
            for i in range(start, min(start + 128, len(frames))):
                take = slice(i-15, i+1)
                if not exists[take].any(0).all():
                    continue
                batch.append(feature_vector(signal[take],exists[take],raw[take],length[take],channel[take]))
                times.append(frames[i] * 25000 + 20000)
            if batch:
                distance = 0.
                for key, weight in mix.items():
                    x = np.stack([r[key] for r in batch])
                    scale = model[key + "_scale"]
                    x = np.clip((x-model[key+"_median"])/scale, -8, 8) / np.sqrt(x.shape[1])
                    distance += weight * cdist(x,model[key+"_train"], "sqeuclidean")
                output = np.exp(-distance/(2*settings["width"]**2)) @ model["weights"] + model["trend"]
                yield from zip(times, output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recordings", type=Path, nargs="+")
    cli.add_argument("--recipe", type=Path, default=OUT / "recipe.json")
    args = cli.parse_args()
    recipe = json.loads(args.recipe.read_text())
    weights = dict(zip(recipe["order"], recipe["weights"]))
    # The simplex optimum lies on the zero-weight boundary for the baseline.
    assert abs(weights["prior_rssi"]) < 1e-12
    models = {}
    for name in ("history", "dense", "wideband_csi"):
        path = ROOT / recipe["models"][name]
        if sha256(path.read_bytes()).hexdigest() != recipe["model_sha256"][name]:
            raise ValueError(f"model hash mismatch for {name}")
        with np.load(path) as archive:
            models[name] = dict(archive)
    csi_settings = json.loads((ROOT/"csi_research/selection.json").read_text())
    writer = csv.writer(sys.stdout)
    writer.writerow(("elapsed_us", "coordinate_frame_id", "x_m", "y_m"))
    for path in args.recordings:
        history = {stamp: np.array([x,y]) for stamp, frame, x, y in history_estimates(path, models["history"])}
        dense = dict(dense_estimates(path, models["dense"]))
        for stamp, rich in wideband(path, models["wideband_csi"], csi_settings):
            if stamp in dense and stamp in history:
                xy = weights["history"]*history[stamp] + weights["dense"]*dense[stamp] + weights["wideband_csi"]*rich
                writer.writerow((stamp, recipe["frame"], *xy))


if __name__ == "__main__":
    main()
