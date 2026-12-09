"""Expand the compact simulation inputs for the shared window loader."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def training_arrays(path, row):
    """Restore the four active radios and the four empty capacity slots."""
    with np.load(path, allow_pickle=False) as data:
        clock = data["elapsed_us"]
        frames = len(clock)
        sensor = data["sensor"]
        modern = sensor.shape[1] == 40
        width = {40: 38, 33: 37, 24: 26}[sensor.shape[1]]
        channel = data["channel"].astype(np.int64)
        angle = 2 * np.pi * (channel - 1) / 11
        meta = np.zeros((frames, 8, width), np.float32)
        active = meta[:, :4]
        active[..., 0] = data["rssi_dbm"].astype(np.float64) / 100
        active[..., 1] = data["noise_dbm"].astype(np.float64) / 100
        active[..., 2] = ((channel - 6) / 5)[:, None]
        active[..., 3] = np.sin(angle)[:, None]
        active[..., 4] = np.cos(angle)[:, None]
        active[..., 5:8] = data["anchor_xyz_m"] / 20
        active[..., 11] = 1
        active[..., 15:18] = 0 if modern else 0.002
        active[..., 18] = 1
        active[..., 19] = 1 / 150
        active[..., 21] = 1
        active[..., 22] = data["first_invalid"]
        active[..., 23] = 256 / 384
        active[..., 24] = (3 if modern else 11) / 31
        if width >= 37:
            active[..., 36] = 159 / 4095
        if modern:
            active[..., 37] = [0.68, 0.56, 0.44, 0.32]
        raw = np.zeros((frames, 8, 384), np.int8)
        raw[:, :4, :256] = data["csi_qi"].reshape(frames, 4, 256)
        length = np.zeros((frames, 8), np.uint16)
        length[:, :4] = 256
        mask = np.zeros((frames, 8), bool)
        mask[:, :4] = data["received"]
        arrays = dict(raw=raw, meta=meta, length=length, mask=mask,
                      sensor=sensor, target=data["target"], channel=channel,
                      yaw=data["yaw_rad"], elapsed_us=clock, utc_us=clock,
                      session=np.array(row["episode"]), trajectory=np.array(row["episode"]),
                      kind=np.array(row["motion"]), environment=np.array(row["environment"]),
                      seed=np.array(int(row["seed"])), truth_source=np.full(frames, "SIMULATED"),
                      truth_accuracy=np.zeros((frames, 2), np.float32))
        if modern:
            arrays.update(sensor_mask=data["sensor_valid"], difficulty=np.array(row["difficulty"]),
                          feature_version=np.array(2))
        return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=[p.stem for p in sorted((HERE / "splits").glob("*.json"))])
    parser.add_argument("destination", type=Path, help="new local working directory")
    args = parser.parse_args()
    with (HERE / "episodes.csv").open() as stream:
        rows = {r["episode"]: r for r in csv.DictReader(stream)}
    splits = json.loads((HERE / "splits" / (args.suite + ".json")).read_text())
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    expanded = {}
    for name, identifiers in splits.items():
        expanded[name] = []
        for episode in identifiers:
            path = destination / (episode + ".npz")
            arrays = training_arrays(HERE / "episodes" / path.name, rows[episode])
            np.savez_compressed(path, **arrays)
            expanded[name].append(str(path))
    (destination / "splits.json").write_text(json.dumps({"group": "session", "splits": expanded}, indent=2) + "\n")


if __name__ == "__main__":
    main()
