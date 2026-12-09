"""Read screened, de-duplicated frame/anchor observations on the elapsed hop grid."""
from pathlib import Path
import json

import numpy as np


def hop_channel(frames):
    """Apply the measured channel phase to relative frame indices."""
    layout = json.loads((Path.cwd() / "spatial" / "layout.json").read_text())
    return (np.asarray(frames) + int(layout["hop_phase"])) % 11 + 1


def frame_packets(path):
    """An episode covers one locked segment. The last valid packet occupies each slot."""
    with np.load(path, allow_pickle=False) as data:
        ts = data["elapsed_us"]
        if ts.ndim != 1 or np.any(ts < 0) or np.any(np.diff(ts) <= 0):
            raise ValueError("Expected strictly increasing elapsed microseconds")
        frames, offsets = np.divmod(ts, 25_000)
        if np.any(offsets != 20_000) or np.any(data["channel"] != hop_channel(frames)):
            raise ValueError("Episode time origin must preserve frame and hop phase")
        mask = data["mask"][:, :4]
        raw = data["raw"][:, :4]
        length = data["length"][:, :4]
        rssi = np.rint(data["meta"][:, :4, 0] * 100).astype(int)
        packets = {}
        for i, frame in enumerate(frames):
            anchors = np.flatnonzero(mask[i])
            if len(anchors):
                packets[int(frame)] = {
                    int(a): (int(frame), int(rssi[i, a]), raw[i, a, :length[i, a]])
                    for a in anchors
                }
        return packets


def write_prefix(path, dest, frame):
    """Physically truncate RF arrays for causal replay verification."""
    keys = ("elapsed_us", "mask", "meta", "raw", "length", "channel")
    with np.load(path, allow_pickle=False) as data:
        frames = data["elapsed_us"] // 25_000
        if not np.any(frames == frame):
            raise ValueError("Requested frame is absent from this episode")
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, **{key: data[key][frames <= frame] for key in keys})
