from pathlib import Path
import argparse, json
import numpy as np
import torch
from torch.utils.data import Dataset
from common.rf_features.features import extract, HISTORY, FEATURES, META, SENSORS


def split_sessions(paths, seed=42, group="session"):
    groups = {}
    for path in sorted(map(str, paths)):
        with np.load(path) as d:
            key = str(d[group].item())
            groups.setdefault(key, []).append(path)
    if len(groups) < 3:
        raise ValueError(
            "need at least 3 independent groups; never split adjacent windows"
        )
    keys = sorted(groups)
    np.random.default_rng(seed).shuffle(keys)
    n = len(keys)
    nt = max(1, round(0.2 * n))
    nv = max(1, round(0.2 * n))
    train = keys[: n - nt - nv]
    val = keys[n - nt - nv : n - nt]
    test = keys[n - nt :]
    if not train:
        raise ValueError("insufficient groups")
    return {
        name: [p for k in ks for p in groups[k]]
        for name, ks in [("train", train), ("val", val), ("test", test)]
    }


def check_split(splits, group="session"):
    seen = {}
    neighborhoods = {}
    for split, paths in splits.items():
        for path in paths:
            with np.load(path) as d:
                key = str(d[group].item())
                session = str(d["session"].item())
                if key in seen and seen[key] != split:
                    raise ValueError(f"{group} leakage: {key}")
                seen[key] = split
                if "utc_us" in d:
                    epochs = d["utc_us"]
                    if len(epochs):
                        neighborhoods.setdefault(session, []).append(
                            (
                                int(epochs.min()) - 400000,
                                int(epochs.max()) + 400000,
                                split,
                            )
                        )
    for session, intervals in neighborhoods.items():
        for i, (a, b, split) in enumerate(intervals):
            for c, d, other in intervals[i + 1 :]:
                if split != other and max(a, c) <= min(b, d):
                    raise ValueError(f"temporal neighborhood leakage: {session}")


def load_splits(path):
    data = json.loads(Path(path).read_text())
    if "splits" in data:
        splits = data["splits"]
        group = data["group"]
    else:
        splits = data
        group = "session"
    check_split(splits, group)
    return splits


class Windows(Dataset):
    def __init__(self, paths, stride=1, precompute=True, anchors=8, paired=False, rf_only=None):
        self.episodes = []
        self.index = []
        self.paired = paired
        for path in paths:
            with np.load(path) as src:
                d = {k: src[k] for k in src.files}
            recorded_rf_only = bool(d.get("rf_only", False))
            # Unmarked historical episodes retain their original inputs by default.
            use_rf_only = recorded_rf_only if rf_only is None else rf_only
            if recorded_rf_only and not use_rf_only:
                raise ValueError("RF-only episodes require RF-only training or validation")
            if len(d["target"]) < HISTORY:
                continue
            if anchors < d["mask"].shape[1] and d["mask"][:, anchors:].any():
                raise ValueError("active anchor data would be discarded")
            for name in ("raw", "length", "meta", "mask"):
                d[name] = d[name][:, :anchors]
            if d["meta"].shape[-1] < META and not np.all(
                d["truth_source"] == "SIMULATED"
            ):
                raise ValueError(
                    "re-convert v1 real logs: exact TX epochs and high-rate preintegration are required"
                )
            if d["meta"].shape[-1] < META:
                # v1 training data did not save slot epochs. Its documented synthetic schedule is known.
                old = d["meta"]
                d["meta"] = np.pad(old, ((0, 0), (0, 0), (0, META - old.shape[-1])))
                if old.shape[-1] == 37:
                    for a in range(anchors):
                        d["meta"][:, a, 37] = (
                            20000
                            - (3000, 6000, 9000, 12000, 15000, 18000, 21000, 23000)[a]
                        ) / 25000
            if use_rf_only:
                # Fixed-width model input shared with archived checkpoints.
                d["sensor"] = np.zeros((len(d["target"]), SENSORS), np.float32)
                sensor_mask = None
            else:
                if "sensor" not in d:
                    raise ValueError("multimodal episodes require stored sensor features")
                if d["sensor"].shape[-1] < SENSORS:
                    d["sensor"] = np.pad(
                        d["sensor"], ((0, 0), (0, SENSORS - d["sensor"].shape[-1]))
                    )
                sensor_mask = d.get("sensor_mask")
            if precompute:
                f = np.zeros((*d["mask"].shape, 128, FEATURES), np.float16)
                for t, a in np.argwhere(d["mask"]):
                    channel = round(float(d["meta"][t, a, 2]) * 5 + 6)
                    f[t, a] = extract(
                        d["raw"][t, a, : d["length"][t, a]],
                        bool(d["meta"][t, a, 22]),
                        channel,
                    )
                d["features"] = f
            e = len(self.episodes)
            self.episodes.append(d)
            for t in range(
                HISTORY if paired else HISTORY - 1, len(d["target"]), stride
            ):
                begin = t - HISTORY if paired else t - HISTORY + 1
                if (
                    np.isfinite(d["target"][t - (1 if paired else 0) : t + 1]).all()
                    and (sensor_mask is None or sensor_mask[begin : t + 1].all())
                    and (np.diff(d["utc_us"][begin : t + 1]) == 25000).all()
                    and (not use_rf_only or d["mask"][begin : t + 1].any())
                ):
                    self.index.append((e, t))

    def __len__(self):
        return len(self.index)

    def _window(self, d, t):
        sl = slice(t - HISTORY + 1, t + 1)
        return (
            np.asarray(d["features"][sl].transpose(1, 0, 2, 3), np.float32),
            d["meta"][sl].transpose(1, 0, 2),
            d["mask"][sl].T,
            d["sensor"][sl],
            d["target"][t],
        )

    def __getitem__(self, i):
        e, t = self.index[i]
        d = self.episodes[e]
        if self.paired:
            xs = tuple(
                np.stack(v) for v in zip(self._window(d, t - 1), self._window(d, t))
            )
        else:
            xs = self._window(d, t)
        return tuple(torch.from_numpy(np.ascontiguousarray(x)) for x in xs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("--out", default="artifacts/splits.json")
    p.add_argument("--group", choices=["session", "trajectory"], default="session")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    s = split_sessions(Path(a.directory).glob("*.npz"), a.seed, a.group)
    check_split(s, a.group)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"group": a.group, "splits": s}, indent=2))
    print({k: len(v) for k, v in s.items()})


if __name__ == "__main__":
    main()
