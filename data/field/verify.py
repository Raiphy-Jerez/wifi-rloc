"""Check field RF coverage, frame alignment, reference joins and held-out histories."""
import csv
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parent
COLORS = ("blue", "green", "red", "yellow")
RF_DTYPES = {
    "int8": "rssi_dbm noise_dbm",
    "uint8": ("anchor_id channel secondary mcs rate bandwidth stbc sgi fec aggregation "
              "antenna rx_state ampdu sig_mode first_invalid anchor_time_source repeat_index"),
    "uint16": "packet_length",
    "int32": ("frame_index rover_elapsed_us logger_local_us radio_delta_us "
              "tx_elapsed_us scheduled_elapsed_us"),
    "float32": "anchor_clock_rms_us anchor_clock_ppm",
    "bool": "synchronized rover_locked anchor_locked",
}


def table(name):
    with (ROOT / name).open(newline="") as file:
        return list(csv.DictReader(file))


def check_capture(summary, rows):
    capture = int(summary["capture_id"])
    path = ROOT / f"capture_{capture:02}" / "rf.npz"
    count = int(summary["rf_observations"])
    types = {key: dtype for dtype, names in RF_DTYPES.items() for key in names.split()}
    with ZipFile(path) as archive:
        keys = {*types, "csi_qi"}
        assert sorted(archive.namelist()) == sorted(key + ".npy" for key in keys)
        assert archive.testzip() is None and not archive.comment
        assert all(not m.extra and not m.comment and m.date_time == (1980, 1, 1, 0, 0, 0)
                   for m in archive.infolist())
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive}
    for key, dtype in types.items():
        assert arrays[key].dtype == dtype and arrays[key].shape == (count,)
        assert np.isfinite(arrays[key]).all()
    qi = arrays["csi_qi"]
    assert qi.shape == (count, 128, 2) and qi.dtype == np.int8
    assert qi.any(axis=(1, 2)).all()
    assert set(zip(arrays["anchor_id"], arrays["channel"])) == {
        (a, ch) for a in range(4) for ch in range(1, 12)
    }
    for key in ("rover_elapsed_us", "tx_elapsed_us", "scheduled_elapsed_us",
                "radio_delta_us", "logger_local_us"):
        low = -1 if key == "rover_elapsed_us" else 0
        assert np.all((low <= arrays[key]) & (arrays[key] < 600_000_000))
    fi = arrays["frame_index"]
    assert np.array_equal(fi, arrays["scheduled_elapsed_us"] // 25_000)
    assert np.array_equal(arrays["rover_elapsed_us"] >= 0, arrays["rover_locked"])
    sync = (arrays["anchor_locked"] & arrays["rover_locked"] & (arrays["rx_state"] == 0)
            & (arrays["rover_elapsed_us"] // 25_000 == fi))
    assert np.array_equal(sync, arrays["synchronized"])
    assert sync.sum() == int(summary["synchronized_rf"])
    assert len(rows) == int(summary["analysis_frames"])
    references = []
    for row in rows:
        index, ch = int(row["frame_index"]), int(row["channel"])
        assert int(row["decision_elapsed_us"]) == index * 25_000 + 20_000
        for anchor, color in enumerate(COLORS):
            i = int(row[color + "_row"])
            if i == -1:
                continue
            assert 0 <= i < count
            assert fi[i] == index and arrays["anchor_id"][i] == anchor and arrays["channel"][i] == ch
            references.append(i)
    assert np.array_equal(sorted(references), np.flatnonzero(sync))


def verify():
    frames = defaultdict(list)
    for row in table("frames.csv"):
        frames[int(row["capture_id"])].append(row)
    captures = table("captures.csv")
    assert [int(r["capture_id"]) for r in captures] == list(range(1, 7))
    for row in captures:
        check_capture(row, frames[int(row["capture_id"])])
    frame_keys = {(c, int(r["frame_index"])) for c, rows in frames.items() for r in rows}
    gnss = table("gnss.csv")
    by_fix = {(int(r["capture_id"]), int(r["solution_elapsed_us"])): r for r in gnss}
    assert len(by_fix) == len(gnss) == 484
    assert Counter(int(r["fix_quality"]) for r in gnss) == {4: 386, 5: 96, 1: 2}
    windows = table("windows.csv")
    extra = table("interpolated_windows.csv")
    assert len(windows) == 352 and len(extra) == 836
    assert Counter(r["spatial_role"] for r in windows) == {
        "train": 278, "validation": 29, "test": 38, "buffer": 7
    }
    assert Counter(r["chronological_role"] for r in windows) == {
        "train": 259, "validation": 28, "test": 59, "guard": 6
    }
    assert sum(int(r["marked_walk"]) for r in windows) == 180
    used = defaultdict(set)
    train_fixes = set()
    for row in windows + extra:
        c = int(row["capture_id"])
        start, end = (int(row[key]) for key in ("history_start_frame_index", "frame_index"))
        decision = int(row["decision_elapsed_us"])
        assert decision == end * 25_000 + 20_000 and 16 <= end - start + 1 <= 40
        history = {(c, frame) for frame in range(start, end + 1)}
        assert history <= frame_keys
        used[row.get("spatial_role", "train")].update(history)
        if "solution_elapsed_us" in row:
            t = int(row["solution_elapsed_us"])
            fix = by_fix[c, t]
            assert fix["fix_quality"] == "4" and t == decision + 5_000
            assert all(abs(float(row[k]) - float(fix[k])) < 0.011 for k in ("x_m", "y_m"))
            if row["spatial_role"] == "train":
                train_fixes.add((c, t))
        else:
            lo, hi = (int(row[key]) for key in ("left_solution_elapsed_us", "right_solution_elapsed_us"))
            assert (c, lo) in train_fixes and (c, hi) in train_fixes
            assert lo < decision < hi and hi - lo == 1_000_000
    assert all(a.isdisjoint(b) for a, b in combinations(used.values(), 2))
    total = sum(int(r["rf_observations"]) for r in captures)
    print(f"{len(captures)} captures, {total:,} RF observations, {len(frame_keys):,} aligned frames, "
          f"{len(gnss)} GNSS solutions, {len(windows)} measured and {len(extra)} interpolated windows")


if __name__ == "__main__":
    verify()
