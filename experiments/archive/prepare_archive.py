"""Build a spatial-variant workspace from the public field tables."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path, keys, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def int_col(table, key):
    return np.array([int(row[key]) for row in table], dtype=np.int64)


def by_capture(table):
    groups = defaultdict(list)
    for row in table:
        groups[int(row["capture_id"])].append(row)
    return groups


def episode(source, dest, frames, fixes, solutions, anchors, colors):
    ts = int_col(frames, "decision_elapsed_us")
    ids = int_col(frames, "frame_index")
    channels = int_col(frames, "channel")
    np.testing.assert_array_equal(ts, ids * 25_000 + 20_000)
    if np.any(np.diff(ts) <= 0):
        raise ValueError("Frame times must increase within a capture")
    slots = np.column_stack([int_col(frames, name + "_row") for name in colors])
    if np.any(slots < -1):
        raise ValueError("Unknown missing-packet marker")
    mask = slots >= 0
    i, a = np.nonzero(mask)
    picks = slots[mask]
    raw = np.zeros((*mask.shape, 256), np.int8)
    # Unavailable metadata stays missing. Populate only fields with a public source.
    meta = np.full((*mask.shape, 38), np.nan, np.float32)
    meta[~mask] = 0
    with np.load(source / "rf.npz", allow_pickle=False) as rf:
        np.testing.assert_array_equal(rf["frame_index"][picks], ids[i])
        np.testing.assert_array_equal(rf["anchor_id"][picks], a)
        np.testing.assert_array_equal(rf["channel"][picks], channels[i])
        if not rf["synchronized"][picks].all():
            raise ValueError("Unscreened RF row in frame index")
        raw[i, a] = rf["csi_qi"][picks].reshape(-1, 256)
        meta[i, a, 0] = rf["rssi_dbm"][picks] / 100
        meta[i, a, 1] = rf["noise_dbm"][picks] / 100
        meta[i, a, 2] = (channels[i] - 6) / 5
        phase = 2 * np.pi * (channels[i] - 1) / 11
        meta[i, a, 3] = np.sin(phase)
        meta[i, a, 4] = np.cos(phase)
        meta[i, a, 5:7] = anchors[a] / 20
        meta[i, a, 18] = rf["anchor_locked"][picks]
        meta[i, a, 19] = rf["anchor_clock_rms_us"][picks] / 150
        meta[i, a, 20] = rf["mcs"][picks] / 7
        meta[i, a, 21] = rf["sig_mode"][picks]
        meta[i, a, 22] = rf["first_invalid"][picks]
        meta[i, a, 23] = raw.shape[-1] / 384
        for k, (name, scale) in enumerate((
            ("secondary", 1), ("rate", 31), ("bandwidth", 1), ("stbc", 3),
            ("sgi", 1), ("fec", 1), ("aggregation", 1), ("antenna", 1),
            ("rx_state", 255), ("ampdu", 255), ("packet_length", 4095),
        ), 26):
            meta[i, a, k] = rf[name][picks] / scale
        meta[i, a, 37] = np.clip((ts[i] - rf["scheduled_elapsed_us"][picks]) / 25_000, -1, 1)
    target = np.full((len(ts), 4), np.nan)
    truth_source = np.full(len(ts), "", dtype="U9")
    by_solution = {r["solution_elapsed_us"]: r for r in solutions}
    if len(by_solution) != len(solutions):
        raise ValueError("Duplicate solution in capture")
    truth = []
    for r in fixes:
        idx = int(np.searchsorted(ts, int(r["decision_elapsed_us"])))
        if ts[idx] != int(r["decision_elapsed_us"]):
            raise ValueError("Window endpoint missing from RF frames")
        g = by_solution[r["solution_elapsed_us"]]
        if g["fix_quality"] != "4":
            raise ValueError("Expected fixed reference")
        target[idx] = [float(r["x_m"]), float(r["y_m"]), float(g["vx_mps"]), float(g["vy_mps"])]
        truth_source[idx] = "RTK_FIXED"
        truth.append(dict(g, elapsed_us=g["solution_elapsed_us"], x_m=r["x_m"], y_m=r["y_m"],
                          source="RTK_FIXED", fix=4))
    dest.mkdir(parents=True)
    np.savez_compressed(dest/"episode.npz", elapsed_us=ts, channel=channels, mask=mask,
                        raw=raw, length=mask.astype(np.uint16)*256, meta=meta,
                        target=target, truth_source=truth_source, coordinate_frame=0)
    keys = ("elapsed_us", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "source", "fix")
    write_table(dest/"truth.csv", keys, truth)
    write_table(dest/"supplemental-fixes.csv", ("elapsed_us", "x_m", "y_m", "fix"),
                (dict(g, elapsed_us=g["solution_elapsed_us"], fix=g["fix_quality"]) for g in solutions))
    return truth, (channels - 1 - ids) % 11


def prepare(data, work):
    spatial = work / "spatial"
    table = sorted(rows(data/"anchors.csv"), key=lambda r: int(r["anchor_id"]))
    colors = [r["color"].lower() for r in table]
    if colors != ["blue", "green", "red", "yellow"]:
        raise ValueError("Unexpected anchor order")
    anchors = np.array([[float(r[k]) for k in ("x_m", "y_m")] for r in table])
    frames = by_capture(rows(data/"frames.csv"))
    windows = sorted(rows(data/"windows.csv"), key=lambda r: int(r["decision_elapsed_us"]))
    fixes = by_capture(windows)
    solutions = by_capture(rows(data/"gnss.csv"))
    paths, walk, phases = [], [], set()
    for cid, batch in sorted(frames.items()):
        capture = f"capture_{cid:02d}"
        dest = spatial / "field-blocks" / (capture + "-all")
        truth, phase = episode(data/capture, dest, batch, fixes[cid], solutions[cid], anchors, colors)
        phases.update(phase.tolist())
        paths.append((dest/"episode.npz").relative_to(work).as_posix())
        walk.extend(g for g, w in zip(truth, fixes[cid], strict=True) if int(w["marked_walk"]))
    if len(phases) != 1:
        raise ValueError("A common hop phase is required")
    write_json(spatial/"layout.json", dict(coordinate_frame_id=0, anchors=anchors.tolist(),
                                          hop_phase=phases.pop()))
    write_json(spatial/"field-splits.json", {"splits": {"all": paths}})
    write_table(spatial/"walk-truth.csv", ("elapsed_us","x_m","y_m","vx_mps","vy_mps","source","fix"), walk)
    write_table(spatial/"spatial-split.csv", ("elapsed_us","x_m","y_m","cell_x","cell_y","role"),
                (dict(r, elapsed_us=r["decision_elapsed_us"], role=r["spatial_role"]) for r in windows))
    holds = defaultdict(list)
    for r in rows(data/"survey_intervals.csv"):
        holds[colors[int(r["anchor_id"])]].append([
            f"capture_{int(r['capture_id']):02d}", int(r["start_elapsed_us"]), int(r["stop_elapsed_us"])
        ])
    write_json(spatial/"survey-holds.json", {"holds": [dict(color=c, elapsed_spans_us=h) for c,h in holds.items()]})
    measured = [(r, False) for r in windows if r["spatial_role"] == "train"]
    extra = [(r, True) for r in rows(data/"interpolated_windows.csv")]
    labels = sorted(measured + extra, key=lambda pair: int(pair[0]["decision_elapsed_us"]))
    times = np.array([int(r["decision_elapsed_us"]) for r,_ in labels])
    if len(set(times)) != len(times):
        raise ValueError("Duplicate training label")
    cache = spatial/"dense-training"
    cache.mkdir()
    np.savez_compressed(cache/"training-labels.npz", epochs=times,
                        xy=np.array([[float(r["x_m"]), float(r["y_m"])] for r,_ in labels]),
                        interpolated=np.array([flag for _,flag in labels]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for local intermediates")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2]/"data"/"field")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new workspace directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)/"workspace"
        prepare(args.data, work)
        work.rename(args.output)
