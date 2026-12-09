"""Convert immutable binary logs and accuracy-qualified ENU truth into compact episodes.
Truth CSV: utc_us,x,y,z,vx,vy,source,accuracy_x,accuracy_y,fix,coordinate_frame_id.
UTC is the receiver solution epoch on the node PPS timebase, never UART arrival.
"""

from pathlib import Path
from dataclasses import replace
import argparse, json, csv
import numpy as np
from common.protocol.records import read_records, decode_rf, IMU, ENV
from common.rf_features.features import metadata, sensor_features
from common.model.motion import MotionAccumulator


def interpolate_truth(rows, epochs, frame_id, max_gap_us=300000, max_accuracy=0.1,
                      nearest_epoch_us=None, allow_unqualified_fixed=False):
    if len(rows) < 2:
        raise ValueError("need at least two truth epochs")
    rows = sorted(rows, key=lambda r: int(r["utc_us"]))
    t = np.array([int(r["utc_us"]) for r in rows], np.int64)
    if np.any(np.diff(t) <= 0):
        raise ValueError("duplicate/nonmonotonic truth epoch")
    if any(int(r["coordinate_frame_id"]) != frame_id for r in rows):
        raise ValueError("truth coordinate frame mismatch")
    target = np.full((len(epochs), 4), np.nan, np.float32)
    accuracy = np.full((len(epochs), 2), np.nan, np.float32)
    source = np.full(len(epochs), "INVALID", dtype="<U32")

    def good(r):
        measured = [float(r["accuracy_x"]), float(r["accuracy_y"])]
        if allow_unqualified_fixed and r["source"] == "RTK_FIXED" and int(r["fix"]) == 4:
            if np.isnan(measured).all():
                return True
        return (
            r["source"] in ("RTK_FIXED", "RTK_FLOAT", "SURVEYED", "MOCAP")
            and int(r["fix"]) > 0
            and np.isfinite([float(r["accuracy_x"]), float(r["accuracy_y"])]).all()
            and 0 <= float(r["accuracy_x"]) <= max_accuracy
            and 0 <= float(r["accuracy_y"]) <= max_accuracy
        )

    for k, epoch in enumerate(epochs):
        j = int(np.searchsorted(t, epoch, side="right"))
        if nearest_epoch_us is not None:
            candidates = [i for i in (j - 1, j) if 0 <= i < len(t)]
            i = min(candidates, key=lambda i: abs(t[i] - epoch))
            row = rows[i]
            if abs(t[i] - epoch) <= nearest_epoch_us and good(row):
                target[k] = [float(row[v]) for v in ("x", "y", "vx", "vy")]
                accuracy[k] = [float(row[v]) for v in ("accuracy_x", "accuracy_y")]
                source[k] = row["source"]
            continue
        j = min(j, len(t) - 1) if epoch == t[-1] else j
        i = j - 1
        if (
            i < 0
            or j >= len(t)
            or t[j] - t[i] > max_gap_us
            or not good(rows[i])
            or not good(rows[j])
            or rows[i]["source"] != rows[j]["source"]
        ):
            continue
        u = (epoch - t[i]) / (t[j] - t[i])
        keys = ["x", "y", "vx", "vy"]
        a = np.array([float(rows[i][v]) for v in keys])
        b = np.array([float(rows[j][v]) for v in keys])
        target[k] = a + (b - a) * u
        accuracy[k] = np.maximum(
            [float(rows[i]["accuracy_x"]), float(rows[i]["accuracy_y"])],
            [float(rows[j]["accuracy_x"]), float(rows[j]["accuracy_y"])],
        )
        source[k] = rows[i]["source"]
    return target, accuracy, source


def archived_sensor_fields(imu, env, epochs):
    """Decode optional context from already recorded multimodal logs."""
    sensor = np.zeros((len(epochs), 40), np.float32)
    it = np.array([r.utc_us for r in imu])
    et = np.array([r.utc_us for r in env])
    sensor_good = np.zeros(len(epochs), dtype=bool)
    motion = MotionAccumulator()
    imu_index = 0
    for k, epoch in enumerate(epochs):
        while imu_index < len(imu) and imu[imu_index].utc_us <= epoch:
            sample = IMU.unpack(imu[imu_index].body)
            motion.add(imu[imu_index].utc_us, np.asarray(sample[24:27]))
            imu_index += 1
        integrated = motion.get(int(epoch // 25000))
        ii = np.searchsorted(it, epoch, side="right") - 1
        ei = np.searchsorted(et, epoch, side="right") - 1
        if ii < 0 or ei < 0 or epoch - it[ii] > 50000 or epoch - et[ei] > 200000:
            continue
        environment = ENV.unpack(env[ei].body)
        # ENV header may be refreshed by the other sensor: inspect each sample clock.
        ages = [
            (int(env[ei].local_us) - int(environment[j])) & 0xFFFFFFFF for j in (0, 1)
        ]
        if any(epoch - env[ei].utc_us + age > 200000 for age in ages):
            continue
        sensor[k] = sensor_features(IMU.unpack(imu[ii].body), environment, integrated)
        sensor_good[k] = np.isfinite(sensor[k]).all() and integrated[6] > 0.9
    return dict(sensor=sensor, sensor_mask=sensor_good, yaw=sensor[:, 18] * np.pi)


def convert(
    logdir,
    truth_csv,
    out,
    session,
    trajectory,
    frame_id=1,
    max_accuracy=0.1,
    channels=tuple(range(1, 12)),
    surveyed_site=None,
    rf_only=True,
    allow_unqualified_fixed=False,
):
    if allow_unqualified_fixed and not rf_only:
        raise ValueError("provisional FIXED labels require --rf-only")
    anchor_positions = None
    if surveyed_site is not None:
        site = json.loads(Path(surveyed_site).read_text())
        if site.get("frame") != "ENU" or site.get("coordinate_frame_id") != frame_id:
            raise ValueError("surveyed site coordinate-frame mismatch")
        anchor_positions = np.asarray(site["anchors"], dtype=float)
        if (
            anchor_positions.ndim != 2
            or anchor_positions.shape[1] != 3
            or not 1 <= len(anchor_positions) <= 8
            or not np.isfinite(anchor_positions).all()
        ):
            raise ValueError("surveyed site needs 1–8 finite ENU XYZ positions by ID")

    records = []
    for path in Path(logdir).glob("*.bin"):
        records.extend(read_records(path, strict=True))
    records.sort(key=lambda r: r.local_us)
    imu = [] if rf_only else [r for r in records if r.kind == 2 and r.flags & 1]
    env = [] if rf_only else [r for r in records if r.kind == 3 and r.flags & 1]
    rf = [r for r in records if r.kind == 1 and r.flags & 1]
    if not rf:
        raise ValueError("requires locked RF records")
    if not rf_only and (not imu or not env):
        raise ValueError("requires IMU and environment streams unless --rf-only is selected")
    decoded = []
    for r in rf:
        b, m, qi = decode_rf(r.body, channels)
        if b.coordinate_frame != frame_id:
            raise ValueError("RF coordinate-frame mismatch")
        if (
            b.lock
            and m["rx_state"] == 0
            and b.frame * 25000 <= r.utc_us < (b.frame + 1) * 25000
        ):
            decoded.append((r, b, m, qi))
    rf_frames = {b.frame for r, b, m, qi in decoded}
    if not rf_frames:
        raise ValueError("no validated RF frame epochs")
    first, last = min(rf_frames), max(rf_frames)
    # A frame with no received RF still exists if the common clock/IMU continued.
    # Use observed locked IMU epochs, so long time-lock gaps do not allocate fake frames.
    frames = sorted(
        rf_frames
        | {r.utc_us // 25000 for r in imu if first <= r.utc_us // 25000 <= last}
    )
    if rf_only:
        # Keep missing packet frames inside each connected capture segment.
        frames = [
            missing
            for left, right in zip(frames, frames[1:])
            for missing in range(left, right if right - left <= 16 else left + 1)
        ] + [frames[-1]]
    lookup = {f: i for i, f in enumerate(frames)}
    n = len(frames)
    raw = np.zeros((n, 8, 384), np.int8)
    length = np.zeros((n, 8), np.uint16)
    meta = np.zeros((n, 8, 38), np.float32)
    mask = np.zeros((n, 8), bool)
    epochs = np.array(frames, np.int64) * 25000 + 20000
    # Preserve every repeated beacon in binary logs; model v1 chooses latest sequence per frame.
    for r, b, m, qi in sorted(decoded, key=lambda x: (x[1].frame, x[1].sequence)):
        i = lookup[b.frame]
        a = b.anchor
        raw[i, a, : len(qi)] = qi
        length[i, a] = len(qi)
        if anchor_positions is not None and b.position_source == 0 and b.flags & 1:
            if a >= len(anchor_positions):
                raise ValueError(f"surveyed site has no coordinates for A{a}")
            b = replace(b, position=tuple(anchor_positions[a]))
        mf = metadata(b, m)
        if b.flags & 1 and np.isfinite(mf).all():
            meta[i, a] = mf
            mask[i, a] = True
    with open(truth_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    target, accuracy, source = interpolate_truth(
        rows, epochs, frame_id, max_accuracy=max_accuracy,
        nearest_epoch_us=12499 if rf_only else None,
        allow_unqualified_fixed=allow_unqualified_fixed,
    )
    context = {} if rf_only else archived_sensor_fields(imu, env, epochs)
    if context:
        target[~context["sensor_mask"]] = np.nan
    if not np.isfinite(target).all(1).any():
        raise ValueError("no valid aligned precision labels")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        raw=raw,
        length=length,
        meta=meta,
        mask=mask,
        target=target,
        feature_version=np.array(2),
        **context,
        rf_only=np.array(rf_only),
        channel=np.asarray(channels)[np.array(frames) % len(channels)],
        utc_us=epochs,
        truth_source=source,
        truth_accuracy=accuracy,
        session=np.array(session),
        trajectory=np.array(trajectory),
        coordinate_frame=np.array(frame_id),
    )
    Path(str(out) + ".json").write_text(
        json.dumps(
            dict(
                logdir=str(logdir),
                truth=str(truth_csv),
                session=session,
                trajectory=trajectory,
                frame_id=frame_id,
                frames=n,
                valid_labels=int(np.isfinite(target).all(1).sum()),
                max_accuracy=max_accuracy,
                rf_only=rf_only,
                allow_unqualified_fixed=allow_unqualified_fixed,
                anchor_position_override=(
                    None if anchor_positions is None else {
                        "site": str(surveyed_site),
                        "enu_by_id": anchor_positions.tolist(),
                    }
                ),
            ),
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logdir")
    p.add_argument("--truth-csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--trajectory", required=True)
    p.add_argument("--frame-id", type=int, default=1)
    p.add_argument("--max-accuracy", type=float, default=0.1)
    p.add_argument("--site", default="config/site_config.json")
    p.add_argument("--rf-only", action=argparse.BooleanOptionalAction, default=True,
                   help="align RF frames to measured truth epochs (use --no-rf-only for legacy sensor logs)")
    p.add_argument("--allow-unqualified-fixed", action="store_true")
    p.add_argument(
        "--surveyed-site",
        help="site JSON with measured ENU positions for fixed surveyed anchors",
    )
    a = p.parse_args()
    convert(
        a.logdir,
        a.truth_csv,
        a.out,
        a.session,
        a.trajectory,
        a.frame_id,
        a.max_accuracy,
        tuple(json.loads(Path(a.site).read_text())["channels"]),
        surveyed_site=a.surveyed_site,
        rf_only=a.rf_only,
        allow_unqualified_fixed=a.allow_unqualified_fixed,
    )


if __name__ == "__main__":
    main()
