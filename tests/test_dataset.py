import csv
import json
import numpy as np
import pytest
from training.dataset import split_sessions, check_split, Windows
from training.convert_logs import interpolate_truth, convert
from common.protocol.records import *


def rows():
    return [
        dict(
            utc_us=1000000 + i * 100000,
            x=i * 0.1,
            y=2,
            z=1,
            vx=1,
            vy=0,
            source="RTK_FIXED",
            accuracy_x=0.02,
            accuracy_y=0.02,
            fix=4,
            coordinate_frame_id=1,
        )
        for i in range(5)
    ]


def test_alignment_truth_quality_and_gap():
    target, acc, src = interpolate_truth(rows(), [1050000, 900000], 1)
    np.testing.assert_allclose(target[0], [0.05, 2, 1, 0])
    assert np.isnan(target[1]).all()
    r = rows()
    r[1]["source"] = "GPS"
    assert np.isnan(interpolate_truth(r, [1050000], 1)[0]).all()
    r = rows()
    r[1]["accuracy_x"] = 2
    assert np.isnan(interpolate_truth(r, [1050000], 1)[0]).all()
    with pytest.raises(ValueError):
        interpolate_truth(rows(), [1050000], 2)


def test_rf_only_truth_uses_measured_epoch_and_marks_unknown_accuracy():
    r = [dict(rows()[0], accuracy_x="nan", accuracy_y="nan")]
    r.append(dict(r[0], utc_us=2000000, x=2.0))
    epochs = [995000, 1020000, 1995000]
    settings = dict(nearest_epoch_us=12499)
    assert np.isnan(interpolate_truth(r, epochs, 1, **settings)[0]).all()
    target, accuracy, sources = interpolate_truth(
        r, epochs, 1, allow_unqualified_fixed=True, **settings
    )
    np.testing.assert_allclose(target[[0, 2], 0], [0, 2])
    assert np.isnan(target[1]).all() and np.isnan(accuracy).all()
    assert sources.tolist() == ["RTK_FIXED", "INVALID", "RTK_FIXED"]


def test_splits_and_leakage(tmp_path):
    paths = []
    for i in range(8):
        p = tmp_path / f"{i}.npz"
        np.savez(p, session=f"s{i // 2}", trajectory=f"t{i}")
        paths.append(p)
    splits = split_sessions(paths)
    check_split(splits)
    assert all(splits.values())
    bad = {k: list(v) for k, v in splits.items()}
    bad["test"].append(bad["train"][0])
    with pytest.raises(ValueError, match="leakage"):
        check_split(bad)


def test_binary_log_to_aligned_windows(tmp_path):
    base = 1000000
    data = []
    for t in range(40):
        epoch = base + t * 25000
        # Sensor records precede frame decision epoch; exact layouts from firmware.
        floats = np.zeros(26)
        floats[9] = 1
        floats[16] = 1
        for sample in range(20):
            ts = epoch + sample * 1250
            data.append(encode_record(2, ts, ts, IMU.pack(ts, *floats, *range(6))))
        data.append(
            encode_record(
                3,
                epoch + 1000,
                epoch + 1000,
                ENV.pack(epoch + 1000, epoch + 1000, 20, 0, 40, 101325, 25, 1),
            )
        )
        if t == 20:
            continue  # An entire localization frame is lost; sensors/truth continue.
        for a in range(4):
            f = epoch // 25000
            b = Beacon(
                a, frame=f, channel=f % 11 + 1, position=(a * 5, 0, 1),
                position_source=1 if a == 3 else 0,
            )
            data.append(
                encode_record(
                    1,
                    epoch + 3000 + a * 3000,
                    epoch + 3000 + a * 3000,
                    pack_rf(b, np.ones(256, np.int8)),
                )
            )
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "all.bin").write_bytes(b"".join(data))
    truth = tmp_path / "truth.csv"
    r = rows()
    for i in range(12):
        r.append(dict(r[0], utc_us=1500000 + i * 100000, x=0.5 + i * 0.1))
    with truth.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=r[0].keys())
        w.writeheader()
        w.writerows(r)
    out = tmp_path / "session.npz"
    convert(logs, truth, out, "session1", "trajectory1", rf_only=False)
    d = Windows([out])
    assert len(d) == 24
    assert not d.episodes[0]["mask"][20].any()
    rf, meta, mask, sensor, target = d[0]
    assert rf.shape == (8, 16, 128, 18) and int(mask.sum()) == 64
    site = tmp_path / "survey.json"
    xyz = [[0, 0, 1], [18, 0, 1], [18, 23, 1], [0, 23, 1]]
    site.write_text(json.dumps(dict(frame="ENU", coordinate_frame_id=1, anchors=xyz)))
    corrected = tmp_path / "corrected.npz"
    convert(logs, truth, corrected, "session1", "trajectory1", surveyed_site=site, rf_only=False)
    with np.load(out) as original, np.load(corrected) as changed:
        np.testing.assert_allclose(changed["meta"][0, :3, 5:8] * 20, xyz[:3])
        np.testing.assert_array_equal(changed["meta"][:, 3], original["meta"][:, 3])
        np.testing.assert_array_equal(changed["raw"], original["raw"])
        np.testing.assert_array_equal(changed["target"], original["target"])
    assert (logs / "all.bin").read_bytes() == b"".join(data)
    provenance = json.loads(corrected.with_suffix(".npz.json").read_text())
    assert provenance["anchor_position_override"]["enu_by_id"] == xyz
    rf_logs = tmp_path / "rf_logs"
    rf_logs.mkdir()
    (rf_logs / "usb.bin").write_bytes(b"".join(packet for packet in data if packet[5] == 1))
    rf_out = tmp_path / "rf.npz"
    convert(rf_logs, truth, rf_out, "session1", "trajectory1")
    with np.load(rf_out) as saved:
        assert bool(saved["rf_only"]) and "sensor" not in saved
    rf_dataset = Windows([rf_out])
    assert len(rf_dataset) == 7
    np.testing.assert_array_equal(
        [rf_dataset.episodes[e]["utc_us"][t] for e, t in rf_dataset.index],
        np.arange(1395000, 1995001, 100000),
    )
    assert not rf_dataset[0][3].any()
    with pytest.raises(ValueError, match="RF-only episodes"):
        Windows([rf_out], rf_only=False)
    site.write_text(json.dumps(dict(frame="ENU", coordinate_frame_id=2, anchors=xyz)))
    with pytest.raises(ValueError, match="surveyed site coordinate-frame mismatch"):
        convert(logs, truth, corrected, "session1", "trajectory1", surveyed_site=site)


def test_trajectory_split_temporal_guard(tmp_path):
    def write(name, start):
        p = tmp_path / (name + ".npz")
        np.savez(
            p, session="same", trajectory=name, utc_us=np.arange(20) * 25000 + start
        )
        return str(p)

    a = write("a", 1000000)
    b = write("b", 2000000)
    with pytest.raises(ValueError, match="neighborhood"):
        check_split({"train": [a], "test": [b]}, "trajectory")
    c = write("c", 4000000)
    check_split({"train": [a], "test": [c]}, "trajectory")


def test_finetune_rejects_unqualified_truth(tmp_path):
    from training.finetune import validate_truth

    p = tmp_path / "bad.npz"
    np.savez(
        p,
        target=np.ones((2, 4)),
        truth_source=np.array(["GPS", "GPS"]),
        truth_accuracy=np.ones((2, 2)),
    )
    with pytest.raises(ValueError, match="precision"):
        validate_truth([p])
    np.savez(
        p,
        target=np.ones((2, 4)),
        truth_source=np.array(["SIMULATED", "SIMULATED"]),
        truth_accuracy=np.zeros((2, 2)),
    )
    with pytest.raises(ValueError, match="real truth"):
        validate_truth([p])
    np.savez(
        p,
        target=np.ones((2, 4)),
        truth_source=np.array(["RTK_FIXED", "RTK_FIXED"]),
        truth_accuracy=np.full((2, 2), 0.02),
    )
    validate_truth([p])


def test_old_real_feature_cache_requires_raw_reconversion(tmp_path):
    p = tmp_path / "v1.npz"
    np.savez(
        p,
        target=np.zeros((20, 4)),
        raw=np.zeros((20, 8, 384), np.int8),
        length=np.zeros((20, 8), np.uint16),
        mask=np.zeros((20, 8), bool),
        meta=np.zeros((20, 8, 37)),
        sensor=np.zeros((20, 33)),
        truth_source=np.full(20, "RTK_FIXED"),
    )
    with pytest.raises(ValueError, match="re-convert"):
        Windows([p])
