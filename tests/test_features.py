import numpy as np
import pytest
from common.rf_features.features import extract, metadata, sensor_features
from common.protocol.records import Beacon, pack_rf, decode_rf, IMU, ENV


@pytest.mark.parametrize("n", [128, 256, 384])
@pytest.mark.parametrize("bad", [False, True])
def test_embedded_feature_equivalence(bridge, n, bad):
    rng = np.random.default_rng(n)
    qi = rng.integers(-127, 128, n, dtype=np.int8)
    cpp = np.zeros((128, 18), np.float32)
    bridge.extract_features(qi.ctypes.data, n, bad, cpp.ctypes.data)
    np.testing.assert_allclose(cpp, extract(qi, bad), rtol=1e-4, atol=8e-6)


def test_zero_invalid_buffers(bridge):
    z = extract(np.zeros(256, np.int8), True)
    assert np.isfinite(z).all()
    assert not z[:2, :14].any()
    assert not z[32:38, :14].any()


def test_metadata_and_sensor_equivalence(bridge):
    b = Beacon(2, frame=2, channel=3, position=(20, 20, 1))
    body = pack_rf(b, np.ones(256, np.int8), rssi=-55, noise=-96, first_invalid=1)
    bb, m, qi = decode_rf(body)
    o = np.zeros(38, np.float32)
    bridge.extract_meta(body, o.ctypes.data)
    np.testing.assert_allclose(o, metadata(bb, m), atol=2e-7)
    i = (123, *np.linspace(-3, 3, 26), *range(6))
    e = (100, 101, *np.linspace(1, 6, 6))
    out = np.zeros(40, np.float32)
    bridge.extract_sensor(IMU.pack(*i), ENV.pack(*e), out.ctypes.data)
    np.testing.assert_allclose(
        out,
        sensor_features(IMU.unpack(IMU.pack(*i)), ENV.unpack(ENV.pack(*e))),
        atol=2e-7,
    )


@pytest.mark.parametrize("channel", [1, 6, 11])
def test_frequency_coordinates_and_motion(bridge, channel):
    from common.model.motion import MotionAccumulator

    qi = np.random.default_rng(71).integers(-127, 128, 256, dtype=np.int8)
    out = np.zeros((128, 18), np.float32)
    bridge.extract_features_channel(qi.ctypes.data, 256, 1, channel, out.ctypes.data)
    np.testing.assert_allclose(out, extract(qi, True, channel), rtol=1e-4, atol=8e-6)
    times = np.arange(0, 45001, 1250, dtype=np.int64)
    acc = np.tile(np.array([1.0, -2.0, 0.5], np.float32), (len(times), 1))
    m = MotionAccumulator()
    for t, a in zip(times, acc):
        m.add(int(t), a)
    cpp = np.zeros(7, np.float32)
    bridge.motion_accumulate(
        times.ctypes.data, acc.ctypes.data, len(times), 1, cpp.ctypes.data
    )
    np.testing.assert_allclose(cpp, m.get(1), atol=1e-6)
    np.testing.assert_allclose(cpp[:3], [0.025, -0.05, 0.0125], atol=1e-7)
    np.testing.assert_allclose(cpp[3:6], [0.0125, -0.025, 0.00625], atol=1e-7)
    assert abs(cpp[6] - 1) < 1e-6


def test_preintegration_linear_acceleration_and_recovery(bridge):
    from common.model.motion import MotionAccumulator

    times = np.arange(0, 45001, 1250, dtype=np.int64)
    acc = np.zeros((len(times), 3), np.float32)
    acc[:, 0] = times * 1e-6
    m = MotionAccumulator()
    for t, a in zip(times, acc):
        m.add(int(t), a)
    cpp = np.zeros(7, np.float32)
    bridge.motion_accumulate(
        times.ctypes.data, acc.ctypes.data, len(times), 1, cpp.ctypes.data
    )
    np.testing.assert_allclose(cpp, m.get(1), atol=1e-6)
    np.testing.assert_allclose(cpp[0], (0.045**2 - 0.020**2) / 2, atol=1e-8)
    bad = np.array([np.nan, 0, 0], np.float32)
    m = MotionAccumulator()
    m.add(0, [0, 0, 0])
    m.add(1250, bad)
    m.add(2500, [1, 0, 0])
    m.add(3750, [1, 0, 0])
    assert np.isfinite(m.get(0)).all()
    t = np.array([0, 1250, 2500, 3750], np.int64)
    a = np.array([[0, 0, 0], bad, [1, 0, 0], [1, 0, 0]], np.float32)
    bridge.motion_accumulate(t.ctypes.data, a.ctypes.data, len(t), 0, cpp.ctypes.data)
    np.testing.assert_allclose(cpp, m.get(0), atol=1e-7)
