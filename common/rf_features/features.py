import numpy as np

BINS = 128
FEATURES = 18
META = 38
SENSORS = 40
HISTORY = 16
MAX_ANCHORS = 8
FEATURE_ORDER = (
    "normalized_I",
    "normalized_Q",
    "log_magnitude",
    "sin_phase",
    "cos_phase",
    "sin_dphi",
    "cos_dphi",
    "sin_reference_phase",
    "cos_reference_phase",
    "relative_magnitude",
    "phase_slope",
    "magnitude_slope",
    "LLTF_HT_magnitude_delta",
    "LLTF_HT_sin_phase_delta",
    "subcarrier_index",
    "LTF_type",
    "absolute_frequency",
    "bin_valid",
)


def extract(qi, first_invalid=False, channel=6):
    qi = np.asarray(qi, dtype=np.int8)
    n = len(qi)
    z = np.zeros(128, np.complex64)
    z[: min(n // 2, 128)] = qi[1 : min(n, 256) : 2].astype(np.float32) + 1j * qi[
        : min(n, 256) : 2
    ].astype(np.float32)
    k = np.tile(np.r_[np.arange(32), np.arange(-32, 0)], 2)
    valid = (
        (2 * np.arange(128) + 1 < n) & (k != 0) & (np.abs(k) <= np.repeat([26, 28], 64))
    )
    if first_invalid:
        valid[:2] = False
    mag = np.abs(z)
    phase = np.angle(z)
    scale = max(float(mag[valid].mean()) if valid.any() else 0, 1.0)
    out = np.zeros((128, 18), np.float32)
    for block in range(2):
        base = block * 64
        ref = base + 8
        if not valid[ref]:
            continue
        j = np.arange(base, base + 64)
        prev = np.maximum(j - 1, base)
        adjacent = (j > base) & valid[j] & valid[prev] & (k[j] == k[prev] + 1)
        dp = phase[j] - phase[prev]
        slope = (
            float(np.arctan2(np.sin(dp[adjacent]), np.cos(dp[adjacent])).mean())
            if adjacent.any()
            else 0
        )
        ms = (
            float(((mag[j[adjacent]] - mag[prev[adjacent]]) / scale).mean())
            if adjacent.any()
            else 0
        )
        p = phase[j]
        rel = p - phase[ref]
        ratio = mag[j] / scale
        out[j, :12] = np.stack(
            [
                ratio * np.cos(rel),
                ratio * np.sin(rel),
                np.log(np.maximum(ratio, 1e-4)),
                np.sin(p),
                np.cos(p),
                np.where(adjacent, np.sin(dp), 0),
                np.where(adjacent, np.cos(dp), 0),
                np.sin(rel),
                np.cos(rel),
                ratio - 1,
                np.full(64, slope),
                np.full(64, ms),
            ],
            -1,
        )
        other = (j + 64) % 128
        both = valid[j] & valid[other]
        out[j[both], 12] = (mag[j[both]] - mag[other[both]]) / scale
        out[j[both], 13] = np.sin(phase[j[both]] - phase[other[both]])
    out[~valid, :14] = 0
    out[:, 14] = k / 32
    out[:, 15] = np.repeat([0.0, 1.0], 64)
    out[:, 16] = ((2412 + 5 * (channel - 1) - 2437) + k * 0.3125) / 35
    out[:, 17] = valid
    return out


def metadata(b, m):
    c = m["channel"]
    return np.array(
        [
            m["rssi"] / 100,
            m["noise"] / 100,
            (c - 6) / 5,
            np.sin(2 * np.pi * (c - 1) / 11),
            np.cos(2 * np.pi * (c - 1) / 11),
            *np.array(b.position) / 20,
            *np.array(b.velocity if b.flags & 2 else (0, 0, 0)) / 10,
            *(b.quaternion if b.flags & 4 else (1, 0, 0, 0)),
            *np.array(b.uncertainty if b.flags & 8 else (0, 0, 0)) / 10,
            b.lock,
            b.clock_rms_us / 150,
            m.get("mcs", 0) / 7,
            m.get("sig_mode", 0),
            m.get("first_invalid", 0),
            m["csi_length"] / 384,
            b.flags / 31,
            b.position_source / 4,
            m.get("secondary", 0),
            m.get("rate", 0) / 31,
            m.get("bandwidth", 0),
            m.get("stbc", 0) / 3,
            m.get("sgi", 0),
            m.get("fec", 0),
            m.get("aggregation", 0),
            m.get("antenna", 0),
            m.get("rx_state", 0) / 255,
            m.get("ampdu", 0) / 255,
            m.get("packet_length", 0) / 4095,
            np.clip((b.frame * 25000 + 20000 - b.scheduled_us) / 25000, -1, 1),
        ],
        np.float32,
    )


def sensor_features(imu, env, motion=None):
    # imu is sample_us then 26 floats: raw acc/gyro/temp, acc/gyro/mag/q/rpy/ENU acc.
    s = np.asarray(imu[1:27], float)
    e = np.asarray(env[2:], float)
    return np.array(
        [
            *s[16:20],
            *(s[10:13] / 200),
            *s[7:10],
            *(s[13:16] / 100),
            *(s[23:26] / 10),
            *(s[20:23] / 180),
            *(e[:3] / 100),
            e[5] / 100,
            e[4] / 50,
            *s[:3],
            *(s[3:6] / 200),
            s[6] / 50 if np.isfinite(s[6]) else 0,
            (e[3] - 101325) / 10000,
            float(np.isfinite(s[6])),
            *(np.zeros(7) if motion is None else motion),
        ],
        np.float32,
    )
