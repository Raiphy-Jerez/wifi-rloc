"""Persistent geometric multipath and correlated commodity-radio imperfections."""

import numpy as np

C = 299792458.0
K = np.r_[np.arange(32), np.arange(-32, 0)]


def frequencies(channel):
    if not 1 <= channel <= 11:
        raise ValueError("US channels 1..11")
    return (2412 + 5 * (channel - 1)) * 1e6 + K * 312500


def direct(distance, freq, exponent=2.0):
    return np.exp(-2j * np.pi * np.asarray(freq) * distance / C) / max(
        distance, 0.1
    ) ** (exponent / 2)


class RFEnvironment:
    def __init__(self, rng, anchors, kind=None, difficulty="full", config=None):
        self.rng = rng
        self.difficulty = difficulty
        self.config = config or {}
        self.level = {"clean": 0.0, "ground": 0.2, "moderate": 0.5, "full": 1.0}[
            difficulty
        ]
        self.anchors = np.array(anchors, float).copy()
        height = self.config.get("anchor_height_m", [0.6, 1.8])
        self.anchors[:, 2] += rng.uniform(*height)
        self.kind = kind or rng.choice(
            self.config.get("environments", ["open", "moderate", "clutter"])
        )
        n = {"open": 2, "moderate": 6, "clutter": 12}[self.kind]
        self.reflectors = rng.uniform([-10, -10, 0.1], [30, 30, 9], (n, 3))
        self.scatter = rng.uniform(0.04, 0.5, n) * np.exp(
            1j * rng.uniform(-np.pi, np.pi, n)
        )
        self.epsilon = rng.uniform(3, 25)
        self.ground_gain = rng.uniform(0.3, 1)
        self.ground_phase = rng.uniform(-0.4, 0.4)
        self.exponent = (
            2.0
            if difficulty == "clean"
            else rng.uniform(*self.config.get("path_loss_exponent", [1.8, 2.6]))
        )
        self.rx_gain = rng.normal(0, 2.5) * self.level
        self.tx_gain = rng.normal(0, 1.2, 8) * self.level
        self.rx_phase = rng.uniform(-np.pi, np.pi)
        self.tx_phase = rng.uniform(-np.pi, np.pi, 8)
        # Smooth frontend response across physical frequency plus smaller channel-setting offsets.
        self.rx_response = rng.normal(0, 0.7, 3) * self.level
        self.tx_response = rng.normal(0, 0.35, (8, 3)) * self.level
        self.channel_gain = rng.normal(0, 0.35, (8, 11)) * self.level
        self.channel_phase = rng.uniform(-np.pi, np.pi, (8, 11))
        self.rx_cfo = rng.normal(0, 12000) * self.level
        self.tx_cfo = rng.normal(0, 12000, 8) * self.level
        self.rx_sfo = rng.normal(0, 20e-6) * self.level
        self.tx_sfo = rng.normal(0, 20e-6, 8) * self.level
        self.rx_pattern = rng.uniform(0.75, 1.25, 3)
        self.tx_pattern = rng.uniform(0.75, 1.25, (8, 3))
        self.base_noise = rng.uniform(-100, -93)
        self.noise_channel = rng.normal(0, 1, 11)
        self.drift_phase = rng.uniform(-np.pi, np.pi)
        self.drift_rate = rng.uniform(0.005, 0.04)
        self.loss = self.level * rng.uniform(
            *self.config.get("independent_loss_probability", [0.0, 0.06])
        )
        self.nlos = rng.random(8) < 0.12 * self.level
        self.nlos_gain = rng.uniform(0.08, 0.4, 8)
        self.timing_std_ns = self.config.get("timing_std_ns", 12.0) * self.level

    def antenna_gain(self, anchor, arrival, departure, R):
        if self.difficulty == "clean":
            return 1.0
        arrival = arrival / max(np.linalg.norm(arrival), 1e-9)
        departure = departure / max(np.linalg.norm(departure), 1e-9)
        body = R.T @ np.array([arrival[1], arrival[0], -arrival[2]])
        rx = max(0.04, 1 - body[2] ** 2)
        tx = max(0.04, 1 - departure[2] ** 2)
        return (
            np.sqrt(rx * tx)
            * max(0.2, float(np.abs(body) @ self.rx_pattern))
            * max(0.2, float(np.abs(departure) @ self.tx_pattern[anchor]))
        )

    def channel(
        self,
        anchor,
        pos,
        orientation,
        channel,
        t=0,
        corrupt=True,
        ground=True,
        multipath=True,
    ):
        rng = self.rng
        a = self.anchors[anchor]
        pos = np.asarray(pos)
        delta = pos - a
        d = np.linalg.norm(delta)
        f = frequencies(channel)
        fc = f[0]
        r, p, y = orientation
        cr, sr, cp, sp, cy, sy = (
            np.cos(r),
            np.sin(r),
            np.cos(p),
            np.sin(p),
            np.cos(y),
            np.sin(y),
        )
        R = np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )
        h = direct(d, f, self.exponent) * self.antenna_gain(anchor, delta, delta, R)
        if self.nlos[anchor] and self.difficulty == "full":
            h *= self.nlos_gain[anchor]
        if ground and self.difficulty != "clean":
            image = a.copy()
            image[2] *= -1
            dr = np.linalg.norm(pos - image)
            cosi = (pos[2] + a[2]) / dr
            root = np.sqrt(self.epsilon - 1 + cosi * cosi)
            reflection = (cosi - root) / (cosi + root)
            departure = pos - a
            departure[2] = -(pos[2] + a[2])
            h += (
                self.ground_gain
                * reflection
                * np.exp(1j * self.ground_phase)
                * direct(dr, f, self.exponent)
                * self.antenna_gain(anchor, pos - image, departure, R)
            )
        if multipath and self.difficulty not in ("clean", "ground"):
            for reflector, g in zip(self.reflectors, self.scatter):
                path = np.linalg.norm(a - reflector) + np.linalg.norm(pos - reflector)
                h += (
                    g
                    * direct(path, f, self.exponent)
                    * self.antenna_gain(anchor, pos - reflector, reflector - a, R)
                )
        freq = (f - 2437e6) / 35e6
        coef = self.rx_response + self.tx_response[anchor]
        frontend = (
            coef[0]
            + coef[1] * freq
            + coef[2] * freq * freq
            + self.channel_gain[anchor, channel - 1]
        )
        drift = self.level * (
            0.25 * np.sin(self.drift_rate * t + self.drift_phase)
            + 0.1 * np.sin(0.02 * t + anchor)
        )
        h *= 10 ** ((frontend + self.rx_gain + self.tx_gain[anchor] + drift) / 20)
        power = float(np.mean(abs(h) ** 2))
        rssi = -35 + 10 * np.log10(max(power, 1e-14))
        # Interference is spatially shared by the receiver and persists for ~seconds.
        burst = (
            max(0.0, np.sin(0.7 * t + channel * 1.3 + self.drift_phase) - 0.75)
            * self.level
            * 24
        )
        noise_floor = (
            self.base_noise
            + self.noise_channel[channel - 1]
            + burst
            + (rng.normal(0, 0.4) if corrupt else 0)
        )
        snr_db = 45.0 if self.difficulty == "clean" else rssi - noise_floor
        snr = 10 ** (np.clip(snr_db, -20, 65) / 10)
        noise = np.sqrt(max(power, 1e-14) / snr / 2)
        cfo = (self.tx_cfo[anchor] - self.rx_cfo) + self.level * 120 * np.sin(
            0.03 * t + self.drift_phase
        )
        sfo = self.tx_sfo[anchor] - self.rx_sfo + self.level * 0.5e-6 * np.sin(0.02 * t)
        if corrupt and self.difficulty != "clean":
            phase = (
                rng.uniform(-np.pi, np.pi)
                + self.rx_phase
                + self.tx_phase[anchor]
                + self.channel_phase[anchor, channel - 1]
            )
            timing = rng.normal(0, self.timing_std_ns * 1e-9)
            phase_slope = -2 * np.pi * (f - fc) * (timing + sfo * 40e-6)
            h = h * np.exp(1j * (phase + phase_slope))
        lltf = h.copy()
        ht = h.copy()
        if corrupt:
            lltf += noise * (rng.normal(size=64) + 1j * rng.normal(size=64))
            ht *= np.exp(1j * 2 * np.pi * cfo * 4e-6)
            ht += noise * (rng.normal(size=64) + 1j * rng.normal(size=64))
        lltf[(K == 0) | (abs(K) > 26)] = 0
        ht[(K == 0) | (abs(K) > 28)] = 0
        h = np.r_[lltf, ht]
        agc = rng.uniform(16, 32) * (1 + 0.02 * np.sin(0.02 * t + self.drift_phase))
        h = h / max(float(np.sqrt(np.mean(abs(h) ** 2))), 1e-9) * agc
        qi = (
            np.clip(np.rint(np.c_[h.imag, h.real]), -127, 127)
            .astype(np.int8)
            .reshape(-1)
        )
        reception = 1 / (1 + np.exp(-np.clip((snr_db - 3) / 2, -30, 30)))
        ok = rng.random() < (1 - self.loss) * reception
        return (
            qi,
            int(np.clip(rssi, -110, -15)),
            int(np.clip(noise_floor, -110, -50)),
            ok,
        )
