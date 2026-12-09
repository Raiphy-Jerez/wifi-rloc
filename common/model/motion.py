"""Same time intervals/integration as the target-neutral embedded accumulator."""

import numpy as np


class MotionAccumulator:
    def __init__(self):
        self.has_previous = False
        self.previous_us = 0
        self.previous_acc = np.zeros(3)
        self.bins = {}

    def add(self, utc_us, acc):
        acc = np.asarray(acc, float)
        finite = np.isfinite(acc).all()
        if (
            not self.has_previous
            or not finite
            or utc_us <= self.previous_us
            or utc_us - self.previous_us > 20000
        ):
            self.has_previous = finite
            self.previous_us = utc_us if finite else 0
            self.previous_acc = acc.copy()
            return
        begin = self.previous_us
        total = utc_us - begin
        jerk = (acc - self.previous_acc) / (total * 1e-6)
        while begin < utc_us:
            frame = (begin + 5000) // 25000
            end = min(utc_us, frame * 25000 + 20000)
            if end <= begin:
                break
            b = self.bins.setdefault(frame, [np.zeros(3), np.zeros(3), 0.0])
            dt = (end - begin) * 1e-6
            a = (
                self.previous_acc
                + (acc - self.previous_acc) * (begin - self.previous_us) / total
            )
            b[1] += b[0] * dt + 0.5 * a * dt**2 + jerk * dt**3 / 6
            b[0] += a * dt + 0.5 * jerk * dt**2
            b[2] += dt
            begin = end
        self.previous_us = utc_us
        self.previous_acc = acc.copy()
        for k in list(self.bins):
            if k < (utc_us + 5000) // 25000 - 4:
                del self.bins[k]

    def get(self, frame):
        b = self.bins.get(frame, [np.zeros(3), np.zeros(3), 0.0])
        return np.r_[b[0], b[1] / 0.025, b[2] / 0.025].astype(np.float32)
