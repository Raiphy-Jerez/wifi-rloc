"""Host reference for clock regression and receiver-configured UTC association."""

from collections import deque
from datetime import datetime, timezone
import numpy as np
import re


def parse_rmc(line):
    if not line.startswith("$") or len(line) > 160:
        raise ValueError("NMEA framing")
    body, check = line[1:].strip().split("*")
    c = 0
    for v in body:
        c ^= ord(v)
    if len(check) != 2 or c != int(check, 16):
        raise ValueError("NMEA checksum")
    f = body.split(",")
    if len(f) < 10 or f[0][2:] != "RMC":
        raise ValueError("not RMC")
    t = f[1]
    d = f[9]
    if not re.fullmatch(r"\d{6}(?:\.\d+)?", t) or not re.fullmatch(r"\d{6}", d):
        raise ValueError("NMEA time/date")
    year = int(d[4:6])
    year += 1900 if year >= 80 else 2000
    sec = float(t[4:])
    epoch = (
        datetime(
            year,
            int(d[2:4]),
            int(d[:2]),
            int(t[:2]),
            int(t[2:4]),
            int(sec),
            tzinfo=timezone.utc,
        ).timestamp()
        + sec % 1
    )

    def coord(s):
        if not re.fullmatch(r"\d+(?:\.\d+)?", s):
            raise ValueError("NMEA coordinate")
        v = float(s)
        if v % 100 >= 60:
            raise ValueError("NMEA minutes")
        return int(v / 100) + (v % 100) / 60

    valid = f[2] == "A" and bool(f[3]) and bool(f[5])
    if valid and (f[4] not in ("N", "S") or f[6] not in ("E", "W")):
        raise ValueError("NMEA hemisphere")
    return dict(
        epoch_us=round(epoch * 1e6),
        valid=valid,
        lat=coord(f[3]) * (-1 if f[4] == "S" else 1) if valid else 0,
        lon=coord(f[5]) * (-1 if f[6] == "W" else 1) if valid else 0,
    )


class Clock:
    def __init__(self):
        self.points = deque(maxlen=16)
        self.scale = 1.0
        self.offset = 0.0
        self.rms = 0.0
        self.rejected = 0

    def add(self, local, epoch):
        if self.points:
            x, y = self.points[-1]
            if local <= x:
                self.rejected += 1
                return False
            if local - x > 2500000:
                self.points.clear()
                self.scale = 1.0
                self.offset = 0.0
            elif (
                epoch <= y
                or abs((epoch - y) - (local - x)) > 2000
                or (len(self.points) >= 4 and abs(self.utc(local) - epoch) > 500)
            ):
                self.rejected += 1
                return False
        self.points.append((local, epoch))
        x0, y0 = self.points[0]
        x = np.array([x - x0 for x, y in self.points], float)
        y = np.array([y - y0 for x, y in self.points], float)
        if len(x) > 1:
            self.scale = float(
                ((x - x.mean()) @ (y - y.mean())) / np.square(x - x.mean()).sum()
            )
            self.offset = float(y.mean() - self.scale * x.mean())
        else:
            self.scale = 1.0
            self.offset = 0.0
        self.rms = float(np.sqrt(np.mean((y - self.offset - self.scale * x) ** 2)))
        return True

    def utc(self, local):
        if not self.points:
            return 0
        x, y = self.points[0]
        return y + round(self.offset + self.scale * (local - x))

    def locked(self, now):
        return (
            len(self.points) >= 4
            and 0 <= now - self.points[-1][0] <= 1500000
            and self.rms < 150
            and abs(self.scale - 1) < 0.001
        )

    def associate(self, fix, edge, arrival, offset_seconds=0):
        if not edge or not 0 <= arrival - edge <= 850000:
            self.rejected += 1
            return False
        return self.add(edge, (fix["epoch_us"] // 1000000 + offset_seconds) * 1000000)


def frame_of(utc_us):
    return max(0, int(utc_us) // 25000)


def channel_of(frame, channels=tuple(range(1, 12))):
    return channels[frame % len(channels)]


def slot_of(anchor):
    return (3000, 6000, 9000, 12000, 15000, 18000, 21000, 23000)[anchor]
