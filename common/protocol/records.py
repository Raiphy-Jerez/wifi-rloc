"""Little-endian wire ABI; CRC protects header + body, or the beacon alone."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

BEACON = struct.Struct("<IBBHIqQBBBBffqqQ13fBHI")
HEADER = struct.Struct("<IBBHQqIH")
RF_META = struct.Struct("<I6sbb14BHH")
IMU = struct.Struct("<I26f6h")
ENV = struct.Struct("<II6f")
GNSS = struct.Struct("<q3d6f4B")
CLOCK = struct.Struct("<Qqd f I BB")
MAGIC = 0x4C535043


@dataclass
class Beacon:
    anchor: int = 0
    coordinate_frame: int = 1
    utc_second: int = 0
    frame: int = 0
    channel: int = 1
    sequence: int = 0
    lock: int = 1
    time_source: int = 1
    clock_rms_us: float = 1
    clock_ppm: float = 0
    scheduled_us: int = 0
    send_us: int = 0
    send_local_us: int = 0
    position: tuple = (0.0, 0.0, 0.0)
    velocity: tuple = (0.0, 0.0, 0.0)
    quaternion: tuple = (1.0, 0.0, 0.0, 0.0)
    uncertainty: tuple = (0.02, 0.02, 0.02)
    position_source: int = 0
    flags: int = 11

    def pack(self):
        b = BEACON.pack(
            0x31535043,
            1,
            self.anchor,
            BEACON.size,
            self.coordinate_frame,
            self.utc_second,
            self.frame,
            self.channel,
            self.sequence,
            self.lock,
            self.time_source,
            self.clock_rms_us,
            self.clock_ppm,
            self.scheduled_us,
            self.send_us,
            self.send_local_us,
            *self.position,
            *self.velocity,
            *self.quaternion,
            *self.uncertainty,
            self.position_source,
            self.flags,
            0,
        )
        return b[:-4] + struct.pack("<I", zlib.crc32(b[:-4]))

    @classmethod
    def unpack(cls, b):
        if len(b) != BEACON.size:
            raise ValueError("beacon length")
        v = BEACON.unpack(b)
        if (
            v[0] != 0x31535043
            or v[1] != 1
            or v[3] != len(b)
            or v[2] >= 8
            or v[-1] != zlib.crc32(b[:-4])
        ):
            raise ValueError("beacon magic/version/CRC")
        return cls(
            v[2],
            *v[4:16],
            tuple(v[16:19]),
            tuple(v[19:22]),
            tuple(v[22:26]),
            tuple(v[26:29]),
            v[29],
            v[30],
        )


def encode_record(kind, local_us, utc_us, body, sequence=0, flags=1):
    head = HEADER.pack(MAGIC, 1, kind, len(body), local_us, utc_us, sequence, flags)
    return head + body + struct.pack("<I", zlib.crc32(head + body))


@dataclass
class Record:
    kind: int
    local_us: int
    utc_us: int
    sequence: int
    flags: int
    body: bytes


def read_records(path, strict=True):
    data = Path(path).read_bytes()
    i = 0
    while i < len(data):
        if i + HEADER.size + 4 > len(data):
            if strict:
                raise ValueError(f"truncated record at {i}")
            break
        v = HEADER.unpack_from(data, i)
        n = v[3]
        end = i + HEADER.size + n
        good = v[0] == MAGIC and v[1] == 1 and n <= 4096 and end + 4 <= len(data)
        good = (
            good and zlib.crc32(data[i:end]) == struct.unpack_from("<I", data, end)[0]
        )
        if not good:
            if strict:
                raise ValueError(f"record version/CRC/length at {i}")
            i += 1
            continue
        yield Record(v[2], v[4], v[5], v[6], v[7], data[i + HEADER.size : end])
        i = end + 4


def decode_rf(body, channels=tuple(range(1, 12))):
    import numpy as np

    if len(body) != BEACON.size + RF_META.size + 384:
        raise ValueError("RF length")
    b = Beacon.unpack(body[: BEACON.size])
    v = RF_META.unpack_from(body, BEACON.size)
    names = [
        "channel",
        "secondary",
        "mcs",
        "rate",
        "bandwidth",
        "stbc",
        "sgi",
        "fec",
        "aggregation",
        "antenna",
        "rx_state",
        "ampdu",
        "sig_mode",
        "first_invalid",
        "packet_length",
        "csi_length",
    ]
    m = dict(zip(names, v[4:]))
    m.update(rx_us=v[0], mac=v[1], rssi=v[2], noise=v[3])
    if m["csi_length"] > 384 or m["csi_length"] % 2:
        raise ValueError("CSI length")
    if b.channel != m["channel"] or b.channel != channels[b.frame % len(channels)]:
        raise ValueError("frame/channel association")
    if m["bandwidth"] != 0:
        raise ValueError("unsupported HT40 layout (raw retained)")
    return b, m, np.frombuffer(body[-384:], np.int8)[: m["csi_length"]].copy()


def pack_rf(b, qi, **meta):
    import numpy as np

    raw = np.asarray(qi, np.int8).tobytes()
    if len(raw) > 384:
        raise ValueError("CSI overflow")
    names = [
        "channel",
        "secondary",
        "mcs",
        "rate",
        "bandwidth",
        "stbc",
        "sgi",
        "fec",
        "aggregation",
        "antenna",
        "rx_state",
        "ampdu",
        "sig_mode",
        "first_invalid",
        "packet_length",
    ]
    defaults = {"channel": b.channel, "sig_mode": int(len(raw) >= 256), "packet_length": 151}
    defaults.update(meta)
    return (
        b.pack()
        + RF_META.pack(
            defaults.get("rx_us", 0),
            defaults.get("mac", b"\x02\x43\x50\x53\x00" + bytes([b.anchor])),
            defaults.get("rssi", -60),
            defaults.get("noise", -96),
            *[defaults.get(k, 0) for k in names],
            len(raw),
        )
        + raw.ljust(384, b"\0")
    )


EVENT = struct.Struct("<10I")
PREDICTION = struct.Struct("<Q14fIB")

PARK_XY = struct.Struct("<BBHIQ2fII")


def decode_park_xy(body):
    """Decode the position-only compact model record (USB record type 10)."""
    if len(body) != PARK_XY.size:
        raise ValueError("park position length")
    version, history, reserved, frame_id, frame, x, y, cost, drops = PARK_XY.unpack(body)
    if version != 1 or reserved or frame_id != 2 or not 16 <= history <= 40:
        raise ValueError("unsupported park position header")
    return dict(frame=frame, coordinate_frame_id=frame_id, site_x_m=x, site_y_m=y,
                history_frames=history, inference_us=cost, input_drops=drops)
