"""Report synchronized RF reception and RTK status from a finished field capture."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from common.protocol.records import BEACON, RF_META, Beacon, read_records
from common.protocol.rtcm3 import Rtcm3Filter
from common.protocol.rtcm_relay import latest_gga


def base_references(frames):
    offset = 0
    while offset < len(frames):
        size = (frames[offset + 1] & 3) * 256 + frames[offset + 2]
        payload = frames[offset + 3 : offset + 3 + size]
        if len(payload) >= 19 and int.from_bytes(payload[:2], "big") >> 4 == 1005:
            bits = int.from_bytes(payload[:19], "big")
            station = (bits >> 128) & 0xFFF
            coords = []
            for shift in (80, 40, 0):
                value = (bits >> shift) & ((1 << 38) - 1)
                coords.append((value - (1 << 38) if value >= 1 << 37 else value) / 10000)
            yield station, *coords
        offset += size + 6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    channels = defaultdict(Counter)
    colors_by_frame = defaultdict(set)
    files = sorted(args.capture.glob("csi*/usb.bin"))
    files += sorted(args.capture.glob("csi*/usb.bin.partial"))
    if not files:
        parser.error("capture has no CSI files")
    print(f"Inspecting {len(files)} CSI segment(s), {sum(p.suffix == '.partial' for p in files)} interrupted")
    for path in files:
        for record in read_records(path, strict=path.suffix != ".partial"):
            if record.kind != 1 or not record.flags & 1:
                continue
            beacon = Beacon.unpack(record.body[:BEACON.size])
            rf_channel = RF_META.unpack_from(record.body, BEACON.size)[4]
            if (
                not beacon.lock
                or beacon.channel != rf_channel
                or rf_channel != 1 + beacon.frame % 11
                or record.utc_us // 25000 != beacon.frame
            ):
                continue
            channels[beacon.anchor][rf_channel] += 1
            colors_by_frame[beacon.frame].add(beacon.anchor)

    for anchor, color in enumerate(("Blue", "Green", "Red", "Yellow")):
        counts = channels[anchor]
        print(f"{color:6} {sum(counts.values()):6,} synchronized CSI across channels {sorted(counts)}")
    full = sum({0, 1, 2, 3} <= ids for ids in colors_by_frame.values())
    print(f"{full:,} frames with all four colors")

    fixes = Counter()
    with (args.capture / "rover.nmea").open("rb") as lines:
        for line in lines:
            if fix := latest_gga(bytearray(line)):
                fixes[fix[0]] += 1
    print(f"DA GGA epochs by quality {dict(sorted(fixes.items()))} (4 is RTK FIXED)")
    corrections = args.capture / "corrections.rtcm3"
    if corrections.is_file():
        rtcm = Rtcm3Filter()
        with corrections.open("rb") as stream:
            while chunk := stream.read(4096):
                rtcm.feed(chunk)
        print(f"{rtcm.stats.valid_frames:,} CRC-valid RTCM frames")


if __name__ == "__main__":
    main()
