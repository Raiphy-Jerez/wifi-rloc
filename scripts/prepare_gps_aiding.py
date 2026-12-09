"""Prepare u-blox 7 AID-EPH messages from current GPS LNAV RINEX 3 data."""

import argparse
import gzip
import json
import math
import struct
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

GPS_EPOCH = datetime(1980, 1, 6, tzinfo=UTC)
WEEK_SECONDS = 604800
BKG = "https://igs.bkg.bund.de/root_ftp/IGS/BRDC"
URA_LIMITS = (
    2.4,
    3.4,
    4.85,
    6.85,
    9.65,
    13.65,
    24,
    48,
    96,
    192,
    384,
    768,
    1536,
    3072,
    6144,
)


def ubx(message_id, payload):
    body = struct.pack("<BBH", 0x0B, message_id, len(payload)) + payload
    a = b = 0
    for byte in body:
        a = (a + byte) & 255
        b = (b + a) & 255
    return b"\xb5\x62" + body + bytes((a, b))


def gps_utc_offset(now):
    # GPS started with TAI−UTC = 19 seconds. Use the OS leap table when it is current.
    path = Path("/usr/share/zoneinfo/leap-seconds.list")
    ntp_now = now.timestamp() + 2208988800
    if path.is_file():
        lines = path.read_text().splitlines()
        expirations = [int(line.split()[1]) for line in lines if line.startswith("#@")]
        if expirations and ntp_now <= expirations[0]:
            offsets = [
                int(row.split()[1])
                for row in lines
                if row[:1].isdigit() and int(row.split()[0]) <= ntp_now
            ]
            if offsets:
                return offsets[-1] - 19
    raise ValueError("no current system leap table; supply --gps-utc-offset explicitly")


def nav_records(text):
    lines = iter(text.splitlines())
    first = next(lines)
    if not first[:9].strip().startswith("3.") or "NAV DATA" not in first:
        raise ValueError("expected RINEX 3 navigation data")
    for line in lines:
        if "END OF HEADER" in line[60:]:
            break
    else:
        raise ValueError("missing RINEX header terminator")

    def number(value):
        value = value.strip()
        return float(value.replace("D", "E")) if value else None

    for line in lines:
        if not (line.startswith("G") and line[1:3].isdigit()):
            continue
        rows = [next(lines) for _ in range(7)]
        epoch = datetime(*map(int, line[4:23].split()), tzinfo=UTC)
        clock = tuple(number(line[i : i + 19]) for i in (23, 42, 61))
        orbit = [
            tuple(number(row[i : i + 19]) for i in (4, 23, 42, 61)) for row in rows
        ]
        yield int(line[1:3]), epoch, clock, orbit


def aid_payload(prn, epoch, clock, orbit):
    af0, af1, af2 = clock
    (
        (iode, crs, dn, m0),
        (cuc, ecc, cus, sqrt_a),
        (toe, cic, omega0, cis),
        (i0, crc, omega, omega_dot),
        (i_dot, l2, week, l2p),
        (ura, health, tgd, iodc),
        (tx_tow, fit, _, _),
    ) = orbit
    if not 1 <= prn <= 32 or health != 0 or int(iodc) & 255 != int(iode):
        raise ValueError("unhealthy satellite or inconsistent issue of data")
    toc_week, toc = divmod(round((epoch - GPS_EPOCH).total_seconds()), WEEK_SECONDS)
    if toc_week != int(week) or not 0 <= toe < WEEK_SECONDS:
        raise ValueError("unaligned GPS week or TOE")
    ura_index = next((i for i, limit in enumerate(URA_LIMITS) if 0 <= ura <= limit), 15)
    if ura_index == 15:
        raise ValueError("invalid or unusable URA")

    def u(start, width, value, scale=1):
        return start, width, value, scale, False

    def s(start, width, value, scale=1):
        return start, width, value, scale, True

    def subframe(*fields):
        bits = 0
        for offset, width, value, scale, signed in fields:
            quantized = round(value / scale)
            low = -(1 << (width - 1)) if signed else 0
            high = 1 << (width - int(signed))
            if not low <= quantized < high:
                raise ValueError(f"GPS LNAV field out of range at bit {offset}")
            bits |= (quantized & ((1 << width) - 1)) << (192 - offset - width)
        return [(bits >> shift) & 0xFFFFFF for shift in range(168, -1, -24)]

    sf1 = subframe(
        u(0, 10, int(week) % 1024),
        u(10, 2, l2),
        u(12, 4, ura_index),
        u(16, 6, health),
        u(22, 2, int(iodc) >> 8),
        u(24, 1, l2p),
        s(112, 8, tgd, 2.0**-31),
        u(120, 8, int(iodc) & 255),
        u(128, 16, toc, 16),
        s(144, 8, af2, 2.0**-55),
        s(152, 16, af1, 2.0**-43),
        s(168, 22, af0, 2.0**-31),
    )
    sf2 = subframe(
        u(0, 8, iode),
        s(8, 16, crs, 2.0**-5),
        s(24, 16, dn, math.pi * 2.0**-43),
        s(40, 32, m0, math.pi * 2.0**-31),
        s(72, 16, cuc, 2.0**-29),
        u(88, 32, ecc, 2.0**-33),
        s(120, 16, cus, 2.0**-29),
        u(136, 32, sqrt_a, 2.0**-19),
        u(168, 16, toe, 16),
        u(184, 1, bool(fit and fit > 4)),
    )
    sf3 = subframe(
        s(0, 16, cic, 2.0**-29),
        s(16, 32, omega0, math.pi * 2.0**-31),
        s(48, 16, cis, 2.0**-29),
        s(64, 32, i0, math.pi * 2.0**-31),
        s(96, 16, crc, 2.0**-5),
        s(112, 32, omega, math.pi * 2.0**-31),
        s(144, 24, omega_dot, math.pi * 2.0**-43),
        u(168, 8, iode),
        s(176, 14, i_dot, math.pi * 2.0**-43),
    )
    # RINEX from RTCM often marks transmission time unavailable. UBX requires a
    # nonzero subframe-1 HOW, but its truncated TOW is not a receiver time aid.
    how_epoch = tx_tow if tx_tow is not None and 0 <= tx_tow < WEEK_SECONDS else toc
    how = (((int(how_epoch) // 30 * 30 + 6) % WEEK_SECONDS) // 6 << 7) | (1 << 2)
    return struct.pack("<26I", prn, how, *sf1, *sf2, *sf3)


def bundle(sources, now, offset):
    gps_seconds = (now - GPS_EPOCH).total_seconds() + offset
    selected = {}
    for text in sources:
        for prn, epoch, clock, orbit in nav_records(text):
            toe, week = orbit[2][0], orbit[4][2]
            if toe is None or week is None:
                continue
            age = gps_seconds - (int(week) * WEEK_SECONDS + toe)
            # The nominal GPS fit spans two hours on either side of TOE. Limit
            # future TOE to ten minutes because the hourly feed may include cutovers.
            if not -600 <= age <= 7200:
                continue
            try:
                payload = aid_payload(prn, epoch, clock, orbit)
            except (TypeError, ValueError):
                continue
            if prn not in selected or epoch > selected[prn][0]:
                selected[prn] = (epoch, age, payload)
    return selected


def read_nav(path):
    raw = path.read_bytes()
    return (gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rinex", action="append", type=Path, help="Local RINEX 3 input, gzip accepted"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gps-utc-offset", type=int)
    args = parser.parse_args()
    now = datetime.now(UTC)
    offset = gps_utc_offset(now) if args.gps_utc_offset is None else args.gps_utc_offset
    if not 0 <= offset <= 30:
        parser.error("GPS−UTC offset outside supported range")
    if args.rinex:
        sources = [str(path) for path in args.rinex]
        texts = [read_nav(path) for path in args.rinex]
    else:
        days = [now, now - timedelta(days=1)] if now.hour < 3 else [now]
        sources = [
            f"{BKG}/{day:%Y/%j}/BRDC00WRD_S_{day:%Y%j}0000_01D_MN.rnx.gz"
            for day in days
        ]
        texts = []
        for url in sources:
            with urllib.request.urlopen(url, timeout=15) as response:
                texts.append(gzip.decompress(response.read()).decode("ascii"))
    selected = bundle(texts, now, offset)
    if len(selected) < 4:
        parser.exit(
            1, f"Only {len(selected)} healthy, fresh GPS records; no bundle written\n"
        )
    metadata = {
        "prepared_utc": now.isoformat(),
        "gps_utc_offset": offset,
        "source": sources,
        "satellites": {
            prn: {"toe_age_seconds": age, "ubx": ubx(0x31, payload).hex()}
            for prn, (_, age, payload) in sorted(selected.items())
        },
    }
    with args.out.open("x") as output:
        json.dump(metadata, output, indent=2)
        output.write("\n")
    print(f"Prepared {len(selected)} GPS ephemerides in {args.out}")


if __name__ == "__main__":
    main()
