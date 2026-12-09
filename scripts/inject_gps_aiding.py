"""Send a fresh GPS aiding bundle to selected CPS anchors and verify readback."""

import argparse
import concurrent.futures
import json
import re
import struct
import time
from datetime import UTC, datetime
from pathlib import Path

import serial
if __package__:
    from .prepare_gps_aiding import GPS_EPOCH, WEEK_SECONDS, ubx
else:
    from prepare_gps_aiding import GPS_EPOCH, WEEK_SECONDS, ubx

PORT_PREFIX = "/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_"
RAW = re.compile(rb"CPS GNSS RAW ([0-9a-f]+)\r?\n")


def frames(raw):
    offset = 0
    while (start := raw.find(b"\xb5\x62", offset)) >= 0:
        offset = start + 1
        if start + 8 > len(raw):
            return
        size = int.from_bytes(raw[start + 4 : start + 6], "little")
        end = start + size + 8
        if end <= len(raw) and raw[start + 2] == 0x0B:
            kind = raw[start + 3]
            payload = raw[start + 6 : end - 2]
            if raw[start:end] == ubx(kind, payload):
                yield kind, payload
                offset = end


def send(dev, message, log):
    dev.write(b"+" + message.hex().encode("ascii") + b"\n")
    deadline = time.monotonic() + 2
    expected = f"CPS GNSS AID {len(message)}".encode()
    while time.monotonic() < deadline:
        line = dev.readline()
        log.write(line)
        reply = line.strip()
        if reply.startswith(b"CPS GNSS AID "):
            if reply == expected:
                return
            raise ValueError(f"anchor rejected aiding frame: {reply!r}")
    raise TimeoutError(
        "anchor returned no aiding response; check firmware and USB connection"
    )


def inject(port, records, offset, seed_time, log_path):
    dev = serial.Serial(port=None, baudrate=115200, timeout=0.25, exclusive=True)
    dev.port = port
    dev.dtr = dev.rts = False
    dev.open()
    with dev, log_path.open("xb") as log:
        ready = time.monotonic() + 5
        while time.monotonic() < ready:
            line = dev.readline()
            log.write(line)
            if line.startswith(b"CPS lock="):
                break
        else:
            raise TimeoutError("no anchor health line over USB")
        if seed_time:
            gps_ms = round(
                ((datetime.now(UTC) - GPS_EPOCH).total_seconds() + offset) * 1000
            )
            week, tow_ms = divmod(gps_ms, WEEK_SECONDS * 1000)
            # Coarse host time only, with 2 s uncertainty. Keep position and
            # clock-drift validity bits clear.
            payload = struct.pack(
                "<iiiIHHIiIIiII", 0, 0, 0, 0, 0, week, tow_ms, 0, 2000, 0, 0, 0, 2
            )
            send(dev, ubx(0x01, payload), log)
            time.sleep(0.1)
        for packet in records.values():
            send(dev, packet, log)
            time.sleep(0.13)  # 112 bytes at 9600 8N1 takes about 117 ms.
        send(dev, ubx(0x31, b""), log)
        deadline = time.monotonic() + 6
        received = bytearray()
        while time.monotonic() < deadline:
            line = dev.readline()
            log.write(line)
            match = RAW.fullmatch(line)
            if match:
                received.extend(bytes.fromhex(match[1].decode()))
        verified = set()
        for kind, payload in frames(received):
            if kind != 0x31 or len(payload) != 104:
                continue
            prn = str(int.from_bytes(payload[:4], "little"))
            sent = records.get(prn)
            # GPS receivers can normalize the HOW and reserved LNAV words.
            # Match the issue and clock reference, TOE, and both orbital subframes.
            if (
                sent
                and sent[6 + 28 : 6 + 40] == payload[28:40]
                and sent[6 + 40 : -2] == payload[40:]
            ):
                verified.add(prn)
        return len(verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("anchors", nargs="+", choices=("A0", "A1", "A2", "A3"))
    parser.add_argument(
        "--seed-time", action="store_true", help="Send coarse synchronized host time"
    )
    parser.add_argument("--field", type=Path, required=True, help="private directory containing anchors.json and logs/")
    args = parser.parse_args()
    if len(set(args.anchors)) != len(args.anchors):
        parser.error("select each anchor at most once")
    bundle = json.loads(args.bundle.read_text())
    prepared = datetime.fromisoformat(bundle["prepared_utc"])
    elapsed = (datetime.now(UTC) - prepared).total_seconds()
    if not -10 <= elapsed <= 600:
        parser.error(
            "bundle is more than ten minutes old or host clock differs; regenerate it"
        )
    records = {}
    for prn, row in bundle["satellites"].items():
        data = bytes.fromhex(row["ubx"])
        if (
            len(data) != 112
            or data != ubx(0x31, data[6:-2])
            or prn != str(int.from_bytes(data[6:10], "little"))
            or not 1 <= int(prn) <= 32
        ):
            parser.error(f"invalid GPS aiding frame for PRN {prn}")
        if -600 <= row["toe_age_seconds"] + elapsed <= 7200:
            records[prn] = data
    if len(records) < 4:
        parser.error("fewer than four healthy, fresh GPS records")

    map_path = args.field / "anchors.json"
    mapping = json.loads(map_path.read_text())
    ports = {name: PORT_PREFIX + mapping[name] + "-if00" for name in args.anchors}
    missing = [name for name, port in ports.items() if not Path(port).exists()]
    if missing:
        parser.error(f"anchors unavailable: {', '.join(missing)}")
    if args.seed_time:
        import subprocess

        clock = subprocess.check_output(
            ["timedatectl", "show", "-p", "NTPSynchronized", "--value"], text=True
        )
        if clock.strip() != "yes":
            parser.error("host time synchronization isn't confirmed")
    out = args.field / "logs" / f"gnss-aid-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    out.mkdir()
    (out / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")

    def save(values):
        temp = map_path.with_suffix(".aid.tmp")
        temp.write_text(json.dumps(values, indent=2) + "\n")
        temp.replace(map_path)

    def run(anchor):
        try:
            count = inject(
                ports[anchor],
                records,
                bundle["gps_utc_offset"],
                args.seed_time,
                out / f"{anchor}.log",
            )
            print(
                f"{anchor}: forwarded {len(records)} ephemerides. Matched {count} in receiver readback.",
                flush=True,
            )
            return count > 0
        except (OSError, ValueError) as error:
            print(f"{anchor}: {error}", flush=True)
            return False

    save({**mapping, **dict.fromkeys(args.anchors)})
    try:
        time.sleep(1.5)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ports)) as pool:
            results = list(pool.map(run, ports))
    finally:
        save(mapping)
    print(f"Evidence: {out}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
