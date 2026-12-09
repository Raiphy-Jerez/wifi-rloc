"""Forward live RTCM to a USB rover and record its raw NMEA output."""

import argparse
import socket
import time
from pathlib import Path

from .rtcm3 import Rtcm3Filter


def serial_port(path, baud):
    import serial

    port = serial.Serial(
        port=None, baudrate=baud, timeout=0.05, write_timeout=0.25, exclusive=True
    )
    port.dtr = False
    port.rts = False
    port.port = path
    port.open()
    return port


def latest_gga(pending):
    """Consume complete lines, reporting the newest checksum-valid GGA."""
    quality = None
    while b"\n" in pending:
        line, _, remaining = pending.partition(b"\n")
        pending[:] = remaining
        data, marker, checksum = line.rstrip(b"\r").partition(b"*")
        if data[:1] != b"$" or data[3:6] != b"GGA" or not marker or len(checksum) != 2:
            continue
        check = 0
        for value in data[1:]:
            check ^= value
        try:
            fields = data.split(b",")
            if check == int(checksum, 16):
                quality = int(fields[6]), fields[13].decode(), fields[14].decode()
        except (IndexError, ValueError):
            continue
    if len(pending) > 4096:
        pending.clear()
    return quality


def relay(source, rover, corrections, nmea, seconds, forward_nmea=None, *, stop=None,
          on_update=None, on_source=None):
    frames = Rtcm3Filter()
    pending = bytearray()
    connection = None
    last_gga = None
    last_rtcm = None
    retry_at = 0
    next_report = time.monotonic() + 5
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end and (stop is None or not stop.is_set()):
            now = time.monotonic()
            if isinstance(source, tuple) and connection is None and now >= retry_at:
                try:
                    connection = socket.create_connection(source, timeout=0.5)
                    connection.settimeout(0.05)
                except OSError:
                    retry_at = now + 1

            data = b""
            if connection is not None:
                try:
                    data = connection.recv(4096)
                    if not data:
                        raise ConnectionError("relay closed")
                except socket.timeout:
                    pass
                except OSError:
                    connection.close()
                    connection = None
                    frames.reset_source()
                    retry_at = now + 1
            elif not isinstance(source, tuple):
                data = source.read(4096)
            if data:
                if on_source is not None:
                    on_source(data)
                valid = frames.feed(data)
                if valid:
                    if rover.write(valid) != len(valid):
                        raise OSError("short RTCM write to rover")
                    corrections.write(valid)
                    last_rtcm = time.monotonic()

            raw = rover.read(4096)
            if raw:
                nmea.write(raw)
                if forward_nmea is not None:
                    forward_nmea(raw)
                pending.extend(raw)
                gga = latest_gga(pending)
                if gga is not None:
                    last_gga = time.monotonic(), gga

            now = time.monotonic()
            if on_update is not None:
                on_update(frames.stats.valid_frames, last_rtcm, last_gga, connection is not None)
            if now >= next_report or now >= end:
                age = "none" if last_rtcm is None else f"{now - last_rtcm:.1f}s"
                fix = "no recent GGA"
                if last_gga is not None and now - last_gga[0] < 5:
                    quality, correction_age, station = last_gga[1]
                    label = {4: "RTK FIXED", 5: "RTK FLOAT"}.get(quality, "GGA")
                    fix = f"{label} quality={quality} age={correction_age or '-'}"
                if on_update is None:
                    print(f"RTCM frames={frames.stats.valid_frames} received_age={age} {fix}", flush=True)
                corrections.flush()
                nmea.flush()
                next_report = now + 5
    finally:
        if connection is not None:
            connection.close()
    return frames.stats.valid_frames


class NmeaForwarder:
    def __init__(self, device):
        self.device = device
        self.pending = bytearray()

    def __call__(self, raw):
        self.pending.extend(raw)
        while b"\n" in self.pending:
            line, _, remaining = self.pending.partition(b"\n")
            self.pending[:] = remaining
            if line.startswith(b"$") and line[3:6] in (b"RMC", b"GGA", b"GST") and len(line) < 164:
                self.device.write(line + b"\n")
        if len(self.pending) > 4096:
            self.pending.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    transport = parser.add_mutually_exclusive_group(required=True)
    transport.add_argument("--base-usb", help="connect both receivers for a wired check")
    transport.add_argument("--relay-host")
    parser.add_argument("--relay-port", type=int, default=2101)
    parser.add_argument("--rover", required=True, help="LC29H DA USB serial device")
    parser.add_argument("--base-baud", type=int, default=115200)
    parser.add_argument("--rover-baud", type=int, default=115200)
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.seconds < 1 or min(args.base_baud, args.rover_baud) < 1:
        parser.error("duration and baud rates must be positive")
    if not 1 <= args.relay_port <= 65535:
        parser.error("invalid TCP port")
    if args.base_usb and Path(args.base_usb).resolve() == Path(args.rover).resolve():
        parser.error("base and rover must be different devices")

    try:
        with serial_port(args.rover, args.rover_baud) as rover:
            args.directory.mkdir()
            with (args.directory / "corrections.rtcm3").open("xb") as corrections, (
                args.directory / "rover.nmea"
            ).open("xb") as nmea:
                if args.base_usb:
                    with serial_port(args.base_usb, args.base_baud) as base:
                        count = relay(base, rover, corrections, nmea, args.seconds)
                else:
                    source = (args.relay_host, args.relay_port)
                    count = relay(source, rover, corrections, nmea, args.seconds)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"RTCM relay failed: {error}\n")
    if not count:
        parser.exit(1, "No CRC-valid RTCM frames delivered to the rover.\n")
    print(f"Wrote {count} RTCM frames to the rover. Logs: {args.directory}")


if __name__ == "__main__":
    main()
