"""Save a timed rover USB capture directly to a fresh session directory."""

import argparse
import json
import math
import struct
import termios
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

from .records import EVENT, HEADER, MAGIC
from .usb_bench import RF_BYTES, read_chunk, read_reply, serial_device

READY = b"CPS USB RF v1\n"


@contextmanager
def capture_device(port, on_open, on_close, restart):
    with serial_device(port) as device:
        if restart:
            # Stop any previous recording still active after the host lost sync.
            device.write(b"S")
            settle = time.monotonic() + 0.5
            try:
                while True:
                    read_chunk(device.fileno(), settle, 65536, "previous USB stream drained")
            except TimeoutError:
                pass
            termios.tcflush(device.fileno(), termios.TCIFLUSH)
        device.write(b"G")
        if on_open is not None:
            on_open(device)
        try:
            yield device
        finally:
            if on_close is not None:
                on_close()


def capture(port, directory, duration, on_open=None, on_record=None, stop=None,
            on_close=None, restart=False):
    directory.mkdir()
    partial = directory / "usb.bin.partial"
    with partial.open("xb") as output, capture_device(port, on_open, on_close, restart) as device:
        fd = device.fileno()
        startup = time.monotonic() + 5
        pending = read_reply(fd, READY, startup)
        while b"\n" not in pending:
            if len(pending) > 8192:
                raise ValueError("USB run metadata exceeded 8192 bytes")
            pending.extend(read_chunk(fd, startup, 4096, "no USB run metadata"))
        metadata, pending = pending.split(b"\n", 1)
        run = json.loads(metadata)
        if run.get("capture_profile") != "usb_rf":
            raise ValueError("unexpected USB capture profile")
        (directory / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        end = time.monotonic() + duration
        stopping = False
        sequence = 0
        last_data = time.monotonic()
        while True:
            now = time.monotonic()
            if not stopping and (now >= end or (stop is not None and stop.is_set())):
                device.write(b"S")
                stopping = True
                end = now + 5
                last_data = now
            if stopping and now >= end:
                raise TimeoutError("rover did not acknowledge USB stop")
            offset = 0
            stopped = False
            while len(pending) - offset >= HEADER.size:
                magic, version, kind, length, local, utc, received, flags = HEADER.unpack_from(
                    pending, offset
                )
                if (
                    magic != MAGIC
                    or version != 1
                    or not 1 <= kind <= 10
                    or length > RF_BYTES
                ):
                    raise ValueError(
                        f"invalid USB record header at sequence {sequence}"
                    )
                body_end = offset + HEADER.size + length
                record_end = body_end + 4
                if record_end > len(pending):
                    break
                if received != sequence:
                    raise ValueError(
                        f"USB sequence gap: expected {sequence}, got {received}"
                    )
                if (
                    zlib.crc32(pending[offset:body_end])
                    != struct.unpack_from("<I", pending, body_end)[0]
                ):
                    raise ValueError(f"USB CRC mismatch at sequence {sequence}")
                output.write(pending[offset:record_end])
                if on_record is not None:
                    on_record(kind, local, utc, flags, pending[offset + HEADER.size : body_end])
                sequence += 1
                if (
                    kind == 5
                    and EVENT.unpack(pending[offset + HEADER.size : body_end])[0] == 1
                ):
                    if not stopping:
                        raise ValueError("unexpected USB stop acknowledgement")
                    stopped = True
                    break
                offset = record_end
            if stopped:
                break
            del pending[:offset]
            now = time.monotonic()
            wait_until = min(end, now + (0.2 if stop is not None else 2))
            try:
                pending.extend(
                    read_chunk(
                        fd, wait_until, 65536, "no USB stream data for 2 seconds"
                    )
                )
                last_data = time.monotonic()
            except TimeoutError:
                if not stopping and time.monotonic() - last_data >= 2 and time.monotonic() < end:
                    raise
        output.flush()
    partial.rename(directory / "usb.bin")
    return sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    try:
        count = capture(args.port, args.directory, args.seconds)
    except (OSError, ValueError, AttributeError, struct.error, termios.error) as error:
        parser.exit(
            1, f"FAIL {error}. Any partial log remains in the session directory.\n"
        )
    print(f"Saved {count:,} CRC-valid records to {args.directory / 'usb.bin'}")


if __name__ == "__main__":
    main()
