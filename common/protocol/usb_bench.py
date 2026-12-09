"""Run the 60-second CPS USB bench on a Linux serial device."""

import argparse
import os
import select
import termios
import time
import tty
from contextlib import contextmanager
from pathlib import Path

from .records import BEACON, HEADER, IMU, RF_META, read_records

READY = b"CPS USB BENCH v1\n"
FRAMES = 60 * 40
RF_BYTES = BEACON.size + RF_META.size + 384
FRAME_BYTES = 4 * RF_BYTES + 20 * IMU.size + 24 * (HEADER.size + 4)
TOTAL_BYTES = FRAMES * FRAME_BYTES


def verify(path):
    count = 0
    for index, record in enumerate(read_records(path)):
        slot = index % 24
        expected_kind, expected_size = (1, RF_BYTES) if slot < 4 else (2, IMU.size)
        if record.sequence != index:
            raise ValueError(f"record {index}: received sequence {record.sequence}")
        if record.kind != expected_kind or len(record.body) != expected_size:
            raise ValueError(f"record {index}: unexpected type or payload length")
        if record.flags != 0 or record.utc_us != 0:
            raise ValueError(f"record {index}: unexpected UTC in synthetic test")
        count += 1
    if count != FRAMES * 24:
        raise ValueError(f"received {count} records, expected {FRAMES * 24}")
    return count


@contextmanager
def serial_device(port):
    with open(port, "r+b", buffering=0) as device:
        fd = device.fileno()
        original = termios.tcgetattr(fd)
        tty.setraw(fd)
        try:
            termios.tcflush(fd, termios.TCIFLUSH)
            yield device
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSANOW, original)
            except termios.error:
                pass  # The device may have disconnected during capture.


def read_chunk(fd, deadline, size, on_timeout):
    timeout = deadline - time.monotonic()
    if timeout <= 0 or not select.select([fd], [], [], timeout)[0]:
        raise TimeoutError(on_timeout)
    chunk = os.read(fd, size)
    if not chunk:
        raise OSError("USB serial disconnected")
    return chunk


def read_reply(fd, marker, deadline):
    pending = bytearray()
    while marker not in pending:
        pending.extend(
            read_chunk(fd, deadline, 4096, "no USB start reply within 5 seconds")
        )
        if marker not in pending:
            del pending[: max(0, len(pending) - len(marker) + 1)]
    return pending.split(marker, 1)[1]


def capture(port, path):
    with serial_device(port) as device, open(path, "xb") as output:
        fd = device.fileno()
        device.write(b"G")
        started = time.monotonic()
        output.write(read_reply(fd, READY, started + 5))
        received = output.tell()
        while received < TOTAL_BYTES:
            chunk = read_chunk(
                fd,
                min(time.monotonic() + 5, started + 75),
                min(65536, TOTAL_BYTES - received),
                f"capture stalled at {received:,}/{TOTAL_BYTES:,} bytes",
            )
            output.write(chunk)
            received += len(chunk)
    return time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="Native USB serial device, e.g. /dev/ttyACM0")
    parser.add_argument(
        "path", type=Path, help="Binary test file (must be new with --port)"
    )
    args = parser.parse_args()
    try:
        elapsed = capture(args.port, args.path) if args.port else None
        count = verify(args.path)
        if elapsed is not None:
            if not 59 <= elapsed <= 62:
                raise ValueError(f"transfer took {elapsed:.2f}s, expected 59–62s")
            print(f"{TOTAL_BYTES / (elapsed * 1024):.1f} KiB/s in {elapsed:.2f}s")
        print(
            f"PASS {count:,} records, {TOTAL_BYTES:,} bytes, valid CRCs and continuous sequence"
        )
    except (OSError, ValueError, termios.error) as error:
        parser.exit(1, f"FAIL {error}\n")


if __name__ == "__main__":
    main()
