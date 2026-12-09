"""Capture PPS-synchronized CSI and DA truth with both devices on laptop USB."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from .rtcm_relay import NmeaForwarder, relay, serial_port
from .usb_capture import capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relay-host", required=True)
    parser.add_argument("--relay-port", type=int, default=2101)
    parser.add_argument("--da", required=True)
    parser.add_argument("--csi", required=True)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.seconds < 10:
        parser.error("capture needs at least 10 seconds for PPS acquisition")
    if Path(args.da).resolve() == Path(args.csi).resolve():
        parser.error("specify separate USB devices for DA and CSI")

    args.directory.mkdir()
    ready = Event()
    forward = []

    def on_open(device):
        forward.append(NmeaForwarder(device))
        ready.set()

    with serial_port(args.da, 115200) as da, ThreadPoolExecutor(max_workers=1) as pool:
        rf = pool.submit(capture, args.csi, args.directory / "csi", args.seconds + 4, on_open)
        if not ready.wait(3):
            rf.result()
            raise RuntimeError("CSI logger failed to open")
        with (args.directory / "corrections.rtcm3").open("xb") as rtcm, (
            args.directory / "rover.nmea"
        ).open("xb") as nmea:
            count = relay((args.relay_host, args.relay_port), da, rtcm, nmea, args.seconds, forward[0])
        print(f"Saved {rf.result():,} CRC-valid CSI logger records and {count:,} RTCM frames")
    if not count:
        raise SystemExit("No corrections received. The raw capture is still saved.")


if __name__ == "__main__":
    main()
