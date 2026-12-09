"""Run continuous CPS field logging with live health and elapsed-time segment markers."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import curses
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import termios
from threading import Event, Lock
from time import monotonic, time_ns

from common.protocol.records import EVENT, RF_META, BEACON, decode_park_xy
from common.protocol.rtcm_relay import NmeaForwarder, relay, serial_port
from common.protocol.usb_capture import capture
from scripts.field_base import checksum

COLORS = ("BLUE", "GREEN", "RED", "YELLOW")
SECTIONS = {
    **{str(i + 1): f"survey_{color.lower()}" for i, color in enumerate(COLORS)},
    "c": "center_hold", "t": "train_walk", "v": "validation_walk",
    "e": "test_walk", "p": "pause",
}
FIX = {0: "NO FIX", 1: "STANDALONE", 2: "DGPS", 4: "RTK FIXED", 5: "RTK FLOAT"}


class FieldState:
    def __init__(self):
        self.started = monotonic()
        self.lock = Lock()
        self.rf = [Counter() for _ in COLORS]
        self.last_rf = [None] * 4
        self.recent_rf = [None] * 4
        self.last_event = None
        self.field_xy = None
        self.health = None
        self.corrections = (0, None, None, False)
        self.survey = None
        self.base_tail = b""
        self.segment = 0
        self.usb_retry = None

    def record(self, kind, local, utc, flags, body):
        with self.lock:
            if kind == 5:
                self.health = EVENT.unpack(body)
                self.last_event = (monotonic(), local, utc, bool(flags & 1))
            elif kind == 10 and flags & 1:
                self.field_xy = (monotonic(), decode_park_xy(body))
            elif kind == 1 and flags & 1:
                beacon = BEACON.unpack_from(body)
                anchor, frame, channel, locked = beacon[2], beacon[6], beacon[7], beacon[9]
                if anchor >= len(COLORS) or not locked or utc // 25000 != frame:
                    return
                meta = RF_META.unpack_from(body, BEACON.size)
                if channel != meta[4] or channel != frame % 11 + 1:
                    return
                self.rf[anchor][channel] += 1
                self.last_rf[anchor] = (monotonic(), channel, meta[2])
                bucket = int(monotonic())
                previous = self.recent_rf[anchor]
                if previous and previous[0] == bucket:
                    self.recent_rf[anchor] = (bucket, previous[1] + 1, previous[2])
                else:
                    count = previous[1] if previous and previous[0] == bucket - 1 else 0
                    self.recent_rf[anchor] = (bucket, 1, count)

    def relay_update(self, frames, last_rtcm, gga, connected):
        with self.lock:
            self.corrections = (frames, last_rtcm, gga, connected)

    def relay_data(self, data):
        self.base_tail += data
        lines = self.base_tail.split(b"\n")
        self.base_tail = lines.pop()[-256:]
        for line in lines:
            match = re.search(rb"\$(PQTMSVINSTATUS,1,([^,*]+),([012]),[^*]+)\*([0-9a-fA-F]{2})\r?$", line)
            if match and checksum(match[1]) == match[4].upper():
                with self.lock:
                    self.survey = (int(match[3]), monotonic())

    def marker(self, section):
        now = monotonic()
        with self.lock:
            event = self.last_event
            gga = self.corrections[2]
        fresh = event and now - event[0] < 3
        return {
            "section": section,
            "elapsed_s": now - self.started,
            "host_utc_us": time_ns() // 1000,
            "rover_utc_us_estimate": event[2] + round((now - event[0]) * 1e6)
            if fresh and event[3] else None,
            "rover_local_us_estimate": event[1] + round((now - event[0]) * 1e6) if fresh else None,
            "gga_quality": gga[1][0] if gga and now - gga[0] < 3 else None,
        }


def age(now, received):
    return "none" if received is None else f"{now - received:.1f}s"


def capture_segments(port, directory, duration, state, stop, open_rover, close_rover):
    deadline = monotonic() + duration
    segment = 0
    total = 0
    while not stop.is_set() and monotonic() < deadline:
        segment += 1
        name = "csi" if segment == 1 else f"csi-{segment:03}"
        with state.lock:
            state.segment = segment
            state.usb_retry = None
            state.last_event = None
        try:
            total += capture(port, directory / name, deadline - monotonic(),
                             open_rover, state.record, stop, close_rover, restart=segment > 1)
        except (OSError, ValueError, struct.error, termios.error) as error:
            with state.lock:
                state.usb_retry = str(error)
            with (directory / "capture-errors.jsonl").open("a") as errors:
                errors.write(json.dumps(dict(segment=name, elapsed_s=monotonic() - state.started,
                                             error=str(error))) + "\n")
            stop.wait(0.8)
            continue
        break
    return total, segment


def dashboard(screen, stop, state, directory, markers, rf, corrections):
    screen.timeout(200)
    start = monotonic()
    section = "setup"

    def mark(name):
        markers.write(json.dumps(state.marker(name)) + "\n")
        markers.flush()

    mark(section)
    try:
        while not stop.is_set() and not rf.done() and not corrections.done():
            now = monotonic()
            with state.lock:
                event = state.last_event
                health = state.health
                field_xy = state.field_xy
                count, last_rtcm, gga, connected = state.corrections
                survey = state.survey
                segment, retry = state.segment, state.usb_retry
                anchors = [(sum(c.values()), sorted(c), r, n)
                           for c, r, n in zip(state.rf, state.last_rf, state.recent_rf)]
            locked = event and now - event[0] < 3 and event[3]
            survey_text = ("waiting for status" if not survey or now - survey[1] > 5 else
                           ("INVALID", "SURVEYING", "VALID")[survey[0]])
            quality, correction_age, _ = gga[1] if gga and now - gga[0] < 3 else (None, "", "")
            fix = FIX.get(quality, "WAITING" if quality is None else f"quality {quality}")
            rows = [
                (f"CPS FIELD  |  RECORDING  |  {int(now - start)}s  |  {section.upper()}", curses.A_BOLD),
                (str(directory), 0),
                ("", 0),
                (f"ROVER PPS {'LOCKED' if locked else 'WAITING'}  |  DA {fix}  |  corr age {correction_age or '-'}s", curses.A_BOLD),
                (f"ORANGE BASE {survey_text}  |  relay {'CONNECTED' if connected else 'WAITING'}"
                 f"  |  RTCM {count:,}  |  last {age(now, last_rtcm)}", 0),
                (f"CSI segment {segment} · retrying USB: {retry}" if retry else f"CSI segment {segment}", 0),
            ]
            if field_xy:
                received, point = field_xy
                rows.append((f"PURPLE Wi-Fi XY  {point['site_x_m']:.2f}, {point['site_y_m']:.2f} m"
                             f"  |  frame {point['coordinate_frame_id']}  |  last {age(now, received)}", 0))
            for name, (total, channels, last, rate) in zip(COLORS, anchors):
                hz = (rate[2] if rate[0] == int(now) else rate[1]) if rate and int(now) - rate[0] <= 1 else 0
                channel_list = ",".join(map(str, channels)) or "-"
                detail = f"last CH{last[1]:02} {last[2]} dBm {age(now, last[0])} ago" if last else "no synced CSI"
                rows.append((f"{name:7} {hz:2}/s  {total:7,} total   channels {channel_list:23}  {detail}", 0))
            if health:
                rows.append((f"Drops  RF {health[1]}  PPS {health[8]}  USB errors {health[5]}  |  disk free {shutil.disk_usage(directory).free / 2**30:.1f} GB", 0))
            rows.extend([
                ("", 0),
                ("MARK  1 Blue  2 Green  3 Red  4 Yellow   C center   P pause", curses.A_BOLD),
                ("      T train walk   V validation walk   E test walk   Q save and quit", curses.A_BOLD),
            ])
            height, width = screen.getmaxyx()
            for row, (line, style) in enumerate(rows[:height]):
                screen.move(row, 0)
                screen.clrtoeol()
                screen.addnstr(row, 0, line, width - 1, style)
            screen.refresh()
            key = screen.getch()
            if 0 <= key <= 255:
                choice = chr(key).lower()
                if choice == "q":
                    break
                if choice in SECTIONS:
                    section = SECTIONS[choice]
                    mark(section)
    finally:
        mark("end")
        stop.set()


def run(args):
    if not all(port.exists() for port in (args.da, args.csi)):
        raise OSError(f"Connect rover USB and DA USB. Expected {args.csi} and {args.da}")
    if args.join:
        subprocess.run(["nmcli", "--wait", "20", "connection", "up", args.join], check=True)
    args.directory.mkdir(parents=True)
    state = FieldState()
    stop = Event()
    stop_rf = Event()
    forward_lock = Lock()
    forward = None

    def open_rover(device):
        nonlocal forward
        with forward_lock:
            forward = NmeaForwarder(device)

    def close_rover():
        nonlocal forward
        with forward_lock:
            forward = None

    def forward_nmea(raw):
        nonlocal forward
        with forward_lock:
            if forward is not None:
                try:
                    forward(raw)
                except OSError:
                    # The CSI reader detects this transport failure and reconnects.
                    forward = None

    with serial_port(str(args.da), 115200) as da, ThreadPoolExecutor(max_workers=2) as pool, (
        args.directory / "corrections.rtcm3"
    ).open("xb") as valid, (args.directory / "base.raw").open("xb") as base, (
        args.directory / "rover.nmea"
    ).open("xb") as nmea, (args.directory / "markers.jsonl").open("x") as markers:
        rf = pool.submit(capture_segments, args.csi, args.directory, args.seconds + 4,
                         state, stop_rf, open_rover, close_rover)

        def record_source(data):
            base.write(data)
            state.relay_data(data)

        corrections = pool.submit(relay, (args.relay_host, args.relay_port), da, valid, nmea,
                                  args.seconds, forward_nmea, stop=stop,
                                  on_update=state.relay_update, on_source=record_source)
        try:
            curses.wrapper(dashboard, stop, state, args.directory, markers, rf, corrections)
        finally:
            stop.set()
            try:
                frames = corrections.result()
            finally:
                stop_rf.set()
        count, segments = rf.result()
    print(f"Saved {segments} CSI segment(s) and {frames:,} RTCM frames in {args.directory}")
    print(f"{count:,} CRC-valid records in closed segments. Any interrupted segments end in .partial.")
    print(f"Review with python -m scripts.field_status {args.directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--da", required=True, type=Path)
    parser.add_argument("--csi", required=True, type=Path)
    parser.add_argument("--seconds", default=7200, type=int, help="upper limit. Press Q to stop early")
    parser.add_argument("--join", metavar="PROFILE", help="activate this local network profile first")
    parser.add_argument("--relay-host", required=True)
    parser.add_argument("--relay-port", default=2101, type=int)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.seconds < 10:
        parser.error("allow at least 10 seconds")
    if args.da.resolve() == args.csi.resolve():
        parser.error("DA and CSI must use separate USB devices")
    try:
        run(args)
    except KeyboardInterrupt:
        print(f"Capture stopped. Logs are in {args.directory}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\nCapture files, if any, are in {args.directory}\n")


if __name__ == "__main__":
    main()
