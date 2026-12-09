"""Monitor CPS anchor health over Linux USB serial using an explicit USB-ID map."""

import argparse
import json
import os
import re
import select
import time
from datetime import UTC, datetime
from pathlib import Path

import serial

BY_ID = Path("/dev/serial/by-id")
ESP_USB = "usb-Espressif_USB_JTAG_serial_debug_unit_"
USB_ID = re.compile(r"(?:[0-9A-F]{2}:){5}[0-9A-F]{2}")
HEALTH = re.compile(r"([a-z_]+)=(-?\d+)")


def list_ports():
    return {
        path.name.removeprefix(ESP_USB).removesuffix("-if00").upper(): path
        for path in BY_ID.glob(f"{ESP_USB}*-if00")
    }


def read_mapping(path):
    mapping = json.loads(path.read_text())
    if set(mapping) != {"A0", "A1", "A2", "A3"}:
        raise ValueError("map must contain A0, A1, A2 and A3")
    mapped = [value for value in mapping.values() if value is not None]
    if any(
        not isinstance(value, str) or not USB_ID.fullmatch(value) for value in mapped
    ):
        raise ValueError("map values must be uppercase USB serials or null")
    if len(set(mapped)) != len(mapped):
        raise ValueError("USB serials must be unique")
    return mapping


def receive(connection, state, raw):
    chunk = os.read(connection.fileno(), 4096)
    if not chunk:
        raise OSError("USB serial disconnected")
    raw.write(chunk)
    buffer = state.get("pending", b"") + chunk
    lines = buffer.split(b"\n")
    state["pending"] = lines.pop()[-4096:]
    for line in lines:
        text = line.decode(errors="replace")
        fields = {key: int(value) for key, value in HEALTH.findall(text)}
        if (
            text.startswith("CPS lock=")
            and {"lock", "utc", "frame", "ch", "tx_errors"} <= fields.keys()
        ):
            state["clock"] = fields
            state["received"] = time.monotonic()
        elif text.startswith("CPS GNSS "):
            state["gnss"] = fields


def status(states, mapping, ports):
    output = {}
    now = time.monotonic()
    for anchor, usb_id in mapping.items():
        state = states.get(anchor, {})
        clock = state.get("clock", {})
        recent = now - state.get("received", 0) < 3
        if recent:
            label = "locked" if clock["lock"] else "acquiring"
        else:
            label = (
                state.get("error", "waiting for status")
                if usb_id in ports
                else "disconnected"
            )
            if usb_id is None:
                label = "USB ID unassigned"
        output[anchor] = {
            "status": label,
            "usb_id": usb_id,
            **(clock if recent else {}),
            **(state.get("gnss", {}) if recent else {}),
        }
    return {
        "updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "anchors": output,
        "unassigned_usb": sorted(set(ports) - set(mapping.values())),
    }


def monitor(map_path, directory, status_path):
    directory.mkdir(parents=True, exist_ok=False)
    connections = {}
    raw = {}
    states = {}
    last_report = 0
    try:
        while True:
            mapping = read_mapping(map_path)
            ports = list_ports()
            for anchor, usb_id in mapping.items():
                old = connections.get(anchor)
                if old is not None and (
                    usb_id not in ports or old.port != str(ports[usb_id])
                ):
                    old.close()
                    del connections[anchor]
                    states.pop(anchor, None)
                if anchor in connections or usb_id not in ports:
                    continue
                try:
                    connections[anchor] = serial.Serial(
                        str(ports[usb_id]), 115200, timeout=0, exclusive=True
                    )
                    states[anchor] = {}
                    key = (anchor, usb_id)
                    if key not in raw:
                        raw[key] = (
                            directory / f"{anchor}_{usb_id.replace(':', '')}.log"
                        ).open("ab", buffering=0)
                except serial.SerialException as error:
                    states[anchor] = {"error": str(error)}

            readable, _, _ = select.select(list(connections.values()), [], [], 0.5)
            for anchor, connection in list(connections.items()):
                if connection in readable:
                    try:
                        receive(
                            connection, states[anchor], raw[(anchor, mapping[anchor])]
                        )
                    except OSError:
                        connection.close()
                        del connections[anchor]
                        states.pop(anchor, None)
            if time.monotonic() - last_report >= 1:
                snapshot = status(states, mapping, ports)
                temp = status_path.with_suffix(".tmp")
                temp.write_text(json.dumps(snapshot, indent=2) + "\n")
                temp.replace(status_path)
                labels = " ".join(
                    f"{anchor}={row['status']}"
                    for anchor, row in snapshot["anchors"].items()
                )
                print(f"{snapshot['updated_utc']} {labels}", flush=True)
                last_report = time.monotonic()
    finally:
        for connection in connections.values():
            connection.close()
        for stream in raw.values():
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--status", required=True, type=Path)
    args = parser.parse_args()
    try:
        monitor(args.map, args.log_dir, args.status)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
