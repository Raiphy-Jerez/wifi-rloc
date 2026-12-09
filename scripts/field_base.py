"""Read the LC29H-BS configuration or start a fresh survey at the deployed tripod."""

import argparse
from time import monotonic

from common.protocol.rtcm_relay import serial_port


def checksum(body):
    result = 0
    for byte in body:
        result ^= byte
    return f"{result:02X}".encode()


def request(device, command):
    prefix = command.split(b",", 1)[0]
    device.write(b"$" + command + b"*" + checksum(command) + b"\r\n")
    pending = bytearray()
    end = monotonic() + 3
    while monotonic() < end:
        for byte in device.read(512):
            if byte == ord("$"):
                pending[:] = b"$"
            elif byte == ord("\n"):
                body, _, check = pending.rstrip(b"\r").partition(b"*")
                pending.clear()
                if body.startswith(b"$" + prefix + b",") and checksum(body[1:]) == check.upper():
                    return body[1:].split(b",")
            elif pending and len(pending) < 256:
                pending.append(byte)
    raise TimeoutError(f"No valid {prefix.decode()} response from base. Check USB and jumper A.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--start-survey", action="store_true",
                        help="replace the saved base reference, with the antenna at the field site")
    args = parser.parse_args()
    try:
        with serial_port(args.port, 115200) as device:
            ident = request(device, b"PQTMVERNO")
            if not ident[1].startswith(b"LC29HBS"):
                raise ValueError("Expected an LC29H-BS receiver")
            settings = request(device, b"PQTMCFGSVIN,R")
            if settings[1] != b"OK":
                raise ValueError("Base rejected the survey settings readback")
            print("Receiver accepted the survey configuration query.")
            if args.start_survey:
                for command in (b"PQTMCFGSVIN,W,1,300,15,0,0,0", b"PQTMSAVEPAR"):
                    if request(device, command)[1] != b"OK":
                        raise ValueError(f"Base rejected {command.decode()}")
                print("Saved survey-in mode. Power off, return the BS jumper to B, and restart at the tripod.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
