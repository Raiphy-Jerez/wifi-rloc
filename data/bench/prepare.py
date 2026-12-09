"""Export instrument-level bench observations into anonymous, independent sessions."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from common.protocol.records import decode_rf, read_records
from common.protocol.rtcm3 import Rtcm3Filter


def csv_table(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def rf_sessions(source, dest):
    # The same lab captures can also appear in equipment backup folders. Pass
    # the live instrument folders rather than digit-for-digit copies or backups.
    captures = sorted(source.glob("*/usb.bin*")) + sorted(source.glob("*/*/usb.bin*"))
    inventory = []
    for i, file in enumerate(captures, start=1):
        records = list(read_records(file, strict=False))
        first = min((r.local_us for r in records), default=0)
        samples, rows = [], []
        misses = 0
        for rec in records:
            if rec.kind != 1:
                continue
            try:
                beacon, meta, iq = decode_rf(rec.body)
            except ValueError:
                misses += 1
                continue
            if len(iq) not in (128, 256, 384):
                raise ValueError("Unexpected receiver layout")
            samples.append(np.pad(iq, (0, 384-len(iq))))
            rows.append((rec.local_us-first, beacon.anchor, beacon.channel,
                         meta["rssi"], meta["noise"], len(iq), meta["first_invalid"],
                         meta["sig_mode"], meta["mcs"], meta["rate"], meta["bandwidth"],
                         meta["rx_state"], meta["packet_length"], beacon.lock, rec.flags & 1))
        if rows:
            columns = ("elapsed_us","anchor_id","channel","rssi_dbm","noise_dbm","csi_bytes",
                       "first_word_invalid","phy_mode","mcs","rate","bandwidth","rx_state",
                       "packet_length","anchor_clock_lock","receiver_clock_lock")
            fields = {k: np.array(v, dtype=np.int64 if k=="elapsed_us" else np.int16)
                      for k,v in zip(columns,zip(*rows))}
            np.savez_compressed(dest/f"rf_{i:02}.npz", **fields, csi_qi=np.stack(samples))
        inventory.append((i,len(records),len(rows),misses))
    csv_table(dest/"rf_sessions.csv", ("session","crc_valid_records","rf_exported","rf_decode_rejected"), inventory)


def gnss_health(source, dest):
    # Only diagnostic fields leave the GGA sentence. Never carry a raw sentence,
    # position, absolute altitude, UTC field or message payload through to disk.
    rows = []
    for i, file in enumerate(sorted(source.rglob("*.nmea")), 1):
        number = 0
        for line in file.read_bytes().splitlines():
            core, _, checksum=line.partition(b"*")
            if len(checksum)!=2 or core[:1]!=b"$":
                continue
            check=0
            for c in core[1:]:
                check ^= c
            try:
                if check!=int(checksum,16):
                    continue
                cols=core.split(b",")
                if not cols[0].endswith(b"GGA"):
                    continue
                quality=int(cols[6] or 0)
                satellites=int(cols[7] or 0)
                hdop=float(cols[8]) if cols[8] else ""
                if not (0<=quality<=9 and 0<=satellites<=128 and (hdop=="" or 0<=hdop<=999)):
                    continue
            except (IndexError,ValueError):
                continue
            number+=1
            rows.append((i,number,quality,satellites,hdop))
    csv_table(dest/"gnss_quality.csv",("session","sample","quality","satellites","hdop"),rows)


def correction_health(source, dest):
    rows=[]
    for i, file in enumerate(sorted(source.rglob("*.rtcm3")),1):
        reader=Rtcm3Filter()
        body=reader.feed(file.read_bytes())
        types=Counter()
        j=0
        while j<len(body):
            length=((body[j+1]&3)<<8)+body[j+2]
            if length>=2:
                types[(body[j+3]<<4)+(body[j+4]>>4)]+=1
            j+=length+6
        for kind,count in sorted(types.items()):
            rows.append((i,kind,count))
    csv_table(dest/"corrections.csv",("session","rtcm_message_type","valid_frames"),rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("instrument_folders", type=Path)
    cli.add_argument("output", type=Path)
    args=cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    rf_sessions(args.instrument_folders,args.output)
    gnss_health(args.instrument_folders,args.output)
    correction_health(args.instrument_folders,args.output)
