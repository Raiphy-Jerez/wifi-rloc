"""Export externally acquired, accuracy-qualified NMEA RTK to ENU truth CSV."""

from pathlib import Path
import argparse, json, csv
import numpy as np
from common.protocol.records import GNSS, read_records


def ecef(lat, lon, h):
    lat, lon = np.deg2rad([lat, lon])
    a = 6378137.0
    e2 = 6.69437999014e-3
    n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.array(
        [
            (n + h) * np.cos(lat) * np.cos(lon),
            (n + h) * np.cos(lat) * np.sin(lon),
            (n * (1 - e2) + h) * np.sin(lat),
        ]
    )


def enu(lat, lon, h, origin):
    phi, lam = np.deg2rad(origin[:2])
    sp, cp, sl, cl = np.sin(phi), np.cos(phi), np.sin(lam), np.cos(lam)
    R = np.array([[-sl, cl, 0], [-sp * cl, -sp * sl, cp], [cp * cl, cp * sl, sp]])
    return R @ (ecef(lat, lon, h) - ecef(*origin))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logdir")
    p.add_argument("--site", required=True, help="private survey configuration outside the release tree")
    p.add_argument("--out", required=True)
    p.add_argument("--allow-unqualified-fixed", action="store_true",
                   help="export fixed RTK epochs with missing precision as provisional labels")
    p.add_argument(
        "--gga-geoid-separation",
        type=float,
        required=True,
        help="local ellipsoid minus MSL height in meters, measured/sourced independently",
    )
    a = p.parse_args()
    site = json.loads(Path(a.site).read_text())
    origin = site.get("origin_wgs84")
    if not origin or len(origin) != 3:
        raise ValueError("site needs surveyed WGS84 [lat,lon,ellipsoidal height]")
    rows = {}
    for path in Path(a.logdir).glob("*.bin"):
        for r in read_records(path):
            if r.kind != 4 or not r.flags & 1:
                continue
            v = GNSS.unpack(r.body)
            epoch, lat, lon, h = v[:4]
            vel = v[4:7]
            acc = v[7:10]
            source, fix, truth, role = v[10:]
            if (
                role != 1
                or source not in (1, 2)
                or fix not in (4, 5)
                or not np.isfinite([lat, lon, h, *vel[:2]]).all()
            ):
                continue
            if not np.isfinite(acc[:2]).all() and not (
                a.allow_unqualified_fixed and source == 1 and fix == 4
            ):
                continue
            xyz = enu(lat, lon, h + a.gga_geoid_separation, origin)
            row = dict(
                utc_us=epoch,
                x=xyz[0],
                y=xyz[1],
                z=xyz[2],
                vx=vel[0],
                vy=vel[1],
                source="RTK_FIXED" if source == 1 else "RTK_FLOAT",
                accuracy_x=acc[0],
                accuracy_y=acc[1],
                fix=fix,
                coordinate_frame_id=site["coordinate_frame_id"],
            )
            if epoch not in rows or np.isfinite(acc[:2]).all():
                rows[epoch] = row
    if not rows:
        raise ValueError(
            "no external RTK epochs with matching GGA/GST accuracy; MAX-M10S is not precision truth"
        )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=next(iter(rows.values())).keys())
        w.writeheader()
        w.writerows(rows[t] for t in sorted(rows))


if __name__ == "__main__":
    main()
