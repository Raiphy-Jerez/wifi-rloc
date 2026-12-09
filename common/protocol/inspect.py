"""Inspect raw collection health without substituting for physical timing tests."""

from pathlib import Path
import argparse, json, collections
import numpy as np
from .records import read_records, decode_rf, decode_park_xy, EVENT, PREDICTION, CLOCK


def inspect(directory, recover=False, channels=tuple(range(1, 12))):
    counts = collections.Counter()
    channel_counts = collections.Counter()
    anchors = collections.Counter()
    lengths = collections.Counter()
    mcs = collections.Counter()
    identifiers = set()
    duplicates = 0
    events = []
    rx_delta = []
    clock = []
    prediction_cost = []
    valid_predictions = 0
    latest_park_xy = None
    park_costs = []
    for path in sorted(Path(directory).glob("*.bin")):
        for r in read_records(path, strict=not recover):
            counts[r.kind] += 1
            if r.kind == 1:
                b, m, qi = decode_rf(r.body, channels)
                channel_counts[b.channel] += 1
                anchors[b.anchor] += 1
                lengths[m["csi_length"]] += 1
                mcs[(m["sig_mode"], m["mcs"])] += 1
                key = (b.anchor, b.frame, b.sequence)
                if key in identifiers:
                    duplicates += 1
                identifiers.add(key)
                if r.flags & 1:
                    rx_delta.append(r.utc_us - b.scheduled_us)
            elif r.kind == 5:
                events.append(EVENT.unpack(r.body))
            elif r.kind == 6:
                c = CLOCK.unpack(r.body)
                if c[1]:
                    clock.append(c)
            elif r.kind == 7:
                p = PREDICTION.unpack(r.body)
                prediction_cost.append(p[-2])
                valid_predictions += p[-1]
            elif r.kind == 10:
                latest_park_xy = decode_park_xy(r.body)
                park_costs.append(latest_park_xy["inference_us"])

    def summary(v):
        return (
            dict(
                p50=float(np.percentile(v, 50)),
                p95=float(np.percentile(v, 95)),
                p99=float(np.percentile(v, 99)),
                max=float(np.max(v)),
            )
            if len(v)
            else None
        )

    return dict(
        mode="explicit_recovery" if recover else "strict",
        records=dict(counts),
        rf_by_channel=dict(channel_counts),
        rf_by_anchor=dict(anchors),
        csi_lengths=dict(lengths),
        phy_mode_mcs={str(k): v for k, v in mcs.items()},
        duplicate_packet_identifiers=duplicates,
        last_health=dict(
            zip(
                [
                    "code",
                    "rf_drop",
                    "imu_drop",
                    "join_miss",
                    "sd_errors",
                    "tx_errors",
                    "free_heap",
                    "min_heap",
                    "pps_drop",
                    "inference_missed",
                ],
                events[-1],
            )
        )
        if events
        else None,
        pps_associations=len(clock),
        callback_minus_scheduled_us=summary(rx_delta),
        note="Callback latency includes software/TX jitter; not TDoA or propagation delay.",
        temporal_inference_cost_us=summary(prediction_cost),
        valid_predictions=valid_predictions,
        **(dict(park_xy_last=latest_park_xy, park_feature_and_inference_us=summary(park_costs))
           if park_costs else {}),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("--recover", action="store_true")
    p.add_argument("--site", default="config/site_config.json")
    a = p.parse_args()
    channels = tuple(json.loads(Path(a.site).read_text())["channels"])
    print(json.dumps(inspect(a.directory, a.recover, channels), indent=2))


if __name__ == "__main__":
    main()
