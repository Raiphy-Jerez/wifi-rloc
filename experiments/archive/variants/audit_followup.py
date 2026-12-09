"""Measure training-only RSSI repeatability across separated visits."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

SPATIAL = Path.cwd() / "spatial"


def repeatability(training):
    times, medians, xy = [], [], []
    for path in sorted(SPATIAL.glob("field-blocks/*/episode.npz")):
        with np.load(path) as f:
            epochs, mask, rssi = f["elapsed_us"], f["mask"][:, :4], f["meta"][:, :4, 0] * 100
        for i, epoch in enumerate(epochs):
            if epoch not in training:
                continue
            history = slice(i - 15, i + 1)
            assert i >= 15 and np.all(np.diff(epochs[history]) == 25000)
            values = np.nanmedian(np.where(mask[history], rssi[history], np.nan), axis=0)
            medians.append(values - values.mean())
            times.append(epoch)
            xy.append(training[epoch])
    times = np.asarray(times)
    candidates = np.abs(times - times[:, None]) > 10_000_000
    d_rf = cdist(medians, medians) / np.sqrt(4)
    distance = cdist(xy, xy)
    close_pair = np.triu(candidates & (distance < 1))
    rf_neighbor = np.argmin(np.where(candidates, d_rf, np.inf), axis=1)
    assert candidates[np.arange(len(times)), rf_neighbor].all()
    return dict(training_windows=len(times), min_temporal_separation_s=10,
                count_location_pairs_under_1m=int(close_pair.sum()),
                median_rssi_rms_difference_db_for_close_locations=float(np.median(d_rf[close_pair])),
                median_rssi_rms_difference_db_of_closest_RF_match=float(np.median(d_rf[np.arange(len(times)),rf_neighbor])),
                median_spatial_distance_of_closest_RF_match_m=float(np.median(distance[np.arange(len(times)),rf_neighbor])),
                p90_spatial_distance_of_closest_RF_match_m=float(np.quantile(distance[np.arange(len(times)),rf_neighbor],.9)))



def main():
    with (SPATIAL / "spatial-split.csv").open() as stream:
        training = {int(row["elapsed_us"]): np.array([float(row["x_m"]), float(row["y_m"])])
                    for row in csv.DictReader(stream) if row["role"] == "train"}
    print(json.dumps(repeatability(training), indent=2))


if __name__ == "__main__":
    main()
