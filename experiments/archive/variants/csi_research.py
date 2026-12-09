"""Frequency-aligned CSI fingerprints for the frozen field location experiment."""

import csv
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from calibrate_rssi import evaluate

EXPERIMENT = Path.cwd()
SPLIT = EXPERIMENT / "spatial/spatial-split.csv"
OUT = EXPERIMENT / "csi_research"
FRAMES = 16
COLORS = ["blue", "green", "red", "yellow"]
K = np.r_[np.arange(32), np.arange(-32, 0)]
BIN = np.flatnonzero((np.abs(K) <= 26) & (np.abs(K) > 1))
BIN = BIN[np.argsort(K[BIN])]
# Seven Fourier coefficients fit the shape shared by overlapping Wi-Fi channels.
MODES = np.arange(1, 8)


def feature_vector(signal, valid, raw, length, channels):
    """Per-anchor summaries computed using only received frames."""
    medians = []
    statistics = []
    spectral = []
    delay_spread = []
    for anchor in range(len(COLORS)):
        active = valid[:, anchor]
        if not active.any():
            raise ValueError("fingerprint requires observations from each anchor")
        packet_rssi = signal[active, anchor]
        mon = np.median(packet_rssi)
        medians.append(mon)
        raw_anchor = raw[active, anchor, :256].astype(np.float32)
        packet_length = length[active, anchor]
        h = raw_anchor[:, 1::2] + 1j * raw_anchor[:, ::2]
        ht = np.where((packet_length >= 256)[:, None], h[:, 64:128], h[:, :64])
        ll = h[:, :64]
        assert np.all(packet_length >= 128)
        # Avoid the DC guard, band edges, and both invalid-first-word candidates.
        ll = ll[:, BIN]
        ht = ht[:, BIN]
        mag = np.sqrt((abs(ll)**2 + abs(ht)**2) / 2)
        db = 20 * np.log10(np.maximum(mag, 1))
        rel = db - db.mean(axis=1, keepdims=True)
        stats = [
            *(np.quantile(packet_rssi, [.15, .85]) - mon),
            np.median(db.mean(axis=1)),
            np.median(rel.std(axis=1)),
            np.median(np.abs(rel).mean(axis=1)),
            active.mean(),
        ]
        statistics.extend(stats)
        # Fit a smooth wideband log-power profile. Subtracting each packet's
        # feature mean removes AGC, and overlapping subcarriers tie hops together.
        freq = (channels[active, None] - 6) * 5 + .3125 * K[BIN]
        basis = np.cos(np.pi * (freq[..., None] + 35) / 70 * MODES)
        local = basis - basis.mean(axis=1, keepdims=True)
        narrow = local.reshape(-1, len(MODES))
        hop = basis.mean(axis=1)
        hop = hop - hop.mean(axis=0, keepdims=True)
        # Lower per-hop weight accounts for uncertainty in RSSI during hopping.
        gram = narrow.T @ narrow / len(BIN) + .3 * hop.T @ hop
        response = narrow.T @ rel.ravel() / len(BIN) + .3 * hop.T @ (packet_rssi - packet_rssi.mean())
        spectral.extend(solve(gram + .25 * np.eye(len(MODES)), response, assume_a="pos"))

        # Magnitude of complex frequency correlation is invariant to common
        # phase and to constant phase slope within each packet.
        packet_desc = []
        for lag in (1, 4, 10, 20):
            usable = (K[BIN][lag:] - K[BIN][:-lag]) == lag
            a = ht[:, lag:][:, usable]
            b = ht[:, :-lag][:, usable]
            den = np.sqrt((abs(a)**2).sum(1) * (abs(b)**2).sum(1))
            corr = np.abs((a * b.conj()).sum(1)) / np.maximum(den, 1)
            packet_desc.extend(np.quantile(corr, [.2, .5]))
        delay_spread.extend(packet_desc)
    medians = np.asarray(medians)
    return {
        "rssi": np.r_[medians - medians.mean(), .4 * medians.mean()] / 5,
        "envelope": np.asarray(statistics),
        "band": np.asarray(spectral),
        "correlation": np.asarray(delay_spread),
    }


def collect(rows, paths):
    index = {int(row["elapsed_us"]): i for i, row in enumerate(rows)}
    output = [None] * len(rows)
    for path in paths:
        with np.load(path) as archive:
            times = archive["elapsed_us"]
            meta, valid, raw = archive["meta"], archive["mask"], archive["raw"]
            channel, length = archive["channel"], archive["length"]
        for t, epoch in enumerate(times):
            if int(epoch) not in index:
                continue
            take = slice(t - FRAMES + 1, t + 1)
            assert t >= FRAMES - 1 and (np.diff(times[take]) == 25000).all()
            output[index[int(epoch)]] = feature_vector(
                meta[take, :4, 0] * 100, valid[take, :4], raw[take, :4],
                length[take, :4], channel[take])
    assert all(item is not None for item in output)
    return {k: np.stack([v[k] for v in output]) for k in output[0]}


def profile(features, use):
    blocks = {}
    medians = {}
    scales = {}
    for k, values in features.items():
        if k == "rssi":
            medians[k] = np.zeros(values.shape[1])
            scales[k] = np.ones(values.shape[1])
        else:
            lo, hi = np.quantile(values[use], [.1,.9], axis=0)
            medians[k] = np.median(values[use], axis=0)
            floor = {"envelope": .1, "band": .2, "correlation": .003}[k]
            scales[k] = np.maximum((hi - lo) / 2.56, floor)
        blocks[k] = np.clip((values - medians[k]) / scales[k], -8, 8) / np.sqrt(values.shape[1])
    return blocks, medians, scales


def main():
    OUT.mkdir(exist_ok=True)
    with SPLIT.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["role"] != "buffer"]
    paths = json.loads((EXPERIMENT / "spatial/field-splits.json").read_text())["splits"]["all"]
    feats = collect(rows, paths)
    train, val, test = [np.flatnonzero([r["role"] == role for r in rows])
                        for role in ("train","validation","test")]
    assert (len(train), len(val), len(test)) == (278,29,38)
    stamps = np.array([int(r["elapsed_us"]) for r in rows])
    for a, b in ((train,val),(train,test),(val,test)):
        assert abs(stamps[a,None] - stamps[b]).min() >= FRAMES*25000
    def xy(indices):
        return np.array([[float(rows[i][v]) for v in ("x_m","y_m")] for i in indices])
    blocks, medians, scales = profile(feats, train)
    squared = {k: cdist(x, x[train], "sqeuclidean") for k,x in blocks.items()}
    cell = np.array([int(rows[i]["cell_x"]) * 1000 + int(rows[i]["cell_y"]) for i in train])
    _, where, count = np.unique(cell, return_counts=True, return_inverse=True)
    penalty = np.sqrt(count[where])
    truth, reference = xy(train), xy(val)
    trend = truth.mean(axis=0)
    # Small candidate family, fixed before evaluating the test section.
    mixes = [
        ("band", {"band": 1}),
        ("band_corr", {"band": .7, "correlation": .3}),
        ("band_envelope", {"band": .5, "envelope": .5}),
        ("band_corr_envelope", {"band": .35, "correlation": .15, "envelope": .5}),
    ]
    best = None
    for label, mix in mixes:
        csi_distance = sum(squared[k] * w for k,w in mix.items())
        for balance in (.15, .5, 1.):
            distance = squared["rssi"] + balance * csi_distance
            for width in (.8, 1.4, 2.2):
                kernel = np.exp(-distance / (2 * width**2))
                for alpha in (.03, .15, .5):
                    w = solve(kernel[train] + np.diag(alpha * penalty), truth - trend, assume_a="pos")
                    pred = kernel[val] @ w + trend
                    result = evaluate(pred, reference)
                    if best is None or result["selection_score"] < best[0]:
                        details = dict(features=label, weights=mix, balance=balance, width=width, ridge=alpha,
                                       validation=result, split_sha256=sha256(SPLIT.read_bytes()).hexdigest())
                        best = (result["selection_score"], details, kernel, w)
    _, details, kernel, w = best
    (OUT / "selection.json").write_text(json.dumps(details, indent=2))
    predicted = kernel[test] @ w + trend
    scored = dict(details, test=evaluate(predicted, xy(test)))
    (OUT / "metrics.json").write_text(json.dumps(scored, indent=2) + "\n")
    np.savez_compressed(OUT / "predictions.npz", epochs=stamps[test], truth=xy(test), pred=predicted,
                        validation_epochs=stamps[val], validation_pred=kernel[val] @ w + trend)
    np.savez_compressed(OUT / "model.npz", weights=w, trend=trend,
                        **{k+"_train": x[train] for k,x in blocks.items()},
                        **{k+"_median": x for k,x in medians.items()},
                        **{k+"_scale": x for k,x in scales.items()})
    print(json.dumps(scored, indent=2))


if __name__ == "__main__":
    main()
