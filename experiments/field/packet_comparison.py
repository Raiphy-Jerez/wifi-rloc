"""Refit the matched packet encoders with random or synthetic initialization."""

import argparse
from collections import Counter

import numpy as np
import torch
from model import DATA, Encoder
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from tables import HERE, estimates, read_rows
from torch import nn
from torch.nn import functional as F

# Number of fine-tuning passes and prediction head chosen on the 29 spatial validation fixes.
SETTINGS = {
    "packet_scratch": {31: (12, "readout"), 73: (48, "readout")},
    "packet_pretrained": {31: (48, "direct"), 73: (4, "readout")},
}


def gather(data, index):
    return data["windows"][index], data["site"][index], data["xy"][index]


@torch.no_grad()
def infer(net, data, ix):
    preds, embeddings, signals = [], [], []
    for part in np.array_split(ix, max(1, int(np.ceil(len(ix) / 96)))):
        w, s, _ = gather(data, part)
        pred, _, h, signal = net(w, s)
        preds.extend(pred.numpy())
        embeddings.extend(h.flatten(1).numpy())
        signals.extend(signal.flatten(1).numpy())
    return np.asarray(preds), np.asarray(embeddings), np.asarray(signals)


def train_epoch(model, opt, data, train_ix, rng):
    model.train()
    for idx in np.array_split(
        rng.permutation(train_ix), max(1, int(np.ceil(len(train_ix) / 64)))
    ):
        w, s, t = gather(data, idx)
        xy, ranges, _, _ = model(w, s)
        dist = (s - t[:, None]).square().sum(-1).sqrt()
        loss = F.smooth_l1_loss(xy, t, beta=2.0, reduction="none").mean(
            -1
        ) + 0.35 * F.smooth_l1_loss(ranges, dist, beta=2.0, reduction="none").mean(-1)
        importance = torch.tensor(
            np.where(data["pseudo"][idx], 0.35, 1), dtype=torch.float32
        )
        loss = (loss * importance).sum() / importance.sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 8.0)
        opt.step()


def scaled_dists(features, signal, ntrain):
    blocks = []
    for x in (features, signal):
        lo, hi = np.quantile(x[:ntrain], [0.1, 0.9], axis=0)
        std = np.maximum((hi - lo) / 2.563, 0.07)
        z = np.clip((x - np.median(x[:ntrain], axis=0)) / std, -5, 5) / np.sqrt(
            x.shape[-1]
        )
        blocks.append(cdist(z, z[:ntrain], "sqeuclidean"))
    return 0.6 * blocks[0] + 0.4 * blocks[1]


def dataset(partition):
    rows = read_rows(HERE / "inputs/fingerprint_windows.csv")
    keep = [i for i, r in enumerate(rows) if r["partition"] == partition]
    with np.load(HERE / "inputs/packet_training.npz", allow_pickle=False) as bank:
        windows = bank["features"][bank["window_lookup"][keep]]
        site = bank["layout_xy_m"][keep]
    group = [rows[i] for i in keep]
    return {
        "windows": torch.tensor(windows),
        "site": torch.tensor(site),
        "xy": torch.tensor(
            [[float(r["x_m"]), float(r["y_m"])] for r in group], dtype=torch.float32
        ),
        "pseudo": np.array([bool(r["left_fix_id"]) for r in group]),
        "role": np.array([r["role"] for r in group]),
        "ids": [int(r["fix_id"] or 0) for r in group],
    }


def fit(data, method, seed):
    passes, head = SETTINGS[method][seed]
    torch.manual_seed(seed)
    net = Encoder()
    if method == "packet_pretrained":
        with np.load(DATA / "network_arrays.npz", allow_pickle=False) as archive:
            net.load_state_dict(
                {
                    key: torch.tensor(archive[f"synthetic_{seed}__{key}"])
                    for key in net.state_dict()
                }
            )
    train = np.flatnonzero(data["role"] == "train")
    test = np.flatnonzero(data["role"] == "test")
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.003)
    rng = np.random.default_rng(seed + 8259)
    for _ in range(passes):
        train_epoch(net, opt, data, train, rng)
    pred, emb, signal = infer(net, data, np.r_[train, test])
    if head == "direct":
        return pred[len(train) :]
    y = data["xy"][train].numpy()
    cells = list(map(tuple, np.floor(y / 2)))
    size = Counter(cells)
    penalty = np.sqrt([size[c] for c in cells]) / np.where(
        data["pseudo"][train], 0.35, 1.0
    )
    distance = scaled_dists(emb, signal, len(train))
    kernel = np.exp(-distance / (2 * 1.4**2))
    coef = solve(
        kernel[: len(train)] + np.diag(0.02 * penalty), y - y.mean(0), assume_a="pos"
    )
    return y.mean(0) + kernel[len(train) :] @ coef


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partition", choices=("spatial", "chronological", "both"), default="both"
    )
    opts = parser.parse_args()
    torch.set_num_threads(2)
    for part in (
        ("spatial", "chronological") if opts.partition == "both" else (opts.partition,)
    ):
        data = dataset(part)
        test = np.flatnonzero(data["role"] == "test")
        for method in SETTINGS:
            pred = np.mean([fit(data, method, s) for s in (31, 73)], axis=0)
            ref = estimates(method, "reserved38" if part == "spatial" else "later59")
            target = np.stack([ref[data["ids"][i]] for i in test])
            np.testing.assert_allclose(pred, target, rtol=0, atol=0.001)
            error = np.linalg.norm(pred - data["xy"][test].numpy(), axis=1)
            print(
                f"{part} {method}: {len(test)} fixes, median {np.median(error):.6f} m, max coordinate difference from archived fit {np.abs(pred - target).max():.6f} m",
                flush=True,
            )


if __name__ == "__main__":
    main()
