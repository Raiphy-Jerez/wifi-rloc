"""Frozen spatial reference ensemble and scheduled-beacon likelihood, in local meters."""

from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from torch import nn
from torch.nn import functional as F

HISTORY = 40
K = np.r_[np.arange(-26, 0), np.arange(2, 27)]
REGIONS = (1.0, 3.5, 6.0, 8.5, 11.0)
HOP_PENALTY = 1.15
BANDS = ((1, 4), (5, 7), (8, 11))
DATA = Path(__file__).resolve().parent / "model"


def packet_features(raw, signal, mask, channel):
    h = raw[..., 1::2].astype(np.float32) + 1j * raw[..., ::2].astype(np.float32)
    l = h[..., K % 64]
    h = h[..., 64 + K % 64]
    mag = 20 * np.log10(np.maximum(abs(h), 1))
    mag_l = 20 * np.log10(np.maximum(abs(l), 1))
    rel = (mag - mag.mean(-1, keepdims=True)) / 5
    base = [
        (signal + 60) / 10,
        np.broadcast_to(((channel - 6) / 5)[:, None], signal.shape),
        (mag.mean(-1) - 25) / 8,
        (mag_l.mean(-1) - 25) / 8,
        mag.std(-1) / 4,
        mag_l.std(-1) / 4,
    ]
    for part in np.array_split(np.arange(len(K)), 8):
        base.append(rel[..., part].mean(-1))
    for lag in (2, 6, 12, 20):
        i = np.flatnonzero(np.isin(K + lag, K))
        a, b = h[..., i], h[..., np.searchsorted(K, K[i] + lag)]
        power = np.maximum((abs(a) ** 2).sum(-1) * (abs(b) ** 2).sum(-1), 1.0)
        corr = np.abs((a * b.conj()).sum(-1)) / np.sqrt(power)
        base.append(np.log(np.maximum(1 - corr * corr, 0.002)) / 3)
    vec = np.stack(base, -1).astype(np.float32)
    vec = np.where(mask[..., None], vec, 0)
    return np.concatenate([vec, mask[..., None]], axis=-1).astype(np.float32), mask


def compact(raw, dbm):
    h = raw[..., 1:256:2].astype(np.float32) + 1j * raw[..., :256:2].astype(np.float32)
    h = h[..., 64 + K % 64]
    mag = abs(h)
    unit = h / np.maximum(mag, 1)
    step = (h[..., 1:] * h[..., :-1].conj())[..., np.diff(K) == 1].sum(-1)
    slope = np.angle(step)
    p = int(np.where(K == 8)[0][0])
    z = unit * unit[..., p, None].conj() * np.exp(-1j * slope[..., None] * (K - 8))
    rel = np.log(np.maximum(mag, 1))
    rel -= rel.mean(axis=-1, keepdims=True)
    shape = [dbm, 20 * np.log10(np.maximum(mag.mean(-1), 1.0))]
    for ix in np.array_split(np.arange(len(K)), 4):
        shape.extend(
            [rel[..., ix].mean(-1), z[..., ix].mean(-1).real, z[..., ix].mean(-1).imag]
        )
    return np.stack(shape, -1)


def embed(row, center, scale, directions, quant):
    result = []
    for measured, channel in row:
        assert len(measured)
        rf = np.clip((measured - center) / scale, -5, 5)
        rf[:, 0] *= 2
        z = np.c_[rf, (channel - 6) * HOP_PENALTY] @ directions
        ix = np.argsort(z, axis=0)
        value = np.take_along_axis(z, ix, axis=0)
        # Channel-specific packet masses taper across adjacent hops. Each projection
        # retains the empirical distribution. Quantile matching approximates scalar OT.
        for region in REGIONS:
            mass = np.exp(-0.5 * ((channel - region) / 1.65) ** 2)
            sortw = mass[ix]
            cumulative = (np.cumsum(sortw, axis=0) - 0.5 * sortw) / (mass.sum() + 1e-20)
            result.extend(
                [
                    np.interp(quant, cumulative[:, j], value[:, j])
                    for j in range(value.shape[1])
                ]
            )
    return np.array(result, dtype=np.float32).ravel()


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.packet = nn.Sequential(
            nn.Linear(18, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU()
        )
        self.anchor = nn.Sequential(
            nn.Linear(36, 32), nn.SiLU(), nn.Linear(32, 16), nn.LayerNorm(16), nn.SiLU()
        )
        self.range = nn.Linear(16, 1)
        self.fuse = nn.Sequential(
            nn.Linear(4 * 18, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU()
        )
        self.xy = nn.Linear(24, 2)

    def forward(self, window, site):
        mask = window[..., -1:]
        count = mask.sum(1).clamp_min(1)
        z = self.packet(window[..., :-1])
        avg = (z * mask).sum(1) / count
        std = ((z.square() * mask).sum(1) / count - avg.square()).clamp_min(1e-6).sqrt()
        rssi = window[..., 0:1]
        level = (rssi * mask).sum(1) / count
        spread = (
            ((rssi.square() * mask).sum(1) / count - level.square())
            .clamp_min(1e-6)
            .sqrt()
        )
        high = rssi.masked_fill(mask == 0, -20).amax(1)
        h = self.anchor(torch.cat([avg, std, level, high, spread, count / HISTORY], -1))
        center = site.mean(1, keepdim=True)
        xy = self.fuse(torch.cat([h, (site - center) / 10], -1).flatten(1))
        return (
            self.xy(xy) * 10 + center[:, 0],
            F.softplus(self.range(h)[..., 0]) * 10,
            h,
            torch.cat([level, high, spread], -1),
        )


class Compare(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.single = nn.Sequential(
            nn.Linear(n, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 32)
        )
        self.joint = nn.Sequential(
            nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 6)
        )

    def compare(self, a, b):
        def side(d):
            return self.joint(torch.cat((d, (a + b) / 2, abs(d)), dim=-1))

        l = side(a - b)
        r = side(b - a)
        delta = 0.5 * (l[..., :4] - r[..., :4])
        sigma = 0.4 + 4.5 * torch.sigmoid(0.5 * (l[..., 4:] + r[..., 4:]))
        return delta[..., :2], 10 * delta[..., 2:], sigma


def batch(net, readout, windows, site):
    with torch.no_grad():
        w = torch.from_numpy(np.stack(windows))
        xy, _, h, sig = net(
            w, torch.from_numpy(np.broadcast_to(site, (len(w), 4, 2)).copy())
        )
    if readout is None:
        return xy.numpy()
    parts = []
    for k, x, weight in (
        ("embedding", h.flatten(1).numpy(), 0.6),
        ("signal", sig.flatten(1).numpy(), 0.4),
    ):
        z = (x - readout[k + "_center"]) / readout[k + "_scale"]
        parts.append(np.clip(z, -5, 5) * np.sqrt(weight / x.shape[-1]))
    template = np.concatenate(parts, axis=1)
    kernel = np.exp(-cdist(template, readout["template"], "sqeuclidean") / (2 * 1.4**2))
    return kernel @ readout["coef"] + readout["trend"]


def counts(power, ch):
    seen = np.isfinite(power)
    eligible = (seen.sum(1, keepdims=True) - seen) > 0
    total = []
    hits = []
    level = []
    for a in range(4):
        center = np.median(power[seen[:, a], a])
        for low, high in BANDS:
            ok = eligible[:, a] & (ch >= low) & (ch <= high)
            hit = seen[:, a] & ok
            n = int(ok.sum())
            k = int(hit.sum())
            total.append(n)
            hits.append(k)
            level.append(
                (float(np.sum(power[hit, a], dtype=np.float32)) + 2 * float(center))
                / (k + 2)
            )
    return np.array(total), np.array(hits), np.array(level)


class Model:
    def __init__(self):
        with np.load(DATA / "reference_arrays.npz", allow_pickle=False) as a:
            self.lib = dict(a)
        with np.load(DATA / "network_arrays.npz", allow_pickle=False) as a:
            weights = {}
            for key in a.files:
                group, layer = key.split("__")
                weights.setdefault(group, {})[layer] = torch.from_numpy(a[key])
        self.encoder = []
        self.domain = []
        self.heads = []
        for seed in (31, 73):
            net = Encoder().eval()
            net.load_state_dict(weights[f"synthetic_{seed}"])
            self.encoder.append(net)
            net = Encoder().eval()
            net.load_state_dict(weights[f"domain_{seed}"])
            prefix = f"readout_{seed}_"
            store = {
                k[len(prefix) :]: v for k, v in self.lib.items() if k.startswith(prefix)
            }
            self.domain.append((net, store or None))
        for kind in ("baseline", "continued"):
            for seed in (128, 613):
                net = Compare(len(self.lib["center"])).eval()
                net.load_state_dict(weights[f"{kind}_{seed}"])
                with torch.no_grad():
                    refs = net.single(torch.from_numpy(self.lib["normalized_support"]))
                self.heads.append((kind, net, refs))
        xy = self.lib["xy"]
        self.grid = []
        for k in range(2):
            loc = np.arange(xy[:, k].min() - 8, xy[:, k].max() + 8, 0.05)
            delta = loc[:, None] - xy[:, k]
            self.grid.append((loc, delta, np.clip(expit(delta), 1e-7, 1 - 1e-7)))

    def transport(self, src):
        l = self.lib
        return embed(
            src, l["ot_center"], l["ot_scale"], l["ot_directions"], l["ot_quantiles"]
        )

    @torch.no_grad()
    def predict(self, windows, transports):
        l = self.lib
        w = torch.from_numpy(np.stack(windows))
        s = torch.from_numpy(np.broadcast_to(l["site"], (len(w), 4, 2)).copy())
        feature = []
        for net in self.encoder:
            p, _, h, signal = net(w, s)
            feature.extend((p.numpy(), h.flatten(1).numpy()))
        query = np.concatenate(feature + [signal.flatten(1).numpy()], axis=-1)
        query = torch.from_numpy(
            np.clip((query - l["center"]) / l["scale"], -5, 5).astype("f")
        )
        base = l["cell_weight"]
        distance = (
            cdist(transports, l["ot_support"], "sqeuclidean") / l["ot_support"].shape[1]
        )
        adjustment = np.exp(-distance / (l["ot_train_bandwidth"] * 0.55**2)) * base
        adjustment /= adjustment.sum(1, keepdims=True)
        local = 0.65 * adjustment + (1 - 0.65) * base
        original = []
        transported = []
        continued = []
        for kind, head, refs in self.heads:
            q = head.single(query)
            nref = len(refs)
            shape = (len(q), nref, -1)
            logits, off, sd = head.compare(
                q[:, None].expand(*shape), refs[None].expand(*shape)
            )
            f = logits.sigmoid().numpy()
            bias = off.numpy()
            scale = sd.numpy().clip(0.5, 6)
            common = np.empty((len(q), 2))
            weighted = np.empty_like(common)
            for k, (loc, delta, expected) in enumerate(self.grid):
                for i in range(len(q)):
                    cost = -np.log(
                        np.maximum(
                            expected * f[i, :, k] + (1 - expected) * (1 - f[i, :, k]),
                            0.005,
                        )
                    )
                    cost += 0.22 * np.log1p(
                        0.5 * ((delta - bias[i, :, k]) / scale[i, :, k]) ** 2
                    )
                    common[i, k] = loc[(cost @ base).argmin()]
                    if kind == "baseline":
                        weighted[i, k] = loc[(cost @ local[i]).argmin()]
            if kind == "baseline":
                original.append(common)
                transported.append(weighted)
            else:
                continued.append(common)
        dom = np.mean(
            [batch(net, store, windows, l["site"]) for net, store in self.domain],
            axis=0,
        )
        f = 0.75
        transport = f * np.mean(transported, 0) + (1 - f) * dom
        original = np.mean(original, 0)
        continued = np.mean(continued, 0)
        return transport + f * (continued - original), transport, continued, original


class Correction:
    def __init__(self):
        with np.load(DATA / "reception_map.npz", allow_pickle=False) as data:
            self.data = dict(data)

    def predict(self, prior, n, k, level):
        level = np.clip(level, -3.0, 3.0)
        f = np.stack((np.ones_like(level), level, level**2), -1)
        b = np.clip(expit((f * self.data["power_coeff"]).sum(-1)), 0.005, 0.995)
        shift = self.data["log_odds_shift"]
        grid = self.data["grid"]
        p = expit(logit(b)[None] + shift)
        obs = (np.log(p) @ k + np.log1p(-p) @ (n - k)) * 50 / max(1, n.sum())
        penalty = np.sum((grid - prior) ** 2, axis=1) / (2 * 2.0**2)
        score = 1.5 * obs - penalty
        weight = np.exp(score - score.max())
        return (weight @ grid) / weight.sum()
