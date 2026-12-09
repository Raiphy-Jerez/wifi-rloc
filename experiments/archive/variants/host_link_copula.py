"""Transfer within-link spectral dependence to a small field residual encoder."""

from collections import Counter
import json

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F

from host_spectral import ROOT, FIELD, FRAME, load_registry, chrono_labels
from host_sim_metric import geometry
from host_ordinal import report

OUT = FIELD / "host-link-copula"
K = np.r_[np.arange(-25, -1), np.arange(2, 26)]
SEEDS = (27, 91)
GAINS = (0., .25, .5, 1.)


def frequency_values(amplitude, kind):
    if kind == "rank":
        # Average tied ranks. A flat, quantized response has exactly zero shape.
        return ((rankdata(amplitude, axis=-1) - .5) * (2 / len(K)) - 1).astype("f")
    level = 20 * np.log10(np.maximum(amplitude, 1))
    return np.clip((level - level.mean(-1, keepdims=True)) / 6, -2, 2)


def packet_summary(raw, length):
    z = raw[..., 1:256:2].astype("f") + 1j * raw[..., :256:2].astype("f")
    legacy = np.abs(z[..., K % 64])
    ht = np.where((length >= 256)[..., None], np.abs(z[..., 64 + K % 64]), legacy)
    groups = {}
    for kind in ("rank", "scale"):
        a = frequency_values(legacy, kind)
        b = frequency_values(ht, kind)
        def band(x):
            return x.reshape(*x.shape[:-1], 8, 6).mean(-1)
        groups[kind] = np.concatenate((band(a), band(b), band(a * b)), -1)
    return groups


def window(groups, masks, rssi, channel):
    hits = np.stack([(masks & (channel == c)[:, None]) for c in range(1, 12)], 1)
    count = hits.sum(0).T
    present = count > 0
    level = np.einsum("tca,ta->ac", hits, rssi) / np.maximum(count, 1)
    # Each link ranks only its own received hops. An unobserved hop has no rank.
    clean = np.where(present, level, np.nan)
    order = rankdata(clean, axis=-1, nan_policy="omit")
    relative = {
        "rank": (order - .5) * (2 / np.maximum(present.sum(1, keepdims=True), 1)) - 1,
        "scale": (level - (level * count).sum(1, keepdims=True) / np.maximum(count.sum(1, keepdims=True), 1)) / 7,
    }
    result = {}
    for kind, g in groups.items():
        mean = np.einsum("tca,taf->acf", hits, g) / np.maximum(count, 1)[..., None]
        hop = np.where(present, np.clip(relative[kind], -2, 2), 0)[..., None]
        result[kind] = np.concatenate((mean, hop * mean[..., 8:16], hop, present[..., None]), -1).astype("f")
    strength = (rssi * masks).sum(0) / np.maximum(masks.sum(0), 1)
    power = np.exp(np.where(masks.any(0), (strength - np.max(strength[masks.any(0)])) / 6., -40.))
    return result, (power / power.sum()).astype("f")


def dataset(part):
    sim = part == "synthetic"
    if sim:
        labels = None
        table = json.loads((ROOT / "synthetic-splits.json").read_text())["splits"]
        files = [(role, path) for role in ("train", "val") for path in table[role]]
    else:
        labels, files = load_registry(part == "chronology")
    rows = []
    used = {}
    for role, path in files:
        with np.load(path) as d:
            site = geometry(d)
            raw = d["raw"][:, :4, :256]
            lengths = d["length"][:, :4]
            signal = np.rint(d["meta"][:, :4, 0] * 100)
            seen = d["mask"][:, :4]
            ch = d["channel"]
            ts = d["elapsed_us"]
            if sim:
                target = d["target"]
                assert (d["truth_source"] == "SIMULATED").all()
                entries = [(i, role, target[i, :2]) for i in range(39, len(ts), 12)
                           if np.isfinite(target[i, :2]).all()]
            else:
                labels = chrono_labels(ts, d["target"], role) if part == "chronology" else labels
                entries = [(i, labels[t][0], labels[t][2]) for i, t in enumerate(ts)
                           if t in labels and not labels[t][1]]
        blocks = [packet_summary(raw[k:k+256], lengths[k:k+256]) for k in range(0, len(raw), 256)]
        g = {kind: np.concatenate([b[kind] for b in blocks]) for kind in ("rank", "scale")}
        y_order = site[:, 1].argsort()
        order = np.r_[y_order[:2][np.argsort(site[y_order[:2], 0])],
                      y_order[2:][np.argsort(site[y_order[2:], 0])]]
        for i, status, truth in entries:
            lo = max(0, i - 39)
            if not sim:
                gap = np.flatnonzero(np.diff(ts[lo:i+1]) != FRAME)
                if len(gap):
                    lo += gap[-1] + 1
            if i - lo < 15 or not seen[i-15:i+1].any(0).all():
                continue
            sl = slice(lo, i+1)
            if not sim:
                used.setdefault(status, set()).update(ts[sl])
            if status == "buffer":
                continue
            features, w = window({kind: arr[sl] for kind, arr in g.items()}, seen[sl], signal[sl], ch[sl])
            rows.append((int(ts[i]), status, truth, site[order], w @ site, features["rank"][order], features["scale"][order]))
    if not sim:
        for a in used:
            for b in used:
                if a != b:
                    assert used[a].isdisjoint(used[b])
        rows.sort(key=lambda r: r[0])
    ts, role, xy, site, coarse, rank, scale = zip(*rows)
    return dict(t=np.array(ts), role=np.array(role),
                **{k: torch.tensor(np.stack(x), dtype=torch.float32) for k, x in
                   (("xy", xy), ("site", site), ("coarse", coarse), ("rank", rank), ("scale", scale))})


class LinkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hop = nn.Sequential(nn.Linear(34, 20), nn.SiLU(), nn.Linear(20, 12), nn.SiLU())
        self.link = nn.Sequential(nn.Linear(36, 14), nn.SiLU(), nn.Linear(14, 6), nn.Tanh())
        self.range = nn.Linear(6, 1)
        self.resid = nn.Sequential(nn.Linear(34, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, x, site, coarse):
        h = self.hop(x)
        mask = x[..., -1:]
        bins = []
        for ix in (slice(0, 4), slice(4, 7), slice(7, 11)):
            bins.append((h[:, :, ix] * mask[:, :, ix]).sum(2) /
                        mask[:, :, ix].sum(2).clamp_min(1))
        code = self.link(torch.cat(bins, -1))
        center = site.mean(1)
        fused = torch.cat((code.flatten(1), ((site - center[:, None]) / 10).flatten(1), (coarse - center) / 10), 1)
        residual = 8 * self.resid(fused)
        ranges = F.softplus(self.range(code).squeeze(-1)) * 12
        return coarse + residual, ranges, code


def pretrain(data, kind):
    train = np.flatnonzero(data["role"] == "train")
    val = np.flatnonzero(data["role"] == "val")
    models = []
    scores = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = LinkNet()
        opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.004)
        for _ in range(15):
            for idx in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 96))):
                est, ranges, _ = net(data[kind][idx], data["site"][idx], data["coarse"][idx])
                xy = data["xy"][idx]
                r = torch.linalg.vector_norm(xy[:, None] - data["site"][idx], dim=-1)
                loss = F.smooth_l1_loss(est, xy, beta=2.) + .24 * F.smooth_l1_loss(ranges, r, beta=2.)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 4)
                opt.step()
        net.eval()
        with torch.no_grad():
            p = net(data[kind][val], data["site"][val], data["coarse"][val])[0].numpy()
        scores.append(report(p, data["xy"][val].numpy()))
        torch.save(net.state_dict(), OUT / f"{kind}-{seed}.pt")
        models.append(net)
    return models, scores


def crossfit_residuals(data, idx, part):
    rows = []
    for fold in range(3):
        short = "chrono" if part == "chronology" else part
        fold_path = FIELD / "host-ord-balance" / f"{short}-fold-{fold}" / "oof.npz"
        with np.load(fold_path) as f:
            rows.extend(zip(f["epochs"], f["truth"], f["ord"]))
    rows.sort(key=lambda r: r[0])
    t, target, pred = map(np.stack, zip(*rows))
    np.testing.assert_array_equal(t, data["t"][idx])
    np.testing.assert_allclose(target, data["xy"][idx].numpy(), atol=1e-5)
    return target - pred


def correction(nets, data, kind, tr, resid):
    y = data["xy"][tr].numpy()
    cells = list(map(tuple, np.floor(y / 2)))
    counts = Counter(cells)
    weight = 1. / np.sqrt([counts[c] for c in cells])
    weight /= weight.mean()
    preds = []
    for net in nets:
        with torch.no_grad():
            _, _, code = net(data[kind], data["site"], data["coarse"])
        feats = code.flatten(1).numpy()
        mu = np.average(feats[tr], axis=0, weights=weight)
        # Correlated adjacent channels and many repeated parked windows call
        # for a strongly regularized, low-dimensional residual readout.
        scale = np.maximum(np.sqrt(np.average((feats[tr]-mu)**2, axis=0, weights=weight)), .05)
        z = np.clip((feats-mu) / scale, -3, 3)
        ztr = z[tr]
        intercept = np.average(resid, axis=0, weights=weight)
        penalty = .2 * weight.sum() * np.eye(z.shape[1])
        coef = np.linalg.solve(ztr.T @ (ztr * weight[:, None]) + penalty,
                               ztr.T @ ((resid - intercept) * weight[:, None]))
        preds.append(intercept + z @ coef)
    return np.mean(preds, axis=0)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    sim = dataset("synthetic")
    synth = {"training_count": int((sim["role"] == "train").sum()), "validation_count": int((sim["role"] == "val").sum())}
    nets = {}
    val = sim["role"] == "val"
    synth["coarse_only"] = report(sim["coarse"][val].numpy(), sim["xy"][val].numpy())
    for kind in ("rank", "scale"):
        nets[kind], synth[kind] = pretrain(sim, kind)
    (OUT / "synthetic.json").write_text(json.dumps(synth, indent=2))
    del sim
    result = {}
    for part in ("spatial", "chronology"):
        d = dataset(part)
        v, test, tr = [np.flatnonzero(d["role"] == part_role) for part_role in ("validation", "test", "train")]
        residual = crossfit_residuals(d, tr, part)
        delta = {k: correction(n, d, k, tr, residual) for k, n in nets.items()}
        with np.load(FIELD / "host-ordinal" / f"{part}.npz") as f:
            np.testing.assert_array_equal(d["t"][test], f["epochs"])
            baseline = f["pred"]
            if part == "spatial":
                np.testing.assert_array_equal(d["t"][v], f["val_epochs"])
                vp = f["val_pred"]
        if part == "spatial":
            choices = []
            for kind in ("rank", "scale"):
                for gain in GAINS:
                    p = vp + gain * delta[kind][v]
                    choices.append(dict(kind=kind, gain=gain, validation=report(p, d["xy"][v].numpy())))
            recipe = min(choices, key=lambda c: c["validation"]["median_tail_score"])
            fixed = {k: min((c for c in choices if c["kind"] == k and c["gain"] > 0),
                            key=lambda c: c["validation"]["median_tail_score"])["gain"] for k in ("rank", "scale")}
            (OUT / "selection.json").write_text(json.dumps(dict(recipe=recipe, nonzero=fixed, candidates=choices), indent=2))
        truth = d["xy"][test].numpy()
        pred = {k: baseline + fixed[k] * delta[k][test] for k in ("rank", "scale")}
        pred["selected"] = baseline + recipe["gain"] * delta[recipe["kind"]][test]
        pred["baseline"] = baseline
        values = {k: report(x, truth) for k, x in pred.items()}
        pkg = dict(epochs=d["t"][test], truth=truth, **pred)
        if part == "spatial":
            pkg.update(val_epochs=d["t"][v], val_truth=d["xy"][v].numpy(),
                       val_pred=vp + recipe["gain"] * delta[recipe["kind"]][v])
        np.savez_compressed(OUT / (part + ".npz"), **pkg)
        result[part] = dict(measured_training_count=len(tr), role_frame_intersections=0, metrics=values)
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"selection": recipe, "results": result}, indent=2))


if __name__ == "__main__":
    main()
