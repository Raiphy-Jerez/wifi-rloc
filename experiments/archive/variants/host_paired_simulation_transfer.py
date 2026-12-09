"""Frozen simulation-only ranking on independent RSSI-matched field returns."""
import csv
import json
from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import binomtest

from host_context import summaries
from host_ordinal import report
from host_repeat_site import training
from host_sim_metric import FIELD, packet_features, prepared
from host_sweep_displacement import prior_for
from host_visit_identity import packed

OUT = FIELD / 'host-paired-simulation-transfer'
CALIPER = .75
# host_context.summaries: median and temporal SD of CSI levels, spreads, shape and correlations.
# Median RSSI is used only for matching and the control.
GROUPS = [(2, 4), (4, 6), (6, 14), (14, 18), (20, 22), (22, 24), (24, 32), (32, 36)]


def rssi(x):
    # Source packets contain integer dBm; median is a multiple of half a dB.
    return np.rint(x[..., 0].astype(float) * 20) * .5 - 60


def costs(query, ref):
    delta = np.abs(query - ref)
    features = []
    for lo, hi in GROUPS:
        links = np.mean(delta[..., lo:hi], axis=-1)
        features.extend((np.median(links, axis=-1), np.mean(links, axis=-1)))
    return np.stack(features, axis=-1)


def choose_sim_triplet(site, x, xy, visit, band):
    geometry = cdist(xy, xy)
    strength = cdist(rssi(x), rssi(x)) / 2
    near = (geometry >= .3) & (geometry < 1.) & (visit[:, None] != visit)
    far = geometry >= (1. if band == 1 else 3.)
    if band == 1:
        far &= geometry < 3.
    # Random positive, then tightest RSSI match on the remaining independent visit.
    rng = np.random.default_rng(76191 + site)
    for i, j in rng.permutation(np.argwhere(near)):
        ok = np.flatnonzero(far[i] & (visit != visit[i]) & (visit != visit[j]))
        if not len(ok):
            continue
        gap = abs(strength[i, ok] - strength[i, j])
        k = ok[np.argmin(gap)]
        if gap.min() <= CALIPER:
            return (i, j, k), geometry[i, [j, k]], strength[i, [j, k]]
    return None


def simulation():
    triplets, features = [], []
    for site in range(324):
        path = FIELD / 'host-manysite-scale' / 'corpus' / f'{site:03}.npz'
        with np.load(path) as src:
            x, xy, visit = src['x'], src['y'], src['visit']
            assert np.all(src['site'] == site)
        held = site % 12 < 2
        # Alternate comparison band within each split independently.
        band = 1 + site % 2
        picked = choose_sim_triplet(site, x, xy, visit, band)
        if picked is None:
            continue
        (i, j, k), dist, signal = picked
        assert len(set(visit[[i, j, k]])) == 3
        triplets.append(dict(site=site, held=held, band=band, indices=[int(i), int(j), int(k)],
                             near_m=dist[0], control_m=dist[1], near_db=signal[0], control_db=signal[1]))
        features.append(costs(x[i], x[[j, k]]))
    obs = np.asarray(features)
    tr = np.array([not r['held'] for r in triplets])
    assert len({r['site'] for r in triplets}) == len(triplets)
    # One fixed ridge-regularized logistic fit. Link costs saturate for outlying CSI changes.
    scale = np.maximum(np.median(obs[tr].reshape(-1, obs.shape[-1]), axis=0), .015)
    delta = np.diff(np.log1p(obs / scale), axis=1)[:, 0]
    train = delta[tr]

    def objective(w):
        logit = train @ w
        return (np.logaddexp(0, -logit).mean() + .025 * (w @ w),
                -train.T @ expit(-logit) / len(train) + .05 * w)

    fit = minimize(objective, np.zeros(train.shape[1]), method='L-BFGS-B', jac=True,
                   bounds=[(0, None)] * train.shape[1])
    assert fit.success and np.isfinite(fit.x).all()
    for r, score in zip(triplets, delta @ fit.x):
        r['margin'] = float(score)
    return scale, fit.x, triplets


def field_training():
    rows = training()
    ts = np.array([r[2] for r in rows])
    assert len(ts) == 278 and np.all(np.diff(ts) >= 1e6)
    x, start = [], []
    for path in dict.fromkeys(r[1] for r in rows):
        group = [r for r in rows if r[1] == path]
        with np.load(path) as src:
            data = {key: src[key] for key in ('meta', 'mask', 'raw', 'length', 'channel')}
            t = src['elapsed_us']
        windows = []
        for _, _, epoch, sl, _, order, _ in group:
            ticks = t[sl]
            assert 1 <= len(ticks) <= 40 and np.all(np.diff(ticks) == 25000) and ticks[-1] == epoch
            features, mask = packet_features({k: v[sl] for k, v in data.items()})
            assert mask.any(0).all()
            w = np.zeros((40, 4, features.shape[-1]), dtype=np.float32)
            w[-len(features):] = features[:, order]
            windows.append(w)
            start.append(ticks[0])
        x.extend(summaries(np.stack(windows)))
    return ts, np.array([r[4] for r in rows]), np.array(x), np.array(start)


def field_packs(ts):
    epochs = {int(t): i for i, t in enumerate(ts)}
    by_band, visits, cells = {}, {}, {}
    for band in (1, 2):
        filename = FIELD / 'host-visit-identity' / f'band{band}-cell.csv'
        choices = []
        with filename.open() as stream:
            for row in csv.DictReader(stream):
                ids = tuple(epochs[int(row[tag + '_elapsed_us'])] for tag in ('query', 'near', 'control'))
                for i, tag in zip(ids, ('query', 'near', 'control')):
                    visit = int(row[tag + '_visit'])
                    assert visits.setdefault(i, visit) == visit
                cell = tuple(int(row['query_cell_' + a]) for a in 'xy')
                assert cells.setdefault(ids[0], cell) == cell
                if band == 2 or row['in_disjoint_packing'] == 'True':
                    choices.append((*ids, float(row['rssi_delta_db'])))
        by_band[band] = choices
    hard = by_band[1]
    assert len(hard) == 12
    used = {visits[i] for row in hard for i in row[:3]}
    used_cells = {cells[row[0]] for row in hard}
    feasible = [row for row in by_band[2]
                if cells[row[0]] not in used_cells and all(visits[i] not in used for i in row[:3])]
    visit_array = np.array([visits.get(i, -1) for i in range(len(ts))])
    cell_array = np.array([cells.get(i, (0, 0)) for i in range(len(ts))])
    wider, _ = packed(feasible, visit_array, cell_array)
    rows = [(1, r) for r in hard] + [(2, r) for r in wider]
    endpoints = [i for _, row in rows for i in row[:3]]
    assert len(set(endpoints)) == len(set(visit_array[endpoints])) == 3 * len(rows)
    assert len({cells[row[0]] for _, row in rows}) == len(rows)
    return rows, visit_array


def field_audit(model, ts, xy, x, starts):
    scale, w = model
    rows, visits = field_packs(ts)
    results = []
    for band, (i, j, k, gap) in rows:
        ids = [i, j, k]
        db = np.linalg.norm(rssi(x[[j, k]]) - rssi(x[i]), axis=1) / 2
        dist = np.linalg.norm(xy[[j, k]] - xy[i], axis=1)
        np.testing.assert_allclose(abs(db[1] - db[0]), gap, atol=1e-6)
        assert gap <= CALIPER and .3 <= dist[0] < 1
        assert (1 <= dist[1] < 3) if band == 1 else dist[1] >= 3
        assert np.min(np.diff(np.sort(ts[ids]))) >= 10e6
        value = np.log1p(costs(x[i], x[[j, k]]) / scale) @ w
        results.append(dict(band=band, epochs=ts[ids].tolist(), visits=visits[ids].tolist(),
                            cell=np.floor(xy[i] / 2).astype(int).tolist(), near_m=dist[0],
                            control_m=dist[1], near_db=db[0], control_db=db[1],
                            margin=float(value[1] - value[0])))
    intervals = sorted((starts[t], ts[t]) for _, row in rows for t in row[:3])
    assert all(a[1] < b[0] for a, b in zip(intervals, intervals[1:]))
    return results


def tally(rows):
    records = {}
    for band in (1, 2):
        group = [r for r in rows if r['band'] == band]
        a = np.array([np.sign(r['margin']) for r in group])
        b = np.array([np.sign(r['control_db'] - r['near_db']) for r in group])
        n = len(group)
        better, worse = int(sum(a > b)), int(sum(a < b))
        records[band] = dict(n=n, ranker_wins=float(sum((1 + a) / 2)), rssi_wins=float(sum((1 + b) / 2)),
                             ranker_better=better, ranker_worse=worse,
                             paired_sign_p=float(binomtest(better, better + worse).pvalue) if better+worse else None,
                             median_distance_gap_m=float(np.median([r['control_m'] - r['near_m'] for r in group])) if n else None)
    return records


def site_estimates(model, x, xy, queries, prior):
    # One measured representative per 2 m training cell, nearest its center.
    cells = defaultdict(list)
    for i, cell in enumerate(np.floor(xy / 2).astype(int)):
        cells[tuple(cell)].append(i)
    ids = [ids[np.argmin(np.linalg.norm(xy[ids] - (2 * np.array(cell) + 1), axis=1))]
           for cell, ids in cells.items()]
    sx, sy = x[ids], xy[ids]
    scale, w = model
    axis = np.arange(-3, 3.01, .25)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    estimates = []
    for q, center in zip(queries, prior):
        ix = np.flatnonzero(np.linalg.norm(sy - center, axis=1) <= 6)
        strength = np.linalg.norm(rssi(sx[ix]) - rssi(q), axis=1) / 2
        score = np.log1p(costs(q, sx[ix]) / scale) @ w
        a, b = np.triu_indices(len(ix), 1)
        matched = abs(strength[a] - strength[b]) <= CALIPER
        a, b = a[matched], b[matched]
        if not len(a):
            estimates.append(center)
            continue
        # Fractional pair preference on geometric bisectors; average the dependent pair evidence.
        d = cdist(grid + center, sy[ix])
        geo = (d[:, b] - d[:, a]) / .75
        pref = expit(score[b] - score[a])
        log_weight = -np.sum(grid**2, axis=1) / (2 * 1.5**2)
        log_weight -= (np.logaddexp(0, geo) - geo * pref).mean(axis=1)
        prob = np.exp(log_weight - log_weight.max())
        estimates.append(center + prob @ grid / prob.sum())
    return np.array(estimates)


def field_score(model, data, role, tag):
    tr = (data['role'] == 'train') & ~data['pseudo']
    q = np.flatnonzero((data['role'] == role) & ~data['pseudo'])
    train_xy = data['xy'][tr].numpy()
    assert np.min(abs(data['t'][q, None] - data['t'][tr])) >= 1e6
    if tag == 'chronology':
        assert data['t'][tr].max() < data['t'][q].min()
    prior = prior_for(tag, data, q)
    x = summaries(data['windows'][tr].numpy())
    query_x = summaries(data['windows'][q].numpy())
    pred = site_estimates(model, x, train_xy, query_x, prior)
    truth = data['xy'][q].numpy()
    if tag == 'spatial':
        assert set(map(tuple, np.floor(train_xy / 2))).isdisjoint(map(tuple, np.floor(truth / 2)))
    assert len(q) == (29 if role == 'validation' else 38 if tag == 'spatial' else 59)
    assert pred.shape == prior.shape == truth.shape and np.isfinite(pred).all()
    name = 'validation' if role == 'validation' else tag
    np.savez_compressed(OUT / f'{name}.npz', epochs=data['t'][q], prior=prior, pred=pred, truth=truth)
    return dict(incumbent=report(prior, truth), paired=report(pred, truth))


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    scale, w, simulated = simulation()
    np.savez(OUT / 'ranker.npz', scale=scale, weights=w)
    (OUT / 'simulation-triplets.json').write_text(json.dumps(simulated, indent=2) + '\n')
    ts, xy, x, start = field_training()
    field = field_audit((scale, w), ts, xy, x, start)
    (OUT / 'field-triplets.json').write_text(json.dumps(field, indent=2) + '\n')
    transfer = tally(field)
    result = dict(synthetic_train=tally([r for r in simulated if not r['held']]),
                  synthetic_held=tally([r for r in simulated if r['held']]), field_zero_shot=transfer,
                  field_training_fixes=len(ts), selected='incumbent')
    # Test a single fixed site estimator if either independent stratum beats chance and RSSI.
    if any(s['ranker_wins'] > max(s['n'] / 2, s['rssi_wins']) for s in transfer.values()):
        data = prepared(chrono=False)
        val = result['validation'] = field_score((scale, w), data, 'validation', 'spatial')
        if val['paired']['median_tail_score'] < val['incumbent']['median_tail_score']:
            result['selected'] = 'paired'
            result['spatial'] = field_score((scale, w), data, 'test', 'spatial')
            result['chronology'] = field_score((scale, w), prepared(chrono=True), 'test', 'chronology')
    (OUT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
