"""Training-only matched test of same-channel RSSI tail orientation."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path.cwd()
FIELD = ROOT / "spatial"
OUT = FIELD / "host-power-tail-transfer"
SEED = 7103
N_SHUFFLES = 499


def shape(sorted_dbm):
    """Positive when the upper tail extends farther from the sample median."""
    width = sorted_dbm[-1] - sorted_dbm[0]
    if width == 0:
        return 0.
    return (sorted_dbm[-1] + sorted_dbm[0] - 2 * np.median(sorted_dbm)) / width


def training_windows():
    with (FIELD / "spatial-split.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    labels = {int(r["elapsed_us"]): r for r in rows if r["role"] == "train"}
    excluded = {int(r["elapsed_us"]) for r in rows if r["role"] != "train"}
    assert len(labels) == 278
    assert not ({(r["cell_x"], r["cell_y"]) for r in labels.values()} &
                {(r["cell_x"], r["cell_y"]) for r in rows if r["role"] in ("validation", "test")})
    assert json.loads((FIELD / "layout.json").read_text())["coordinate_frame_id"] == 0
    early = json.loads((ROOT / "field-splits.json").read_text())["splits"]["train"]
    paths = json.loads((FIELD / "field-splits.json").read_text())["splits"]["all"]
    spans = []
    for hold in json.loads((FIELD / "survey-holds.json").read_text())["holds"]:
        for capture, start, end in hold["elapsed_spans_us"]:
            spans.append((capture, int(start), int(end)))

    windows = []
    for path in paths:
        capture = Path(path).parent.name.removesuffix("-all")
        early_path, = [p for p in early if Path(p).parent.name == capture + "-train"]
        with np.load(early_path) as d:
            early_times = set(d["elapsed_us"])
        with np.load(path) as d:
            assert int(d["coordinate_frame"]) == 0
            ts = d["elapsed_us"]
            mask = d["mask"][:, :4]
            signal = np.rint(d["meta"][:, :4, 0] * 100).astype(int)
            channels = d["channel"]
        endpoints = [(i, int(t)) for i, t in enumerate(ts) if int(t) in labels and t in early_times]
        by_truth = {round(t / 1e6) * 1000000: t for _, t in endpoints}
        speed = {}
        with (Path(path).parent / "truth.csv").open() as stream:
            for r in csv.DictReader(stream):
                stamp = int(r["elapsed_us"])
                if stamp in by_truth:
                    speed[by_truth[stamp]] = np.hypot(float(r["vx_mps"]), float(r["vy_mps"]))
        for i, t in endpoints:
            lo = max(0, i - 39)
            gaps = np.flatnonzero(np.diff(ts[lo:i + 1]) != 25000)
            if len(gaps):
                lo += int(gaps[-1]) + 1
            w = slice(lo, i + 1)
            assert i - lo >= 15 and mask[i - 15:i + 1].any(0).all()
            assert set(ts[w]) <= early_times
            assert all(abs(t - other) >= 1000000 for other in excluded)
            state = "other"
            if any(c == capture and left <= t < right for c, left, right in spans):
                state = "static"
            elif speed[t] > .5:
                state = "moving"
            r = labels[t]
            xy = [float(r["x_m"]), float(r["y_m"])]
            cell = (int(r["cell_x"]), int(r["cell_y"]))
            np.testing.assert_array_equal(np.floor(np.array(xy) / 2), cell)
            windows.append((t, xy, cell, capture, state, signal[w], mask[w], channels[w]))
    return windows


def measurements(windows):
    """Index the observed packet multiset by fix, native anchor index, and actual channel."""
    records = []
    packets = []
    for i, (_, _, _, _, _, signal, mask, channels) in enumerate(windows):
        for a in range(4):
            for ch in range(1, 12):
                values = np.sort(signal[(channels == ch) & mask[:, a], a])
                if len(values) < 3:
                    continue
                assert len(values) <= 4
                records.append((i, a, ch, len(values), values.sum()))
                packets.append(values)
    return np.array(records, dtype=int), packets


def matches(windows, records):
    t, xy, cells, cap, state = (np.array(v) for v in zip(*(w[:5] for w in windows)))
    distance = cdist(xy, xy)
    different_cell = (cells[:, None] != cells).any(2)
    separated = np.abs(t[:, None] - t) >= 10_000_000
    out = defaultdict(list)
    pools = defaultdict(list)
    for j, (_, a, ch, n, total) in enumerate(records):
        pools[a, ch, n, total].append(j)
    fix = records[:, 0]
    for row, (i, a, ch, n, total) in enumerate(records):
        if state[i] not in ("static", "moving"):
            continue
        # Nearest integer level first. Same fractional mean addresses dBm quantization.
        groups = [np.asarray(pools.get((a, ch, n, total + n * d), []), int)
                  for d in (0, -1, 1, -2, 2, -3, 3)]
        for fold in ("cell", "cell_and_capture"):
            best = {}
            for group in groups:
                ids = fix[group]
                eligible = separated[i, ids] & different_cell[i, ids]
                if fold == "cell_and_capture":
                    eligible &= cap[i] != cap[ids]
                donors = group[eligible]
                for j in donors[distance[i, fix[donors]] <= 3]:
                    f = fix[j]
                    if state[f] == "other":
                        continue
                    # Reference candidates come from one capture. Never pair adjacent RF histories.
                    others = donors[(cap[fix[donors]] == cap[f]) & separated[f, fix[donors]]]
                    same = others[state[fix[others]] == state[f]]
                    remote = same[(distance[i, fix[same]] >= 6) & (distance[i, fix[same]] <= 12)]
                    key = state[i] + "_to_" + state[f]  # query state to reference state
                    comparisons = [(key, remote)]
                    if state[i] == "moving" and state[f] == "moving":
                        same_place = others[(state[fix[others]] == "static") &
                                            (distance[i, fix[others]] <= 3) &
                                            (abs(distance[i, fix[others]] - distance[i, f]) <= 1)]
                        comparisons.append(("handling", same_place))
                    for key, options in comparisons:
                        if not len(options):
                            continue
                        if key == "handling":
                            cost = abs(distance[i, fix[options]] - distance[i, f])
                        else:
                            cost = abs(distance[i, fix[options]] - 9)
                        k = options[np.argmin(cost)]
                        rank = (abs(total - records[j, 4]), distance[i, f],
                                float(cost.min()), j, k)
                        if key not in best or rank < best[key][0]:
                            best[key] = (rank, j, k)
            for key, (_, j, k) in best.items():
                assert np.array_equal(records[j, 1:], records[k, 1:])
                assert np.array_equal(records[row, 1:4], records[j, 1:4])
                out[fold, key].append((row, j, k))
    return {k: np.array(v) for k, v in out.items()}


def permutation_inputs(windows, records, packets):
    # Permute complete packet multisets, never individual packets within a window.
    # The capture and handling class stay fixed in addition to all RF matching margins.
    groups = defaultdict(list)
    for j, (i, a, ch, n, total) in enumerate(records):
        cap, state = windows[i][3:5]
        groups[a, ch, n, total, cap, state].append(j)
    g = [np.asarray(v) for v in groups.values() if len(v) > 1]
    raw_shape = np.array([shape(v) for v in packets])
    fix, anchor = records[:, :2].T
    xy = np.array([w[1] for w in windows])[fix]
    theta = np.pi * (anchor + .5) / 4
    field = np.sin((xy[:, 0] * np.cos(theta) + xy[:, 1] * np.sin(theta)) / 3.)
    order = np.arange(len(records))
    for ix in g:
        order[ix[np.argsort(field[ix], kind="stable")]] = ix[np.argsort(raw_shape[ix], kind="stable")]
    np.testing.assert_array_equal(records[:, 1:], records[order, 1:])
    # Re-extract the positive control from the assigned observed dBm multisets.
    positive = np.array([shape(packets[j]) for j in order])
    np.testing.assert_array_equal(raw_shape[order], positive)
    # Sensitivity with a deliberately strong planted effect. Reconstruct artificial
    # sub-dBm values at each original mean and RMS spread, then extract shape again.
    injected = []
    for observed, s in zip(packets, field):
        prototype = np.r_[0., np.full(len(observed) - 2, (1 - s) / 2), 1.]
        values = observed.mean() + (prototype - prototype.mean()) * observed.std() / prototype.std()
        np.testing.assert_allclose([values.mean(), values.std()], [observed.mean(), observed.std()], atol=1e-10)
        injected.append(shape(values))
    return raw_shape, positive, np.array(injected), g


def matched_static_pairs(windows, records, shape_values):
    """Handling contrast at overlapping geography and exactly equal RSSI level."""
    site = np.array([w[1] for w in windows])
    clock = np.array([w[0] for w in windows])
    state = np.array([w[4] for w in windows])
    dist = cdist(site, site)
    static = defaultdict(list)
    for j, (i, *margin) in enumerate(records):
        if state[i] == "static":
            static[tuple(margin)].append(j)
    matches = []
    for j, (i, *margin) in enumerate(records):
        if state[i] != "moving":
            continue
        possible = np.array(static[tuple(margin)], dtype=int)
        ref = records[possible, 0]
        eligible = possible[(dist[i, ref] <= 2) & (abs(clock[i] - clock[ref]) >= 10_000_000)]
        if len(eligible):
            k = eligible[np.argmin(dist[i, records[eligible, 0]])]
            matches.append((j, k))
    if not matches:
        return dict(packet_group_pairs=0)
    j, k = np.array(matches).T
    np.testing.assert_array_equal(records[j, 1:], records[k, 1:])
    query, ref = records[j, 0], records[k, 0]
    cells, cell_id, weights = score_design(windows, records, np.array(matches))
    delta = shape_values[j] - shape_values[k]
    return dict(packet_group_pairs=len(j), moving_fixes=len(set(query)), static_fixes=len(set(ref)),
                median_distance_m=float(np.median(dist[query, ref])), moving_query_cells=len(cells),
                mean_signed_moving_minus_static=float(delta @ weights / len(cells)),
                mean_absolute_difference=float(abs(delta) @ weights / len(cells)),
                by_query_cell=[dict(cell=c.tolist(), signed_moving_minus_static=float(v)) for c, v in
                               zip(cells, np.bincount(cell_id, weights=delta * weights))])


def score_design(windows, records, triples):
    # Equal weight per query cell, per contributing fix in cell, then per eligible
    # link in that fix and per eligible channel of that link.
    q = triples[:, 0]
    fix, anchor = records[q, :2].T
    cells = np.array([windows[i][2] for i in fix])
    cell_names, cell_id = np.unique(cells, axis=0, return_inverse=True)
    _, link_id, channels = np.unique(records[q, :2], axis=0, return_inverse=True, return_counts=True)
    links_per_fix = np.bincount(fix, weights=1 / channels[link_id])
    w = 1 / (channels[link_id] * links_per_fix[fix])
    cell_fixes = np.bincount(cell_id, weights=w)
    cell_w = w / cell_fixes[cell_id]
    return cell_names, cell_id, cell_w


def run():
    windows = training_windows()
    records, packets = measurements(windows)
    comparisons = matches(windows, records)
    real, positive, injected, groups = permutation_inputs(windows, records, packets)
    rng = np.random.default_rng(SEED)
    shuffled = np.broadcast_to(real, (N_SHUFFLES, len(real))).copy()
    for ix in groups:
        shuffled[:, ix] = rng.permuted(shuffled[:, ix], axis=1)
    state = np.array([w[4] for w in windows])
    out = dict(frame=0, history_frames=40, spatial_training_fixes=278,
               earlier_spatial_training_overlap=len(windows),
               state_counts={s: int((state == s).sum()) for s in np.unique(state)},
               usable_link_channel_groups=len(records), nonzero_shapes=int(np.count_nonzero(real)),
               mutable_shapes=sum(len(ix) for ix in groups if np.ptp(real[ix]) > 0),
               geographically_matched_handling=matched_static_pairs(windows, records, real),
               shuffle_seed=SEED, shuffle_draws=N_SHUFFLES, comparisons={})
    evidence = []
    for (fold, name), tri in sorted(comparisons.items()):
        names, cell_id, weights = score_design(windows, records, tri)
        def margin(x):
            q, near, far = (x[..., i] for i in tri.T)
            return abs(q - far) - abs(q - near)
        cell_score = np.bincount(cell_id, weights=weights * margin(real))
        null = margin(shuffled) @ weights / len(names)
        gain = float(cell_score.mean())
        control = float(margin(positive) @ weights / len(names))
        threshold = float(np.quantile(null, .95))
        fixes = records[tri, 0]
        cap = np.array([w[3] for w in windows])
        xy = np.array([w[1] for w in windows])
        d = np.linalg.norm(xy[fixes[:, :1]] - xy[fixes[:, 1:]], axis=-1)
        key = fold + "/" + name
        out["comparisons"][key] = dict(
            triples=len(tri), query_fixes=len(np.unique(fixes[:, 0])), query_cells=len(names),
            query_captures=sorted(set(cap[fixes[:, 0]])), wins_positive_cells=int(sum(cell_score > 0)),
            margin=gain, planted_margin=control, shuffled_quantiles=np.quantile(null, [.05,.5,.95]).tolist(),
            strong_injected_margin=float(margin(injected) @ weights / len(names)),
            median_candidate_distances_m=np.median(d, axis=0).tolist(),
            query_reference_mean_gap_db_median=float(np.median(abs(records[tri[:,0],4]-records[tri[:,1],4])/records[tri[:,0],3])),
            cells=[dict(cell=c.tolist(), margin=float(m)) for c, m in zip(names, cell_score)],
            passes=bool(len(names) >= 6 and min(control, gain) > max(0.,threshold)))
        for triple in tri:
            evidence.append((fold, name, *(windows[i][0] for i in records[triple, 0]),
                             *records[triple[0], 1:], records[triple[1], 4],
                             *(float(real[j]) for j in triple)))
    # Demand repeatability on walking queries and transfer between handling states.
    def passes(fold, name):
        return out["comparisons"].get(fold + "/" + name, {}).get("passes", False)
    merits_joint_trial = all(
        passes(fold, "moving_to_moving") and
        (passes(fold, "moving_to_static") or passes(fold, "static_to_moving"))
        for fold in ("cell", "cell_and_capture"))
    out["joint_trial_gate_passed"] = merits_joint_trial
    if not merits_joint_trial:
        original = json.loads((FIELD / "host-link-erasures/selection.json").read_text())["selected"]["metrics"]
        score = original["p50"] + .25 * original["p95"]
        np.testing.assert_allclose(score, original["median_tail_score"])
        out["selection"] = dict(selected="incumbent", validation_source="host-link-erasures/selection.json",
                                validation_count=original["count"], median_plus_quarter_p95=score,
                                new_position_candidates=0, locked_position_rescores=0)
    OUT.mkdir(exist_ok=True)
    (OUT / "diagnostic.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    with (OUT / "matches.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(("exclusion", "query_to_reference", "query_epoch", "first_epoch", "second_epoch",
                         "anchor_index", "channel", "n", "query_sum_dbm", "both_reference_sum_dbm",
                         "query_shape", "first_shape", "second_shape"))
        writer.writerows(evidence)
    print(json.dumps({k: v for k, v in out.items() if k != "comparisons"}))
    for key, v in out["comparisons"].items():
        print(key, v["triples"], v["query_cells"], round(v["margin"], 4), round(v["planted_margin"], 4),
              np.round(v["shuffled_quantiles"], 4), v["passes"])


if __name__ == "__main__":
    run()
