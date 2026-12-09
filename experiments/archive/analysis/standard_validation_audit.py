"""Audit frozen field rankings from the archive workspace. No fitting or model search."""
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

HERE = (Path.cwd() / "analysis")
ROOT = Path.cwd()
E = ROOT
F = E / "spatial"
OUTPUT = HERE / "standard_validation_audit.json"
SEED = 7321
DRAWS = 4000
# Sampling frame fixed by the existing HOST_ITERATIONS "Matched results" table in
# publication order, plus the two additional named methods with four-block refits.
# First point-complete recipe per architectural lineage represents that family.
# Later comparisons inherit the ordinal + regional base, including the erasure update.
# The last two add distinct objectives and have aggregate-only validation archives.
ROSTER = [
    ("combined-history", "fingerprint"),
    ("host-metric", "supervised packet features"),
    ("host-posterior", "position probability map"),
    ("scratch", "two-seed packet regressor"),
    ("synthetic", "two-seed packet regressor"),
    ("host-sim-metric-extended", "two-seed packet regressor"),
    ("host-domain", "two-seed packet regressor"),
    ("host-fading", "two-seed packet regressor"),
    ("host-ordinal", "ordinal comparisons"),
    ("host-ot", "ordinal comparisons"),
    ("host-motion-experts", "ordinal comparisons"),
    ("host-link-erasures", "ordinal comparisons"),
    ("host-group-risk", "ordinal comparisons"),
    ("host-stable-subspace", "ordinal comparisons"),
    ("host-geometric-loss", "two-seed packet regressor"),
    ("host-location-ratio", "RF/coordinate likelihood"),
    ("host-local-reconstruction", "local affine reconstruction"),
]
SUMMARY = {
    "host-group-risk": ("selected", "val"),
    "host-stable-subspace": ("winner", "metrics"),
    "host-geometric-loss": ("choice", "metrics"),
    "host-location-ratio": ("selected", "metrics"),
    "host-local-reconstruction": ("selected", "validation"),
}
V, S, C, W = "validation", "spatial", "chronology", "walk"
SOURCES = {}


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def archive(path):
    with np.load(path) as f:
        return dict(f)


def xy(rows):
    return np.array([[float(r["x_m"]), float(r["y_m"])] for r in rows])


def registry():
    rows = sorted(read_csv(F / "spatial-split.csv"), key=lambda r: int(r["elapsed_us"]))
    t = np.array([int(r["elapsed_us"]) for r in rows])
    role = np.array([r["role"] for r in rows])
    pos = xy(rows)
    cells = np.array([[int(r["cell_x"]), int(r["cell_y"])] for r in rows])
    np.testing.assert_array_equal(np.floor(pos / 2), cells)
    assert len(set(t)) == len(rows) == 352
    groups = {k: set(map(tuple, cells[role == k])) for k in ("train", V, "test")}
    assert [len(s) for s in groups.values()] == [67, 14, 14]
    assert all(a.isdisjoint(b) for a, b in itertools.combinations(groups.values(), 2))
    data = {}
    for key, label in ((V, V), (S, "test")):
        mask = role == label
        data[key] = (t[mask], pos[mask], np.unique(cells[mask], axis=0, return_inverse=True)[1])

    # Verify chronology against the actual episode, including RF and truth cutoff.
    parts = read_json(E / "field-splits.json")["splits"]
    assert len(parts["test"]) == 1
    with np.load(ROOT / parts["test"][0]) as f:
        ok = np.isfinite(f["target"]).all(1)
        assert np.all(f["truth_source"][ok] == "RTK_FIXED") and f["coordinate_frame"].item() == 0
        ct, cy, first_frame = f["elapsed_us"][ok], f["target"][ok, :2], f["elapsed_us"].min()
    np.testing.assert_array_equal(np.diff(ct), np.full(58, 1000000))
    data[C] = (ct, cy, (ct - ct[0]) // 15000000)
    train_xy, train_times, train_frames_end = [], [], []
    for path in parts["train"]:
        with np.load(ROOT / path) as f:
            ok = np.isfinite(f["target"]).all(1)
            assert np.all(f["truth_source"][ok] == "RTK_FIXED") and f["coordinate_frame"].item() == 0
            train_xy.extend(f["target"][ok, :2])
            train_times.extend(f["elapsed_us"][ok])
            train_frames_end.append(f["elapsed_us"].max())
    assert max(train_frames_end) < first_frame
    for tag, stamps in (("spatial", t[role == "train"]), ("chronology", train_times)):
        with np.load(F / "host-link-erasures" / f"{tag}.npz") as f:
            np.testing.assert_array_equal(np.sort(f["train_epochs"]), np.sort(stamps))

    site = read_json(F / "layout.json")
    assert site["coordinate_frame_id"] == 0
    walk = read_csv(F / "walk-truth.csv")
    assert all(r["source"] == "RTK_FIXED" and r["fix"] == "4" for r in walk)
    wt = np.array([int(r["elapsed_us"]) - 5000 for r in walk])
    wy = np.array([[float(r["x_m"]), float(r["y_m"])] for r in walk])
    bounds = read_json(F / "host-walk-folds/protocol.json")["blocks"]
    np.testing.assert_array_equal(np.asarray(bounds), wt.reshape(4, 45))
    data[W] = (wt, wy, np.repeat(np.arange(4), 45))
    assert [len(data[k][0]) for k in (V, S, C, W)] == [29, 38, 59, 180]

    # Endpoints of a one-second history span at most 975 ms on the 25 ms grid.
    dense = archive(F / "dense-training/training-labels.npz")
    dt, dy, pseudo = (dense[k] for k in ("epochs", "xy", "interpolated"))
    np.testing.assert_array_equal(dt[~pseudo], t[role == "train"])
    np.testing.assert_allclose(dy[~pseudo], pos[role == "train"], atol=2e-6, rtol=0)
    protected = role != "train"
    gap = np.min(np.abs(dt[:, None] - t[protected]))
    assert gap >= 1000000 and np.all(np.diff(t) >= 1000000)
    assert cdist(dy, pos[np.isin(role, [V, "test"])]).min() >= .65
    assert set(map(tuple, np.floor(dy / 2))).issubset(groups["train"])
    i = np.searchsorted(t, dt[pseudo])
    assert np.all(role[i-1] == "train") and np.all(role[i] == "train")
    assert np.all((t[i] - t[i-1]) <= 1050000)
    sessions = read_json(F / "split-audit.json")
    same_capture = np.zeros(len(i), dtype=int)
    for session in sessions:
        same_capture += ((t[i-1] >= session["observation_start_us"]) &
                         (t[i] <= session["observation_end_us"]))
    assert np.all(same_capture == 1)
    # Check the archived interpolates against both training endpoints, the actual
    # segment guard at all cell crossings, and the 5 ms RF-to-fix offset.
    for j in np.unique(i):
        start, stop = pos[j-1], pos[j]
        delta = stop - start
        alpha = ((dt[pseudo][i == j] - t[j-1] - 5000) / (t[j] - t[j-1]))[:, None]
        np.testing.assert_allclose(start + alpha * delta, dy[pseudo][i == j], rtol=0, atol=4e-6)
        u = np.clip((pos[protected] - start) @ delta / max(delta @ delta, 1e-15), 0, 1)
        assert np.linalg.norm(start + u[:, None]*delta - pos[protected], axis=1).min() >= .65
        cuts = [0., 1.]
        for a, b in zip(start, stop):
            if a != b:
                lo, hi = sorted([a, b])
                cuts.extend((np.arange(np.floor(lo/2)+1, np.ceil(hi/2))*2-a)/(b-a))
        cuts = np.sort(cuts)
        probes = np.r_[cuts, (cuts[1:]+cuts[:-1])/2]
        assert set(map(tuple, np.floor((start + probes[:, None]*delta)/2))).issubset(groups["train"])

    checks = [read_json(F / f"host-walk-folds/block{b}/audit.json") for b in range(4)]
    assert all(c["shared_raw_frames"] == c["shared_truth_endpoints"] == 0 and
               c["min_label_center_gap_s"] > 5 and c["min_truth_source_gap_s"] >= 5 for c in checks)
    hull = Delaunay(np.asarray(site["anchors"])[:, :2])
    details = {}
    for k, (ids, y, group) in data.items():
        sizes = np.bincount(group)
        details[k] = dict(n=len(ids), cluster_sizes=sizes.tolist(),
                          outside_anchor_hull=int((hull.find_simplex(y, tol=1e-8)<0).sum()),
                          spatial_registry_roles=dict(Counter(role[np.isin(t, ids)])))
        if k != W:
            ref = train_xy if k == C else pos[role == "train"]
            details[k]["median_nearest_measured_training_m"] = float(np.median(cdist(y, ref).min(1)))
    details["pairwise_shared_epochs"] = {
        f"{a}/{b}": len(set(data[a][0]) & set(data[b][0])) for a, b in itertools.combinations(data, 2)}
    details["walk_outside_spatial_and_chrono_tests"] = len(set(wt) - set(ct) - set(data[S][0]))
    details["guards"] = dict(spatial_train_measured=len(dt[~pseudo]), spatial_train_cells=67,
        spatial_train_interpolated=len(i), verified_train_endpoint_pairs=len(np.unique(i)),
        min_train_to_protected_center_gap_s=float(gap/1e6),
        chronology_measured_training_fixes=len(train_xy),
        gap_between_chronology_train_end_and_test_start_rf_s=float((first_frame-max(train_frames_end))/1e6),
        walk_fold_guard_audits=checks)
    return data, details


def aligned(blob, registry_data, part, pred="pred", prefix="", key_prefix=None):
    ids, reference, _ = registry_data[part]
    key_prefix = prefix if key_prefix is None else key_prefix
    stamps = blob[prefix + "epochs"]
    order = np.argsort(stamps)
    np.testing.assert_array_equal(stamps[order], ids)
    truth = blob[prefix + "truth"][order]
    predicted = blob[key_prefix + pred][order]
    assert truth.shape == predicted.shape == (len(ids), 2) and np.isfinite(predicted).all()
    np.testing.assert_allclose(truth, reference, rtol=0, atol=4e-6)
    # The archived arrays retain full precision. Registry CSV coordinates are rounded.
    return np.linalg.norm(predicted.astype(float)-truth.astype(float), axis=1)


def recipes(data):
    errors, val_summary = {}, {}
    for name, family in ROSTER:
        root = F / name
        spatial, chrono = "spatial.npz", "chronology.npz"
        if name in ("combined-history", "host-metric", "host-posterior"):
            spatial, chrono = "predictions.npz", "chronology-predictions.npz"
        elif name in ("scratch", "synthetic"):
            root = F / "host-sim-metric"
            spatial, chrono = [f"{name}-{part}-predictions.npz" for part in ("spatial", "chrono")]
        elif name in ("host-domain", "host-fading", "host-ot", "host-sim-metric-extended"):
            spatial = "spatial-predictions.npz"
            chrono = ("chronology" if name == "host-ot" else "chrono") + "-predictions.npz"
        elif name in ("host-group-risk", "host-stable-subspace", "host-geometric-loss"):
            chrono = "chrono.npz"
        if name in ("host-metric", "host-posterior"):
            chrono = spatial
        s = archive(root / spatial)
        c = s if spatial == chrono else archive(root / chrono)
        prefix = "chronology_" if chrono == spatial else ""
        out = {S: aligned(s, data, S), C: aligned(c, data, C, "chronology" if prefix else "pred",
                                                  prefix, key_prefix="")}
        valfile = root / spatial
        if name in SUMMARY:
            valfile = root / "selection.json"
            recipe_key, metric_key = SUMMARY[name]
            metric = read_json(valfile)[recipe_key][metric_key]
            assert metric["count"] == 29
            val_summary[name] = [metric["p50"], metric["p95"]]
        elif name == "host-metric":
            valfile = root / "validation-predictions.npz"
            out[V] = aligned(archive(valfile), data, V)
        elif name == "host-link-erasures":
            valfile = F / "host-erasure-replay/reserved.csv"
            replay = read_csv(valfile)
            by_id = {int(r["rf_elapsed_us"]): r for r in replay}
            assert set(by_id) == set(np.r_[data[V][0], data[S][0]]) and len(replay) == len(by_id)
            assert all(r["coordinate_frame_id"] == "0" for r in replay)
            np.testing.assert_allclose(xy([by_id[t] for t in s["epochs"]]), s["pred"], rtol=0, atol=1e-6)
            ref = archive(F / "host-motion-experts/spatial.npz")
            ref["val_pred"] = xy([by_id[t] for t in ref["val_epochs"]])
            out[V] = aligned(ref, data, V, prefix="val_")
            expected = read_json(root / "selection.json")["selected"]["metrics"]
            np.testing.assert_allclose(np.percentile(out[V], [50, 95]), [expected["p50"], expected["p95"]],
                                       rtol=0, atol=1e-6)
        else:
            out[V] = aligned(s, data, V, prefix="val_")
        SOURCES[name] = dict(family=family, validation=str(valfile.relative_to(F)),
                             validation_form="selected summary" if name in SUMMARY else "coordinates",
                             spatial=str((root/spatial).relative_to(F)), chronology=str((root/chrono).relative_to(F)))
        errors[name] = out
    return errors, val_summary


def walk_predictions(data, errors):
    oldpath = "host-walk-folds/predictions.npz"
    newpath = "host-location-ratio-walk/predictions.npz"
    localpath = "host-local-reconstruction/walk.npz"
    previous, newer, local = [archive(F / path) for path in (oldpath, newpath, localpath)]
    for blob in (previous, newer, local):
        np.testing.assert_array_equal(blob["block"], data[W][2])
    for name, blob, path, key in [
        ("host-ordinal", previous, oldpath, "previous"), ("host-motion-experts", previous, oldpath, "active"),
        ("host-link-erasures", newer, newpath, "erasure"), ("host-location-ratio", newer, newpath, "pred"),
        ("host-local-reconstruction", local, localpath, "pred")]:
        errors[name][W] = aligned(blob, data, W, key)
        SOURCES[name][W] = f"{path} [{key}]"
    np.testing.assert_allclose(previous["active"], newer["base"], atol=1e-5, rtol=0)
    np.testing.assert_allclose(newer["erasure"], local["incumbent"], atol=1e-5, rtol=0)
    # Regional-domain predictions and transported ordinal components also exist
    # per fold. Use exactly the host_ot.predict 3:1 blend fixed on validation.
    cfg = read_json(F / "host-ot/selection.json")["selected"]
    assert (cfg["width"], cfg["frac"]) == (.55, .65)
    domain, ot = [], []
    for b in range(4):
        base = F / f"host-walk-folds/block{b}"
        d, o = [archive(base / p) for p in ("predictions.npz", "ordinal_predictions.npz")]
        target = data[W][0][data[W][2] == b]
        for blob in (d, o):
            np.testing.assert_array_equal(blob["epochs"], target)
            np.testing.assert_allclose(blob["truth"], data[W][1][data[W][2] == b], rtol=0, atol=4e-6)
        domain.extend(d["pred"])
        ot.extend(.75*o["transported"] + .25*d["pred"])
    for name, prediction, description in [
        ("host-domain", domain, "host-walk-folds/block{0..3}/predictions.npz [pred]"),
        ("host-ot", ot, "0.75 * block{0..3}/ordinal_predictions.npz [transported] + 0.25 * domain, host-walk-folds")]:
        errors[name][W] = aligned(dict(previous, pred=np.asarray(prediction)), data, W)
        SOURCES[name][W] = description


def summarize(vec):
    med, tail = np.percentile(vec, [50, 95])
    return dict(n=len(vec), p50_m=med, p95_m=tail, score_m=med+.25*tail, within_one_m=int(sum(vec <= 1.)))


def resamples(labels, rng, exact=False):
    blocks = [np.flatnonzero(labels == b) for b in np.unique(labels)]
    size = len(blocks)
    draws = itertools.product(range(size), repeat=size) if exact else rng.integers(size, size=(DRAWS, size))
    return [np.concatenate([blocks[i] for i in draw]) for draw in draws]


def rank_agreement(a, b):
    x, y = rankdata(a), rankdata(b)
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def interval(x):
    return np.quantile(x, [.025, .975]).tolist()


def association(names, metrics, target, field, val_draws, target_draws):
    a = np.array([metrics[n][V]["score_m"] for n in names])
    b = np.array([metrics[n][target][field] for n in names])
    ij = np.triu_indices(len(names), 1)
    diff = np.sign(a[ij[0]]-a[ij[1]]) * np.sign(b[ij[0]]-b[ij[1]])
    result = dict(spearman=rank_agreement(a,b), pairs=len(diff), concordant=int(sum(diff>0)),
                  discordant=int(sum(diff<0)), tied=int(sum(diff==0)),
                  validation_order=[names[i] for i in np.argsort(a)],
                  outcome_order=[names[i] for i in np.argsort(b)])
    # Keep the opposing partition fixed. The two registries may share epochs.
    # These perturbation ranges are deliberately conditional, not joint CIs.
    for key, fixed, draws in (("validation", b, val_draws), ("outcome", a, target_draws)):
        if draws is not None:
            ranks = rankdata(draws, axis=1)
            center = ranks - ranks.mean(axis=1, keepdims=True)
            f = rankdata(fixed) - rankdata(fixed).mean()
            scale = np.linalg.norm(center, axis=1)*np.linalg.norm(f)
            valid = scale > 0
            ratios = (center[valid] @ f)/scale[valid]
            result[key+"_cluster_rho_range"] = interval(ratios) if len(ratios) else None
            result[key+"_defined_draws"] = int(valid.sum())
    return result


def main():
    data, details = registry()
    errors, summaries = recipes(data)
    walk_predictions(data, errors)
    metrics = {n: {p: summarize(x) for p, x in partitions.items()} for n, partitions in errors.items()}
    for n, (med, tail) in summaries.items():
        metrics[n][V] = dict(n=29, p50_m=med, p95_m=tail, score_m=med+.25*tail)
    complete = [n for n, _ in ROSTER if V in errors[n]]
    representatives = {}
    for n in complete:
        representatives.setdefault(SOURCES[n]["family"], n)
    ordinal = [n for n in complete if SOURCES[n]["family"] == "ordinal comparisons"]
    walk = [n for n, _ in ROSTER if W in errors[n]]
    panels = dict(family_representatives=list(representatives.values()), all_exact_recipes=complete,
                  ordinal_refinements=ordinal, exact_walk=[n for n in walk if n in complete],
                  walk_including_validation_summaries=walk, all_including_validation_summaries=list(errors))

    rng = np.random.default_rng(SEED)
    samples = {p: resamples(group, rng, exact=p in (C, W)) for p, (_, _, group) in data.items()}
    simulated = {}
    allnames = {}
    for part, draws in samples.items():
        names = [n for n in errors if part in errors[n]]
        allnames[part] = names
        matrix = np.array([errors[n][part] for n in names])
        quantiles = np.asarray([np.percentile(matrix[:, draw], [50, 95], axis=1) for draw in draws])
        simulated[part] = {"p50_m": quantiles[:,0], "score_m": quantiles[:,0]+.25*quantiles[:,1]}
    def simulated_scores(names, part, field):
        if not set(names).issubset(allnames[part]):
            return None
        return simulated[part][field][:, [allnames[part].index(n) for n in names]]

    ordering = {}
    for label, names in panels.items():
        targets = [S, C, W] if "walk" in label else [S, C]
        ordering[label] = {}
        for p in targets:
            ordering[label][p] = {field: association(names, metrics, p, field,
                simulated_scores(names, V, "score_m"), simulated_scores(names, p, field))
                for field in ("p50_m", "score_m")}

    base, prev = "host-link-erasures", "host-motion-experts"
    stability = {}
    for p, (_, _, labels) in data.items():
        delta = simulated_scores([base, prev], p, "score_m")
        med = simulated_scores([base], p, "p50_m")[:, 0]
        leftout = []
        for k in np.unique(labels):
            keep = labels != k
            leftout.append(summarize(errors[base][p][keep])["score_m"] -
                           summarize(errors[prev][p][keep])["score_m"])
        stability[p] = dict(incumbent_median_cluster_range_m=interval(med),
            incumbent_minus_predecessor_score_m=metrics[base][p]["score_m"]-metrics[prev][p]["score_m"],
            paired_cluster_score_change_range_m=interval(delta[:,0]-delta[:,1]),
            leave_one_cluster_out_score_change_range_m=[min(leftout), max(leftout)],
            leave_one_cluster_out_incumbent_favored=sum(d<0 for d in leftout),
            clusters=len(leftout), resamples=len(delta))
    target = np.sort(errors[base][S])
    verified = read_json(HERE / "verified-host-benchmarks.json")
    for p in (S,C):
        for n in (prev,base,"host-location-ratio"):
            np.testing.assert_allclose(metrics[n][p]["p50_m"], verified[p][n]["median"], rtol=0, atol=1e-6)
    protocol = read_json(F / "host-sim-metric/protocol.json")
    assert hashlib.sha256((F / "spatial-split.csv").read_bytes()).hexdigest() == protocol["spatial_split_sha256"]
    assert protocol["spatial_overlap_frames"] == protocol["chrono_overlap_frames"] == 0
    methods_by_block = {n: [summarize(errors[n][W][data[W][2] == b]) for b in range(4)]
                        for n in walk}
    results = dict(
        scope="Frozen field outing, survey frame 0. A retrospective audit of recorded outputs. No estimator fitted, reselected or deployed.",
        sampling="Existing HOST_ITERATIONS matched-results table (15 rows), plus both additional methods with published four-block estimates. This bounded historical roster predates this audit and is not a census of the 140+ investigations. Source report and model development already saw outcomes.",
        deduplication="First point-complete published row per architectural lineage, in table order. Initializations, training schedules, RF calibrations, blended reference weightings and the erasure correction remain in their parent lineages. Separate recipe panel counts one frozen ensemble per named row. Replay copies, standalone controls, individual seeds and grid trials never receive extra votes.",
        eligibility="Primary requires per-fix coordinates at all 29/38/59 epochs from the named archive or verified reserved replay. Five selected validation summaries have no per-fix validation coordinates in the named primary output; their ranks enter sensitivity panels only. Results include both target median and the same median + 0.25 P95 score used here to rank validation. Historical within-recipe selection criteria varied.",
        uncertainty="Matched resampling across models within a partition. Validation and spatial resample 14 complete 2 m cells with replacement, 4000 draws each. Later walk enumerates 4^4 draws of 15 s consecutive groups (last 14 s); whole walk enumerates 4^4 draws of its four 45 s refit blocks. Each rho range varies one partition while holding the other ordering fixed. Descriptive sensitivity conditional on recipes and this visit. Four time blocks cannot establish between-walk uncertainty. Pair counts share fixes and models.",
        sampling_seed=SEED, source_root=str(F.relative_to(ROOT)), sources=SOURCES, panels=panels,
        registry=details, registry_sha256=protocol["spatial_split_sha256"], metrics=metrics,
        ordering=ordering, walk_scores_by_block=methods_by_block, incumbent_stability=stability,
        one_metre=dict(n=len(target), within=int(sum(target<=1)), central_errors_m=target[18:20].tolist(),
                       median_m=np.median(target), p95_m=np.quantile(target,.95), p99_m=np.quantile(target,.99),
                       max_m=target[-1], exact_recipes_at_target=sum(metrics[n][S]["p50_m"]<=1 for n in complete),
                       total_exact=len(complete)),
        interpretation=[
            "The five primary families agree on 8/10 spatial median orderings and 9/10 late-walk orderings. In the five recipes also carrying exact four-block results, validation and pooled walk median ranks have zero Spearman correlation. Those five walk recipes represent only two primary architectural lineages.",
            "The erasure correction gains 0.029 m over its predecessor on the validation selection score. Omitting one validation cell at a time favors the correction in 8 of 14 deletions. Eight of 38 incumbent spatial errors are within one metre; the two central errors are 1.730 and 1.863 m.",
            "Use the 29 to screen broad differences. Calculate paired changes by validation cell before interpreting small improvements. Additional training-only purged time-block and spatial-cell refits can measure transfer and rank stability before freezing a candidate. Fit interpolation and all transformations within each training fold. This prospective check has no measured selection gain here.",
            "Inspect training support inside and outside the anchor polygon and report block-specific performance. The spatial benchmark, late walk and quarter-walk refits have different training support and share observations; none is a fresh independent outing. Do not tune weights, recipes or selection rules on their reported rankings."
        ],
        reproduce="python $ARCHIVE/analysis/standard_validation_audit.py")
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False, default=lambda x: x.item())+"\n")


if __name__ == "__main__":
    main()
