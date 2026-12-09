"""Predeclared purged quarter-walk transfer check for both frozen field recipes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

import host_domain_capture as domain
import host_ordinal as ordinal
import host_ot as transport
from host_sim_metric import FIELD, pack, prepared

OUT = FIELD / "host-walk-folds"
WALK = FIELD / "walk-truth.csv"
GAP = 5000000
FRAME = 25000
OFF = 5000


def save_json(path, item):
    path.write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")


def registry():
    with WALK.open() as f:
        rows = list(csv.DictReader(f))
    ts = np.array([int(r["elapsed_us"]) - OFF for r in rows])
    np.testing.assert_array_equal(ts, np.arange(ts[0], ts[-1] + 1, 1000000))
    assert all(r["source"] == "RTK_FIXED" and r["fix"] == "4" for r in rows)
    return ts, np.array([np.hypot(float(r["vx_mps"]), float(r["vy_mps"])) for r in rows])


def declare():
    ts, _ = registry()
    protocol = dict(walk_solution_start_us=int(ts[0])+OFF, walk_solution_end_us=int(ts[-1])+OFF,
        blocks=[b.tolist() for b in np.split(ts, 4)], endpoint_gap_us=GAP,
        history_frames=40, minimum_contiguous_frames=16,
        fits=["200-step ordinal + regional domain prior (3:1)",
              "reference OT width 0.55, fraction 0.65, then +0.75*(110-step continued - baseline ordinal)"],
        strata=["all", "outside two earlier test registries", "speed <0.25", "0.25<=speed<1",
                "speed >=1", "inside surveyed convex hull incl edge", "outside surveyed hull"],
        use="Same-outing blocked interpolation diagnostic; date, route, clock and velocity excluded from model inputs.")
    p = OUT / "protocol.json"
    if p.exists():
        assert json.loads(p.read_text()) == protocol
    else:
        save_json(p, protocol)
    return protocol


def frame_history(t, available):
    history = set()
    for dt in range(40):
        s = t - FRAME * dt
        if s not in available:
            break
        history.add(s)
    assert len(history) >= 16
    return history


def parts(captures, block, protocol):
    test_ts = set(protocol["blocks"][block])
    lo, hi = min(test_ts), max(test_ts)
    train, test, tr_frames, te_frames = [], [], set(), set()
    min_endpoint = np.inf
    source_train, source_test = set(), set()
    counts = {}
    for cap in captures:
        count = 0
        available = cap["ts"]
        complete = np.array(sorted(available))
        file_paths = json.loads((FIELD / "field-splits.json").read_text())["splits"]["all"]
        file_path = next(p for p in file_paths if Path(p).parent.name == cap["name"])
        with np.load(file_path) as inp:
            all_meas = inp["elapsed_us"][np.isfinite(inp["target"]).all(axis=1)]
        for row in cap["rows"]:
            t, _, pseudo = row[:3]
            if t in test_ts and not pseudo:
                test.append((t, "test", *row[2:]))
                te_frames.update(frame_history(t, available))
                source_test.add((cap["name"], t))
            elif t < lo - GAP or t > hi + GAP:
                train.append(row)
                tr_frames.update(frame_history(t, available))
                train_source = [t]
                if pseudo:
                    idx = all_meas.searchsorted(t)
                    assert 0 < idx < len(all_meas)
                    train_source = all_meas[idx-1:idx+1]
                    assert train_source[1] - train_source[0] <= 1050000
                    assert not set(train_source) & test_ts
                if complete.min() <= hi and complete.max() >= lo:
                    for endpoint in train_source:
                        min_endpoint = min(min_endpoint,
                            np.min(np.abs(np.asarray(list(test_ts)) - endpoint)))
                source_train.update((cap["name"], int(endpoint)) for endpoint in train_source)
                count += 1
        counts[cap["name"]] = count
    assert {r[0] for r in test} == test_ts and len(test) == len(test_ts)
    assert tr_frames.isdisjoint(te_frames)
    assert source_train.isdisjoint(source_test)
    train_q = np.array([r[0] for r in train])
    test_q = np.array(sorted(test_ts))
    min_q = np.abs(train_q[:,None] - test_q).min()
    assert min_q > GAP
    audit = dict(train_rows_by_capture=counts, train_measured=sum(not r[2] for r in train),
                 train_interpolated=sum(r[2] for r in train), test_measured=len(test_ts),
                 distinct_training_raw_frames=len(tr_frames), distinct_held_raw_frames=len(te_frames),
                 shared_raw_frames=len(tr_frames & te_frames), shared_truth_endpoints=len(source_train & source_test),
                 min_truth_source_gap_s=float(min_endpoint)/1e6, min_label_center_gap_s=float(min_q)/1e6)
    sub = OUT / f"block{block}"
    sub.mkdir(exist_ok=True)
    save_json(sub / "audit.json", audit)
    return [dict(name=sub.name, rows=test, ts=te_frames),
            dict(name="training", rows=train, ts=tr_frames)]


def fit_domain(captures, blocks, protocol):
    domain.WORK = OUT
    sim = prepared(sim=True)
    big = domain.extend.extended_sim()
    sim_stats, _ = domain.summarize(sim)
    for block in blocks:
        domain.fit_k(0, parts(captures, block, protocol), sim, big, sim_stats)


def continuation(net, x, xy, train, w, all_refs, nearby, seed):
    # Same all-state continuation selected in host_motion_experts.fit_heads.
    torch.manual_seed(seed + 3)
    rng = np.random.default_rng(seed + 3)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00032, weight_decay=.01)
    q_weights = w.copy()
    q_weights /= q_weights.sum()
    for _ in range(110):
        query = rng.choice(len(train), 160, p=q_weights)
        ref = [rng.choice(nearby[i] if n%2 == 0 and len(nearby[i]) else all_refs[i])
               for n, i in enumerate(query)]
        a, b = train[query], train[ref]
        rf = torch.cat((x[a], x[b]))
        embedding = net.single(rf + .035 * torch.randn_like(rf))
        sign, offset, sigma = net.compare(*embedding.chunk(2))
        delta = xy[a] - xy[b]
        loss = F.binary_cross_entropy_with_logits(sign, (delta/.6).sigmoid())
        loss += .36 * (sigma.log() + torch.log1p(.5*((delta-offset)/sigma)**2)).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 4)
        optimizer.step()
    net.eval()


def fit_ordinal(captures, blocks, protocol):
    for block in blocks:
        held, other = parts(captures, block, protocol)
        dest = OUT / held["name"]
        data = pack(sorted(held["rows"] + other["rows"], key=lambda r:r[0]))
        train = np.flatnonzero((data["role"]=="train") & ~data["pseudo"])
        query = np.flatnonzero(data["role"]=="test")
        ordinal.OUT = dest
        original = ordinal.fit(data, query, (200,), save="ordinal")[200]
        xy = data["xy"][train].numpy()
        x = ordinal.inputs(data, train)
        weights, all_refs, nearby = ordinal.refs(xy, data["t"][train])
        stamps, features = transport.load(data, False)
        index = {int(t):i for i,t in enumerate(stamps)}
        def embed(indices):
            return features[[index[int(t)] for t in data["t"][indices]]]
        train_z, query_z = embed(train), embed(query)
        td = cdist(train_z,train_z, "sqeuclidean")/train_z.shape[-1]
        bw = np.median(td[~np.eye(len(train_z), dtype=bool)])
        qd = cdist(query_z, train_z, "sqeuclidean")/train_z.shape[-1]
        local = np.exp(-qd/max(1e-8,bw*.55**2)) * weights[None]
        local /= local.sum(1, keepdims=True)
        quality = .35*weights[None] + .65*local
        continued, transported = [], []
        for seed in ordinal.SEEDS:
            net = ordinal.Compare(x.shape[1])
            net.load_state_dict(torch.load(dest/f"ordinal-{seed}-200.pt", weights_only=True))
            net.eval()
            transported.append(transport.weighted_invert(net,x,train,query,xy,quality))
            continuation(net, x, data["xy"], train, weights, all_refs, nearby, seed)
            continued.append(ordinal.invert(net, x, train, query, xy, weights))
            torch.save(net.state_dict(), dest/f"ordinal-{seed}-310.pt")
        np.savez_compressed(dest/"ordinal_predictions.npz", epochs=data["t"][query],
                truth=data["xy"][query].numpy(), original=original, transported=np.mean(transported,0),
                continued=np.mean(continued,0), nearest_support_m=cdist(data["xy"][query].numpy(),xy).min(1))
        print("ordinal complete", block, flush=True)



def aggregate():
    epochs, speed = registry()
    previous, active, truth, nearest = [], [], [], []
    audits = []
    for block, target in enumerate(np.split(epochs, 4)):
        dst = OUT / f"block{block}"
        audits.append(json.loads((dst / "audit.json").read_text()))
        with np.load(dst / "ordinal_predictions.npz") as o, np.load(dst / "predictions.npz") as dom:
            np.testing.assert_array_equal(target, o["epochs"])
            np.testing.assert_array_equal(target, dom["epochs"])
            np.testing.assert_array_equal(o["truth"], dom["truth"])
            previous.append(.75*o["original"] + .25*dom["pred"])
            active.append(.75*(o["transported"] + o["continued"] - o["original"]) + .25*dom["pred"])
            truth.append(o["truth"])
            nearest.extend(o["nearest_support_m"])
    previous, active, truth = map(np.concatenate, (previous, active, truth))
    nearest = np.array(nearest)
    site = json.loads((FIELD / "layout.json").read_text())
    with WALK.open() as f:
        truth_site = np.array([[float(row["x_m"]),float(row["y_m"])] for row in csv.DictReader(f)])
    np.testing.assert_allclose(truth_site, truth, rtol=0, atol=4e-6)
    inside = Delaunay(np.array(site["anchors"])[:,:2]).find_simplex(truth, tol=1.e-8) >= 0
    previous_epochs = set()
    for name, expected in (("spatial",38), ("chronology",59)):
        with np.load(FIELD / "host-ordinal" / f"{name}.npz") as f:
            assert len(f["epochs"]) == expected
            previous_epochs.update(f["epochs"])
    separate = ~np.isin(epochs, list(previous_epochs))
    fold = np.repeat(np.arange(4), 45)
    # Velocity and inside/outside enter this scoring routine after predictions are frozen.
    np.savez_compressed(OUT/"predictions.npz", epochs=epochs, truth=truth, previous=previous, active=active,
                        block=fold, inside=inside, speed=speed, distinct_test=separate, nearest_support_m=nearest)
    def score(mask):
        if not np.any(mask): return dict(count=0)
        base, new = [np.linalg.norm(p[mask]-truth[mask], axis=1) for p in (previous, active)]
        return dict(count=len(base), earlier=ordinal.report(previous[mask],truth[mask]),
            latest=ordinal.report(active[mask],truth[mask]), latest_wins=int(np.sum(new<base)),
            mean_paired_change_m=float((new-base).mean()),
            nearest_measured_training_label_p50_m=float(np.median(nearest[mask])),
            nearest_measured_training_label_p95_m=float(np.percentile(nearest[mask],95)))
    groups = dict(all=np.ones(len(fold),bool), outside_prior_test_registries=separate,
                  speed_under_0p25=speed<.25, speed_0p25_to_1=(speed>=.25)&(speed<1),
                  speed_at_least_1=speed>=1, inside_anchors=inside, outside_anchors=~inside)
    pooled = {k:score(mask) for k,mask in groups.items()}
    by_fold = [{k:score((fold==block)&mask) for k,mask in groups.items()} for block in range(4)]
    planes = ConvexHull(np.array(site["anchors"])[:,:2]).equations
    def signed_support_displacement(points):
        return (points @ planes[:,:-1].T + planes[:,-1]).max(1)
    gt = signed_support_displacement(truth[~inside])
    displacements = {}
    for name, pred in (("earlier", previous), ("latest", active)):
        est = signed_support_displacement(pred[~inside])
        displacements[name] = dict(exterior_predicted_inside=int((est<=0).sum()),
            exterior_n=len(est), median_true_outward_displacement_m=float(np.median(gt)),
            median_predicted_displacement_m=float(np.median(est)),
            median_inward_shift_in_maximum_signed_edge_displacement_m=float(np.median(gt-est)))
    save_json(OUT/"results.json", dict(pooled=pooled,blocks=by_fold,leakage=audits,
                                      exterior_signed_edge_displacement=displacements))
    lines = ["# Four purged blocks of the marked field walk", "",
        "All four consecutive 45 s blocks were declared before fitting. Every measured label in the 180 s walk contributes exactly once. Each fold trains on eligible measured and safely interpolated labels from the other five captures and the remainder of this capture after purging over 5 s on both sides of the evaluated epochs. Each ensemble member is refitted. The site coordinate frame and the four surveyed anchor positions are shared. Every query uses up to one second of its own preceding RF frames. The models receive RF and surveyed anchor data. Ground-truth velocity and location are used for scoring strata.", "",
        "The earlier recipe is the fixed two-seed 200-step ordinal model blended 3:1 with the two-seed field-adapted synthetic domain model. The latest recipe also weights ordinal references by sliced Wasserstein distance and adds the selected 110-step continuation. Both use the settings fixed on the prior field validation. Model selection had already seen this outing. The restricted row removes any test epochs that appear in either previously reported test registry. Some of its epochs appeared in earlier training or validation. This check measures refit transfer across time blocks in one walk and one surveyed site.", "",
        "| Epochs | n | Earlier p50 | Latest p50 | Earlier p95 | Latest p95 | Earlier p99 | Latest p99 | Earlier max | Latest max | Earlier RMSE | Latest RMSE |", 
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def row(label, score_row):
        if score_row["count"] == 0: return f"| {label} | 0 |" + " — |"*10
        nums = [score_row[model][key] for key in ("p50","p95","p99","max","position_rmse") for model in ("earlier","latest")]
        return f"| {label} | {score_row['count']} | " + " | ".join(f"{v:.3f}" for v in nums) + " |"
    for b in range(4):
        lines.append(row(f"Block {b+1}", by_fold[b]["all"]))
    for k,v in pooled.items(): lines.append(row(k.replace("_"," "), v))
    lines += ["", "All distances are metres. The newest recipe reduced individual errors at " +
              f"{pooled['all']['latest_wins']} of 180 epochs. Median distance to the closest measured training label across folds was {pooled['all']['nearest_measured_training_label_p50_m']:.2f} m. Every fold had zero shared RF frames and zero shared truth endpoints. Each reported block stores its actual raw frame counts and minimum train–test time gap in audit.json.",
              "", f"The latest model placed {displacements['latest']['exterior_predicted_inside']} of {pooled['outside_anchors']['count']} truly exterior epochs inside the surveyed quadrilateral. For the exterior epochs the median maximum signed displacement from a surveyed edge was {np.median(gt):.2f} m outward. The median change from the true to the predicted maximum signed displacement was {displacements['latest']['median_inward_shift_in_maximum_signed_edge_displacement_m']:.2f} m inward. The nearest measured training label lay a median {pooled['outside_anchors']['nearest_measured_training_label_p50_m']:.2f} m from exterior test points and {pooled['inside_anchors']['nearest_measured_training_label_p50_m']:.2f} m from interior ones. The inside/outside counts combine several joined runs of positions in the same walk.",
              "", "Reproduce from the archive workspace by running the following commands.", "",
              "~~~sh", "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2",
              "driver=$ARCHIVE/variants/host_walk_folds.py",
              "python \"$driver\" declare", "python \"$driver\" domain",
              "python \"$driver\" ordinal", "python \"$driver\" score", "~~~", ""]
    (OUT/"README.md").write_text("\n".join(lines))
    for k, v in pooled.items():
        if v["count"]:
            print(k, v["count"], [round(v[m]["p50"],3) for m in ("earlier","latest")], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["declare","domain","ordinal","score"])
    p.add_argument("--folds", type=int, nargs="+", default=list(range(4)))
    args = p.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    protocol = declare()
    if args.mode == "declare": return
    if args.mode == "score":
        aggregate()
        return
    captures = domain.fileset()
    if args.mode == "domain": fit_domain(captures, args.folds, protocol)
    if args.mode == "ordinal": fit_ordinal(captures, args.folds, protocol)


if __name__ == "__main__":
    main()
