"""Estimate motion from hopping CSI and route query/reference comparisons by state."""
import json
from collections import Counter
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from host_ordinal import Compare, SEEDS, inputs, refs, invert, report
from host_sim_metric import FIELD, prepared
from host_overlap_flow import load

OUT = FIELD / "host-motion-experts"
STEPS = 110


def motion_gate(z, labels, train, train_xy):
    """Kernel probability from RF overlap features, trained on fold-exclusive motion labels."""
    low, center, high = np.nanquantile(z[train], [.1,.5,.9], axis=0)
    scale = np.maximum((high-low)/2.56,.025)
    x = np.clip((np.where(np.isfinite(z), z, center)-center)/scale, -5, 5)
    dist = cdist(x, x[train], "sqeuclidean") / x.shape[1]
    k = np.exp(-dist/(2*1.4**2))
    cells = np.floor(train_xy/2).astype(int)
    count = Counter(map(tuple, cells))
    penalty = .12*np.sqrt([count[tuple(c)] for c in cells])
    mu = labels.mean()
    weights = solve(k[train]+np.diag(penalty), labels-mu, assume_a="pos")
    return np.clip(k@weights+mu, .02, .98), dict(weights=weights, training_features=x[train],
                                                mean=mu, center=center, scale=scale)


def fit_heads(tag, x, xy, stamps, train, moving, queries, *, source_dir=FIELD/"host-ordinal",
              target_dir=OUT, names=("original","all","stationary","moving")):
    trxy = xy[train].numpy()
    weights, all_refs, nearby = refs(trxy, stamps[train])
    results = {name:[] for name in names}
    for seed in SEEDS:
        initial = torch.load(source_dir/f"{tag}-{seed}-200.pt", weights_only=True)
        for name in results:
            net = Compare(x.shape[-1])
            net.load_state_dict(initial)
            if name != "original":
                torch.manual_seed(seed+3)
                rng = np.random.default_rng(seed+3)
                optimizer = torch.optim.AdamW(net.parameters(), lr=.00032, weight_decay=.01)
                q_weights = weights.copy()
                if name in ("stationary","moving"):
                    q_weights *= (moving == (name=="moving"))
                q_weights /= q_weights.sum()
                for _ in range(STEPS):
                    q = rng.choice(len(train), 160, p=q_weights)
                    ref = []
                    for n, i in enumerate(q):
                        candidates = nearby[i] if n%2==0 and len(nearby[i]) else all_refs[i]
                        ref.append(rng.choice(candidates))
                    # Any training motion state can contribute references to either query expert.
                    a,b = train[q],train[ref]
                    rf = torch.cat((x[a],x[b]))
                    embedding = net.single(rf+.035*torch.randn_like(rf))
                    sign, offset, sigma = net.compare(*embedding.chunk(2))
                    delta = xy[a]-xy[b]
                    loss = F.binary_cross_entropy_with_logits(sign,(delta/.6).sigmoid())
                    loss += .36*(sigma.log()+torch.log1p(.5*((delta-offset)/sigma)**2)).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),4)
                    optimizer.step()
                torch.save(net.state_dict(), target_dir/f"{tag}-{seed}-{name}.pt")
            net.eval()
            results[name].append(invert(net,x,train,queries,trxy,weights))
    return {name:np.mean(preds,0) for name,preds in results.items()}


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    report_by_fold = {}
    for tag, chrono in (("spatial",False),("chronology",True)):
        data = prepared(chrono)
        measured = ~data["pseudo"]
        ids = np.flatnonzero(measured)
        roles = data["role"][measured]
        train = np.flatnonzero(roles=="train")
        val = np.flatnonzero(roles=="validation")
        test = np.flatnonzero(roles=="test")
        queries = np.r_[val,test] if not chrono else test
        stamps, gate_roles, _, z, velocities, audit = load(chrono)
        np.testing.assert_array_equal(stamps,data["t"][measured])
        np.testing.assert_array_equal(gate_roles,roles)
        minimum_gap = np.abs(stamps[train,None]-stamps[queries]).min()/1e6
        assert minimum_gap>=1.
        train_xy = data["xy"][ids[train]].numpy()
        # The only use of RTK velocity is supervised labels for the measured training rows.
        moving = np.linalg.norm(velocities[train],axis=-1)>=.25
        del velocities
        p, gate_model = motion_gate(z, moving.astype(float), train, train_xy)
        np.savez_compressed(OUT/f"{tag}-gate.npz", **gate_model, train_epochs=stamps[train])
        x = inputs(data,ids[train])
        heads = fit_heads(tag,x,data["xy"],data["t"],ids[train],moving,ids[queries])
        gate = p[queries,None]
        constant = moving.mean()
        weighted = {"all":heads["all"],
            "equal":.5*(heads["stationary"]+heads["moving"]),
            "constant":constant*heads["moving"]+(1-constant)*heads["stationary"],
            "rf_gate":gate*heads["moving"]+(1-gate)*heads["stationary"]}
        with np.load(FIELD/"host-ot"/f"{tag}-predictions.npz") as ref:
            np.testing.assert_array_equal(stamps[test],ref["epochs"])
            prior = ref["pred"]
            if not chrono:
                np.testing.assert_array_equal(stamps[val],ref["val_epochs"])
                prior = np.concatenate((ref["val_pred"],prior))
        # Correct the same comparator term in the existing position ensemble for every control.
        candidates = {"unchanged":prior}
        for name, value in weighted.items():
            candidates[name] = prior+.75*(value-heads["original"])
        if not chrono:
            val_xy = data["xy"][ids[val]].numpy()
            scores = {name:report(arr[:len(val)],val_xy) for name,arr in candidates.items()}
            selected = min(scores,key=lambda name:scores[name]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=selected,validation=scores),indent=2)+"\n")
        test_xy = data["xy"][ids[test]].numpy()
        score = {name:report(arr[-len(test):], test_xy) for name,arr in candidates.items()}
        raw = {name:report(arr[-len(test):], test_xy) for name,arr in heads.items()}
        audit.update(training_static=int((~moving).sum()),training_moving=int(moving.sum()),
                     min_support_query_seconds=float(minimum_gap),training_fraction_moving=constant,
                     test_gate_quantiles=np.quantile(gate[-len(test):],[0,.1,.5,.9,1]).tolist(),
                     test_n=len(test))
        extra = {}
        if not chrono:
            extra=dict(val_epochs=stamps[val], val_truth=val_xy, val_pred=candidates[selected][:len(val)],
                       val_gate=gate[:len(val)].ravel())
            audit["validation_gate_quantiles"]=np.quantile(gate[:len(val)],[0,.1,.5,.9,1]).tolist()
        np.savez_compressed(OUT/f"{tag}.npz",epochs=stamps[test],truth=test_xy,pred=candidates[selected][-len(test):],
            gate=gate[-len(test):].ravel(), **{f"pred_{n}":a[-len(test):] for n,a in candidates.items()},**extra)
        report_by_fold[tag]=dict(selected=selected,position=score,raw_experts=raw,audit=audit)
        print(tag,selected,{k:round(v["p50"],3) for k,v in score.items()},flush=True)
        (OUT/"results.json").write_text(json.dumps(report_by_fold,indent=2)+"\n")


if __name__=="__main__":
    main()
