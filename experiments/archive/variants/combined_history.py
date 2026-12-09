"""Fit one-second field fingerprints using safeguarded interpolation labels."""
import csv
import json
from collections import Counter
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from calibrate_rssi import descriptors, evaluate
from history_rf import signal_features

ROOT = Path.cwd() / "spatial"
OUT = ROOT / "combined-history"
FRAME = 25000
DEPTH = 40
MIXES = (
    {"signal":1., "fading":.35},
    {"signal":1., "fading":.35, "channels":.15},
    {"signal":1., "fading":.35, "shape":.15},
    {"signal":1., "fading":.35, "channels":.15, "shape":.15},
)
ROLES = ("train", "validation", "test", "buffer")


def features(signal, valid, channel, shape):
    keep = np.where(valid, signal, np.nan)
    low, middle, high = np.nanpercentile(keep,[15, 50, 85], axis=0)
    if not np.isfinite(middle).all():
        return None
    fading = np.r_[signal_features(high), high-low]
    bands = []
    for low_ch, high_ch in [(1, 3), (4, 6), (7, 9), (10, 11)]:
        use = (channel >= low_ch) & (channel <= high_ch)
        for a in range(4):
            samples = signal[use & valid[:, a], a]
            bands.append((np.median(samples)-middle[a])*len(samples)/(len(samples)+2) if len(samples) else 0.)
    csi = np.stack([np.median(shape[valid[:,a],a,:], axis=0) for a in range(4)])
    return dict(signal=signal_features(middle), fading=fading, channels=bands, shape=csi.ravel())


def load_sources():
    split = ROOT / "spatial-split.csv"
    with split.open() as f:
        records = {int(row["elapsed_us"]): (row["role"], False) for row in csv.DictReader(f)}
    with np.load(ROOT / "dense-training/training-labels.npz") as saved:
        training = {int(ts): xy for ts,xy in zip(saved["epochs"], saved["xy"])}
        for ts in saved["epochs"][saved["interpolated"]]:
            assert int(ts) not in records
            records[int(ts)] = ("train", True)
    paths = json.loads((ROOT / "field-splits.json").read_text())["splits"]["all"]
    rows = []
    used = {r:set() for r in ROLES}
    rejected = []
    for path in paths:
        with np.load(path) as d:
            ts = d["elapsed_us"]
            seen = d["mask"][:,:4]
            rssi = np.rint(d["meta"][:,:4,0]*100)
            channel = d["channel"]
            raw = d["raw"][:,:4]
        shape = np.concatenate([descriptors(raw[i:i+256]) for i in range(0,len(raw),256)])
        ordered = np.array([i for i,t in enumerate(ts) if t in records])
        ordered = sorted(ordered,key=lambda i:records[ts[i]][1])
        for i in ordered:
            t = ts[i]
            role, supplemental = records[t]
            start = i
            while start > 0 and i-start+1 < DEPTH and ts[start]-ts[start-1]==FRAME:
                start -= 1
            w = slice(start,i+1)
            frames = set(ts[w])
            if supplemental and any(frames & used[r] for r in ("test","validation","buffer")):
                rejected.append(int(t))
                continue
            used[role].update(frames)
            if role == "buffer":
                continue
            assert i-start+1 >= 16
            feat = features(rssi[w], seen[w], channel[w], shape[w])
            assert feat is not None
            rows.append((int(t),role,supplemental,feat,i-start+1))
    for i,a in enumerate(ROLES):
        for b in ROLES[i+1:]:
            assert used[a].isdisjoint(used[b])
    rows.sort()
    return rows, training, dict(rejected_supplementary=rejected,role_frames={r:len(s) for r,s in used.items()},
                                pairwise_shared_frames=0,split_sha256=sha256(split.read_bytes()).hexdigest())


def reference(times, role):
    with (ROOT / "spatial-split.csv").open() as f:
        by_time={int(r["elapsed_us"]):[float(r["x_m"]),float(r["y_m"])]
                 for r in csv.DictReader(f) if r["role"]==role}
    return np.array([by_time[t] for t in times])


def transform(v, center, scale, name):
    v = (v-center)/scale
    return (v if name == "signal" else np.clip(v,-6.,6.)) / np.sqrt(v.shape[-1])


def infer(model, rows):
    z = np.concatenate([transform(np.array([r[b] for r in rows]), model[b+"_center"], model[b+"_scale"], b)
                        * np.sqrt(w) for b,w in zip(model["blocks"],model["block_weights"])],axis=1)
    distances = cdist(z,model["template"],"sqeuclidean")
    return np.exp(-distances/(2*model["width"]**2)) @ model["weights"] + model["trend"]


def main():
    OUT.mkdir(exist_ok=True)
    rows, targets, audit = load_sources()
    epochs = np.array([r[0] for r in rows])
    roles=np.array([r[1] for r in rows])
    train,val,test=[np.flatnonzero(roles==r) for r in ROLES[:3]]
    additional=np.array([r[2] for r in rows])[train]
    audit.update(training=int(len(train)), supplemental=int(additional.sum()), validation=len(val), test=len(test),
                 short_train_histories=int(sum(rows[i][4]<DEPTH for i in train)),short_test_histories=int(sum(rows[i][4]<DEPTH for i in test)))
    xy=np.stack([targets[t] for t in epochs[train]])
    valid_xy=reference(epochs[val],"validation")
    cells=[tuple(c) for c in np.floor(xy/2)]
    counts=Counter(cells)
    reg=np.sqrt([counts[c] for c in cells]) / np.where(additional,.35,1.)
    trend=xy.mean(axis=0)
    scaled,scalers={},{}
    for name in rows[0][3]:
        v=np.array([r[3][name] for r in rows])
        center=np.median(v[train],axis=0)
        q=np.percentile(v[train],[10,90],axis=0)
        scale=np.maximum((q[1]-q[0])/2.56,.025 if name=="shape" else 1.)
        if name=="signal":
            center,scale=0.,5.
        scalers[name+"_center"]=center
        scalers[name+"_scale"]=scale
        scaled[name]=transform(v,center,scale,name)
    best=None
    for mix in MIXES:
        z=np.concatenate([scaled[b]*np.sqrt(w) for b,w in mix.items()],axis=1)
        d2=cdist(z[train],z[train],"sqeuclidean")
        val_d2=cdist(z[val],z[train],"sqeuclidean")
        for width in (.65,1.05,1.7):
            gram=np.exp(-d2/(2*width**2))
            val_k=np.exp(-val_d2/(2*width**2))
            for ridge in (.015,.07,.25):
                w=solve(gram+np.diag(ridge*reg),xy-trend,assume_a="pos")
                pred=val_k @ w + trend
                stats=evaluate(pred,valid_xy)
                if best is None or stats["selection_score"] < best[0]:
                    cfg=dict(mix=mix,ridge=ridge,width=width,validation=stats)
                    model=dict(blocks=list(mix),block_weights=list(mix.values()),width=width,
                               trend=trend,template=z[train],weights=w,**scalers)
                    best=(stats["selection_score"],cfg,model,pred)
    _,cfg,model,vpred=best
    (OUT/"selection.json").write_text(json.dumps(dict(audit=audit,selection=cfg),indent=2))
    np.savez_compressed(OUT/"model.npz",**model)
    pred=infer(model,[rows[i][3] for i in test])
    truth=reference(epochs[test],"test")
    stats=evaluate(pred,truth)
    np.savez_compressed(OUT/"predictions.npz",epochs=epochs[test],truth=truth,pred=pred,
                        val_epochs=epochs[val],val_pred=vpred,val_truth=valid_xy)
    (OUT/"results.json").write_text(json.dumps(dict(audit=audit,selection=cfg,test=stats),indent=2))
    print(audit,cfg,stats,flush=True)


if __name__=="__main__":
    main()
