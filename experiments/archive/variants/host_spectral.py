"""One-second full-band Wi-Fi fingerprints on spatial and chronological field splits."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from calibrate_rssi import evaluate

ROOT = Path.cwd()
FIELD = ROOT / "spatial"
OUT = FIELD / "host-spectral"
FRAME = 25000
K = np.r_[np.arange(-26, 0), np.arange(2, 27)]
GROUPS = ("signal", "level", "shape", "corr", "diff")
MIXES = (
    dict(signal=1, level=.25, shape=.5),
    dict(signal=1, level=.25, shape=.25, corr=.35, diff=.15),
    dict(signal=1, level=.5, shape=1, corr=.6, diff=.3),
    dict(signal=.5, level=.5, shape=1.5, corr=.6),
)


def packet_features(raw, lengths):
    z = raw[..., 1:256:2].astype(np.float32) + 1j * raw[..., :256:2].astype(np.float32)
    l = z[..., K % 64]
    h = np.where((lengths >= 256)[...,None], z[...,64 + K % 64], l)
    ml = 20*np.log10(np.maximum(np.abs(l), 1.))
    mh = 20*np.log10(np.maximum(np.abs(h), 1.))
    level = np.stack([mh.mean(-1), ml.mean(-1), mh.std(-1), ml.std(-1)], -1)
    # Preserve every active HT magnitude. Relative LL/HT response distinguishes gain patterns.
    shape = mh - mh.mean(-1,keepdims=True)
    diff = ml - mh
    correlation = []
    for lag in (1, 3, 7, 11, 17, 23, 32, 40):
        usable = np.flatnonzero(np.isin(K+lag, K))
        a = h[..., usable]
        b = h[..., np.searchsorted(K, K[usable]+lag)]
        cross = a.conj()*b
        power = np.maximum((abs(a)**2).sum(-1)*(abs(b)**2).sum(-1), 1)
        correlation.append(np.abs(cross.sum(-1))/np.sqrt(power))
    return dict(shape=shape, level=level, diff=diff, corr=np.stack(correlation,-1))


def summarize(fields, seen, rssi, channel):
    count = np.stack([(seen & (channel == ch)[:,None]).sum(0) for ch in range(1,12)])
    # Shrink channel estimates toward their across-hop mean when packets are rare.
    output = {}
    for name, array in fields.items():
        prior = (array*seen[...,None]).sum(0) / np.maximum(seen.sum(0)[:,None],1)
        sums = []
        for ch in range(1, 12):
            which = channel == ch
            sums.append((array[which] * seen[which, :, None]).sum(0))
        sums = np.stack(sums)
        value = (sums + prior[None] * 1.5)/(count[...,None]+1.5)
        output[name] = value.transpose(1,0,2).reshape(4,-1)
    strength = np.where(seen, rssi, np.nan)
    quantiles = np.nanquantile(strength,[.15,.5,.85],axis=0)
    signal = np.c_[quantiles[1] - quantiles[1].mean(), quantiles[2] - quantiles[2].mean(),
                   quantiles[1]*.4, quantiles[2] - quantiles[0]]
    output["signal"] = signal
    return output


def load_registry(chrono):
    if chrono:
        splits = json.loads((ROOT/"field-splits.json").read_text())["splits"]
        return None, [(r, p) for r in ("train","test") for p in splits[r]]
    with (FIELD/"spatial-split.csv").open() as stream:
        labels = {int(r["elapsed_us"]):(r["role"],False,np.array([float(r["x_m"]),float(r["y_m"])]))
                  for r in csv.DictReader(stream)}
    with np.load(FIELD/"dense-training/training-labels.npz") as saved:
        for t,xy,pseudo in zip(saved["epochs"],saved["xy"],saved["interpolated"]):
            if pseudo:
                assert t not in labels
                labels[int(t)] = ("train",True,xy)
    paths = json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]
    return labels, [(None,p) for p in paths]


def chrono_labels(times, target, role):
    indexes = np.flatnonzero(np.isfinite(target).all(1))
    lookup = {int(times[i]):(role,False,target[i,:2]) for i in indexes}
    if role != "train":
        return lookup
    for i,j in zip(indexes,indexes[1:]):
        dt = (times[j]-times[i])/1e6
        if not 0 < dt <= 1.05:
            continue
        velocity = (target[j,:2]-target[i,:2])/dt
        if max(np.linalg.norm(v) for v in (velocity,target[i,2:],target[j,2:])) > 3:
            continue
        if np.linalg.norm(velocity - .5*(target[i,2:]+target[j,2:])) > .8:
            continue
        for n in np.flatnonzero((times >= times[i]+155000)&(times < times[j]-95000))[::8]:
            lookup[int(times[n])] = (role,True,target[i,:2]+(times[n]-times[i]-5000)*velocity/1e6)
    return lookup


def prepare(chrono):
    labels, paths = load_registry(chrono)
    rows = []
    used = {role:set() for role in ("train","validation","test","buffer")}
    for partition, path in paths:
        with np.load(path) as data:
            ts = data["elapsed_us"]
            seen = data["mask"][:,:4]
            signal = np.rint(data["meta"][:,:4,0]*100)
            channel = data["channel"]
            raw, length = data["raw"][:,:4,:256], data["length"][:,:4]
            registry = chrono_labels(ts,data["target"],partition) if chrono else labels
        fields = {}
        for lo in range(0,len(ts),256):
            for name,v in packet_features(raw[lo:lo+256],length[lo:lo+256]).items():
                fields.setdefault(name,[]).append(v)
        fields = {k:np.concatenate(v) for k,v in fields.items()}
        ids = [i for i,t in enumerate(ts) if int(t) in registry]
        for i in sorted(ids, key=lambda i:registry[int(ts[i])][1]):
            stamp = int(ts[i])
            role, pseudo, xy = registry[stamp]
            start = max(i-39, 0)
            gaps = np.flatnonzero(np.diff(ts[start:i+1]) != FRAME)
            if len(gaps):
                start += 1 + gaps[-1]
            if i-start<15 or not seen[i-15:i+1].any(0).all():
                continue
            sl = slice(start,i+1)
            frames = set(ts[sl])
            if pseudo and any(frames & used[r] for r in ("validation", "test", "buffer")):
                continue
            used[role].update(frames)
            if role != "buffer":
                feat = summarize({n:v[sl] for n,v in fields.items()},seen[sl],signal[sl],channel[sl])
                rows.append((stamp,role,pseudo,xy,feat))
    for a,sa in used.items():
        for b,sb in used.items():
            if a!=b:
                assert not sa&sb
    return sorted(rows,key=lambda r:r[0])


def d2_anchors(x, train):
    d2 = []
    for i in range(4):
        v = np.ascontiguousarray(x[:,i],dtype=np.float32)
        t = np.ascontiguousarray(v[train])
        d = (v*v).sum(1)[:,None]+(t*t).sum(1)[None,:] - 2*(v@t.T)
        d2.append(np.maximum(d / v.shape[-1],0.).astype(float))
    return np.stack(d2)


def setup(rows):
    ts = np.array([v[0] for v in rows])
    roles = np.array([v[1] for v in rows])
    tr,va,te = [np.flatnonzero(roles == r) for r in ("train","validation","test")]
    xy = np.array([v[3] for v in rows])
    trainxy = xy[tr]
    cells = list(map(tuple,np.floor(trainxy/2)))
    count = Counter(cells)
    pseudo = np.array([v[2] for v in rows])[tr]
    reg = np.sqrt([count[cell] for cell in cells])/np.where(pseudo,.35,1)
    dists, modeling = {}, {}
    for name in GROUPS:
        x = np.array([v[4][name] for v in rows])
        low,hi = np.percentile(x[tr],[10,90],axis=0)
        floors = dict(signal=1,level=.5,shape=.35,corr=.012,diff=.5)
        scale = np.maximum((hi-low)/2.563, floors[name])
        center = np.median(x[tr],axis=0)
        if name == "signal":
            scale[:,:3] = 5
        z = np.clip((x-center)/scale,-6,6)
        dists[name] = d2_anchors(z,tr)
        modeling[name+"_train"] = z[tr].astype(np.float32)
        modeling[name+"_center"] = center
        modeling[name+"_scale"] = scale
    return (ts, tr,va,te, xy, reg, dists, modeling)


def models(dists, recipe=None):
    if recipe is not None:
        cases = [(recipe["mix"],recipe["width"],recipe["additive"])]
    else:
        cases = [(mix,w,add) for mix in MIXES for w in (.8,1.4,2.2) for add in (0.,.5)]
    for mix,w,add in cases:
        d = sum(dists[k]*v for k,v in mix.items())
        den = 2*w*w
        gram = np.exp(-d.mean(0)/den)
        if add:
            gram = gram*(1-add) + add*np.exp(-d/den).mean(0)
        yield mix,w,add,gram


def run(chrono):
    OUT.mkdir(exist_ok=True)
    rows = prepare(chrono)
    ts,tr,va,te,xy,reg,dists,archive = setup(rows)
    trend = xy[tr].mean(0)
    recipe = json.loads((OUT/"selection.json").read_text()) if chrono else None
    best = None
    for mix,width,add,gram in models(dists,recipe):
        for ridge in ([recipe["ridge"]] if chrono else (.005,.035,.2)):
            w = solve(gram[tr]+np.diag(reg*ridge),xy[tr]-trend,assume_a="pos")
            if chrono:
                best=(0,recipe,w,gram)
                continue
            validation = evaluate(gram[va]@w+trend,xy[va])
            if best is None or validation["selection_score"] < best[0]:
                cfg = dict(mix=mix,width=width,additive=add,ridge=ridge,validation=validation)
                best=(validation["selection_score"],cfg,w,gram)
    _,chosen,w,gram = best
    prefix = "chronology-" if chrono else ""
    if not chrono:
        chosen.update(split_sha256=sha256((FIELD/"spatial-split.csv").read_bytes()).hexdigest(),shared_RF_frames=0)
        (OUT/"selection.json").write_text(json.dumps(chosen,indent=2))
    pred = gram[te]@w+trend
    with np.load(ROOT/"field-comparison-predictions.npz" if chrono else FIELD/"predictions.npz") as baseline:
        np.testing.assert_array_equal(ts[te], baseline["elapsed_us" if chrono else "epochs"])
        np.testing.assert_allclose(xy[te], baseline["truth"])
    result = dict(test=evaluate(pred,xy[te]), train=len(tr),validation=len(va),test_count=len(te),
                  interpolated=sum(int(rows[i][2]) for i in tr),shared_RF_frames=0)
    np.savez_compressed(OUT/(prefix+"predictions.npz"),epochs=ts[te],truth=xy[te],pred=pred,
                        val_epochs=ts[va],val_truth=xy[va],val_pred=gram[va]@w+trend)
    np.savez_compressed(OUT/(prefix+"model.npz"),coeff=w,trend=trend,**archive)
    (OUT/(prefix+"metrics.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(prefix,chosen,result,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chronology",action="store_true")
    run(p.parse_args().chronology)
