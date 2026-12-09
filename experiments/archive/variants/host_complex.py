"""Match complex OFDM packets to training landmarks with unknown delay and phase."""
import argparse
from collections import Counter
from hashlib import sha256
import json

import numpy as np
from scipy.linalg import solve

from calibrate_rssi import evaluate
from host_spectral import FIELD, ROOT, K, FRAME, load_registry, chrono_labels, d2_anchors

OUT = FIELD / "host-complex"
LANDMARKS = 24
DELAYS = np.arange(-6, 6.01, .25)
PHASE = np.exp(2j * np.pi / 64 * DELAYS[:,None] * K[None]).astype(np.complex64)
MIXES = (
    dict(signal=1, envelope=.2, average=.35),
    dict(signal=1, envelope=.2, average=1.),
    dict(signal=.5, envelope=.4, average=1., closest=.5),
    dict(signal=1, envelope=.4, average=.5, closest=.5, common=.35),
    dict(signal=.5, envelope=.4, common=1., closest=.3),
)


def prepare(chrono):
    labels, files = load_registry(chrono)
    arrays, rows, used = [], [], {r:set() for r in ("train","validation","test","buffer")}
    for partition, path in files:
        with np.load(path) as f:
            ts, seen, channels = f["elapsed_us"], f["mask"][:,:4], f["channel"]
            rssi = f["meta"][:,:4,0]*100
            raw, length = f["raw"][:,:4,:256], f["length"][:,:4]
            registry = chrono_labels(ts,f["target"],partition) if chrono else labels
        starts = np.flatnonzero([t in registry for t in ts])
        e = len(arrays)
        for i in sorted(starts, key=lambda i:registry[int(ts[i])][1]):
            t = int(ts[i])
            role, pseudo, xy = registry[t]
            lo = max(i-39,0)
            gaps = np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
            if len(gaps):
                lo += gaps[-1]+1
            if i-lo<15 or not seen[i-15:i+1].any(0).all():
                continue
            stamps = set(ts[lo:i+1])
            if pseudo and any(stamps & used[r] for r in ("validation","test","buffer")):
                continue
            used[role].update(stamps)
            if role!="buffer":
                rows.append((t, role, pseudo, xy, e, lo, i+1))
        z = raw[...,1::2].astype(np.float32) + 1j*raw[...,::2].astype(np.float32)
        ll = z[...,K % 64]
        ht = np.where((length >= 256)[...,None],z[...,64+K%64],ll)
        lnorm = np.sqrt(np.sum(abs(ll)**2, -1))
        hnorm = np.sqrt(np.sum(abs(ht)**2, -1))
        envelope = np.stack((20*np.log10(np.maximum(lnorm,1)),20*np.log10(np.maximum(hnorm,1))),-1)
        ht = ht / np.maximum(hnorm[...,None],1)
        arrays.append((ts,seen,channels,rssi,ht,envelope))
    for a in used:
        for b in used:
            if a!=b:
                assert not (used[a]&used[b])
    return sorted(rows), arrays, used


def similarities(samples, refs):
    # Absolute complex inner product handles packet common phase. The finite
    # Fourier delay search handles the affine phase slope between packets.
    reference = (refs[:,None,:].conj()*PHASE[None]).reshape(-1,len(K))
    dot = abs(samples @ reference.T).reshape(len(samples),len(refs),len(DELAYS))
    return np.minimum(dot.max(-1),1.)


def choose_templates(samples, rng):
    # Farthest-first representatives on training packets for this anchor/channel.
    pool = samples[rng.choice(len(samples), min(len(samples),400), replace=False)]
    chosen = []
    best_score = np.full(len(pool),-1.)
    i = int(rng.integers(len(pool)))
    for _ in range(min(LANDMARKS,len(pool))):
        chosen.append(i)
        best_score = np.maximum(best_score, similarities(pool,pool[i:i+1])[:,0])
        best_score[chosen] = 2.
        i = np.argmin(best_score)
    if len(chosen)<LANDMARKS:
        chosen = list(np.resize(chosen, LANDMARKS))
    return pool[chosen]


def extract(rows, arrays, train_frames):
    rng = np.random.default_rng(7091)
    banks = []
    store = [np.zeros((len(ts),4,LANDMARKS),np.float32) for ts,*_ in arrays]
    for a in range(4):
        templates=[]
        for c in range(1,12):
            train = []
            sels = []
            for ts,seen,ch,rssi,h,env in arrays:
                ix = np.flatnonzero((ch==c)&seen[:,a])
                train.extend(h[i,a] for i in ix if int(ts[i]) in train_frames)
                sels.append(ix)
            refs = choose_templates(np.stack(train), rng)
            templates.append(refs)
            for e,ix in enumerate(sels):
                for b in range(0,len(ix),256):
                    subset = ix[b:b+256]
                    if len(subset):
                        s = similarities(arrays[e][4][subset,a],refs)
                        # Log distance expands the high-coherence region.
                        store[e][subset,a] = -np.log(np.maximum(1-s*s,.0005))
        banks.append(templates)
    feats = []
    for t,role,pseudo,y,e,lo,hi in rows:
        ts,seen,ch,rssi,_,env = arrays[e]
        s = seen[lo:hi]
        c = ch[lo:hi]
        strength = np.where(s,rssi[lo:hi],np.nan)
        quant = np.nanquantile(strength,[.15,.5,.85],axis=0)
        level = np.c_[quant[1]-quant[1].mean(),quant[2]-quant[2].mean(),.4*quant[1],quant[2]-quant[0]]
        env = np.nanquantile(np.where(s[...,None], env[lo:hi], np.nan),[.2,.5,.8],axis=0).transpose(1,0,2).reshape(4,-1)
        average = np.full((4,11,LANDMARKS),np.nan)
        closest = average.copy()
        for a in range(4):
            for channel in np.unique(c[s[:,a]]):
                good = (c==channel)&s[:,a]
                points = store[e][lo:hi,a][good]
                average[a,channel-1] = points.mean(0)
                closest[a,channel-1] = points.max(0)
        # Sorted match-quality distribution can be pooled across channels whose
        # landmark banks are different. Per-channel blocks keep landmark identity.
        common=np.nanmean(np.sort(average,axis=-1),axis=1)
        feats.append(dict(signal=level, envelope=env, average=average.reshape(4,-1),
                          closest=closest.reshape(4,-1), common=common))
    return feats, np.stack(banks)


def run(chrono):
    OUT.mkdir(exist_ok=True)
    rows, arrays, used = prepare(chrono)
    features, refs=extract(rows,arrays,used["train"])
    ts=np.array([r[0] for r in rows])
    xy=np.array([r[3] for r in rows])
    roles=np.array([r[1] for r in rows])
    tr,va,te=[np.flatnonzero(roles==r) for r in ("train","validation","test")]
    trend=xy[tr].mean(0)
    cells=list(map(tuple,np.floor(xy[tr]/2)))
    count=Counter(cells)
    reg=np.sqrt([count[c] for c in cells])/np.where([rows[i][2] for i in tr],.35,1.)
    archive, distances={},{}
    for group in features[0]:
        x=np.array([f[group] for f in features])
        center=np.nanmedian(x[tr],axis=0)
        low,hi=np.nanquantile(x[tr],[.1,.9],axis=0)
        scale=np.maximum((hi-low)/2.563, .1 if group not in ("envelope","signal") else .5)
        if group=="signal":
            scale[:,:3]=5.
        z=np.nan_to_num(np.clip((x-center)/scale,-6,6))
        archive[group+"_train"]=z[tr].astype(np.float32)
        archive[group+"_center"]=center
        archive[group+"_scale"]=scale
        distances[group]=d2_anchors(z,tr).mean(0)

    if chrono:
        frozen=json.loads((OUT/"selection.json").read_text())
        configs=[(frozen["mix"],frozen["width"],frozen["ridge"])]
    else:
        configs=[(mix,width,ridge) for mix in MIXES for width in (.85,1.4,2.1) for ridge in (.005,.03,.12)]
    best=None
    for mix,width,ridge in configs:
        d2=sum(w*distances[k] for k,w in mix.items())
        g=np.exp(-d2/(2*width*width))
        weights=solve(g[tr]+np.diag(ridge*reg),xy[tr]-trend,assume_a="pos")
        cfg=dict(mix=mix,width=width,ridge=ridge)
        if chrono:
            best=(0,cfg,g,weights)
            continue
        metric=evaluate(g[va]@weights+trend,xy[va])
        if best is None or metric["selection_score"]<best[0]:
            cfg.update(validation=metric)
            best=(metric["selection_score"],cfg,g,weights)
    _,recipe,g,weights=best
    prefix="chronology-" if chrono else ""
    if not chrono:
        recipe.update(split_sha256=sha256((FIELD/"spatial-split.csv").read_bytes()).hexdigest(),
                      landmarks_per_radio_channel=LANDMARKS,delay_grid_samples=DELAYS.tolist())
        (OUT/"selection.json").write_text(json.dumps(recipe,indent=2))
    predict=g[te]@weights+trend
    with np.load(ROOT/"field-comparison-predictions.npz" if chrono else FIELD/"predictions.npz") as ref:
        np.testing.assert_array_equal(ts[te],ref["elapsed_us" if chrono else "epochs"])
        np.testing.assert_allclose(xy[te],ref["truth"])
    result=dict(test=evaluate(predict,xy[te]),train=len(tr),validation=len(va),shared_RF_frames=0)
    np.savez_compressed(OUT/(prefix+"predictions.npz"),epochs=ts[te],truth=xy[te],pred=predict,
                        val_epochs=ts[va],val_truth=xy[va],val_pred=g[va]@weights+trend)
    np.savez_compressed(OUT/(prefix+"model.npz"),references=refs,coeff=weights,trend=trend,**archive)
    (OUT/(prefix+"metrics.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(prefix,recipe["mix"],result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--chronology",action="store_true")
    run(parser.parse_args().chronology)
