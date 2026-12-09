"""Causal position, walking-speed and heading particle tracker with a learned radio likelihood."""

import csv
import json
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

from combined_history import ROOT, DEPTH, FRAME, descriptors, features, transform
from radio_metrics import position_metrics

OUT = ROOT / "host-motion"
SEED = 91
HEADINGS = 8


def get_training(path_list, roles):
    rows = []
    used = set()
    for path in path_list:
        with np.load(path) as data:
            ts = data["elapsed_us"]
            raw = data["raw"][:, :4]
            valid = data["mask"][:, :4]
            rssi = np.rint(data["meta"][:, :4, 0] * 100)
            channels = data["channel"]
            target = data["target"]
        shape = np.concatenate([descriptors(raw[i:i+200]) for i in range(0,len(raw),200)])
        for end in np.flatnonzero(np.isfinite(target).all(1)):
            if roles is not None and roles.get(ts[end]) != "train":
                continue
            start = max(0, end - DEPTH + 1)
            breaks = np.flatnonzero(np.diff(ts[start:end+1]) != FRAME)
            if len(breaks):
                start += breaks[-1] + 1
            if end-start+1 < 16:
                continue
            w = slice(start, end+1)
            feature = features(rssi[w], valid[w], channels[w], shape[w])
            if feature is not None:
                rows.append((target[end], feature))
                used.update(ts[w])
    return rows, used


def get_queries(paths, allowed=None):
    """Generate 5 Hz radio features within each continuous allowed RF interval."""
    segments, used = [], set()
    for path in paths:
        with np.load(path) as d:
            ts = d["elapsed_us"]
            valid = d["mask"][:, :4]
            rssi = np.rint(d["meta"][:, :4, 0]*100)
            raw = d["raw"][:, :4]
            channels = d["channel"]
        shape = np.concatenate([descriptors(raw[i:i+200]) for i in range(0,len(raw),200)])
        idx = np.array([i for i, t in enumerate(ts) if allowed is None or t in allowed], dtype=int)
        for part in np.split(idx, np.flatnonzero(np.diff(ts[idx]) != FRAME) + 1):
            if not len(part):
                continue
            times, entries = [], []
            for end in part:
                if (ts[end] // FRAME) % 8 != 7:
                    continue
                begin = max(part[0], end - DEPTH + 1)
                if end - begin + 1 < 16:
                    continue
                w = slice(begin, end+1)
                fv = features(rssi[w], valid[w], channels[w], shape[w])
                if fv is not None:
                    times.append(ts[end])
                    entries.append(fv)
                    used.update(ts[w])
            if entries:
                segments.append((np.array(times), entries))
    return segments, used


def target_map(paths, roles, role):
    out = {}
    for name in paths:
        with np.load(name) as d:
            ts, y = d["elapsed_us"], d["target"]
            for idx in np.flatnonzero(np.isfinite(y).all(1)):
                if roles is None or roles.get(ts[idx]) == role:
                    out[ts[idx]] = y[idx, :2]
    return out


class RadioMap:
    """Local kernel density estimate over RF fingerprints conditional on XY and heading."""
    def __init__(self, rows, xy, xy_anchor):
        self.centers = {}
        self.scales = {}
        for name in ("signal","fading","shape"):
            x = np.array([f[name] for f in rows])
            q = np.quantile(x, [.1,.9], axis=0)
            self.centers[name] = 0 if name=="signal" else np.median(x, axis=0)
            self.scales[name] = 5 if name=="signal" else np.maximum((q[1]-q[0])/2.56, .025 if name=="shape" else 1.)
        self.templates = self.normalize(rows)
        self.lo = np.floor(xy_anchor.min(0)-3.)
        self.hi = np.ceil(xy_anchor.max(0)+3.)
        grid = np.stack(np.meshgrid(*[np.arange(lo,hi+1) for lo,hi in zip(self.lo,self.hi)],indexing="ij"),axis=-1)
        self.shape = grid.shape[:2]
        grid = grid.reshape(-1,2)
        d, self.nearest = cKDTree(xy[:,:2]).query(grid, k=min(48,len(xy)))
        # Equalize repeated observations in small survey cells.
        _, inv, counts = np.unique(np.floor(xy[:,:2]),axis=0,return_counts=True,return_inverse=True)
        self.log_weight = -(d/2.2)**2/2 - np.log(counts[inv[self.nearest]])*.5
        angle = np.arctan2(xy[:,3],xy[:,2])
        speed = np.linalg.norm(xy[:,2:4],axis=1)
        self.direction = (np.cos(np.arange(HEADINGS)[:,None,None]*(2*np.pi/HEADINGS)-angle[self.nearest])
                          * np.clip(speed[self.nearest]/.8,0,1))
        # Reliability decays outside the radio survey. The device knows only the anchored operating area.
        self.reliability = np.exp(-.5*(np.maximum(d[:,0]-1.5,0)/2.5)**2)

    def normalize(self, samples):
        blocks=[]
        for name, weight in (("signal",1.),("fading",.35),("shape",.15)):
            v = np.array([sample[name] for sample in samples])
            blocks.append(transform(v,self.centers[name],self.scales[name],name)*np.sqrt(weight))
        return np.concatenate(blocks,axis=1)

    def lookup(self, query, rf_width, direction_strength):
        distance = cdist(self.normalize(query),self.templates,"sqeuclidean")
        like = np.exp(-(distance-distance.min(1,keepdims=True))/(2*rf_width**2))
        weight = self.log_weight[None,:,:] + self.direction*direction_strength
        weight = np.exp(weight-weight.max(2,keepdims=True))
        weight /= weight.sum(2,keepdims=True)
        grid = np.empty((len(like),HEADINGS,*self.shape),dtype=np.float32)
        for i, obs in enumerate(like):
            averaged = (obs[self.nearest][None,:,:] * weight).sum(2)
            # Weak background density suppresses artificial likelihood zeros.
            fallback = np.quantile(obs,.35) + .015*obs.max()
            scaled = averaged * self.reliability + fallback
            grid[i] = np.log(scaled/scaled.max()).reshape(HEADINGS,*self.shape)
        return grid


def filter_walk(radio, t, emission, strength, diffusion, seed, particles=2400):
    rng = np.random.default_rng(seed)
    location = rng.uniform(radio.lo,radio.hi,(particles,2))
    heading = rng.uniform(0.,2*np.pi,particles)
    speed = np.minimum(rng.rayleigh(1.,particles),3.)
    weight = np.full(particles,1/particles)
    result=[]
    for i, stamp in enumerate(t):
        dt = (stamp-t[i-1])*1.e-6 if i else .2
        if i:
            heading += rng.normal(0,(.5+diffusion)*np.sqrt(dt),particles)
            speed = np.clip(speed + (.9-speed)*.22*dt + rng.normal(0,diffusion*np.sqrt(dt),particles),0.,3.)
            location += dt*speed[:,None]*np.stack((np.cos(heading),np.sin(heading)),axis=-1)
            location += rng.normal(0,.08*np.sqrt(dt),(particles,2))
            outside = ((location<radio.lo) | (location>radio.hi)).any(1)
            heading[outside] += np.pi
            location = np.clip(location,radio.lo,radio.hi)
        idx = np.rint(location-radio.lo).astype(int)
        h = np.rint(heading * HEADINGS/(2*np.pi)).astype(int) % HEADINGS
        # Correlated overlapping one-second RF histories have reduced incremental evidence.
        likelihood = emission[i,h,idx[:,0],idx[:,1]]
        weight *= np.exp((strength*dt if i else 1.) * likelihood)
        weight /= weight.sum()
        result.append(weight @ location)
        if 1/(weight @ weight) < .6*particles:
            picks=np.searchsorted(np.cumsum(weight),(rng.random()+np.arange(particles))/particles)
            picks=np.minimum(picks,particles-1)
            location=location[picks].copy()
            heading=heading[picks].copy()
            speed=speed[picks].copy()
            # A few uniform proposals allow recovery after a bad initial mode.
            n=max(1,particles//100)
            location[:n]=rng.uniform(radio.lo,radio.hi,(n,2))
            heading[:n]=rng.uniform(0,2*np.pi,n)
            speed[:n]=rng.uniform(0,2.,n)
            weight.fill(1/particles)
    return result


def apply(radio, walks, emission, strength, diffusion):
    estimates={}
    for i,((times,_),table) in enumerate(zip(walks,emission)):
        estimates.update(zip(times,filter_walk(radio,times,table,strength,diffusion,SEED+i)))
    return estimates


def score(guess, truth):
    t = np.array(sorted(truth))
    pred = np.array([guess[stamp] for stamp in t])
    y = np.array([truth[stamp] for stamp in t])
    return position_metrics(pred,y),t,pred,y


def main():
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("chronology","spatial"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    roles=None
    allowed={r:None for r in ("val","test")}
    if args.split=="chronology":
        paths=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    else:
        with (ROOT/"spatial-split.csv").open() as f:
            roles={int(row["elapsed_us"]):row["role"] for row in csv.DictReader(f)}
        all_paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
        paths={r:all_paths for r in ("train","val","test")}
        for role,name in (("val","validation"),("test","test")):
            allowed[role]={t-k*FRAME for t,r in roles.items() if r==name for k in range(DEPTH)}
    rows, training_rf = get_training(paths["train"],roles)
    xy = np.array([r[0] for r in rows])
    anchors=np.array(json.loads((ROOT/"layout.json").read_text())["anchors"])[:,:2]
    radio=RadioMap([r[1] for r in rows],xy,anchors)
    val, val_rf = get_queries(paths["val"],allowed["val"])
    assert training_rf.isdisjoint(val_rf)
    ref=target_map(paths["val"],roles,"validation")
    best=None
    for rf_width in (.24,.5, .85):
        for direction_strength in (0.,2.):
            tables=[radio.lookup(q,rf_width,direction_strength) for _,q in val]
            for strength in (.6,2.,5.):
                for diffusion in (.3,1.1):
                    est=apply(radio,val,tables,strength,diffusion)
                    stats,_,_,_=score(est,ref)
                    metric=stats["position_rmse"]+.25*stats["p95"]
                    if best is None or metric < best[0]:
                        best=(metric, rf_width, direction_strength, strength, diffusion, stats, est)
    _,bw,heading,temp,diff,vstats,validation_predictions=best
    _,vt,vp,vy=score(validation_predictions,ref)
    config=dict(rf_width=bw, direction_strength=heading, evidence_per_second=temp, diffusion=diff)
    (OUT/f"{args.split}-selection.json").write_text(json.dumps(dict(config=config, validation=vstats), indent=2))
    test,test_rf=get_queries(paths["test"],allowed["test"])
    assert test_rf.isdisjoint(training_rf | val_rf)
    tables=[radio.lookup(q,bw,heading) for _,q in test]
    est=apply(radio,test,tables,temp,diff)
    test_stats,t,p,y=score(est,target_map(paths["test"],roles,"test"))
    result=dict(config=config,validation=vstats,test=test_stats,training=len(rows),updates=len(est),
                segments=len(test),RF_frame_overlap=0)
    (OUT/f"{args.split}-results.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(OUT/f"{args.split}-predictions.npz",epochs=t,truth=y,pred=p,
                        all_epochs=sorted(est),all_pred=[est[e] for e in sorted(est)],
                        val_epochs=vt,val_pred=vp,val_truth=vy)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
