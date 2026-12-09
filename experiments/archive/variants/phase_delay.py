"""One-second field fingerprints from calibrated CSI slope and RSSI statistics."""

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from history_rf import fit, infer, signal_features
from radio_metrics import position_metrics

FIELD = Path.cwd() / "spatial"
OUT = FIELD / "phase-delay"
FRAMES = 40
COLORS = ["blue", "green", "red", "yellow"]
SUBCARRIER_HZ = 312500.


def delay_response(h, indices):
    """Use long-lag frequency correlation for precision and adjacent-bin slope for unwrapping."""
    def lag_angle(lag):
        first = indices[np.isin(indices+lag,indices)]
        u = h[..., (first+lag) % 64] * h[..., first % 64].conj()
        return np.angle(u.sum(-1))
    angle = lag_angle(1)
    for lag in (4,8):
        fine = lag_angle(lag)
        angle = (fine + 2*np.pi*np.round((angle*lag - fine)/(2*np.pi))) / lag
    return -angle * 1e9 / (2*np.pi*SUBCARRIER_HZ)


def packet_delays(raw):
    z = raw[...,1:256:2].astype(np.float32) + 1j*raw[...,:256:2].astype(np.float32)
    lo = np.arange(-25,-1)
    hi = np.arange(2,26)
    both = np.r_[lo,hi]
    ll = delay_response(z[...,:64], both)
    ht = delay_response(z[...,64:], both)
    return np.stack((ll,ht,delay_response(z[...,64:],lo)-delay_response(z[...,64:],hi)), -1)


def summarize(rssi, channels, values, offsets):
    features = {"level":None, "upper":None, "spread":None, "delay":[], "fraction":[], "band":[], "ltf":[]}
    q = np.nanquantile(rssi,[.15,.5,.85],axis=0)
    features.update(level=signal_features(q[1]), upper=signal_features(q[2]), spread=q[2]-q[0])
    delay_by_anchor = []
    for a in range(4):
        ok = np.isfinite(rssi[:,a])
        ch = channels[ok]-1
        v = values[ok,a] - offsets[a,ch]
        d = .5*(v[:,0]+v[:,1])
        lower,mid,upper=np.quantile(d,[.15,.5,.85])
        features["delay"].extend([lower, mid, upper, upper-lower])
        # Averaging the phasors suppresses whole 50 ns ADC sample slips.
        phasor = np.exp(2j*np.pi*d/50.)
        features["fraction"].extend([phasor.real.mean(), phasor.imag.mean(), abs(phasor.mean())])
        features["ltf"].extend(np.r_[np.quantile(v[:,1]-v[:,0],[.2,.5,.8]),
                                     np.quantile(v[:,2],[.2,.5,.8])])
        for lo,hi in ((0,3),(3,6),(6,9),(9,11)):
            use = (lo<=ch)&(ch<hi)
            features["band"].append(np.median(d[use])-mid if use.any() else 0.)
        delay_by_anchor.append(mid)
    return {k:np.asarray(x) for k,x in features.items()}, delay_by_anchor


def extract():
    with (FIELD/"spatial-split.csv").open() as f:
        rows = {int(r["elapsed_us"]):r for r in csv.DictReader(f)}
    captures = json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]
    windows = []
    used = {}
    for path in captures:
        with np.load(path) as data:
            times = data["elapsed_us"]
            valid = data["mask"][:,:4]
            rssi = np.where(valid,data["meta"][:,:4,0]*100,np.nan)
            ch = data["channel"]
            raw = data["raw"][:,:4,:256]
            delays = np.concatenate([packet_delays(raw[i:i+300]) for i in range(0,len(raw),300)])
        for i,t in enumerate(times):
            if t not in rows:
                continue
            start = i
            while start > 0 and i-start < FRAMES-1 and times[start] - times[start-1] == 25000:
                start-=1
            span=slice(start,i+1)
            role=rows[t]["role"]
            used.setdefault(role,set()).update(times[span])
            if role != "buffer":
                windows.append((int(t),role,rssi[span],ch[span],delays[span]))
    for left in used:
        for right in used:
            if left != right:
                assert used[left].isdisjoint(used[right])
    offsets = np.zeros((4,11,3))
    train = [w for w in windows if w[1] == "train"]
    for a in range(4):
        for c in range(11):
            obs = np.concatenate([v[(ch == c+1) & np.isfinite(dbm[:,a]),a] for _,_,dbm,ch,v in train])
            offsets[a,c] = np.median(obs,axis=0)
    records = []
    for t,role,rssi,ch,delays in sorted(windows,key=lambda w:w[0]):
        feat,central = summarize(rssi,ch,delays,offsets)
        records.append((t,role,feat,central))
    return records,rows,offsets


def run():
    OUT.mkdir(exist_ok=True)
    records,rows,offsets = extract()
    times=np.array([r[0] for r in records])
    roles=np.array([r[1] for r in records])
    train,val,test=[np.where(roles==role)[0] for role in ("train","validation","test")]
    def truth(idx):
        return np.array([[float(rows[t][key]) for key in ("x_m","y_m")] for t in times[idx]])
    y,v=truth(train),truth(val)
    anchor_xy=np.array(json.loads((FIELD/"layout.json").read_text())["anchors"])[:,:2]
    range_by_anchor=cdist(y,anchor_xy)
    delay_by_anchor=np.array([records[i][3] for i in train])
    corrs={color:float(spearmanr(range_by_anchor[:,a],delay_by_anchor[:,a]).statistic)
           for a,color in enumerate(COLORS)}
    blocks,scalers,dists={},{},{}
    for name in records[0][2]:
        x=np.array([r[2][name] for r in records])
        if name in ("level","upper"):
            center,scale=0.,5.
            normalized=x/5.
        else:
            center=np.median(x[train],axis=0)
            floor={"spread":1.,"fraction":.05}.get(name,1.)
            scale=np.maximum(np.diff(np.quantile(x[train],[.1,.9],axis=0),axis=0)[0]/2.563,floor)
            normalized=np.clip((x-center)/scale,-8,8)
        blocks[name]=normalized / np.sqrt(x.shape[1])
        scalers[name]=[center,scale]
        dists[name]=cdist(blocks[name],blocks[name][train],"sqeuclidean")

    rssi={"level":1.,"upper":.4,"spread":.15}
    phase=[
        {"delay":1.},
        {"delay":.55,"fraction":.25,"ltf":.2},
        {"delay":.35,"band":.25,"fraction":.25,"ltf":.15}
    ]
    families={"rssi":[rssi],"phase":phase,
              "combined":[{**rssi,**{k:w*alpha for k,w in mix.items()}}
                    for mix in phase for alpha in (.1,.4,1.)]}
    cell=[tuple(x) for x in np.floor(y/2.)]
    count=Counter(cell)
    cell_weight=np.sqrt([count[c] for c in cell])
    best={}
    for family,mixes in families.items():
        best_score=np.inf
        for mix in mixes:
            d=sum(w*dists[k] for k,w in mix.items())
            for width in (.75,1.1,1.7):
                for ridge in (.025,.12,.5):
                    trend,weights=fit(d[train],y,cell_weight,width,ridge)
                    pred=infer(d[val],trend,weights,width)
                    m=position_metrics(pred,v)
                    score=m["position_rmse"]+.25*m["p95"]
                    if score<best_score:
                        best_score=score
                        best[family]=(dict(mix=mix,width=width,ridge=ridge,val=m,score=score),pred,d,trend,weights)
    selection={k:q[0] for k,q in best.items()}
    (OUT/"selection.json").write_text(json.dumps(selection,indent=2)+"\n")
    info,pred,d,trend,weights=best["combined"]
    model=dict(trend=trend,weights=weights,width=info["width"],delay_offsets=offsets,
               level_names=list(info["mix"]),coefficients=list(info["mix"].values()))
    for name in info["mix"]:
        model["template_"+name]=blocks[name][train]
        model["center_"+name],model["scale_"+name]=scalers[name]
    np.savez_compressed(OUT/"model.npz",**model)
    eval_xy=truth(test)
    predictions={"epochs":times[test],"truth":eval_xy,"val_epochs":times[val],"val_truth":v}
    metrics={}
    for name,(config,val_pred,d,trend,w) in best.items():
        pred=infer(d[test],trend,w,config["width"])
        predictions[name]=pred
        predictions["val_"+name]=val_pred
        metrics[name]=position_metrics(pred,eval_xy)
    np.savez_compressed(OUT/"predictions.npz",**predictions)
    report=dict(selection=selection,test=metrics,train_median_delay_vs_range_spearman=corrs,
                train_median_delay_p10_p90_ns=np.quantile(delay_by_anchor,[.1,.9],axis=0).tolist())
    (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"test":metrics,"train_spearman":corrs},indent=2))

if __name__=="__main__":
    run()
