"""Decode 1 s of ordered RF using short-segment packet embeddings and local trajectory tangents."""

from collections import Counter
import csv
import json

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch

from combined_history import ROOT, reference, evaluate
from combined_history_chronology import windows
from host_metric import Encoder, load, OUT as CHECKPOINTS

OUT = ROOT / "host-tangent"


def embeddings(net_path, signal, mask):
    ckpt = torch.load(net_path, weights_only=True)
    net = Encoder(ckpt["packet_features"], ckpt["style"])
    net.load_state_dict(ckpt["state"])
    net.eval()
    spans = [(0,40), (0,20), (20,40), (0,10), (10,20), (20,30), (30,40)]
    output = []
    with torch.inference_mode():
        for i in range(0, len(mask), 48):
            x = torch.as_tensor(np.clip((signal[i:i+48]-ckpt["input_center"].numpy())/
                                        ckpt["input_scale"].numpy(),-6,6), dtype=torch.float32)
            m = torch.from_numpy(mask[i:i+48])
            segments = []
            for a,b in spans:
                pred, _, z = net(x[:,a:b],m[:,a:b])
                segments.append(torch.cat((z,pred),dim=1).numpy())
            output.append(np.stack(segments,axis=1))
    return np.concatenate(output)


def vectors(train, query, flavor):
    def normalized(block, x):
        center = np.median(block,axis=0)
        p = np.percentile(block,[10,90],axis=0)
        scale = np.maximum((p[1]-p[0])/2.56,.08)
        return np.clip((x-center)/scale,-6,6)/np.sqrt(x.shape[-1])
    def blocks(x):
        half = x[:,2]-x[:,1]
        early = x[:,4]-x[:,3]
        late = x[:,6]-x[:,5]
        curved = late-early
        return [x[:,0], half, curved, x[:,2]-x[:,0]]
    a,b = blocks(train),blocks(query)
    weights={"full":(1.,0,0,0),"slope":(1.,.15,0,0),"order":(1.,.25,.08,.08)}[flavor]
    return (np.concatenate([normalized(c,c)*np.sqrt(w) for c,w in zip(a,weights) if w],axis=1),
            np.concatenate([normalized(c,d)*np.sqrt(w) for c,d,w in zip(a,b,weights) if w],axis=1))


def tangent_pairs(t, samples, xy, weights):
    lookup = {int(stamp): i for i, stamp in enumerate(t)}
    x0,x1,y0,y1,w = [],[],[],[],[]
    for i,stamp in enumerate(t):
        for dt in (200000, 400000, 1000000):
            j = lookup.get(int(stamp)+dt)
            if j is None or np.linalg.norm(xy[j]-xy[i]) > 3.2*dt/1e6:
                continue
            x0.append(samples[i])
            x1.append(samples[j])
            y0.append(xy[i])
            y1.append(xy[j])
            w.append(np.sqrt(weights[i]*weights[j]))
    return [np.asarray(a) for a in (x0,x1,y0,y1,w)]


def predictions(train,query,xy,times,pseudo,config):
    tx,qx = vectors(train,query,config["features"])
    cells=[tuple(c) for c in np.floor(xy/2)]
    counts=Counter(cells)
    w=np.array([1/np.sqrt(counts[c]) for c in cells])*np.where(pseudo,.35,1.)
    width,reg=config["width"],config["ridge"]
    dist=cdist(tx,tx,"sqeuclidean")
    d2=cdist(qx,tx,"sqeuclidean")
    kernel=np.exp(-dist/(2*width**2))
    cross=np.exp(-d2/(2*width**2))
    trend=xy.mean(0)
    beta=solve(kernel+np.diag(reg/w),xy-trend,assume_a="pos")
    pred=trend+cross@beta
    if config["local"] == 0.:
        return pred
    # Fit a local inverse Jacobian from training RF trajectories. Each tangent
    # connects training RF windows from the same continuous, qualifying walk span.
    a,b,ya,yb,ww=tangent_pairs(times,tx,xy,w)
    center=(a+b)*.5
    diff=b-a
    midpoint=(ya+yb)*.5
    movement=yb-ya
    all_d=cdist(qx,center,"sqeuclidean")
    out=[]
    for q, d in zip(qx,all_d):
        weight=np.exp(-(d-d.min())/(2*width**2))*ww
        weight/=weight.sum()
        # An affine inverse model regularized toward a local constant prediction.
        ridge=.008
        jac=solve(diff.T@(diff*weight[:,None])+ridge*np.eye(diff.shape[1]),
                  diff.T@(movement*weight[:,None]),assume_a="pos")
        out.append(weight@midpoint + (q-weight@center)@jac)
    blend=config["local"]
    return (1-blend)*pred+blend*np.asarray(out)


def roles_data(part):
    if part == "spatial":
        paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
        with np.load(ROOT/"dense-training/training-labels.npz") as data:
            train_t,xy,pseudo=data["epochs"],data["xy"],data["interpolated"]
        with (ROOT/"spatial-split.csv").open() as f:
            roles = {int(r["elapsed_us"]):r["role"] for r in csv.DictReader(f)}
        ts=lambda name: np.array(sorted([t for t,r in roles.items() if r==name]))
        tv,tt=ts("validation"),ts("test")
        forbidden={t-j*25_000 for t in np.r_[tv,tt,ts("buffer")] for j in range(40)}
        source=dict(train=paths,val=paths,test=paths)
        truthv=reference(tv,"validation")
    else:
        source=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
        rows,_=windows(source["train"],True)
        train_t=np.array([r[0] for r in rows])
        xy=np.array([r[1] for r in rows])
        pseudo=np.array([r[2] for r in rows])
        def times(paths):
            collected={}
            for path in paths:
                with np.load(path) as d:
                    stamps=d["elapsed_us"]; target=d["target"]
                    for i in np.flatnonzero(np.isfinite(target).all(1)):
                        collected[stamps[i]]=target[i,:2]
            return np.array(sorted(collected)),collected
        tv,vals=times(source["val"])
        tt,_=times(source["test"])
        truthv=np.array([vals[k] for k in tv])
        forbidden=set()
    checkpoint=CHECKPOINTS/("packet-encoder.pt" if part=="spatial" else "chronology-packet-encoder.pt")
    tx,tm,seen=load(source["train"],train_t,forbidden)
    vx,vm,vseen=load(source["val"],tv,seen)
    ex,em,eseen=load(source["test"],tt,seen|vseen)
    emb=[embeddings(checkpoint,x,m) for x,m in [(tx,tm),(vx,vm),(ex,em)]]
    return emb,tv,tt,train_t,xy,pseudo,truthv


def main():
    from argparse import ArgumentParser
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("partition",choices=("spatial","chronology"))
    part=ap.parse_args().partition
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    (train,val,test),tv,tt,ts,xy,pseudo,yval=roles_data(part)
    recipes=[]
    for features in ("full","slope","order"):
        for width in (.5,1.1,2.):
            for ridge in (.02,.15):
                for local in (0.,.25):
                    recipes.append(dict(features=features,width=width,ridge=ridge,local=local))
    best=None
    for cfg in recipes:
        guess=predictions(train,val,xy,ts,pseudo,cfg)
        stats=evaluate(guess,yval)
        if best is None or stats["selection_score"]<best[0]:
            best=(stats["selection_score"],cfg,stats,guess)
    _,cfg,vstats,vp=best
    (OUT/f"{part}-selection.json").write_text(json.dumps(dict(config=cfg,validation=vstats),indent=2))
    p=predictions(train,test,xy,ts,pseudo,cfg)
    if part=="spatial":
        y=reference(tt,"test")
    else:
        with np.load(ROOT.parent/"field-comparison-predictions.npz") as d:
            np.testing.assert_array_equal(tt,d["elapsed_us"])
            y=d["truth"]
    stats=evaluate(p,y)
    np.savez_compressed(OUT/f"{part}-predictions.npz",epochs=tt,truth=y,pred=p,val_epochs=tv,val_truth=yval,val_pred=vp)
    out=dict(config=cfg,validation=vstats,test=stats,disjoint_rf_frames=True,training=len(train))
    (OUT/f"{part}-results.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
