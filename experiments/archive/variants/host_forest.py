"""Compare local XY estimators using the learned forest proximity on packet summaries."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from scipy.spatial.distance import cdist

EXP = Path.cwd()
OUT = EXP / "spatial/host-forest"


def build_cache():
    from combined_history import ROOT, load_sources, reference
    from combined_history_chronology import windows
    from host_metric import load, packet_features
    OUT.mkdir(exist_ok=True)
    sources=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    rows, targets, audit=load_sources()
    folds=json.loads((EXP/"field-splits.json").read_text())["splits"]
    def stats(x, m):
        # Per anchor quantile fingerprints and a small two-half difference to capture motion.
        result=[]
        for packet,seen in zip(x,m):
            a=[]
            for i in range(4):
                one=packet[seen[:,i],i,:]
                levels=np.quantile(one,(.15,.5,.85),axis=0)
                first=packet[:20,i,:][seen[:20,i]]
                last=packet[20:,i,:][seen[20:,i]]
                slope=np.median(last,0)-np.median(first,0) if len(first) and len(last) else np.zeros(one.shape[-1])
                a.extend([levels[1],levels[2]-levels[0],slope])
            result.append(np.concatenate(a))
        return np.stack(result)
    def assemble(name,groups,used):
        entries=[]
        for role, paths, records in groups:
            epochs=[r[0] for r in records]
            z,m,used_here=load(paths,epochs,used)
            used.update(used_here)
            features=stats(z,m)
            xy=np.stack([r[1] for r in records])
            aug=np.array([r[2] for r in records])
            entries.append((role,epochs,xy,features,aug))
        np.savez_compressed(OUT/f"{name}-cache.npz",**{f"{role}_{k}":v for role,ep,xy,feat,aug in entries for k,v in zip(("epochs","xy","x","aug"),(ep,xy,feat,aug))})
    groups=[]
    for role in ("train","validation","test"):
        rs=[r for r in rows if r[1]==role]
        yy=np.stack([targets[r[0]] for r in rs]) if role=="train" else reference([r[0] for r in rs],role)
        groups.append((role,sources,[(r[0],p,r[2]) for r,p in zip(rs,yy)]))
    assemble("spatial",groups,set())
    groups=[]
    for role in ("train","val","test"):
        rs,_=windows(folds[role],role=="train")
        groups.append(("validation" if role=="val" else role,folds[role],rs))
    assemble("chronology",groups,set())


def metric(pred,xy):
    d=np.linalg.norm(pred-xy,axis=1)
    return dict(p50=float(np.median(d)),rmse=float(np.sqrt(np.mean(d**2))),
                p95=float(np.quantile(d,.95)),p99=float(np.quantile(d,.99)),max=float(max(d)))


def train(d,params):
    engine = ExtraTreesRegressor if params["extra"] else RandomForestRegressor
    model=engine(n_estimators=192,random_state=12294,n_jobs=2,min_samples_leaf=params["leaf"],max_features=params["column"])
    return model.fit(d["train_x"],d["train_xy"],sample_weight=np.where(d["train_aug"],.35,1.))


def predict(proximity,xy,sharp):
    # Adaptive local linear smoother in output space via a weighted spatial median.
    w=proximity**sharp
    w/=np.maximum(w.sum(1,keepdims=True),1e-16)
    p=w@xy
    for _ in range(12):
        v=w/np.maximum(cdist(p,xy),.10)
        p=(v@xy)/v.sum(1,keepdims=True)
    return p


def proximities(model,x,query):
    left=model.apply(x)
    right=model.apply(query)
    return np.stack([np.mean(left==r,axis=1) for r in right])


def main():
    best=None
    with np.load(OUT/"spatial-cache.npz") as archive:
        d=dict(archive)
    for extra in (True,False):
        for leaf in (2,6,14):
            for col in (.2,.65):
                params=dict(extra=extra,leaf=leaf,column=col)
                model=train(d,params)
                prox=proximities(model,d["train_x"],d["validation_x"])
                for sharp in (1,1.8,3):
                    p=predict(prox,d["train_xy"],sharp)
                    met=metric(p,d["validation_xy"])
                    score=met["p50"]+.25*met["p95"]
                    if best is None or score<best[0]:
                        best=(score,dict(**params,sharp=sharp),met)
    _,cfg,val=best
    (OUT/"selection.json").write_text(json.dumps(dict(cfg=cfg,validation=val),indent=2))
    report={}
    for name in ("spatial","chronology"):
        with np.load(OUT/f"{name}-cache.npz") as f:
            d=dict(f)
        model=train(d,cfg)
        pred=predict(proximities(model,d["train_x"],d["test_x"]),d["train_xy"],cfg["sharp"])
        report[name]=metric(pred,d["test_xy"])
        np.savez_compressed(OUT/f"{name}-predictions.npz",epochs=d["test_epochs"],pred=pred,truth=d["test_xy"])
    (OUT/"results.json").write_text(json.dumps(report,indent=2))
    print(cfg,val,report)


if __name__=="__main__":
    import sys
    if "--prepare" in sys.argv:
        build_cache()
    else:
        main()
