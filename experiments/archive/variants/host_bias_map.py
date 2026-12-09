"""Learn spatial bias calibration from purged out-of-fold training predictions."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.linalg import solve

from host_sim_metric import Encoder, prepared, infer, OUT as PRETRAIN, train_epoch, evaluate

OUT=PRETRAIN.parent/"host-bias-map"
SEED=1283


def run():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    settings=(31,73)
    results={}
    for part in ("spatial","chrono"):
        ds=prepared(chrono=part=="chrono")
        tr=np.flatnonzero(ds["role"]=="train")
        target=ds["xy"].numpy()
        ts=ds["t"]
        # Only projected training positions define five blocked spatial folds.
        # Purge training endpoints whose 1 s RF windows intersect held fold.
        cells=np.floor(target[tr]/3).astype(int)
        distinct,idx=np.unique(cells,axis=0,return_inverse=True)
        perm=np.random.default_rng(SEED).permutation(len(distinct))
        folds=perm[idx]%5
        hold=np.flatnonzero(~ds["pseudo"][tr])
        oof=np.zeros((len(hold),len(settings),2))
        for fold in range(5):
            held=hold[folds[hold]==fold]
            protected=tr[folds==fold]
            far=np.abs(ts[tr,None]-ts[protected][None,:]).min(1)>=1e6
            training=tr[(folds!=fold)&far]
            query=tr[held]
            assert len(training)>0 and np.abs(ts[training,None]-ts[query]).min()>=1e6
            for k,seed in enumerate(settings):
                cfg=json.loads((PRETRAIN/f"synthetic-{seed}-selection.json").read_text())
                net=Encoder()
                net.load_state_dict(torch.load(PRETRAIN/f"synthetic-seed-{seed}.pt",weights_only=True))
                opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
                rng=np.random.default_rng(seed+8259)
                for _ in range(cfg["epoch"]):
                    train_epoch(net,opt,ds,training,rng)
                pred,feat,signal=infer(net,ds,np.r_[training,query])
                if cfg["method"]=="readout":
                    from host_sim_metric import scaled_dists
                    from collections import Counter
                    train_targets=target[training]
                    tally=Counter(map(tuple,np.floor(train_targets/2)))
                    reg=np.sqrt([tally[tuple(z)] for z in np.floor(train_targets/2)]) / np.where(ds["pseudo"][training],.35,1.)
                    d=scaled_dists(feat,signal,len(training))
                    ker=np.exp(-d/(2*1.4**2))
                    coef=solve(ker[:len(training)]+np.diag(.02*reg),train_targets-train_targets.mean(0),assume_a="pos")
                    pred=train_targets.mean(0)+ker@coef
                positions={int(a):i for i,a in enumerate(hold)}
                oof[[positions[int(a)] for a in held],k]=pred[len(training):]
        obs=oof.mean(1);truth=target[tr[hold]]
        def correct(p,cfg):
            width,weight=cfg
            dist=cdist(p,obs,"sqeuclidean")
            kernel=np.exp(-dist/(2*width**2))
            # Zero prior bias if a query has no calibration samples nearby.
            delta=kernel@(truth-obs)/(5+kernel.sum(1,keepdims=True))
            return p+weight*delta
        name="synthetic-"+part+"-predictions.npz"
        with np.load(PRETRAIN/name) as f: base=dict(f)
        if part=="spatial":
            candidates=[]
            for width in (2.,4.,8.):
                for w in (0.,.33,.67,1):
                    cfg=(width,w)
                    vp=correct(base["val_pred"],cfg)
                    metric=evaluate(vp,base["val_truth"])
                    candidates.append((metric["p50"]+.25*metric["p95"],cfg,metric))
            _,recipe,val=min(candidates,key=lambda v:v[0])
            (OUT/"selection.json").write_text(json.dumps(dict(recipe=recipe,validation=val),indent=2))
        p=correct(base["pred"],recipe)
        results[part]=evaluate(p,base["truth"])
        np.savez_compressed(OUT/(part+".npz"),epochs=base["epochs"],truth=base["truth"],pred=p,oof=obs,oof_truth=truth)
        (OUT/"results.json").write_text(json.dumps(results,indent=2))
        print(part,recipe,results[part],flush=True)


if __name__=="__main__":
    run()
