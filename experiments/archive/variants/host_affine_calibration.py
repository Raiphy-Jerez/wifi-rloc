"""Learn directional bias and regression shrinkage from strictly out-of-fold predictions."""
import json
from collections import Counter
import numpy as np
from scipy.optimize import least_squares
from host_sim_metric import FIELD,prepared
from host_ordinal import report

OUT=FIELD/"host-affine-calibration"
REF=FIELD/"host-ord-balance"


def spatial_basis(xy,anchors,mode):
    center=anchors.mean(0)
    axes=(xy-center)/10
    basis=[np.ones((len(axes),1)),axes]
    if mode=="anchors":
        r=np.linalg.norm(xy[:,None]-anchors[None],axis=-1)
        basis.append(np.exp(-.5*(r/5.)**2))
    return np.concatenate(basis,axis=1)


def train(guess,xy,anchor,mode,ridge):
    feat=spatial_basis(guess,anchor,mode)
    z=xy-guess
    cells=list(map(tuple,np.floor(xy/2)))
    count=Counter(cells)
    # Weight by repeats, with a finite weight for every training fix.
    w=np.array([count[c]**-.5 for c in cells]);w/=np.mean(w)
    def loss(params):
        b=params.reshape(-1,2)
        diff=(feat@b-z)*np.sqrt(w[:,None])
        return np.r_[diff.ravel(),np.sqrt(len(xy)*ridge)*params]
    return least_squares(loss,np.zeros(2*feat.shape[1]),loss="huber",f_scale=2.).x.reshape(-1,2)


def main():
    OUT.mkdir(exist_ok=True)
    for tag in ("spatial","chrono"):
        d=prepared(chrono=tag=="chrono");anchor=d["site"][0].numpy()
        fold=[dict(np.load(REF/f"{tag}-fold-{j}/oof.npz")) for j in range(3)]
        tx=np.concatenate([f["ord"] for f in fold]);ty=np.concatenate([f["truth"] for f in fold])
        tr=np.concatenate([f["epochs"] for f in fold])
        assert set(tr)==set(d["t"][(d["role"]=="train")&~d["pseudo"]])
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if tag=="spatial" else "chronology.npz")) as f: orig=dict(f)
        confs={}
        for basis in ("linear","anchors"):
            for ridge in (.05,.3):
                confs[basis,ridge]=train(tx,ty,anchor,basis,ridge)
        if tag=="spatial":
            options=[]
            for (basis,ridge),coef in confs.items():
                p=orig["val_pred"];shift=spatial_basis(p,anchor,basis)@coef
                for factor in (0.,.33,.67,1.):
                    q=p+factor*shift
                    options.append(dict(basis=basis,ridge=ridge,strength=factor,validation=report(q,orig["val_truth"])))
            cfg=min(options,key=lambda c:c["validation"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(choice=cfg,options=options),indent=2))
        b=confs[cfg["basis"],cfg["ridge"]]
        qq=orig["pred"]+cfg["strength"]*(spatial_basis(orig["pred"],anchor,cfg["basis"])@b)
        met=report(qq,orig["truth"])
        assert not set(tr)&set(orig["epochs"])
        np.savez_compressed(OUT/(tag+".npz"),epochs=orig["epochs"],pred=qq,truth=orig["truth"],coeff=b)
        (OUT/(tag+".json")).write_text(json.dumps(met,indent=2))
        print(tag,cfg["strength"],met["p50"],met["p95"],flush=True)

if __name__=="__main__":main()
