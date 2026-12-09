"""Integrate learned pairwise range differences with an existing passive RF estimate."""
from itertools import combinations
import json

import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from host_fading import BASE, base
from host_sim_metric import Encoder, FIELD, SEEDS, evaluate, infer, prepared

OUT = FIELD / "host-range-differences"
PAIRS = tuple(combinations(range(4), 2))


def features(data, train, tag):
    roots = BASE / json.loads((BASE / "selection.json").read_text())["selected"]
    rows = np.arange(len(data["t"]))
    embeddings = []
    for seed in SEEDS:
        net = Encoder()
        net.load_state_dict(torch.load(roots / f"{tag}-{seed}-model.pt", weights_only=True))
        _, parts, _ = infer(net, data, rows)
        embeddings.append(parts.reshape(len(rows), 4, -1))
    w = data["windows"].numpy()
    mask = w[..., -1] > 0
    channel = np.rint(5*w[..., 1] + 6)
    signatures = []
    for ch in range(1, 12):
        valid = mask & (channel == ch)
        count = valid.sum(1)[...,None]
        values = w[..., [0, 2, 4, 14, 17]]
        mean = (values*mask[..., None]).sum(1)/mask.sum(1).clip(min=1)[...,None]
        signatures.append(((values*valid[...,None]).sum(1)+mean)/(count+1))
    a = np.concatenate(embeddings, axis=-1)
    b = np.concatenate(signatures, axis=-1)
    levels = b[...,::5].mean(-1)
    # Corresponding elements in both trained embeddings describe the same anchor.
    # Absolute power and differences preserve distinct pair information.
    dist = []
    for i,j in PAIRS:
        blocks = [a[:,i]-a[:,j], a[:,i]+a[:,j], b[:,i]-b[:,j], levels]
        total = 0.
        for x, weight in zip(blocks, (.35, .15, .35, .15)):
            q = np.percentile(x[train], [10,50,90], axis=0)
            z = np.clip((x-q[1])/np.maximum((q[2]-q[0])/2.56, .04),-5,5)
            total += weight * cdist(z, z[train], "sqeuclidean") / z.shape[1]
        dist.append(total)
    return dist


def predicted_differences(data, train, dists, width):
    y = data["xy"][train].numpy()
    site = data["site"][0].numpy()
    ranges = cdist(y,site)
    _, inv, counts = np.unique(np.floor(y/2), axis=0, return_inverse=True,return_counts=True)
    reg = .06*np.sqrt(counts[inv])/np.where(data["pseudo"][train],.35,1.)
    diffs=[]
    loo=[]
    for (i,j),d in zip(PAIRS,dists):
        target = ranges[:,i]-ranges[:,j]
        k = np.exp(-d/(2*width**2))
        coeff = solve(k[train]+np.diag(reg), target-target.mean(),assume_a="pos")
        fit = target.mean()+k@coeff
        diffs.append(fit)
        # One estimate per measured training slot. Conservative scatter limits the
        # influence of correlated range differences from neighboring anchors.
        loo.append((fit[train]-target)[~data["pseudo"][train]])
    cov=np.cov(np.stack(loo))
    scale=np.maximum(np.diag(cov),1.)
    precision=np.linalg.inv(.5*cov+.5*np.diag(scale)+np.eye(len(PAIRS))*.5)
    return np.column_stack(diffs),precision


def fuse(prior, D, precision, site, power):
    if power==0:
        return prior.copy()
    # Minimize the pairwise measurement and a prior centered on the RF estimate.
    pos=prior.copy()
    for _ in range(8):
        delta=pos[:,None,:]-site
        r=np.sqrt(np.sum(delta*delta,axis=-1)+.2**2)
        unit=delta/r[:,:,None]
        jac=np.stack([unit[:,i]-unit[:,j] for i,j in PAIRS],axis=1)
        v=np.stack([r[:,i]-r[:,j] for i,j in PAIRS],axis=1)-D
        # A Huber weight in whitened measurement space handles gross multipath.
        L=np.linalg.cholesky(precision)
        u=v@L
        mat=np.einsum("bpv,pq->bqv",jac,L)
        weight=1/np.maximum(abs(u)/2,1)
        hj=np.einsum("bqp,bq,bqr->bpr",mat,weight,mat)
        g=np.einsum("bqp,bq,bq->bp",mat,weight,u)
        hessian=np.eye(2)+power*hj
        step=np.linalg.solve(hessian,(pos-prior+power*g)[...,None])[...,0]
        pos-=step/(np.maximum(1,np.linalg.norm(step,axis=1)/2)[:,None])
    return pos


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    for part in ("spatial","chrono"):
        data=prepared(chrono=part=="chrono")
        role=data["role"]
        train,val,test=[np.flatnonzero(role==k) for k in ("train","validation","test")]
        prior=base(part,data)
        with np.load(BASE / (part+"-predictions.npz")) as ref:
            np.testing.assert_array_equal(ref["epochs"],data["t"][test])
            np.testing.assert_allclose(ref["pred"],prior[test],rtol=0,atol=.00005)
        y=data["xy"].numpy()
        site=data["site"][0].numpy()
        d=features(data,train,part)
        if part=="spatial":
            options=[]
            for width in (.8,1.6):
                differences,precision=predicted_differences(data,train,d,width)
                for power in (0,.5,2,8):
                    pv=fuse(prior[val],differences[val],precision,site,power)
                    m=evaluate(pv,y[val])
                    options.append(dict(width=width,power=power,validation=m))
            recipe=min(options,key=lambda z:z["validation"]["selection_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=recipe,options=options),indent=2))
        pred,covinv=predicted_differences(data,train,d,recipe["width"])
        est=fuse(prior[test],pred[test],covinv,site,recipe["power"])
        r=cdist(y[test],site)
        diffs=np.column_stack([r[:,i]-r[:,j] for i,j in PAIRS])
        info=dict(scored=evaluate(est,y[test]),within_1m=int((np.linalg.norm(est-y[test],axis=1)<=1).sum()),
                  difference_MAE_m=np.abs(diffs-pred[test]).mean(0).tolist())
        (OUT/(part+".json")).write_text(json.dumps(info,indent=2))
        np.savez_compressed(OUT/(part+".npz"),epochs=data["t"][test],pred=est,truth=y[test],differences=pred[test])
        print(part,recipe["power"],info,flush=True)


if __name__=="__main__":
    main()
