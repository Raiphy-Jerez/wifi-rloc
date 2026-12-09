"""Test-time uncertainty integration by resampling received packets in a causal window."""
import json
import numpy as np
import torch
from scipy.stats import spearmanr

from host_sim_metric import Encoder,FIELD,SEEDS,prepared,evaluate
from host_sim_metric_replay import batch

OUT=FIELD/"host-resample"
BASE=FIELD/"host-domain"
GROUP=STATIC_SEED=140913


def load(tag,fold=None):
    nets=[]
    winner=json.loads((BASE/"selection.json").read_text())["selected"]
    for seed in SEEDS:
        directory=BASE/winner if fold is None else BASE/"whole-capture"/fold
        prefix=f"{tag if fold is None else 'fold'}-{seed}"
        cfg=json.loads((BASE/winner/f"spatial-{seed}-selection.json").read_text())
        net=Encoder()
        net.load_state_dict(torch.load(directory/f"{prefix}-model.pt",weights_only=True))
        net.eval()
        readout=None
        if cfg["method"]=="readout":
            with np.load(directory/f"{prefix}-readout.npz") as f:
                readout=dict(f)
        nets.append((net,readout))
    return nets


def predict(nets,w,site):
    out=[]
    for i in range(0,len(w),96):
        part=w[i:i+96]
        out.extend(np.mean([batch(net,readout,part,site) for net,readout in nets],axis=0))
    return np.asarray(out)


def usable(w,x):
    # In windows with heavy packet loss, preserve any anchor with too few samples.
    seen=x[...,18].sum(1)
    return np.where((seen<2)[:,None,:,None],w,x)


def draws(w,kind):
    rng=np.random.default_rng(STATIC_SEED)
    if kind=="hop_jackknife":
        channel=np.rint(5*w[...,1]+6)
        for excluded in range(1,12):
            yield usable(w,np.where((channel==excluded)[...,None],0,w))
    elif kind=="sweep_jackknife":
        for start in (0,10,20,30):
            x=w.copy();x[:,start:start+10]=0
            yield usable(w,x)
    elif kind=="packet_bootstrap":
        # Common relative-frame resamples across estimates avoid introducing elapsed time as a cue.
        for _ in range(20):
            index=rng.integers(0,w.shape[1],size=w.shape[1])
            yield usable(w,w[:,index])
    elif kind=="within_hop_bootstrap":
        for _ in range(20):
            index=np.arange(w.shape[1])
            for h in range(11):
                group=index[h::11].copy()
                index[h::11]=rng.choice(group,size=len(group),replace=True)
            yield usable(w,w[:,index])
    elif kind=="anchor_channel":
        channel=np.rint(5*w[...,1]+6)
        for _ in range(20):
            ablate=np.stack([rng.choice(np.arange(1,12),3,replace=False) for a in range(4)])
            keep=~(channel[...,None]==ablate[None,None]).any(-1)
            yield usable(w,np.where(keep[...,None],w,0))
    else:
        raise ValueError(kind)


def median(samples):
    p=np.median(samples,axis=0)
    for _ in range(32):
        weights=1/np.maximum(np.linalg.norm(samples-p[None],axis=2),1e-6)
        p=(weights[...,None]*samples).sum(0)/weights.sum(0)[:,None]
    return p


def options(samples,base):
    avg=samples.mean(0); mid=median(samples)
    return dict(mean=avg,median=mid,halfmean=(base+avg)*.5)


def windows(data,role):
    idx=np.flatnonzero(data["role"]==role)
    sites=data["site"][idx].numpy()
    assert np.allclose(sites,sites[0],atol=1e-4)
    return data["windows"][idx].numpy(),sites[0],data["t"][idx],data["xy"][idx].numpy()


def process(data,nets,role,fixed=None):
    w,site,epochs,truth=windows(data,role)
    full=predict(nets,w,site)
    before=evaluate(full,truth)
    if fixed==("none","none"):
        return full,np.zeros(len(full)),epochs,truth
    if fixed:
        samples=np.stack([predict(nets,x,site) for x in draws(w,fixed[0])])
        p=options(samples,full)[fixed[1]]
        scatter=np.sqrt(np.mean(((samples-p[None])**2).sum(2),axis=0))
        return p,scatter,epochs,truth
    candidates={"none/none":before}
    for name in ("hop_jackknife","sweep_jackknife","packet_bootstrap","within_hop_bootstrap","anchor_channel"):
        samples=np.stack([predict(nets,x,site) for x in draws(w,name)])
        for statistic,v in options(samples,full).items():
            candidates[name+"/"+statistic]=evaluate(v,truth)
    return candidates


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    data=prepared()
    nets=load("spatial")
    choices=process(data,nets,"validation")
    chosen=min(choices,key=lambda k:choices[k]["selection_score"])
    fixed=tuple(chosen.split("/"))
    (OUT/"selection.json").write_text(json.dumps(dict(selected=chosen,validation=choices,
        seed=STATIC_SEED,randomization="target-independent common relative-frame draws"),indent=2))
    report={}
    for tag,field in (("spatial",data),("chrono",prepared(chrono=True))):
        nets=load(tag)
        pred,spread,ts,y=process(field,nets,"test",fixed)
        with np.load(BASE/f"{tag}-predictions.npz") as before:
            np.testing.assert_array_equal(ts,before["epochs"]);np.testing.assert_allclose(y,before["truth"])
            baseline=evaluate(before["pred"],y)
        metric=evaluate(pred,y)
        rho=float(spearmanr(spread,np.linalg.norm(pred-y,axis=1)).statistic) if np.ptp(spread)>0 else None
        report[tag]=dict(baseline=baseline,integrated=metric,spread_error_rank_correlation=rho)
        extra={}
        if tag=="spatial":
            v,vs,vt,vy=process(field,nets,"validation",fixed)
            extra=dict(val_epochs=vt,val_pred=v,val_truth=vy,val_scatter_m=vs)
        np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=ts,pred=pred,truth=y,scatter_m=spread,**extra)
    (OUT/"results.json").write_text(json.dumps(dict(chosen=chosen,metrics=report),indent=2))
    print(chosen,report)


if __name__=="__main__":
    main()
