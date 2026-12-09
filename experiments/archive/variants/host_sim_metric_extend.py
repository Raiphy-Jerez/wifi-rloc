"""Pretrain on a larger simulator corpus with site-persistent shadows and train-only RF calibration."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from simulator.rf_channel import RFEnvironment
from host_sim_metric import (
    ROOT,FIELD,SEEDS,Encoder,packet_features,geometry,prepared,pack,train_epoch,fit_field,
    evaluate,infer,
)

OUT=FIELD/"host-sim-metric-extended"
BASE=FIELD/"host-sim-metric"


def persistent_map(seed):
    # Three traversals of the same path share reflectors, antenna height,
    # anchor RF chains and a spatially smooth shadow field. Receiver attitude
    # and traversal direction differ. Different maps remain independent.
    rng=np.random.default_rng(79000+seed)
    edge=rng.uniform(14,23,size=2)
    xs,ys=edge
    anchors=np.array([[0,0,0],[xs,0,0],[0,ys,0],[xs,ys,0]],float)
    anchors[:,:2]+=rng.uniform(-1.2,1.2,(4,2))
    env=RFEnvironment(rng,anchors,kind=rng.choice(["open","moderate"]),difficulty="full")
    env.tx_gain[:4]+=rng.normal(0,2.5,4)
    phase=rng.uniform(-np.pi,np.pi,(4,5))
    orientation=rng.normal(size=(4,5,2))
    orientation/=np.linalg.norm(orientation,axis=-1,keepdims=True)
    spatial=orientation/rng.uniform(3.,12.,(4,5,1))
    gain=rng.uniform(.4,1.7,(4,5))
    frames=160
    unit=np.linspace(0,1,frames)
    start=rng.uniform(.01,.99,2)*edge
    tangent=rng.normal(size=2);tangent/=np.linalg.norm(tangent)
    path=start + (unit[:,None]-.5)*rng.uniform(3,11)*tangent
    path+=np.sin(np.pi*unit)[:,None]*rng.uniform(-2.5,2.5,2)
    path=np.clip(path,-1,edge+1)
    rows=[]
    for repeat in range(3):
        xy=(path if repeat%2==0 else path[::-1])+rng.normal(0,.12,2)
        heading=rng.uniform(-np.pi,np.pi)+np.sin(2*np.pi*unit+rng.uniform(-1,1))*rng.uniform(0,.9)
        pitch=rng.uniform(-.4,.4)+.12*np.sin(2*np.pi*unit)
        roll=rng.uniform(-.5,.5)+.09*np.cos(2*np.pi*unit+rng.uniform(-2,2))
        altitude=rng.uniform(.75,1.8)
        raw=np.zeros((frames,4,256),np.int8)
        meta=np.zeros((frames,4,7),np.float32)
        mask=np.zeros((frames,4),bool)
        channels=(np.arange(frames)+rng.integers(11))%11+1
        for i in range(frames):
            shadow=(np.cos(np.einsum("ajd,d->aj",spatial,xy[i])+phase)*gain).sum(1)
            for a in range(4):
                v,rssi,noise,ok=env.channel(a,np.r_[xy[i],altitude],(roll[i],pitch[i],heading[i]),channels[i],(i+frames*repeat)/40.)
                raw[i,a]=v
                mask[i,a]=ok
                meta[i,a,0]=(rssi+shadow[a])/100
        data=dict(raw=raw,meta=meta,mask=mask,channel=channels,length=np.full((frames,4),256))
        vec,seen=packet_features(data)
        order=np.argsort(anchors[:,1])
        order=np.r_[order[:2][np.argsort(anchors[order[:2],0])],order[2:][np.argsort(anchors[order[2:],0])]]
        for i in range(39,frames,12):
            if not seen[i-15:i+1].any(0).all():continue
            role="val" if seed%5==0 else "train"
            rows.append((int((seed*3+repeat)*frames+i),role,False,xy[i],vec[i-39:i+1][:,order],anchors[order,:2]))
    return rows


def extended_sim():
    original=json.loads((ROOT/"synthetic-splits.json").read_text())["splits"]
    parts={r:[] for r in ("train","val","test")}
    for kind in ("clean","ground","moderate","full"):
        data=json.loads(Path(f"simulation/{kind}_splits.json").read_text())["splits"]
        for r,paths in data.items():
            assert not any(set(paths)&set(original[other]) for other in original if other!=r)
            parts[r].extend(paths)
    save=OUT/"extended-splits.json"
    save.write_text(json.dumps(dict(group="session",splits=parts),indent=2))
    bank=OUT/"persistent-rows.npz"
    if not bank.exists():
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows=[row for chunk in pool.map(persistent_map,range(32)) for row in chunk]
        generated=pack(rows)
        np.savez_compressed(bank,**{k:np.asarray(v) for k,v in generated.items()})
    out=prepared(sim=True,synthetic_manifest=save)
    with np.load(bank) as generated:
        for k,v in out.items():
            arr=generated[k]
            out[k]=torch.cat((v,torch.from_numpy(arr).to(v.dtype))) if isinstance(v,torch.Tensor) else np.concatenate((v,arr))
    return out


def calibrate(sim,field,seed):
    # Quantiles estimated only from the RF features of training windows.
    rng=np.random.default_rng(seed)
    def summary(d):
        ids=np.flatnonzero(d["role"]=="train")
        ids=rng.choice(ids,min(900,len(ids)),replace=False)
        x=d["windows"][ids].numpy()
        return np.stack([np.quantile(x[:,:,a,:-1][x[:,:,a,-1]>0],[.15,.5,.85],axis=0) for a in range(4)])
    qsim,qreal=summary(sim),summary(field)
    ratio=np.clip((qreal[:,2]-qreal[:,0])/np.maximum(qsim[:,2]-qsim[:,0],.035),.6,1.65)
    delta=qreal[:,1]-qsim[:,1]
    # Preserve channel encoding and reduce sensitivity to a single outing.
    delta[:,1]=0
    ratio[:,1]=1
    calibrated=dict(sim)
    x=sim["windows"].clone()
    c=torch.from_numpy(qsim[:,1]).float()
    d=torch.from_numpy(delta).float()
    s=torch.from_numpy(ratio-1).float()
    for i in range(0,len(x),256):
        n=min(256,len(x)-i)
        mix=torch.from_numpy(rng.uniform(.2,.9,(n,1,1,1))).float()
        observed=x[i:i+n,...,-1:]
        x[i:i+n,...,:-1]+=observed*mix*(d+(x[i:i+n,...,:-1]-c)*s)
    calibrated["windows"]=x
    return calibrated,dict(centers_sim=qsim[:,1].tolist(),centers_field=qreal[:,1].tolist(),spread_ratio=ratio.tolist(),mixed_fraction_range=[.2,.9])


def pretrain_partition(sim,field,seed,tag):
    torch.manual_seed(seed)
    net=Encoder()
    adapted,profile=calibrate(sim,field,seed)
    (OUT/f"{tag}-{seed}-calibration.json").write_text(json.dumps(profile))
    train=np.flatnonzero(adapted["role"]=="train")
    val=np.flatnonzero(adapted["role"]=="val")
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002)
    rng=np.random.default_rng(seed);best=None
    for ep in range(1,13):
        train_epoch(net,opt,adapted,train,rng,sim=True)
        if ep in (4,8,12):
            v=evaluate(infer(net,adapted,val)[0],adapted["xy"][val].numpy())
            if best is None or v["selection_score"]<best[0]:
                best=v["selection_score"],ep,{k:t.detach().clone() for k,t in net.state_dict().items()}
    net.load_state_dict(best[2])
    torch.save(best[2],OUT/f"{tag}-{seed}-pretrained.pt")
    print("pretrained",tag,seed,len(train),len(val),best[:2],flush=True)
    return net


def pack_readout(net,data,seed,tag):
    tr=np.flatnonzero(data["role"]=="train")
    y=data["xy"][tr].numpy()
    cells=list(map(tuple,np.floor(y/2)))
    count=Counter(cells)
    reg=np.sqrt([count[c] for c in cells])/np.where(data["pseudo"][tr],.35,1)
    _,h,s=infer(net,data,tr)
    parts=[]; model={}
    for k,x,w in (("embedding",h,.6),("signal",s,.4)):
        lim=np.quantile(x,[.1,.9],axis=0); center=np.median(x,axis=0)
        scale=np.maximum((lim[1]-lim[0])/2.563,.07)
        parts.append(np.clip((x-center)/scale,-5,5)*np.sqrt(w/x.shape[-1]))
        model[k+"_center"]=center; model[k+"_scale"]=scale
    template=np.concatenate(parts,axis=1)
    g=np.exp(-cdist(template,template,"sqeuclidean")/(2*1.4**2))
    coef=solve(g+np.diag(.02*reg),y-y.mean(0),assume_a="pos")
    np.savez_compressed(OUT/f"{tag}-{seed}-readout.npz",template=template,coef=coef,trend=y.mean(0),**model)


def main():
    OUT.mkdir(exist_ok=True)
    sim=extended_sim()
    torch.set_num_threads(2)
    results={}
    recipes={}
    for tag,field in (("spatial",prepared()),("chrono",prepared(chrono=True))):
        predictions=[]; val_predictions=[]
        tr=np.flatnonzero(field["role"]=="train"); val=np.flatnonzero(field["role"]=="validation"); test=np.flatnonzero(field["role"]=="test")
        for seed in SEEDS:
            prefix=OUT/f"{tag}-{seed}-predictions.npz"
            if prefix.exists():
                with np.load(prefix) as r:
                    predictions.append(r["pred"]);val_predictions.append(r["val_pred"])
                recipes[seed]=json.loads((OUT/f"spatial-{seed}-selection.json").read_text())
                continue
            net=pretrain_partition(sim,field,seed,tag)
            frozen=tag=="chrono"
            ep,method,state,vpred,vm,pred=fit_field(net,field,[recipes[seed]["epoch"]] if frozen else (4,12,24,48),seed,
                                                     frozen,recipes[seed]["method"] if frozen else None)
            if not frozen:
                recipes[seed]=dict(seed=seed,epoch=ep,method=method,validation=vm)
            (OUT/f"{tag}-{seed}-selection.json").write_text(json.dumps(recipes[seed],indent=2))
            torch.save(state,OUT/f"{tag}-{seed}-model.pt")
            if method=="readout":
                pack_readout(net,field,seed,tag)
            predictions.append(pred);val_predictions.append(vpred)
            np.savez_compressed(prefix,epochs=field["t"][test],truth=field["xy"][test].numpy(),pred=pred,val_epochs=field["t"][val],val_pred=vpred if not frozen else np.empty((0,2)))
        combined=np.mean(predictions,axis=0)
        truth=field["xy"][test].numpy()
        metrics=evaluate(combined,truth)
        payload=dict(epochs=field["t"][test],truth=truth,pred=combined)
        if len(val):
            vp=np.mean(val_predictions,axis=0)
            vt=field["xy"][val].numpy()
            payload.update(val_epochs=field["t"][val],val_pred=vp,val_truth=vt)
            metrics["validation"]=evaluate(vp,vt)
        with np.load(BASE/f"synthetic-{tag}-predictions.npz") as ref:
            np.testing.assert_array_equal(ref["epochs"],payload["epochs"])
            np.testing.assert_allclose(ref["truth"],truth)
        np.savez_compressed(OUT/f"{tag}-predictions.npz",**payload)
        results[tag]=metrics
        (OUT/"results.json").write_text(json.dumps(results,indent=2))
        print(tag,metrics,flush=True)


if __name__=="__main__":
    main()
