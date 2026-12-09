"""Train-only selection and whole-capture tests of an adaptive Gaussian mixture readout."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from scipy.linalg import solve

from host_mixture import OUT,BASE,ROOT,density_components,decode
from host_sim_metric import Encoder,train_epoch,infer,scaled_dists,prepared,evaluate,packet_features,geometry,pack
from host_spectral import chrono_labels

SEEDS=(31,73)
RECIPES=((1,.7,"mean"),(3,.4,"mean"),(3,.4,"mode"),(6,.4,"mean"),(6,.4,"mode"))


def adapted(ds,train,held):
    y=ds["xy"][train].numpy()
    tally=Counter(map(tuple,np.floor(y/2)))
    reg=np.sqrt([tally[tuple(z)] for z in np.floor(y/2)])/np.where(ds["pseudo"][train],.35,1.)
    ix=np.r_[train,held]
    bases=[];blocks=[]
    for seed in SEEDS:
        cfg=json.loads((BASE/f"synthetic-{seed}-selection.json").read_text())
        net=Encoder()
        net.load_state_dict(torch.load(BASE/f"synthetic-seed-{seed}.pt",weights_only=True))
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
        rng=np.random.default_rng(seed+8259)
        for _ in range(cfg["epoch"]):
            train_epoch(net,opt,ds,train,rng)
        pred,z,signal=infer(net,ds,ix)
        if cfg["method"]=="readout":
            d=scaled_dists(z,signal,len(train))
            gram=np.exp(-d/(2*1.4**2))
            coef=solve(gram[:len(train)]+np.diag(.02*reg),y-y.mean(0),assume_a="pos")
            pred=y.mean(0)+gram@coef
        bases.append(pred)
        blocks.extend([pred,z])
    return blocks+[signal],np.mean(bases,0)


def candidates(ds,tr,held):
    idx=np.r_[tr,held]; n=len(tr)
    blocks,base=adapted(ds,tr,held)
    y=ds["xy"][idx].numpy()
    pseudo=ds["pseudo"][idx]
    preds={}
    for experts in (1,3,6):
        model=density_components(blocks,np.arange(n),np.arange(n,len(idx)),y,pseudo,experts)
        for rec in RECIPES:
            if rec[0]!=experts:
                continue
            p,s=decode(model,*rec[1:])
            preds[rec]=(p,s)
    return preds,base[n:]


def select(ds):
    idx=np.flatnonzero(ds["role"]=="train")
    xy=ds["xy"][idx].numpy()
    _,inv=np.unique(np.floor(xy/3),axis=0,return_inverse=True)
    fold=np.random.default_rng(4524).permutation(inv.max()+1)[inv]%3
    t=ds["t"]
    collection={k:[] for k in RECIPES}; base=[]; ys=[]
    for j in range(3):
        guard=idx[fold==j]
        train=idx[(fold!=j)&(np.abs(t[idx,None]-t[guard]).min(1)>=1.05e6)]
        held=idx[(fold==j)&~ds["pseudo"][idx]]
        assert np.min(np.abs(t[held,None]-t[train]))>=1.05e6
        p,b=candidates(ds,train,held)
        for rec,(pred,sigma) in p.items():
            collection[rec].append(pred)
        base.extend(b);ys.extend(ds["xy"][held].numpy())
    y=np.array(ys); base=np.array(base)
    best={}
    for rec,pp in collection.items():
        pred=np.concatenate(pp)
        category="single" if rec[0]==1 else "mixture"
        for coefficient in (0.,.25,.5,.75,1.):
            m=evaluate(base*(1-coefficient)+pred*coefficient,y)
            if category not in best or m["selection_score"]<best[category][0]:
                best[category]=(m["selection_score"],rec,coefficient,m)
    return best


def assess(part,ds):
    recipe=select(ds)
    (OUT/f"{part}-adapt-selection.json").write_text(json.dumps(recipe,indent=2))
    tr=np.flatnonzero(ds["role"]=="train"); held=np.flatnonzero(ds["role"]=="test")
    vv=np.flatnonzero(ds["role"]=="validation")
    query=np.r_[held,vv]
    pred,base_all=candidates(ds,tr,query)
    base=base_all[:len(held)]; y=ds["xy"][held].numpy()
    out={"baseline":evaluate(base,y)}; predictions=dict(epochs=ds["t"][held],truth=y,baseline=base)
    for key,(_,cfg,weight,_) in recipe.items():
        all_p,all_sigma=pred[cfg]
        p,sigma=all_p[:len(held)],all_sigma[:len(held)]
        predictions["val_"+key]=base_all[len(held):]*(1-weight)+all_p[len(held):]*weight
        predictions["val_epochs"]=ds["t"][vv]
        predictions["val_truth"]=ds["xy"][vv].numpy()
        blend=base*(1-weight)+p*weight
        out[key]=dict(recipe=cfg,weight=weight,combined=evaluate(blend,y),standalone=evaluate(p,y))
        predictions[key]=blend;predictions[key+"_sigma"]=sigma
    (OUT/f"{part}-adapt-results.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(OUT/f"{part}-adapt.npz",**predictions)
    return recipe


def captures():
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    rows=[]
    for path in paths:
        with np.load(path) as d:
            t=d["elapsed_us"]; v,m=packet_features(d); anchors=geometry(d)
            reg=chrono_labels(t,d["target"],"train")
        yo=anchors[:,1].argsort()
        order=np.r_[yo[:2][np.argsort(anchors[yo[:2],0])],yo[2:][np.argsort(anchors[yo[2:],0])]]
        for i,ts in enumerate(t):
            if int(ts) not in reg or i<15 or not m[i-15:i+1].any(0).all():
                continue
            l=max(0,i-39)
            br=np.flatnonzero(np.diff(t[l:i+1])!=25000)
            if len(br):
                l+=br[-1]+1
            if i-l+1<16: continue
            x=np.zeros((40,*v.shape[1:]),np.float32)
            x[-(i-l+1):]=v[l:i+1]
            role,pseudo,xy=reg[int(ts)]
            rows.append((int(ts),Path(path).parent.name,pseudo,xy,x[:,order],anchors[order]))
    return pack(rows)


def crosscapture():
    ds=captures()
    total={k:[] for k in ("single","mixture","baseline","standalone","truth","epochs")}
    folds={}
    # The recipe for each held-out file is chosen exclusively on the other files.
    for cap in np.unique(ds["role"]):
        hold=(ds["role"]==cap)&~ds["pseudo"];tr=ds["role"]!=cap
        b=dict(ds,role=np.where(tr,"train","test"))
        recipe=select(b)
        held=np.flatnonzero(hold);train=np.flatnonzero(tr)
        preds,base=candidates(b,train,held)
        y=ds["xy"][held].numpy()
        total["baseline"].extend(base);total["truth"].extend(y);total["epochs"].extend(ds["t"][held])
        folds[cap]={}
        for key,(_,cfg,w,_) in recipe.items():
            p,s=preds[cfg]
            g=base*(1-w)+p*w
            folds[cap][key]=dict(recipe=cfg,weight=w,metrics=evaluate(g,y))
            total[key].extend(g)
            if key=="mixture":total["standalone"].extend(p)
        print(cap,"done",flush=True)
    total={k:np.array(v) for k,v in total.items()}
    result={k:evaluate(total[k],total["truth"]) for k in ("single","mixture","baseline","standalone")}
    result["folds"]=folds
    (OUT/"capture-adapt-results.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(OUT/"capture-adapt.npz",**total)


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    if sys.argv[1]=="capture":
        crosscapture()
    else:
        assess(sys.argv[1],prepared(chrono=sys.argv[1]=="chrono"))
