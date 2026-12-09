"""Stack the ordinal and balanced estimators using spatially purged training predictions."""
from collections import Counter
import json
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from scipy.optimize import minimize

import host_sim_metric_extend as extend
import host_domain
from host_sim_metric import Encoder,FIELD,prepared,infer,SEEDS
from host_ordinal import fit as fit_ordinal,report
from host_geometric_loss import train as balanced_train, OUT as BAL
from host_domain import summarize,corrections,adapt
from host_sim_metric import train_epoch,fit_field

OUT=FIELD/"host-ord-balance"
ORD=FIELD/"host-ordinal"
DOMAIN=FIELD/"host-domain"


def folds(d):
    rows=np.flatnonzero(d["role"]=="train")
    xy=d["xy"][rows].numpy()
    tiles=np.floor(xy/4).astype(int)
    unique,inv=np.unique(tiles,axis=0,return_inverse=True)
    group=np.random.default_rng(1537).permutation(len(unique))[inv]%3
    ts=d["t"][rows]
    for j in range(3):
        q=np.flatnonzero((group==j)&~d["pseudo"][rows])
        # A one-second guard around query timestamps and around every omitted neighborhood
        # including its interpolated labels prevents RF sharing between fold partitions.
        allowed=np.min(np.abs(ts[:,None]-ts[group==j][None,:]),axis=1)>=1e6
        tr=np.flatnonzero((group!=j)&allowed)
        assert np.abs(ts[tr,None]-ts[q]).min()>=1e6
        assert not(set(map(tuple,tiles[tr]))&set(map(tuple,tiles[q])))
        ids=rows[np.r_[tr,q]]
        subset={k:v[ids] for k,v in d.items()}
        subset["role"]=np.array(["train"]*len(tr)+["test"]*len(q))
        yield j,subset


def rf_quality(data,i,ordinal,balanced,seeds):
    x=data["windows"][i].numpy()
    m=x[...,18]>0
    cover=m.mean(1)
    sig=np.where(m,x[...,0],np.nan)
    spread=np.nanstd(sig,axis=1)
    gap=np.linalg.norm(ordinal-balanced,axis=1)
    disagreement=np.linalg.norm(seeds[0]-seeds[1],axis=1)
    return np.stack((cover.min(1),cover.mean(1),np.nanmax(spread,axis=1),np.nanmean(spread,axis=1),
                     gap,disagreement),axis=1)


def fold_oof(data,part,sim,big,simstats):
    for j,ds in folds(data):
        folder=OUT/(part+"-fold-"+str(j));folder.mkdir(exist_ok=True)
        file=folder/"oof.npz"
        if file.exists():continue
        fd,_=summarize(ds,field=True)
        tabs=corrections(simstats,fd)
        test=np.flatnonzero(ds["role"]=="test")
        op=fit_ordinal(ds,test,[200])[200]
        predictions=[];domain=[]
        for seed in SEEDS:
            extend.OUT=folder
            net=extend.pretrain_partition(big,ds,seed,"inner")
            aug=adapt(sim,tabs,"region",seed)
            opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.002)
            rng=np.random.default_rng(seed+934)
            tr=np.arange(len(aug["role"]))
            for _ in range(6):train_epoch(net,opt,aug,tr,rng)
            state={k:v.detach().clone() for k,v in net.state_dict().items()}
            cfg=json.loads((DOMAIN/"region"/f"spatial-{seed}-selection.json").read_text())
            _,_,_,_,_,prediction=fit_field(net,ds,[cfg["epoch"]],seed,True,cfg["method"])
            domain.append(prediction)
            net.load_state_dict(state)
            snap=balanced_train(net,ds,seed,[80],1.)[80]
            net.load_state_dict(snap);predictions.append(infer(net,ds,test)[0])
        balanced=np.mean(predictions,axis=0)
        ordinal=.75*op+.25*np.mean(domain,axis=0)
        np.savez_compressed(file,epochs=ds["t"][test],truth=ds["xy"][test].numpy(),ord=ordinal,balanced=balanced,
                            quality=rf_quality(ds,test,ordinal,balanced,predictions))
        print("completed OOF",part,j,len(test),flush=True)
    loaded=[dict(np.load(OUT/(part+"-fold-"+str(j))/"oof.npz")) for j in range(3)]
    valid={k:np.concatenate([r[k] for r in loaded]) for k in loaded[0]}
    order=np.argsort(valid["epochs"])
    return {k:v[order] for k,v in valid.items()}


def gate(oof):
    x=oof["quality"]
    labels=np.floor(oof["truth"]/2)
    counts=Counter(map(tuple,labels));wt=np.array([1/counts[tuple(c)] for c in labels])
    wt/=wt.sum()
    upper,lower=np.percentile(x,[80,20],axis=0)
    center=np.median(x,axis=0);span=np.maximum((upper-lower)/1.68,.07)
    z=np.clip((x-center)/span,-4,4)
    baseline=oof["ord"];diff=oof["balanced"]-baseline;truth=oof["truth"]
    def obj(p,coeff=.35):
        a=expit(z@p[:-1]+p[-1])
        return wt@np.sqrt(.25+((baseline+diff*a[:,None]-truth)**2).sum(1))+coeff*(p[:-1]**2).sum()
    res=minimize(obj,np.zeros(x.shape[1]+1),method="L-BFGS-B",bounds=[(-4,4)]*z.shape[1]+[(-5,5)])
    assert res.success
    grid=np.linspace(0,1,21)
    best=min(grid,key=lambda a:wt@np.sqrt(.25+((baseline+a*diff-truth)**2).sum(1)))
    return dict(center=center,span=span,coef=res.x,fixed=float(best))


def combine(rule,quality,ordinal,direct,mode):
    if mode=="ordinal":f=np.zeros(len(ordinal))
    elif mode=="balanced":f=np.ones(len(ordinal))
    elif mode=="fixed_oof":f=np.full(len(ordinal),rule["fixed"])
    else:
        z=np.clip((quality-rule["center"])/rule["span"],-4,4)
        f=expit(z@rule["coef"][:-1]+rule["coef"][-1])
    return ordinal+(direct-ordinal)*f[:,None],f


def outer(d,part):
    role=d["role"]; chrono=part=="chrono"
    t=np.flatnonzero(role=="test");v=np.flatnonzero(role=="validation")
    ix=np.r_[v,t]
    seeds=[]
    for s in SEEDS:
        net=Encoder();net.load_state_dict(torch.load(BAL/f"{part}-{s}.pt",weights_only=True));net.eval()
        seeds.append(infer(net,d,ix)[0])
    pred=np.mean(seeds,axis=0)
    with np.load(BAL/f"{part}.npz") as base:
        np.testing.assert_array_equal(base["epochs"],d["t"][t])
        np.testing.assert_allclose(pred[len(v):],base["pred"],atol=2e-4,rtol=0)
    if not chrono:
        expected=json.loads((BAL/"selection.json").read_text())["choice"]["metrics"]
        checked=report(pred[:len(v)],d["xy"][v].numpy())
        assert abs(checked["p50"]-expected["p50"])<1e-4
    with np.load(ORD/("chronology.npz" if chrono else "spatial.npz")) as o:
        np.testing.assert_array_equal(d["t"][t],o["epochs"])
        ordinal=o["pred"] if chrono else np.concatenate((o["val_pred"],o["pred"]))
    return ix,pred,ordinal,rf_quality(d,ix,ordinal,pred,seeds),len(v)


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    sim=prepared(sim=True);simstats,_=summarize(sim)
    big=extend.extended_sim()
    for part in ("spatial","chrono"):
        data=prepared(chrono=part=="chrono")
        oof=fold_oof(data,part,sim,big,simstats)
        assert set(oof["epochs"])==set(data["t"][(data["role"]=="train")&~data["pseudo"]])
        model=gate(oof)
        ix,direct,ordinal,quality,nv=outer(data,part)
        y=data["xy"][ix].numpy()
        ts=data["t"][ix]
        predictions={m:combine(model,quality,ordinal,direct,m) for m in ("ordinal","balanced","fixed_oof","rf_gate_oof")}
        if part=="spatial":
            val={m:report(p[:nv],y[:nv]) for m,(p,f) in predictions.items()}
            primary=min(val,key=lambda m:val[m]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(rule=primary,validation=val),indent=2))
        results={m:report(p[nv:],y[nv:]) for m,(p,f) in predictions.items()}
        p,fr=predictions[primary]
        np.savez_compressed(OUT/(part+"-predictions.npz"),epochs=ts[nv:],pred=p[nv:],truth=y[nv:],
                            val_epochs=ts[:nv],val_pred=p[:nv],val_truth=y[:nv],**{k:v[0][nv:] for k,v in predictions.items()})
        np.savez_compressed(OUT/(part+"-gate.npz"),**model)
        info=dict(rule=primary,evaluation=results,oof_fixes=len(oof["epochs"]),fixed_oof=model["fixed"],
                  test_gate_weight_quantiles=np.percentile(predictions["rf_gate_oof"][1][nv:],[0,25,50,75,100]).tolist())
        (OUT/(part+"-results.json")).write_text(json.dumps(info,indent=2))
        print(part,info,flush=True)


if __name__=="__main__":
    main()
