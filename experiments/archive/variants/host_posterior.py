"""Train a coordinate-conditioned posterior and supervised local RF lookup."""

import csv
import json
from collections import Counter

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from host_metric import SEED, ROOT, load, evaluate, reference, windows
from host_metric import Encoder

OUT = ROOT / "host-posterior"
STEPS = 1000
METHODS = ("posterior_mean", "local_mode", "local_knn")


def lattice(xy):
    coords = [np.arange(np.floor(axis.min())-1, np.ceil(axis.max())+1.01,1.) for axis in xy.T]
    return np.stack(np.meshgrid(*coords),-1).reshape(-1,2)


def coordinate_basis(grid, anchors):
    z=(grid-10)/10
    delta=grid[:,None]-anchors
    radii=np.linalg.norm(delta,axis=-1)
    bearing=delta/np.maximum(radii[:,:,None],1.)
    log_range=np.log1p(radii)
    levels=[z,radii/10,log_range-log_range.mean(1,keepdims=True),bearing.reshape(len(z),-1)]
    for period in (5.,10.,20.,40.):
        for angle in (0.,np.pi/4,np.pi/2,-np.pi/4):
            phi=(grid @ np.array([np.cos(angle),np.sin(angle)]))*2*np.pi/period
            levels.append(np.stack((np.sin(phi),np.cos(phi)),axis=1))
    return np.concatenate(levels,axis=1).astype('f')


class Posterior(nn.Module):
    def __init__(self, dimensions, basis):
        super().__init__()
        self.encoder=Encoder(dimensions,"metric")
        self.position=nn.Sequential(nn.Linear(basis.shape[1],80),nn.SiLU(),nn.Linear(80,32))
        self.key=nn.Sequential(nn.Linear(16,48),nn.SiLU(),nn.Linear(48,32))
        self.bearing=nn.Linear(16,8)
        self.register_buffer("basis",torch.tensor(basis))
        # Spatially varying log-prior is learned from training positions.
        self.bias=nn.Linear(basis.shape[1],1)

    def forward(self,x,m):
        xy,ranges,emb=self.encoder(x,m)
        key=F.normalize(self.key(emb),dim=-1)
        coord=F.normalize(self.position(self.basis),dim=-1)
        logits=key@coord.T*12+self.bias(self.basis).T
        return logits,key,xy,ranges,self.bearing(emb).reshape(-1,4,2)


def fit(tx,tm,xy,pseudo,ex,em,save_path,step_eval):
    torch.manual_seed(SEED+330)
    anchors=np.asarray(json.loads((ROOT/"layout.json").read_text())["anchors"])[:,:2]
    grid=lattice(xy)
    base=coordinate_basis(grid,anchors)
    val=tx[tm]
    center=np.median(val,axis=0)
    q=np.percentile(val,[15,85],axis=0)
    scale=np.maximum((q[1]-q[0])/2.07,.025)
    def norm(x):
        return torch.tensor(np.clip((x-center)/scale,-6,6),dtype=torch.float32)
    tr, te = norm(tx),norm(ex)
    mt, me = torch.tensor(tm),torch.tensor(em)
    targets=torch.tensor((xy-10)/10,dtype=torch.float32)
    d2=cdist(xy,grid,"sqeuclidean")
    density=torch.softmax(torch.tensor(-d2/2/1.6**2,dtype=torch.float32),dim=1)
    cells=[tuple(c) for c in np.floor(xy/2)]
    counts=Counter(cells)
    wt=torch.tensor(np.where(pseudo,.35,1.)/np.sqrt([counts[c] for c in cells]),dtype=torch.float32)
    wt/=wt.mean()
    net=Posterior(tx.shape[-1],base)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.008)
    gen=torch.Generator().manual_seed(SEED+400)
    result={}
    for step in range(1,max(step_eval)+1):
        i=torch.randint(len(tr),(40,),generator=gen)
        x=tr[i].clone()
        # Synthetic gain drift is common per radio/window. Spectral shape stays in gain-normalized coordinates.
        drift=torch.randn((len(i),1,4),generator=gen)*.075
        drift0=torch.randn((len(i),1,1),generator=gen)*.045
        x[...,0]+=(drift+drift0)/float(scale[0])
        x[...,1]+=(drift-drift.mean(-1,keepdim=True))/float(scale[1])
        x+=torch.randn(x.shape,generator=gen)*.025
        mask=mt[i] & (torch.rand(mt[i].shape,generator=gen)>.05)
        logits,key,head,ranges,bearing=net(x,mask)
        cross_entropy=-(F.log_softmax(logits,dim=1)*density[i]).sum(1)
        delta=targets[i,None]-net.encoder.anchors
        rt=torch.linalg.vector_norm(delta,dim=-1)
        ratio=lambda r:torch.log(r+.15)-torch.log(r+.15).mean(-1,keepdim=True)
        guide=F.smooth_l1_loss(ratio(ranges),ratio(rt),reduction="none",beta=.3).mean(-1)
        good=rt>.1
        align=(1-(F.normalize(bearing,dim=-1)*F.normalize(delta,dim=-1)).sum(-1))
        bearing_loss=(align*good).sum(-1)/good.sum(-1).clamp_min(1)
        target_dist=torch.cdist(targets[i],targets[i])
        contrast=F.smooth_l1_loss(torch.cdist(key,key),target_dist.clamp(max=2.0),beta=.2)
        coord_loss=F.smooth_l1_loss(head,targets[i],reduction="none",beta=.25).sum(-1)
        loss=((cross_entropy+.2*guide+.15*bearing_loss+.5*coord_loss)*wt[i]).mean()+.25*contrast
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),4)
        opt.step()
        if step in step_eval:
            with torch.no_grad():
                parts=[net(te[s:s+96],me[s:s+96])[:2] for s in range(0,len(te),96)]
                prob=torch.cat([q[0].softmax(1) for q in parts]).numpy()
                keys=torch.cat([q[1] for q in parts]).numpy()
                train_keys=torch.cat([net(tr[s:s+96],mt[s:s+96])[1] for s in range(0,len(tr),96)]).numpy()
            close=cdist(keys,train_keys,"sqeuclidean")
            nnidx=np.argsort(close,axis=1)[:,:12]
            dist=np.take_along_axis(close,nnidx,axis=1)
            weight=np.exp(-dist/np.maximum(dist[:,-1:],1e-6)*2)*np.where(pseudo[nnidx],.6,1.)
            near=np.sum(xy[nnidx]*weight[:,:,None],axis=1)/weight.sum(1,keepdims=True)
            mode=grid[np.argmax(prob,axis=1)]
            local=prob*np.exp(-cdist(mode,grid,"sqeuclidean")/2/2.5**2)
            result[step]=dict(posterior_mean=prob@grid,local_mode=local@grid/local.sum(1,keepdims=True),local_knn=near)
            if save_path is not None:
                torch.save(dict(state=net.state_dict(),grid=torch.tensor(grid),train_keys=torch.tensor(train_keys),
                                train_positions=torch.tensor(xy),interpolated=torch.tensor(pseudo),
                                center=torch.tensor(center),scale=torch.tensor(scale),steps=step),save_path)
    return result


def summary(pred, truth):
    info=evaluate(pred,truth)
    info["median_tail_score"]=info["p50"]+.25*info["p95"]
    return info


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    with np.load(ROOT/"dense-training/training-labels.npz") as s:
        times,xy,pseudo=s["epochs"],s["xy"],s["interpolated"]
    with (ROOT/"spatial-split.csv").open() as f:
        rows=list(csv.DictReader(f))
    def when(role):
        return np.array([int(r["elapsed_us"]) for r in rows if r["role"]==role])
    vt,tt=when("validation"),when("test")
    blocked=set().union(*(set(np.arange(t-39*25000,t+1,25000)) for t in np.r_[vt,tt,when("buffer")]))
    tx,tm,tf=load(paths,times,blocked)
    vx,vm,vf=load(paths,vt,tf)
    ex,em,ef=load(paths,tt,tf|vf)
    with np.load(ROOT/"host-metric/validation-predictions.npz") as s:
        np.testing.assert_array_equal(vt,s["epochs"])
        bval=s["pred"]
    fixed=np.load(ROOT/"host-metric/predictions.npz")
    np.testing.assert_array_equal(tt,fixed["epochs"])
    btest=fixed["pred"]
    valxy=reference(vt,"validation")
    candidates=fit(tx,tm,xy,pseudo,vx,vm,None,(400,STEPS))
    best=None
    best_pure=None
    for step,modes in candidates.items():
        for method,p in modes.items():
            for weight in (0.,.5,1.):
                val=weight*p+(1-weight)*bval
                stats=summary(val,valxy)
                case=dict(steps=step,method=method,new_fraction=weight,validation=stats)
                if best is None or stats["median_tail_score"]<best["validation"]["median_tail_score"]:
                    best=case; valpred=val.copy()
                if weight==1. and (best_pure is None or stats["median_tail_score"]<best_pure["validation"]["median_tail_score"]):
                    best_pure=case
    (OUT/"selection.json").write_text(json.dumps(dict(selected=best,standalone=best_pure),indent=2)+"\n")
    scores=fit(tx,tm,xy,pseudo,ex,em,OUT/"spatial.pt",tuple(sorted({best["steps"],best_pure["steps"]})))
    def predict(report,ensemble,base):
        f=report["new_fraction"]
        return f*ensemble[report["steps"]][report["method"]]+(1-f)*base
    test_pred=predict(best,scores,btest)
    test_pure=predict(best_pure,scores,btest)
    truth=reference(tt,"test")
    splits=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    tr,fr=windows(splits["train"],True); te,fe=windows(splits["test"],False)
    assert fr.isdisjoint(fe)
    ct=np.array([r[0] for r in te])
    np.testing.assert_array_equal(ct,fixed["chronology_epochs"])
    cr,cm,cf=load(splits["train"],[r[0] for r in tr])
    er,enm,etf=load(splits["test"],ct,cf)
    cxy=np.stack([r[1] for r in tr]); cs=np.array([r[2] for r in tr])
    cp=fit(cr,cm,cxy,cs,er,enm,OUT/"chronology.pt",tuple(sorted({best["steps"],best_pure["steps"]})))
    ctruth=np.stack([r[1] for r in te])
    chronology=predict(best,cp,fixed["chronology"])
    result=dict(spatial=summary(test_pred,truth),spatial_standalone=summary(test_pure,truth),
                chronology=summary(chronology,ctruth),chronology_standalone=summary(predict(best_pure,cp,fixed["chronology"]),ctruth),
                shared_rf_frames=0)
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(OUT/"predictions.npz",epochs=tt,truth=truth,pred=test_pred,standalone=test_pure,val_epochs=vt,
                        val_truth=valxy,val_pred=valpred,chronology_epochs=ct,chronology_truth=ctruth,chronology=chronology)
    print(json.dumps(dict(primary=best,standalone=best_pure,results=result),indent=2))


if __name__=="__main__":
    main()
