"""Learn a local RF distance function from inner spatial folds of the training data."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from combined_history import ROOT, evaluate

OUT=ROOT/"host-geometry-metric"
SEED=19847


def data(split):
    with np.load(ROOT/"host-forest"/f"{split}-cache.npz") as saved:
        return dict(saved)


class SpatialKernel(nn.Module):
    def __init__(self, dims, rank):
        super().__init__()
        self.ard=nn.Parameter(torch.zeros(dims))
        self.proj=nn.Parameter(torch.randn(dims,rank)*.04)
        self.log_ridge=nn.Parameter(torch.tensor(-3.5))

    def embedding(self,x):
        return torch.cat((x*self.ard.clamp(-4,3).exp()/np.sqrt(x.shape[1]),
                          x @ self.proj/np.sqrt(self.proj.shape[-1])),dim=-1)

    def forward(self,x,xy,q,aug):
        z=self.embedding(torch.cat((x,q),dim=0))
        dist=torch.cdist(z,z[:len(x)]).square()
        k=(-.5*dist).exp()
        ridge=self.log_ridge.clamp(-7,-1).exp() / torch.where(aug,.35,1.)
        bias=xy.mean(0)
        coef=torch.linalg.solve(k[:len(x)]+ridge.diag(),xy-bias)
        return k[len(x):] @ coef+bias


def fit(d,rank,steps,checkpoints):
    torch.manual_seed(SEED); rng=np.random.default_rng(SEED)
    xy=d["train_xy"]
    x=d["train_x"]
    cen=np.median(x,axis=0)
    lo,hi=np.percentile(x,[10,90],axis=0)
    span=np.maximum((hi-lo)/2.56, .035)
    def transform(features):
        return torch.tensor(np.clip((features-cen)/span,-5,5),dtype=torch.float32)
    tr=transform(x)
    y=torch.tensor(xy,dtype=torch.float32)
    aug=torch.tensor(d["train_aug"])
    cells=np.floor(xy/2).astype(int)
    _,inverse=np.unique(cells,axis=0,return_inverse=True)
    model=SpatialKernel(x.shape[-1],rank)
    groups=np.unique(inverse)
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    records={}
    for i in range(1,steps+1):
        hidden=rng.choice(groups,max(3,len(groups)//5),replace=False)
        mask=np.isin(inverse,hidden)
        training=rng.choice(np.flatnonzero(~mask),min(210,int((~mask).sum())),replace=False)
        idx=np.flatnonzero(mask & ~d["train_aug"])
        query=rng.choice(idx,min(len(idx),40),replace=False)
        pos=model(tr[training],y[training],tr[query],aug[training])
        error=torch.sqrt(.15+(pos-y[query]).square().sum(-1))
        loss=error.mean()+.007*model.ard.square().mean()+.001*model.proj.square().sum(0).mean()
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        opt.step()
        if i in checkpoints:
            records[i]={k:v.detach().clone() for k,v in model.state_dict().items()}
    return model,records,transform,tr,y,aug


def score(p,y):
    m=evaluate(p,y)
    return m["p50"]+.25*m["p95"]


def select():
    d=data("spatial")
    best=None; choices=[]
    for rank in (4,12):
        model,states,transform,tr,y,aug=fit(d,rank,160,(0,10,35,80,160))
        for step,state in states.items():
            model.load_state_dict(state)
            with torch.no_grad():
                pred=model(tr,y,transform(d["validation_x"]),aug).numpy()
            s=score(pred,d["validation_xy"])
            choices.append(dict(rank=rank,step=step,score=s))
            if best is None or s<best[0]:
                best=(s,rank,step,pred)
    _,rank,step,pred=best
    selection=dict(rank=rank,step=step,validation=evaluate(pred,d["validation_xy"]),candidates=choices)
    (OUT/"selection.json").write_text(json.dumps(selection,indent=2))
    return rank,step


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    rank,steps=select()
    results={}
    for split in ("spatial","chronology"):
        d=data(split)
        m,_,transform,tr,y,aug=fit(d,rank,steps,())
        with torch.no_grad():
            pred=m(tr,y,transform(d["test_x"]),aug).numpy()
            vp=m(tr,y,transform(d["validation_x"]),aug).numpy()
        results[split]=evaluate(pred,d["test_xy"])
        np.savez_compressed(OUT/f"{split}-predictions.npz",epochs=d["test_epochs"],pred=pred,truth=d["test_xy"],
                            val_epochs=d["validation_epochs"],val_pred=vp)
    (OUT/"results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results))


if __name__=="__main__":
    main()
