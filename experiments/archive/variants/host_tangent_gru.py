"""Fit a causal GRU over four successive quarter-second RF embeddings."""

import json
from collections import Counter
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from combined_history import evaluate
from host_tangent import OUT, roles_data


class Decoder(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.gru = nn.GRU(dims, 24, batch_first=True)
        self.xy = nn.Sequential(nn.Linear(24+dims,32), nn.SiLU(),nn.Dropout(.08),nn.Linear(32,2))

    def forward(self, x):
        _, state = self.gru(x[:,3:])
        return self.xy(torch.cat((state.squeeze(0),x[:,0]),dim=1))


def train(data, target, weight, query, seed, checkpoints):
    torch.manual_seed(seed)
    model = Decoder(data.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    outputs={}
    for step in range(1,max(checkpoints)+1):
        model.train()
        i=torch.randint(len(data),(48,))
        x=data[i]+torch.randn_like(data[i])*.04
        x[:,3:]=torch.where((torch.rand(48,4,1)<.1), x[:,:1],x[:,3:])
        pred=model(x)
        loss=(weight[i]*F.smooth_l1_loss(pred,target[i],beta=.20,reduction="none").sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        if step in checkpoints:
            model.eval()
            with torch.no_grad():
                outputs[step]=model(query).numpy()*10+10
    return outputs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("partition",choices=("spatial","chronology"))
    part=ap.parse_args().partition
    torch.set_num_threads(1)
    (trainx,valx,testx),vt,tt,ts,xy,pseudo,yval=roles_data(part)
    mid=np.median(trainx.reshape(-1,trainx.shape[-1]),axis=0)
    q=np.quantile(trainx.reshape(-1,trainx.shape[-1]),[.1,.9],axis=0)
    sd=np.maximum((q[1]-q[0])/2.56,.06)
    normalized=lambda x:torch.tensor(np.clip((x-mid)/sd,-5.,5.),dtype=torch.float32)
    x=normalized(trainx)
    target=torch.tensor((xy-10)/10,dtype=torch.float32)
    cells=[tuple(c) for c in np.floor(xy/2)]
    counts=Counter(cells)
    w=np.where(pseudo,.35,1.)/np.sqrt([counts[c] for c in cells])
    w=torch.tensor(w/w.mean(),dtype=torch.float32)
    steps=[150,400,850]
    seeds=[3541,2811,36]
    validation=[train(x,target,w,normalized(valx),seed,steps) for seed in seeds]
    with np.load(OUT/f"{part}-predictions.npz") as ref:
        np.testing.assert_array_equal(vt,ref["val_epochs"])
        baseline=ref["val_pred"]
    best=None
    for s in steps:
        ensemble=np.mean([r[s] for r in validation],axis=0)
        for coeff in (0.,.25,.5,.75,1.):
            p=ensemble*coeff+baseline*(1-coeff)
            stats=evaluate(p,yval)
            if best is None or stats["selection_score"]<best[0]:
                best=(stats["selection_score"],s,coeff,stats,p)
    _,s,coeff,vstats,vp=best
    cfg=dict(steps=s,seed_ensemble=seeds,gru_fraction=coeff)
    (OUT/f"{part}-gru-selection.json").write_text(json.dumps(dict(config=cfg,validation=vstats),indent=2))
    predictions=[train(x,target,w,normalized(testx),seed,[s])[s] for seed in seeds]
    with np.load(OUT/f"{part}-predictions.npz") as ref:
        np.testing.assert_array_equal(tt,ref["epochs"])
        p=np.mean(predictions,0)*coeff+ref["pred"]*(1-coeff)
        y=ref["truth"]
    stats=evaluate(p,y)
    result=dict(config=cfg,validation=vstats,test=stats)
    (OUT/f"{part}-gru-results.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(OUT/f"{part}-gru-predictions.npz",epochs=tt,truth=y,pred=p,
                        val_epochs=vt,val_truth=yval,val_pred=vp)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
