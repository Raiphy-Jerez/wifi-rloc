"""Learn anisotropic anchor-pair kernels on held-out areas inside training only."""
from collections import Counter
from itertools import combinations
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from host_sim_metric import FIELD, OUT as SRC, SEEDS, prepared, Encoder, infer, train_epoch
from host_ordinal import report

OUT=FIELD/"host-ard"
PAIRS=list(combinations(range(4),2))


def feature_maps(ds,support,indices):
    blocks=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Encoder()
        net.load_state_dict(torch.load(SRC/f"synthetic-seed-{seed}.pt",weights_only=True))
        # Both immutable synthetic features and locally adapted features enter the kernel.
        for adapted in (False,True):
            if adapted:
                opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
                rng=np.random.default_rng(seed+8259)
                for _ in range(8):train_epoch(net,opt,ds,support,rng)
            _,e,signal=infer(net,ds,indices)
            blocks.append(e.reshape(-1,4,16))
    blocks.append(signal.reshape(-1,4,3))
    features=np.concatenate(blocks,axis=2)
    count=len(support)
    # Per-anchor scalers use only current fold training data.
    q=np.percentile(features[:count],[10,50,90],axis=0)
    return torch.tensor(np.clip((features-q[1])/np.maximum((q[2]-q[0])/2.563,.07),-5,5),dtype=torch.float32)


class Kernel(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.axes=nn.Parameter(torch.zeros((4,dim)))
        self.gates=nn.Parameter(torch.full((len(PAIRS)+2,),1./8))
        self.linear=nn.Parameter(torch.tensor(-2.))
        self.width=nn.Parameter(torch.tensor(.3))
        self.ridge=nn.Parameter(torch.tensor(-2.8))

    def weights(self):
        # Euclidean projection onto simplex; poorly performing pairs may reach an exact zero.
        v=self.gates
        sv=torch.sort(v,descending=True).values
        flip=(sv.cumsum(0)-1)/torch.arange(1,len(v)+1,dtype=v.dtype)
        threshold=flip[(sv>flip).nonzero()[-1,0]]
        return torch.relu(v-threshold)

    def forward(self,x,n):
        g=self.weights()
        dim=x.shape[-1]
        z=x*torch.exp(self.axes.clamp(-2.,2.))/math.sqrt(dim)
        base=torch.stack([torch.cdist(z[:,i],z[:n,i]).square() for i in range(4)])
        prec=.5*torch.exp(-2*self.width.clamp(-1.5,1.5))
        result=g[6]*torch.exp(-prec*base.mean(0))
        result=result+g[7]*torch.exp(-prec*base).mean(0)
        for i,(a,b) in enumerate(PAIRS):
            result=result+g[i]*torch.exp(-prec*(base[a]+base[b])/2)
        flat=z.flatten(1)/2
        return result+self.linear.exp()*(flat@flat[:n].T)


def solve_map(net,features,xy,reg):
    k=net(features,len(xy))
    matrix=k[:len(xy)]+torch.diag(reg*net.ridge.clamp(-6,0).exp())
    trend=xy.mean(0)
    alpha=torch.linalg.solve(matrix,xy-trend)
    return trend+k[len(xy):]@alpha


def penalty(xy):
    cells=[tuple(c) for c in np.floor(xy.numpy()/2.)]
    counts=Counter(cells)
    return torch.tensor([math.sqrt(counts[c]) for c in cells],dtype=torch.float32)


def fit(ds,support):
    pos=ds["xy"][support]
    times=ds["t"][support]
    tiles=np.floor(pos.numpy()/4).astype(int)
    unique,where=np.unique(tiles,axis=0,return_inverse=True)
    folds=np.random.default_rng(937).permutation(len(unique))[where]%5
    cache=[];sizes=[]
    for i in range(5):
        query=np.flatnonzero(folds==i)
        train=np.flatnonzero((folds!=i)&(abs(times[:,None]-times[query]).min(1)>=1_000_000))
        assert set(map(tuple,tiles[train])).isdisjoint(map(tuple,tiles[query]))
        assert abs(times[train,None]-times[query]).min()>=1e6
        f=feature_maps(ds,support[train],support[np.r_[train,query]])
        cache.append((f,pos[train],penalty(pos[train]),pos[query]))
        sizes.append((len(train),len(query)))
    net=Kernel(cache[0][0].shape[-1])
    opt=torch.optim.Adam(net.parameters(),lr=.015)
    initial=[]
    for step in range(120):
        x,y,reg,truth=cache[step%5]
        pred=solve_map(net,x,y,reg)
        cost=torch.sqrt((pred-truth).square().sum(1)+.25).mean()
        if step<5:initial.append(float(cost.detach()))
        reg_loss=.05*net.axes.square().mean()
        loss=cost+reg_loss
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),4)
        opt.step()
    return net,dict(purged_inner_folds=sizes,initial_mean_smooth_distance=float(np.mean(initial)),
                    pair_order=PAIRS,weights=net.weights().detach().tolist(),width=float(net.width.detach().exp()),
                    ridge=float(net.ridge.detach().exp()),linear=float(net.linear.detach().exp()),
                    ard_factor_span=np.quantile(net.axes.detach().exp().numpy(),[0,.1,.5,.9,1]).tolist())


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    for part,chrono in (("spatial",False),("chronology",True)):
        ds=prepared(chrono=chrono)
        support=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
        v=np.flatnonzero(ds["role"]=="validation");t=np.flatnonzero(ds["role"]=="test")
        net,details=fit(ds,support)
        indices=np.r_[support,v,t]
        feats=feature_maps(ds,support,indices)
        with torch.no_grad():
            prediction=solve_map(net,feats,ds["xy"][support],penalty(ds["xy"][support])).numpy()
        with np.load(FIELD/"host-ordinal"/(part+".npz")) as f:
            base=f["pred"]
            np.testing.assert_array_equal(ds["t"][t],f["epochs"])
            if not chrono:vbase=f["val_pred"]
        y=ds["xy"].numpy()
        if not chrono:
            best=None
            for gain in (0,.25,.5,.75,1):
                p=gain*prediction[:len(v)]+(1-gain)*vbase
                m=report(p,y[v])
                if best is None or m["median_tail_score"]<best[0]:
                    best=m["median_tail_score"],gain,p,m
            _,gain,vpred,valid=best
            (OUT/"selection.json").write_text(json.dumps(dict(gain=gain,validation=valid,standalone=report(prediction[:len(v)],y[v])),indent=2))
        else:vpred=np.empty((0,2))
        out=gain*prediction[len(v):]+(1-gain)*base
        # Descriptive paired error changes categorised by nearest train position.
        from scipy.spatial.distance import cdist
        gap=cdist(y[t],y[support]).min(1)
        improvement=np.linalg.norm(base-y[t],axis=1)-np.linalg.norm(prediction[len(v):]-y[t],axis=1)
        buckets={}
        for name,selected in (("within_one_m",gap<1),("one_to_two_m",(gap>=1)&(gap<2)),("over_two_m",gap>=2)):
            if selected.any():buckets[name]=dict(n=int(selected.sum()),standalone_mean_error_reduction_m=float(improvement[selected].mean()))
        summary=dict(gain=gain,test=report(out,y[t]),standalone=report(prediction[len(v):],y[t]),baseline=report(base,y[t]),calibration=details,diagnostic=buckets)
        torch.save(net.state_dict(),OUT/(part+"-kernel.pt"))
        (OUT/(part+"-results.json")).write_text(json.dumps(summary,indent=2))
        np.savez_compressed(OUT/(part+"-predictions.npz"),epochs=ds["t"][t],pred=out,truth=y[t],val_epochs=ds["t"][v],val_pred=vpred,standalone=prediction[len(v):])
        print(part,summary,flush=True)


if __name__=="__main__":
    main()
