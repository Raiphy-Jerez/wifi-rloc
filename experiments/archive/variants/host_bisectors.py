"""Localize by jointly ranking heterogeneous pairs of measured training references."""
from collections import Counter
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.distance import cdist
from scipy.special import expit

from host_ordinal import inputs,report
from host_sim_metric import FIELD,prepared

OUT=FIELD/"host-bisectors"


class Triple(nn.Module):
    """The learned margin is exactly antisymmetric in its reference arguments."""
    def __init__(self,n):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,24))
        self.judge=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def compare(self,q,a,b):
        def branch(q,a,b):
            return self.judge(torch.cat((abs(q-a),abs(q-b),a-b,(a+b)/2),dim=-1)).squeeze(-1)
        return branch(q,a,b)-branch(q,b,a)


def sampler(y,rssi,t):
    d=cdist(y,y)
    rf=cdist(rssi,rssi)
    valid=(np.abs(t[:,None]-t)>=1e6)&(d>1.)
    cells=np.floor(y/2.).astype(int)
    w=np.array([1/Counter(map(tuple,cells))[tuple(c)] for c in cells]);w/=w.sum()
    rng=np.random.default_rng(442)
    banks=[]
    for q in range(len(y)):
        ix=np.flatnonzero(valid[q])
        a,b=np.triu_indices(len(ix),1)
        a,b=ix[a],ix[b]
        ok=(d[a,b]>3.)&(abs(t[a]-t[b])>=1e6)
        a,b=a[ok],b[ok]
        same=(abs(rf[q,a]-rf[q,b])<1.2)&(abs(d[q,a]-d[q,b])>2)
        def subsample(a,b):
            pick=rng.choice(len(a),min(750,len(a)),replace=False)
            return np.stack((a[pick],b[pick]),axis=1)
        banks.append((subsample(a,b),subsample(a[same],b[same]) if same.any() else subsample(a,b)))
    return w,banks


def grid_refs(y):
    cells=np.floor(y/2).astype(int)
    chosen=[]
    for cell in np.unique(cells,axis=0):
        ix=np.flatnonzero((cells==cell).all(1))
        mid=(cell+.5)*2
        chosen.append(ix[np.linalg.norm(y[ix]-mid,axis=1).argmin()])
    a,b=np.triu_indices(len(chosen),1)
    ref=np.array(chosen)
    a,b=ref[a],ref[b]
    ok=np.linalg.norm(y[a]-y[b],axis=1)>3.
    a,b=a[ok],b[ok]
    axes=[np.arange(np.floor(v.min()-3),np.ceil(v.max()+3.1),.4) for v in y.T]
    grid=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
    # Normalized bisector signed distance is positive where reference A is nearer.
    sep=np.linalg.norm(y[a]-y[b],axis=1)
    mid=(y[a]+y[b])*.5
    normals=(y[a]-y[b])/sep[:,None]
    plane=(grid@normals.T)-(mid*normals).sum(1)
    return a,b,grid,plane


def rankings(net,x,tr,idx,a,b):
    with torch.no_grad():
        z=net.encode(x)
        score=[]
        for q in idx:
            v=net.compare(z[q].expand(len(a),-1),z[tr[a]],z[tr[b]])
            score.append(v.numpy())
    return np.stack(score)


def invert(logits,grid,plane,decision):
    # A score is a soft preference between supports; fit these at all grid points
    # with soft, Euclidean perpendicular-bisector half-space constraints.
    expected=expit(plane/1.25).astype('f')
    log_A=np.log(np.clip(expected,.01,1));log_B=np.log(np.clip(1-expected,.01,1))
    probability=expit(logits)
    cost=-(probability@log_A.T+(1-probability)@log_B.T)/len(logits.T)
    best=grid[cost.argmin(1)]
    if decision=="min":
        return best
    p=np.exp(-(cost-cost.min(1,keepdims=True))*15)
    return p@grid/p.sum(1,keepdims=True)


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    for part,chrono in (("spatial",False),("chronology",True)):
        d=prepared(chrono=chrono);tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        v=np.flatnonzero(d["role"]=="validation");te=np.flatnonzero(d["role"]=="test")
        ts=d["t"];xy=d["xy"].numpy();x=inputs(d,tr)
        raw=d["windows"][tr].numpy()
        sig=np.nanmedian(np.where(raw[:,:,:,-1]>0,raw[:,:,:,0]*10-60,np.nan),axis=1)
        w,banks=sampler(xy[tr],sig,ts[tr])
        physical=cdist(xy[tr],xy[tr])
        agrid,bgrid,grid,plane=grid_refs(xy[tr])
        with np.load(FIELD/"host-ordinal"/(part+".npz")) as f:
            prior=f["pred"];vprior=None if chrono else f["val_pred"]
            np.testing.assert_array_equal(f["epochs"],ts[te])
        caps=(160,400) if not chrono else sorted({cfg["steps"],scfg["steps"]})
        vprob={k:[] for k in caps}
        for seed in (328,1711):
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            net=Triple(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.0009,weight_decay=.01)
            for step in range(1,max(caps)+1):
                q=rng.choice(len(tr),192,p=w)
                pair=np.stack([banks[qi][j%2][rng.integers(len(banks[qi][j%2]))] for j,qi in enumerate(q)])
                a,b=pair[:,0],pair[:,1]
                f=x[tr[np.r_[q,a,b]]];features=net.encode(f+.035*torch.randn_like(f))
                qf,af,bf=torch.chunk(features,3)
                margin=net.compare(qf,af,bf)
                # Query labels enter only in training labels for reference ranking.
                target=torch.tensor(expit((physical[q,b]-physical[q,a])/1.25),dtype=torch.float32)
                loss=F.binary_cross_entropy_with_logits(margin,target)
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
                if step in caps:
                    torch.save(net.state_dict(),OUT/f"{part}-{seed}-{step}.pt")
                    if not chrono:vprob[step].append(rankings(net,x,tr,v,agrid,bgrid))
        if not chrono:
            best=None;standalone=None
            for steps,l in vprob.items():
                for decision in ("min","mean"):
                    pp=invert(np.mean(l,axis=0),grid,plane,decision)
                    for gain in (0.,.25,.5,.75,1):
                        pred=gain*pp+(1-gain)*vprior
                        metrics=report(pred,xy[v]);row=(metrics["median_tail_score"],dict(steps=steps,decision=decision,gain=gain),metrics,pred)
                        if best is None or row[0]<best[0]:best=row
                        if gain==1 and (standalone is None or row[0]<standalone[0]):standalone=row
            _,cfg,vm,vpred=best
            _,scfg,sv,_=standalone
            (OUT/"selection.json").write_text(json.dumps(dict(selection=cfg,validation=vm,standalone=scfg,standalone_validation=sv),indent=2))
        logits_by_step={}
        for step in {cfg["steps"],scfg["steps"]}:
            test_scores=[]
            for seed in (328,1711):
                net=Triple(x.shape[1]);net.load_state_dict(torch.load(OUT/f"{part}-{seed}-{step}.pt",weights_only=True))
                test_scores.append(rankings(net,x,tr,te,agrid,bgrid))
            logits_by_step[step]=np.mean(test_scores,axis=0)
        logits=logits_by_step[scfg["steps"]]
        pure_pred=invert(logits,grid,plane,scfg["decision"])
        compare=invert(logits_by_step[cfg["steps"]],grid,plane,cfg["decision"])
        pred=cfg["gain"]*compare+(1-cfg["gain"])*prior
        ideal=cdist(xy[te],xy[tr[bgrid]])-cdist(xy[te],xy[tr[agrid]])
        decided=abs(ideal)>2
        stats=dict(test=report(pred,xy[te]),baseline=report(prior,xy[te]),unblended=report(pure_pred,xy[te]),
                   training_fixes=len(tr),reference_cells=len(set(agrid)|set(bgrid)),reference_pairs=len(agrid),
                   decisively_separated_pair_accuracy=float(np.mean((logits[decided]>0)==(ideal[decided]>0))))
        (OUT/(part+"-results.json")).write_text(json.dumps(stats,indent=2))
        np.savez_compressed(OUT/(part+"-predictions.npz"),epochs=ts[te],truth=xy[te],pred=pred,unblended=pure_pred,
                            val_epochs=ts[v],val_pred=vpred if not chrono else np.zeros((0,2)))
        print(part,stats,flush=True)


if __name__=="__main__":
    main()
