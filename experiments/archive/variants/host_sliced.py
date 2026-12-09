"""Localize using uniformly distributed pair-comparison directions with a joint 2D inverse."""

import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
import torch
from torch import nn
from torch.nn import functional as F

from host_sim_metric import FIELD, prepared
from host_ordinal import inputs, refs, report, SEEDS

OUT=FIELD/"host-sliced"


class Sliced(nn.Module):
    def __init__(self, n, directions):
        super().__init__()
        self.n=directions
        self.single=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32))
        self.joint=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),
                                 nn.Linear(48,3*directions))

    def compare(self,a,b):
        avg=(a+b)*.5
        d=a-b
        left=self.joint(torch.cat((d,avg,d.abs()),axis=-1))
        right=self.joint(torch.cat((-d,avg,d.abs()),axis=-1))
        signed=(left-right).chunk(3,dim=-1); symmetric=(left+right).chunk(3,dim=-1)
        return .5*signed[0],5*signed[1],.4+4.5*torch.sigmoid(.5*symmetric[2])


def invert(net,inputs,train,held,xy,ref_weights,angles):
    # Sample each scalar half-space likelihood along its own normal. Summing
    # interpolated projections recovers the full joint planar cost, including
    # mutually inconsistent pair statements. Mode search is in continuous XY.
    extent=np.stack((xy.min(0)-9,xy.max(0)+9))
    axes=[np.arange(extent[0,k],extent[1,k]+.1,.4) for k in range(2)]
    grid=np.stack(np.meshgrid(*axes,indexing="ij"),-1).reshape(-1,2)
    directions=angles.numpy()
    origins=xy@directions.T
    projected=grid@directions.T
    support=[np.arange(projected[:,a].min()-.4,projected[:,a].max()+.45,.1)
             for a in range(len(directions))]
    diffs=[s[:,None]-origins[:,a] for a,s in enumerate(support)]
    sig=[expit(d) for d in diffs]
    results=[]
    with torch.inference_mode():
        z=net.single(inputs)
        for h in held:
            sign,off,sigma=net.compare(z[h].expand(len(train),-1),z[train])
            p=sign.sigmoid().numpy();o=off.numpy();sc=sigma.numpy()
            curves=[]
            for a in range(len(directions)):
                ag=sig[a]*p[:,a]+(1-sig[a])*(1-p[:,a])
                residual=(diffs[a]-o[:,a])/sc[:,a].clip(.5,6)
                loss=-np.log(ag.clip(.005,1))+.22*np.log1p(.5*residual**2)
                curves.append(loss@ref_weights)
            score=sum(np.interp(projected[:,a],s,c) for a,(s,c) in enumerate(zip(support,curves)))
            initial=grid[np.argmin(score)]
            def cost(loc):
                projections=directions@loc
                return sum(np.interp(t,s,c) for t,s,c in zip(projections,support,curves))
            p=minimize(cost,initial,method="Powell",bounds=extent.T,options={"xtol":.005,"ftol":1e-7})
            # Powell line searches can leave the initial basin on nonconvex sums.
            results.append(p.x if cost(p.x)<score.min() else initial)
    return np.asarray(results)


def run(d, angles, steps, held):
    tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
    xy=d["xy"][tr].numpy()
    w,pairs,hard=refs(xy,d["t"][tr])
    x=inputs(d,tr)
    directions=torch.tensor(np.array([[np.cos(a),np.sin(a)] for a in np.arange(angles)*np.pi/angles]),dtype=torch.float32)
    bank={s:[] for s in steps}
    state={}
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        net=Sliced(x.shape[-1],angles)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        for step in range(1,max(steps)+1):
            ii=rng.choice(len(tr),192,p=w)
            jj=[rng.choice(hard[k] if i%2==0 and len(hard[k]) else pairs[k]) for i,k in enumerate(ii)]
            a=tr[ii];b=tr[jj]
            z=net.single(torch.cat((x[a],x[b]))+.035*torch.randn(2*len(a),x.shape[-1]))
            sign,offset,sigma=net.compare(z[:len(a)],z[len(a):])
            target=(d["xy"][a]-d["xy"][b])@directions.T
            loss=F.binary_cross_entropy_with_logits(sign,(target/.6).sigmoid())+.36*(
                torch.log(sigma)+torch.log1p(.5*((target-offset)/sigma)**2)).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
            if step in steps:
                bank[step].append(invert(net,x,tr,held,xy,w,directions))
                state[(seed,step)]={k:v.detach().clone() for k,v in net.state_dict().items()}
    return {s:np.mean(guesses,axis=0) for s,guesses in bank.items()},state


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    results={}
    spec={}
    for part in ("spatial","chronology"):
        d=prepared(chrono=part!="spatial")
        test=np.flatnonzero(d["role"]=="test");val=np.flatnonzero(d["role"]=="validation")
        with np.load(FIELD/"host-ordinal"/f"{part}.npz") as f:
            np.testing.assert_array_equal(f["epochs"],d["t"][test])
            orig=f["pred"]
            if part=="spatial":
                np.testing.assert_array_equal(f["val_epochs"],d["t"][val]);base_val=f["val_pred"]
        if part=="spatial":
            options=[]
            bank={}
            for n in (4,8):
                values,_=run(d,n,(200,650),val)
                for steps,v in values.items():
                    bank[n,steps]=v
                    for fraction in (0.,.25,.5,.75,1.):
                        m=report(v*fraction+base_val*(1-fraction),d["xy"][val].numpy())
                        options.append(dict(directions=n,steps=steps,weight=fraction,validation=m))
            choice=min(options,key=lambda r:r["validation"]["median_tail_score"])
            pure=min((r for r in options if r["weight"]==1.),key=lambda r:r["validation"]["median_tail_score"])
            if choice["weight"]==0.:
                choice=dict(pure,weight=0.,validation=choice["validation"])
            spec=dict(primary=choice,standalone=pure)
            (OUT/"selection.json").write_text(json.dumps(spec,indent=2))
        needed={(q["directions"],q["steps"]) for q in spec.values()}
        hold={}
        for n in sorted({k for k,_ in needed}):
            values,states=run(d,n,sorted(s for m,s in needed if m==n),test)
            for s,v in values.items():hold[n,s]=v
            for (seed,steps),model in states.items():
                torch.save(model,OUT/f"{part}-{n}-{steps}-{seed}.pt")
        chosen=spec["primary"];pure=spec["standalone"]
        pred=chosen["weight"]*hold[chosen["directions"],chosen["steps"]]+(1-chosen["weight"])*orig
        standalone=hold[pure["directions"],pure["steps"]]
        y=d["xy"][test].numpy()
        result=dict(primary=report(pred,y),pure=report(standalone,y),original=report(orig,y))
        results[part]=result
        store=dict(epochs=d["t"][test],truth=y,pred=pred,standalone=standalone)
        if part=="spatial":
            vp=chosen["weight"]*bank[chosen["directions"],chosen["steps"]]+(1-chosen["weight"])*base_val
            store.update(val_epochs=d["t"][val],val_pred=vp,val_truth=d["xy"][val].numpy())
        np.savez_compressed(OUT/f"{part}-predictions.npz",**store)
        (OUT/"results.json").write_text(json.dumps(results,indent=2))
        print(part,spec["primary"],result,flush=True)


if __name__=="__main__":
    main()
