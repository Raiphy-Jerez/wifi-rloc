"""Train through constrained inversion of signed RF comparisons to site coordinates."""
import json
import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from host_ordinal import Compare, SEEDS, inputs, refs, invert, report
from host_sim_metric import FIELD, prepared

OUT=FIELD/"host-ordinal-decision"
STEPS=(60,160)
MODES=("pairs","decision")
SUPPORT=32
BATCH=16


def decision(sign, offset, sigma, support_xy, grid, temperature):
    # Broadcast queries x support x XY axes x coordinate candidates. These are
    # the same per-axis sign likelihood and Cauchy costs used in deployment.
    delta=grid[None,None,:,:]-support_xy[:,:,:,None]
    expected=delta.sigmoid()
    proba=sign.sigmoid()[:,:,:,None]
    agree=expected*proba+(1-expected)*(1-proba)
    err=(delta-offset[:,:,:,None])/sigma.clamp(.5,6)[:,:,:,None]
    cost=(-agree.clamp(.005,1).log()+.22*torch.log1p(.5*err.square())).mean(1)
    posterior=(-cost/temperature).softmax(dim=-1)
    return (posterior*grid[None]).sum(-1)


def fit(tag,x,xy,stamps,train,chrono):
    pos=xy[train].numpy()
    weights,_,_=refs(pos,stamps[train])
    cells=np.floor(pos/2)
    different=np.any(cells[:,None]!=cells[None,:],axis=2)
    gap=stamps[train,None]-stamps[train]
    allowed=different & (cdist(pos,pos)>=.65)
    allowed &= gap>=1.05e6 if chrono else abs(gap)>=1.05e6
    candidates=[np.flatnonzero(a) for a in allowed]
    eligible=np.array([len(c)>=SUPPORT for c in candidates])
    query_weights=weights*eligible
    query_weights/=query_weights.sum()
    assert eligible.any()
    # Common grid for an episode only depends on labeled calibration support.
    # Normalize axes via separate fixed grids, with the original 8 meter margins.
    grid=torch.stack([torch.linspace(float(pos[:,k].min())-8,float(pos[:,k].max())+8,145) for k in range(2)])
    for mode in MODES:
        for seed in SEEDS:
            torch.manual_seed(seed+901)
            rng=np.random.default_rng(seed+901)
            net=Compare(x.shape[1])
            net.load_state_dict(torch.load(FIELD/"host-motion-experts"/f"{tag}-{seed}-all.pt",weights_only=True))
            opt=torch.optim.AdamW(net.parameters(),lr=.00016,weight_decay=.01)
            for step in range(1,max(STEPS)+1):
                q=rng.choice(len(train),BATCH,p=query_weights)
                ref=[]
                for row in q:
                    valid=candidates[row]
                    wr=weights[valid]/weights[valid].sum()
                    ref.append(rng.choice(valid,SUPPORT,replace=False,p=wr))
                a=train[q];b=train[np.stack(ref)]
                xa=x[a];xb=x[b]
                # RF embedding stays shared for the query and each reference.
                za=net.single(xa+.03*torch.randn_like(xa))
                zb=net.single(xb+.03*torch.randn_like(xb))
                sign,offset,sigma=net.compare(za[:,None].expand(-1,SUPPORT,-1),zb)
                delta=xy[a,None]-xy[b]
                pair=F.binary_cross_entropy_with_logits(sign,(delta/.6).sigmoid())
                pair+=.36*(sigma.log()+torch.log1p(.5*((delta-offset)/sigma)**2)).mean()
                if mode=="decision":
                    temp=.025*(.008/.025)**(min(step,STEPS[0])/STEPS[0])
                    prediction=decision(sign,offset,sigma,xy[b],grid,temp)
                    point=F.smooth_l1_loss(prediction,xy[a],beta=1.5)
                    loss=pair+.40*point
                else:
                    loss=pair
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3)
                opt.step()
                if step in STEPS:
                    torch.save(net.state_dict(),OUT/f"{tag}-{mode}-{seed}-{step}.pt")
    return weights,dict(training_support=len(train),eligible_training_queries=int(eligible.sum()),
                        maximum_episode_support=SUPPORT,training_time_guard_seconds=1.05,
                        different_2m_cells=True,min_training_support_distance=.65,
                        inner_refs_must_be_earlier=bool(chrono))


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    results={}
    for tag,chrono in (("spatial",False),("chronology",True)):
        d=prepared(chrono)
        xys=d["xy"];stamps=d["t"]
        tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        val=np.flatnonzero(d["role"]=="validation")
        te=np.flatnonzero(d["role"]=="test")
        x=inputs(d,tr)
        weights,audit=fit(tag,x,xys,stamps,tr,chrono)
        with np.load(FIELD/"host-motion-experts"/f"{tag}.npz") as baseline:
            np.testing.assert_array_equal(stamps[te],baseline['epochs'])
            prior=baseline['pred']
            if not chrono:
                np.testing.assert_array_equal(stamps[val],baseline['val_epochs'])
                valprior=baseline['val_pred']
        def predict(idx,previous):
            all_preds={}
            for mode,step in [("start",0)]+[(m,s) for m in MODES for s in STEPS]:
                seed_preds=[]
                for seed in SEEDS:
                    source=(FIELD/"host-motion-experts"/f"{tag}-{seed}-all.pt" if mode=="start"
                            else OUT/f"{tag}-{mode}-{seed}-{step}.pt")
                    net=Compare(x.shape[-1])
                    net.load_state_dict(torch.load(source,weights_only=True))
                    net.eval()
                    seed_preds.append(invert(net,x,tr,idx,xys[tr].numpy(),weights))
                all_preds[f"{mode}_{step}"]=np.mean(seed_preds,axis=0)
            start=all_preds.pop("start_0")
            return dict(unchanged=previous,**{k:previous+.75*(p-start) for k,p in all_preds.items()})
        if not chrono:
            val_preds=predict(val,valprior)
            vscores={k:report(v,xys[val].numpy()) for k,v in val_preds.items()}
            chosen=min(vscores,key=lambda name:vscores[name]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=chosen,validation=vscores),indent=2)+"\n")
            print("validation",chosen,{k:round(v["median_tail_score"],3) for k,v in vscores.items()},flush=True)
        pred=predict(te,prior)
        y=xys[te].numpy()
        scores={k:report(p,y) for k,p in pred.items()}
        extra={}
        if not chrono:
            extra=dict(val_epochs=stamps[val],val_truth=xys[val].numpy(),val_pred=val_preds[chosen])
        np.savez_compressed(OUT/f"{tag}.npz",epochs=stamps[te],truth=y,pred=pred[chosen],
                            **{f"pred_{k}":p for k,p in pred.items()},**extra)
        audit["min_support_test_separation_seconds"]=np.abs(stamps[tr,None]-stamps[te]).min()/1e6
        assert audit["min_support_test_separation_seconds"]>=1.
        results[tag]=dict(selected=chosen,metrics=scores,audit=audit)
        (OUT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
        print(tag,{k:round(v["p50"],3) for k,v in scores.items()},flush=True)


if __name__=="__main__":
    main()
