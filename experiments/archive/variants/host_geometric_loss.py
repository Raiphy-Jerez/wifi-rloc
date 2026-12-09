"""Fine-tune an RF encoder for horizontal distance with balanced training visits."""
import json
import numpy as np
import torch
from torch.nn import functional as F

from host_sim_metric import Encoder, FIELD, SEEDS, prepared, evaluate, infer
from host_domain import prime

OUT=FIELD/"host-geometric-loss"


def weights(data, idx, balance):
    xy=data["xy"][idx].numpy()
    cells=np.floor(xy/2).astype(int)
    unique,inv=np.unique(cells,axis=0,return_inverse=True)
    measured=~data["pseudo"][idx]
    # Interpolated samples and many nearly identical standing fixes are correlated.
    importance=np.where(measured,1.,.35)
    density=np.bincount(inv,weights=importance)[inv]
    importance/=density**balance
    return torch.tensor(importance/importance.mean(),dtype=torch.float32)


def train(model,data,seed,epoch_set,balance):
    torch.manual_seed(seed+19317)
    rng=np.random.default_rng(seed+990)
    model.train()
    tr=np.where(data["role"]=="train")[0]
    wt=weights(data,tr,balance)
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.003)
    snapshots={}
    # Displacement norm is rotation invariant and targets geometric median;
    # a small smooth region around zero limits jitter near a fixed location.
    for epoch in range(1,max(epoch_set)+1):
        for rows in np.array_split(rng.permutation(len(tr)),int(np.ceil(len(tr)/60))):
            ix=tr[rows]
            x,s,y=[data[k][ix] for k in ("windows","site","xy")]
            pred,ranges,_,_=model(x,s)
            e=torch.sqrt((pred-y).square().sum(1)+.35**2)
            error=F.smooth_l1_loss(ranges,torch.linalg.vector_norm(s-y[:,None],dim=2),beta=2.,reduction="none").mean(1)
            loss=((e+.3*error)*wt[rows]).sum()/wt[rows].sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),6.)
            opt.step()
        if epoch in epoch_set:
            snapshots[epoch]={k:v.detach().clone() for k,v in model.state_dict().items()}
    return snapshots


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    sim=prepared(sim=True)
    for part in ("spatial","chrono"):
        d=prepared(chrono=part=="chrono")
        with np.load(FIELD/"host-domain"/(part+"-transform.npz")) as f:
            tabs=[f[k] for k in ("channel","ranges","regions")]
        with np.load(FIELD/"host-domain"/(part+"-predictions.npz")) as f:
            original=dict(f)
        ix=np.flatnonzero(d["role"]=="test")
        vi=np.flatnonzero(d["role"]=="validation")
        np.testing.assert_array_equal(original["epochs"],d["t"][ix])
        if part=="spatial": np.testing.assert_array_equal(original["val_epochs"],d["t"][vi])
        gaps=(0.,.5,1.) if part=="spatial" else (choice["balance"],)
        epochs=(16,40,80) if part=="spatial" else (choice["epoch"],)
        scores={}; models={}
        for seed in SEEDS:
            net=prime(d,sim,seed,"region",part,tabs)
            init={k:v.detach().clone() for k,v in net.state_dict().items()}
            for balance in gaps:
                net.load_state_dict(init)
                for ep,state in train(net,d,seed,epochs,balance).items():
                    models[seed,balance,ep]=state
                    net.load_state_dict(state)
                    net.eval()
                    if part=="spatial":
                        scores.setdefault((balance,ep),[]).append(infer(net,d,vi)[0])
        if part=="spatial":
            choices=[]
            for (b,ep),arr in scores.items():
                v=np.mean(arr,axis=0)
                for weight in (0.,.5,1.):
                    m=evaluate(v*weight+(1-weight)*original["val_pred"],original["val_truth"])
                    choices.append(dict(balance=b,epoch=ep,weight=weight,metrics=m))
            choice=min(choices,key=lambda row: row["metrics"]["p50"]+.25*row["metrics"]["p95"])
            (OUT/"selection.json").write_text(json.dumps(dict(choice=choice,candidates=choices),indent=2))
        guesses=[]
        for seed in SEEDS:
            model=Encoder(); state=models[seed,choice["balance"],choice["epoch"]]
            model.load_state_dict(state); model.eval()
            guesses.append(infer(model,d,ix)[0])
            torch.save(state,OUT/f"{part}-{seed}.pt")
        pred=np.mean(guesses,axis=0)
        weight=choice["weight"]
        best=pred*weight+original["pred"]*(1-weight)
        report=dict(selected=evaluate(best,original["truth"]),standalone=evaluate(pred,original["truth"]))
        (OUT/(part+".json")).write_text(json.dumps(report,indent=2))
        np.savez_compressed(OUT/(part+".npz"),epochs=original["epochs"],pred=best,truth=original["truth"],standalone=pred)
        print(part,choice,report,flush=True)

if __name__=="__main__":
    main()
