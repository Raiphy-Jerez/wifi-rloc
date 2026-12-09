"""SWA and probabilistic interval training for RF position comparisons."""
import json
import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from host_ordinal import Compare, SEEDS, inputs, refs, invert, report
from host_sim_metric import FIELD, prepared

OUT = FIELD/"host-swa-ordinal"
VARIANTS = ("constant", "cyclic_swa", "interval_swa", "confusion_interval_swa")
CHECKPOINTS = (120, 240)
CYCLE = 30


def fit(tag, x, xy, t, train):
    trxy = xy[train].numpy()
    w, valid, nearby = refs(trxy, t[train])
    rf_distance = cdist(x[train], x[train])
    xy_distance = cdist(trxy, trxy)
    # Select RF neighbors with substantially different positions under the usual
    # cross-cell, nonoverlapping-time support restrictions.
    confusing = []
    for i, peers in enumerate(valid):
        far = peers[xy_distance[i,peers]>=2.5]
        confusing.append(far[np.argsort(rf_distance[i,far])[:12]])
    for variant in VARIANTS:
        for seed in SEEDS:
            torch.manual_seed(seed+713)
            rng = np.random.default_rng(seed+713)
            net = Compare(x.shape[1])
            source = FIELD/"host-motion-experts"/f"{tag}-{seed}-all.pt"
            net.load_state_dict(torch.load(source, weights_only=True))
            opt = torch.optim.AdamW(net.parameters(), lr=.00020, weight_decay=.01)
            summed = {k:torch.zeros_like(v) for k,v in net.state_dict().items()}
            samples = 0
            steps = max(CHECKPOINTS)
            for step in range(1,steps+1):
                phase = ((step-1) % CYCLE)/(CYCLE-1)
                lr = .00020 if variant=="constant" else .00004+.00032*(1+np.cos(np.pi*phase))/2
                opt.param_groups[0]['lr'] = lr
                rows = rng.choice(len(train),160,p=w)
                peers = []
                for j,r in enumerate(rows):
                    candidates = nearby[r] if j%2==0 and len(nearby[r]) else valid[r]
                    if variant=="confusion_interval_swa" and j%4==1 and len(confusing[r]):
                        candidates = confusing[r]
                    peers.append(rng.choice(candidates))
                a, b = train[rows], train[peers]
                rf = torch.cat((x[a],x[b]))
                state = net.single(rf+.035*torch.randn_like(rf))
                sign, offset, sigma = net.compare(*state.chunk(2))
                delta = xy[a]-xy[b]
                sign_loss = F.binary_cross_entropy_with_logits(sign,(delta/.6).sigmoid())
                robust = (sigma.log()+torch.log1p(.5*((delta-offset)/sigma)**2)).mean()
                if variant in ("interval_swa","confusion_interval_swa"):
                    # Central 80% Winkler interval score in meters; proper interval
                    # width and miss penalties jointly discourage under/overconfidence.
                    radius=1.281551566*sigma
                    interval=(2*radius+10*F.relu((delta-offset).abs()-radius)).mean()
                    loss=sign_loss+.27*robust+.025*interval
                else:
                    loss=sign_loss+.36*robust
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),4)
                opt.step()
                if variant!="constant" and step%CYCLE==0:
                    samples+=1
                    for k,v in net.state_dict().items():
                        summed[k]+=v
                if step in CHECKPOINTS:
                    saved=net.state_dict() if variant=="constant" else {k:v/samples for k,v in summed.items()}
                    torch.save(saved,OUT/f"{tag}-{variant}-{seed}-{step}.pt")
    return w


def predict(tag,variant,step,x,xy,t,train,held,weights):
    estimates=[]
    for seed in SEEDS:
        net=Compare(x.shape[-1])
        if variant=="starting":
            path=FIELD/"host-motion-experts"/f"{tag}-{seed}-all.pt"
        else:
            path=OUT/f"{tag}-{variant}-{seed}-{step}.pt"
        net.load_state_dict(torch.load(path,weights_only=True))
        net.eval()
        estimates.append(invert(net,x,train,held,xy[train].numpy(),weights))
    return np.mean(estimates,axis=0)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    metrics = {}
    for tag, chrono in (("spatial",False),("chronology",True)):
        data=prepared(chrono)
        tr=np.flatnonzero((data["role"]=="train")&~data["pseudo"])
        te=np.flatnonzero(data["role"]=="test")
        val=np.flatnonzero(data["role"]=="validation")
        t=data["t"]; xy=data["xy"]
        x=inputs(data,tr)
        weights=fit(tag,x,xy,t,tr)
        with np.load(FIELD/"host-motion-experts"/f"{tag}.npz") as z:
            np.testing.assert_array_equal(z["epochs"],t[te])
            prior=z["pred"]
            if not chrono:
                np.testing.assert_array_equal(z["val_epochs"],t[val])
                priorval=z["val_pred"]
        def models(idx,prev):
            start=predict(tag,"starting",0,x,xy,t,tr,idx,weights)
            preds={"unchanged":prev}
            for variant in VARIANTS:
                for step in CHECKPOINTS:
                    model=predict(tag,variant,step,x,xy,t,tr,idx,weights)
                    preds[f"{variant}_{step}"]=prev+.75*(model-start)
            return preds
        if not chrono:
            validation=models(val,priorval)
            vals={k:report(v,xy[val].numpy()) for k,v in validation.items()}
            chosen=min(vals,key=lambda k:vals[k]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=chosen,validation=vals),indent=2)+"\n")
            print("Validation",chosen,[(k,round(v["median_tail_score"],3)) for k,v in vals.items()],flush=True)
        estimates=models(te,prior)
        truth=xy[te].numpy()
        score={k:report(v,truth) for k,v in estimates.items()}
        gap=np.abs(t[tr,None]-t[te]).min()/1.e6
        assert gap>=1.
        metrics[tag]=dict(metrics=score,selected=chosen,number_calibration=len(tr),
                          minimum_calibration_test_gap_seconds=gap)
        extra={}
        if not chrono:
            extra=dict(val_epochs=t[val],val_truth=xy[val].numpy(),val_pred=validation[chosen])
        np.savez_compressed(OUT/f"{tag}.npz",epochs=t[te],truth=truth,pred=estimates[chosen],**extra,
                            **{f"pred_{k}":v for k,v in estimates.items()})
        (OUT/"results.json").write_text(json.dumps(metrics,indent=2)+"\n")
        print(tag,{k:round(v["p50"],3) for k,v in score.items()},flush=True)


if __name__=="__main__":
    main()
