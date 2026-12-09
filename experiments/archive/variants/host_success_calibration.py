"""Cross-fit probability of first-meter success using only outer training windows."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
import torch
from host_success_tail import OUT,predict,posterior,Compare,SEEDS
from host_ordinal import inputs,refs
import host_ordinal
from host_sim_metric import prepared
from unittest.mock import patch

FOLDER=OUT/"calibration"


def predictors(x,y,tr,held,stamps,nets):
    w=refs(y[tr].numpy(),stamps[tr])[0]
    grid=torch.stack([torch.linspace(float(y[tr,a].min())-8,float(y[tr,a].max())+8,145) for a in range(2)])
    rf_dist=np.sqrt(cdist(x[held],x[tr],"sqeuclidean")/x.shape[1])
    feat=[];pp=[]
    with torch.no_grad():
        for net in nets:
            z=net.single(x);f=[]
            for q in held:
                s,o,sd=net.compare(z[q].expand(len(tr),-1),z[tr])
                _,stat=posterior(s[None],o[None],sd[None],y[tr][None],grid,.008,torch.tensor(w).float()[None])
                f.append(stat[0].numpy())
            feat.append(f)
            pp.append(host_ordinal.invert(net,x,tr,held,y[tr].numpy(),w))
    pp=np.stack(pp)
    feat=np.c_[np.mean(feat,0),np.mean(np.sort(rf_dist,axis=1)[:,:5],axis=1),np.linalg.norm(pp[0]-pp[1],axis=1)]
    return feat,np.mean(pp,0)


def folds(tag,t,xy):
    if tag=="spatial":
        cells=np.floor(xy/2).astype(int)
        uniq,g=np.unique(cells,axis=0,return_inverse=True)
        both=(np.random.default_rng(803).permutation(len(uniq))%3)[g]
        for k in range(3):
            held=np.flatnonzero(both==k)
            safe=(both!=k)&(abs(t[:,None]-t[held]).min(1)>=1.05e6)&(cdist(xy,xy[held]).min(1)>=.65)
            yield np.flatnonzero(safe),held
    else:
        splits=np.array_split(np.arange(len(t)),5)
        for block in splits[2:]:
            yield np.flatnonzero(t<=t[block].min()-1.05e6),block


def fit_logistic(features,target):
    center=features.mean(0);scale=features.std(0).clip(.05)
    x=np.c_[np.ones(len(features)),(features-center)/scale]
    def loss(w):
        z=x@w
        return np.sum(np.logaddexp(0,z)-target*z)+4*(w[1:]**2).sum(), x.T@(expit(z)-target)+np.r_[0.,8*w[1:]]
    ans=minimize(loss,np.zeros(x.shape[1]),jac=True,method="BFGS",tol=1e-6)
    assert np.linalg.norm(loss(ans.x)[1])<.001
    return ans.x,center,scale


def main():
    torch.set_num_threads(2);FOLDER.mkdir(exist_ok=True)
    metrics={}
    for tag,chrono in (("spatial",False),("chronology",True)):
        d=prepared(chrono);y,t=d["xy"],d["t"]
        train=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        test=np.flatnonzero(d["role"]=="test")
        samples=[];events=[];audit=[]
        for j,(i,h) in enumerate(folds(tag,t[train],y[train].numpy())):
            ti,hi=train[i],train[h]
            compact=dict(d,role=np.repeat("omit",len(t)).astype("U10"))
            compact["role"][ti]="train";compact["role"][hi]="held"
            label=f"{tag}-inner{j}"
            with patch.object(host_ordinal,"OUT",FOLDER):
                host_ordinal.fit(compact,hi,[200],label)
            x=inputs(compact,ti)
            nets=[]
            for seed in SEEDS:
                net=Compare(x.shape[1])
                net.load_state_dict(torch.load(FOLDER/f"{label}-{seed}-200.pt",weights_only=True))
                nets.append(net)
            f,p=predictors(x,y,ti,hi,t,nets)
            events.extend(np.linalg.norm(p-y[hi].numpy(),axis=1)<1)
            samples.extend(f)
            audit.append(dict(train=len(ti),held=len(hi),gap_seconds=abs(t[ti,None]-t[hi]).min()/1.e6))
        samples=np.stack(samples);events=np.array(events)
        weights,center,scale=fit_logistic(samples,events)
        np.savez_compressed(FOLDER/f"{tag}-readout.npz",weights=weights,center=center,scale=scale,fold_features=samples,
                            fold_targets=events)
        x=inputs(d,train);out={};stored={}
        for mode in ("ordinary","success"):
            nets=[]
            for seed in SEEDS:
                net=Compare(x.shape[1])
                net.load_state_dict(torch.load(OUT/f"{tag}-{mode}-{seed}.pt",weights_only=True)["model"]);nets.append(net)
            f,p=predictors(x,y,train,test,t,nets)
            prob=expit(weights[0]+((f-center)/scale)@weights[1:])
            with np.load(OUT/f"{tag}.npz") as old:np.testing.assert_allclose(old[f"raw_{mode}"],p)
            event=np.linalg.norm(p-y[test].numpy(),axis=1)<1
            stored[mode]=prob
            out[mode]=dict(mean_probability=prob.mean(),actual=event.mean(),brier=np.mean((prob-event)**2),
                           training_rate_constant_brier=np.mean((events.mean()-event)**2))
        metrics[tag]=dict(audit=audit,training_heldout_events=len(events),training_success=int(events.sum()),
                          readout=out)
        np.savez_compressed(FOLDER/f"{tag}.npz",epochs=t[test],**stored)
        (FOLDER/"results.json").write_text(json.dumps(metrics,indent=2)+"\n")
        print(tag,metrics[tag],flush=True)


if __name__=="__main__":
    main()
