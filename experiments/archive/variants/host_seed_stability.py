"""Fixed nested initialization ensembles with raw probability or position pooling."""
import json
from unittest.mock import patch
import numpy as np
import torch
from scipy.special import expit
import host_motion_experts
from host_ordinal import Compare,inputs,refs,report
import host_ordinal
import host_link_erasures as miss
from host_sim_metric import FIELD,prepared


OUT=FIELD/"host-seed-stability"
# Preserve published seeds, then deterministic group chosen before fitting.
SEEDS=(128,613,1729,2027,3061,4021,5023,6043,7043,8053,9067,10069,11071,12073,13093,14083)
SIZES=(2,4,8,16)


def outputs(tag,x,tr,q):
    bank=[]
    with torch.no_grad():
        for j,seed in enumerate(SEEDS):
            model=Compare(x.shape[1])
            path=(FIELD/"host-motion-experts" if j<2 else OUT)/f"{tag}-{seed}-all.pt"
            model.load_state_dict(torch.load(path,weights_only=True))
            z=model.single(x);results=[]
            for idx in q:
                sign,off,sigma=model.compare(z[idx].expand(len(tr),-1),z[tr])
                results.append(torch.stack((sign.sigmoid(),off,sigma)).numpy())
            bank.append(results)
    return np.array(bank)


def invert_members(bank,xy,weights):
    # Evaluate mixture sign agreement and offset likelihood per reference. Costs
    # keep the original comparison decision rule and sum over surveyed supports.
    total,nquery=bank.shape[:2]
    out=np.zeros((total,nquery,2));pooled={k:np.zeros((nquery,2)) for k in SIZES}
    for a in range(2):
        grid=np.arange(xy[:,a].min()-8,xy[:,a].max()+8,.05)
        delta=grid[:,None]-xy[:,a]
        expected=np.clip(expit(delta),1e-7,1-1e-7)
        for j in range(nquery):
            signs=0.;likes=0.
            for m,(prob,off,sigma) in enumerate(bank[:,j,:,:,a],start=1):
                agree=expected*prob+(1-expected)*(1-prob)
                err=(delta-off)/sigma.clip(.5,6)
                like=1/(1+.5*err**2)
                cost=-np.log(agree.clip(.005,1))-.22*np.log(like)
                out[m-1,j,a]=grid[(cost@weights).argmin()]
                signs=signs+agree
                likes=likes+like
                if m in SIZES:
                    pooled_cost=-np.log((signs/m).clip(.005,1))-.22*np.log(likes/m)
                    pooled[m][j,a]=grid[(pooled_cost@weights).argmin()]
    return out,pooled


def run():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    recipe=json.loads((FIELD/"host-link-erasures"/"selection.json").read_text())["selected"]
    overall={}
    for tag,chrono in (("spatial",False),("chronology",True)):
        d=prepared(chrono)
        tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        val=np.flatnonzero(d["role"]=="validation");te=np.flatnonzero(d["role"]=="test")
        q=te if chrono else np.r_[val,te]
        w,_,_=refs(d["xy"][tr].numpy(),d["t"][tr]);x=inputs(d,tr)
        under=abs(d["t"][tr,None]-d["t"][q]).min()/1e6;assert under>=1.
        for seed in SEEDS[2:]:
            with patch.object(host_ordinal,"SEEDS",(seed,)),patch.object(host_ordinal,"OUT",OUT):
                host_ordinal.fit(d,te[:1],(200,),tag)
            with patch.object(host_motion_experts,"SEEDS",(seed,)):
                host_motion_experts.fit_heads(tag,x,d["xy"],d["t"],tr,None,te[:1],source_dir=OUT,target_dir=OUT,names=("all",))
        arr=outputs(tag,x,tr,q)
        members,pooled=invert_members(arr,d["xy"][tr].numpy(),w)
        mean2=members[:2].mean(0)
        # Coordinate displacement of the continued head preserves exactly the same
        # domain prior and the original frozen 2-seed OT reliability correction.
        with np.load(FIELD/"host-motion-experts"/f"{tag}.npz") as f:
            np.testing.assert_array_equal(d['t'][te],f["epochs"])
            base=f["pred"]
            if not chrono:
                np.testing.assert_array_equal(d['t'][val],f["val_epochs"])
                base=np.concatenate((f["val_pred"],base))
        n,k,levels=miss.prepare(d)
        xy,wmiss,power,_=miss.train_support(d,tr,n,k,levels)
        pred={}
        for size in SIZES:
            for method,proposals in (("coords",members[:size].mean(0)),("likelihood",pooled[size])):
                center=base+.75*(proposals-mean2)
                calibrated=miss.predict(xy,wmiss,power,tr,q,n,k,center,recipe["width"])
                pred[f"{method}_{size}"]=calibrated[recipe["gain"]]
        with np.load(FIELD/"host-link-erasures"/f"{tag}.npz") as f:
            np.testing.assert_array_equal(d["t"][te],f["epochs"])
            np.testing.assert_allclose(pred["coords_2"][-len(te):],f["pred"],atol=1e-6)
        if not chrono:
            vs={key:report(v[:len(val)],d["xy"][val].numpy()) for key,v in pred.items()}
            orig=vs["coords_2"]
            # Require both objective and absolute P95 to improve on validation.
            candidates=[k for k,v in vs.items() if v["median_tail_score"]<=orig["median_tail_score"] and v["p95"]<=orig["p95"]]
            chosen=min(candidates,key=lambda k:vs[k]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=chosen,validation=vs,eligible=candidates,seeds=SEEDS),indent=2)+"\n")
            print("validation",chosen,{k:round(v["median_tail_score"],3) for k,v in vs.items()},flush=True)
        y=d["xy"][te].numpy()
        metrics={key:report(v[-len(te):],y) for key,v in pred.items()}
        part=members[:,-len(te):]
        # Variance before downstream corrections is the variance of initializations
        # of the learned piece; all deterministic corrections remain held fixed.
        pairs=[np.linalg.norm(part[i]-part[j],axis=1) for i in range(len(SEEDS)) for j in range(i)]
        disagreement=np.stack(pairs)
        groups={}
        for size in SIZES[:-1]:
            sections=np.stack([part[o:o+size].mean(0) for o in range(0,len(SEEDS),size)])
            diff=np.stack([np.linalg.norm(sections[i]-sections[j],axis=-1) for i in range(len(sections)) for j in range(i)])
            groups[str(size)]=dict(median=float(np.median(diff)),p95=float(np.quantile(diff,.95)))
        results=dict(selected=chosen,test_metrics=metrics,minimum_train_query_gap_seconds=under,
              raw_seed_pairwise_distance_m=np.quantile(disagreement,[0,.5,.95,1]).tolist(),
              raw_ensemble_block_disagreements=groups,
              single_seed_medians=[float(np.median(np.linalg.norm(v-y,axis=1))) for v in part])
        overall[tag]=results
        (OUT/"results.json").write_text(json.dumps(overall,indent=2)+"\n")
        data=dict(epochs=d["t"][te],truth=y,pred=pred[chosen][-len(te):],raw_members=part,
                  **{f"pred_{k}":p[-len(te):] for k,p in pred.items()})
        if not chrono:data.update(val_epochs=d["t"][val],val_truth=d["xy"][val].numpy(),val_pred=pred[chosen][:len(val)])
        np.savez_compressed(OUT/f"{tag}.npz",**data)
        print(tag,chosen,metrics[chosen]["p50"],metrics[chosen]["p95"],flush=True)


if __name__=="__main__":
    run()
