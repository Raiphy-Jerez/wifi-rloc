"""Leave one complete capture out with fixed all-motion continuation and OT recipe."""
import json
from unittest.mock import patch
import numpy as np
from scipy.spatial.distance import cdist
import torch
import host_ordinal as ordinal
from host_ordinal import Compare, inputs, refs, report, SEEDS
from host_domain_capture import fileset
from host_ot import load, weighted_invert
from host_motion_experts import OUT, fit_heads
from host_sim_metric import FIELD, pack


def paired_stats(base,updated,truth,fold):
    # Preserve capture-level dependence in a paired exploratory interval.
    ebase=np.linalg.norm(base-truth,axis=1)
    eall=np.linalg.norm(updated-truth,axis=1)
    rng=np.random.default_rng(2931)
    groups=[np.flatnonzero(fold==name) for name in np.unique(fold)]
    diffs=[]
    for _ in range(2000):
        ids=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))])
        diffs.append(np.median(eall[ids])-np.median(ebase[ids]))
    return dict(closer=int((eall<ebase).sum()),total=len(eall),
                under_1m_all=int((eall<1).sum()),under_1m_base=int((ebase<1).sum()),
                capture_bootstrap_median_difference_m=np.quantile(diffs,[.025,.5,.975]).tolist())


def main():
    torch.set_num_threads(2)
    folder=OUT/"whole-capture"
    folder.mkdir(exist_ok=True)
    cfg=json.loads((FIELD/"host-ot"/"selection.json").read_text())["selected"]
    assert json.loads((OUT/"selection.json").read_text())["selected"]=="all"
    with np.load(FIELD/"host-ordinal"/"whole-capture.npz") as ref:
        times,truth,fold,dom,ordinary=[ref[k] for k in ("epochs","truth","fold","baseline","ordinal")]
    assert len(set(times))==len(times)==352
    predictions={k:np.empty_like(ordinary) for k in ("transport","all")}
    captures=fileset()
    folds=[]
    for i,cap in enumerate(captures):
        train=[r for j,c in enumerate(captures) if j!=i for r in c["rows"] if not r[2]]
        test=[(t,"test",False,xy,w,a) for t,_,pseudo,xy,w,a in cap["rows"] if not pseudo]
        assert cap["ts"].isdisjoint(set.union(*(c["ts"] for j,c in enumerate(captures) if j!=i)))
        name=cap["name"]
        d=pack(sorted(train+test,key=lambda row:row[0]))
        tr,te=[np.flatnonzero(d["role"]==role) for role in ("train","test")]
        idx=np.flatnonzero(fold==name)
        np.testing.assert_array_equal(d["t"][te],times[idx])
        np.testing.assert_allclose(d["xy"][te].numpy(),truth[idx])
        # Verify that repeat training reproduces the already published pair comparator.
        with patch.object(ordinal,"OUT",folder):
            reproduced=ordinal.fit(d,te,(200,),name)[200]
        np.testing.assert_allclose(reproduced,ordinary[idx],rtol=0,atol=1e-5)
        x=inputs(d,tr);xy=d["xy"][tr].numpy();weights,_,_=refs(xy,d["t"][tr])
        ft=fit_heads(name,x,d["xy"],d["t"],tr,None,te,source_dir=folder,target_dir=folder,names=("all",))["all"]
        stamps,packet_features=load(d,False)
        np.testing.assert_array_equal(stamps,d["t"])
        train_features=packet_features[tr]
        distances=cdist(train_features,train_features,"sqeuclidean")/train_features.shape[1]
        width=np.median(distances[~np.eye(len(tr),dtype=bool)])
        dist=cdist(packet_features[te],train_features,"sqeuclidean")/train_features.shape[1]
        weight=weights*np.exp(-dist/(width*cfg["width"]**2))
        weight/=weight.sum(1,keepdims=True)
        weight=cfg["frac"]*weight+(1-cfg["frac"])*weights
        ot=[]
        for seed in SEEDS:
            net=Compare(x.shape[1])
            net.load_state_dict(torch.load(folder/f"{name}-{seed}-200.pt",weights_only=True))
            ot.append(weighted_invert(net,x,tr,te,xy,weight))
        prior=.75*np.mean(ot,axis=0)+.25*dom[idx]
        predictions["transport"][idx]=prior
        predictions["all"][idx]=prior+.75*(ft-reproduced)
        scores={k:report(v[idx],truth[idx]) for k,v in predictions.items()}
        folds.append(dict(capture=name,n=len(te),train=len(tr),cross_role_frames=0,score=scores))
        print(name,[(k,round(v["p50"],3)) for k,v in scores.items()],flush=True)
    pooled={k:report(p,truth) for k,p in predictions.items()}
    paired=paired_stats(predictions["transport"],predictions["all"],truth,fold)
    np.savez_compressed(OUT/"whole-capture.npz",epochs=times,fold=fold,truth=truth,pred=predictions["all"],
                        prior=predictions["transport"])
    (OUT/"whole-capture.json").write_text(json.dumps(dict(pooled=pooled,paired=paired,folds=folds),indent=2)+"\n")
    print("pooled",pooled,flush=True)


if __name__=="__main__":
    main()
