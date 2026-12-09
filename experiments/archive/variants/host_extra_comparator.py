"""Include the three independently recovered measured RTK reference positions."""
import json
import numpy as np
from scipy.spatial.distance import cdist
import torch
from host_sim_metric import FIELD,prepared,packet_features,geometry,pack
from host_spectral import FRAME,load_registry
from host_ordinal import Compare,SEEDS,inputs,refs,invert,report
from host_motion_experts import fit_heads
from host_ot import load as transport_features,weighted_invert
from host_extra_labels import scan
import host_link_erasures as miss

OUT=FIELD/"host-extra-comparator"


def extend(d,extra,chrono):
    all_train_ts=set()
    _,sources=load_registry(chrono)
    if chrono:
        for role, path in sources:
            if role=="train":
                with np.load(path) as src:all_train_ts.update(src["elapsed_us"])
    ts=d["t"]
    protected=ts[d["role"]!="train"]
    protected_frames=set().union(*(set(range(t-39*FRAME,t+1,FRAME)) for t in protected))
    rows=[];audit=[]
    for t,pos,_,_,run,guard in extra:
        if chrono and t not in all_train_ts:continue
        with np.load(FIELD/"field-blocks"/run/"episode.npz") as f:
            orig=f["elapsed_us"];site=geometry(f);arr,visible=packet_features(f)
        i=np.searchsorted(orig,t)
        assert orig[i]==t and not np.isin(t,ts)
        lo=max(0,i-39);gaps=np.flatnonzero(np.diff(orig[lo:i+1])!=FRAME)
        if len(gaps):lo+=gaps[-1]+1
        frames=orig[lo:i+1]
        assert frames.size>=16 and visible[i-15:i+1].any(0).all()
        assert set(frames).isdisjoint(protected_frames)
        if chrono:assert set(frames)<=all_train_ts
        else:
            assert tuple(np.floor(pos/2)) in set(map(tuple,np.floor(d["xy"][d["role"]=="train"].numpy()/2)))
            assert guard>=.65
        yo=site[:,1].argsort()
        anchor=np.r_[yo[:2][np.argsort(site[yo[:2],0])],yo[2:][np.argsort(site[yo[2:],0])]]
        window=np.zeros((40,4,arr.shape[-1]),np.float32)
        window[-len(frames):]=arr[lo:i+1][:,anchor]
        rows.append((t,"train",False,pos,window,site[anchor]))
        audit.append(dict(epoch_us=t,run=run,xy_m=pos.tolist(),frames=len(frames),
                          shared_protected_frames=0,nearest_protected_spatial_m=guard,
                          min_protected_time_s=float(abs(protected-t).min()/1e6)))
    addition=pack(rows)
    aug={k:(torch.cat((v,addition[k])) if torch.is_tensor(v) else np.concatenate((v,addition[k]))) for k,v in d.items()}
    return aug,audit


def model_average(tag,x,tr,q,xy,weights,folder,name):
    estimates=[]
    for seed in SEEDS:
        net=Compare(x.shape[1])
        net.load_state_dict(torch.load(folder/f"{tag}-{seed}-{name}.pt",weights_only=True))
        estimates.append(invert(net,x,tr,q,xy,weights))
    return np.mean(estimates,axis=0)


def infer(tag,d,x,tr,q,chrono,prior,extra_heads):
    xy=d["xy"][tr].numpy();w=refs(xy,d["t"][tr])[0]
    orig=model_average(tag,x,tr,q,xy,w,FIELD/"host-ordinal","200")
    old=model_average(tag,x,tr,q,xy,w,FIELD/"host-motion-experts","all")
    cfg=json.loads((FIELD/"host-ot"/"selection.json").read_text())["selected"]
    stamps,feat=transport_features(d,chrono)
    lookup={t:i for i,t in enumerate(stamps)}
    supports=feat[[lookup[t] for t in d["t"][tr]]]
    held=feat[[lookup[t] for t in d["t"][q]]]
    D=cdist(supports,supports,"sqeuclidean")/supports.shape[1]
    bw=np.median(D[~np.eye(len(tr),dtype=bool)])
    cross=cdist(held,supports,"sqeuclidean")/supports.shape[1]
    local=w*np.exp(-cross/(bw*cfg["width"]**2))
    local/=local.sum(1,keepdims=True)
    adaptive=w*(1-cfg["frac"])+local*cfg["frac"]
    adjusted=[]
    for seed in SEEDS:
        net=Compare(x.shape[1])
        net.load_state_dict(torch.load(FIELD/"host-ordinal"/f"{tag}-{seed}-200.pt",weights_only=True))
        adjusted.append(weighted_invert(net,x,tr,q,xy,adaptive))
    base=.75*np.mean(adjusted,0)+.25*prior
    heads={"existing":old}
    if extra_heads is not None:heads["continued"]=extra_heads
    n,k,lev=miss.prepare(d)
    px,pw,base_power,_=miss.train_support(d,tr,n,k,lev)
    er=json.loads((FIELD/"host-link-erasures"/"selection.json").read_text())["selected"]
    return {name:miss.predict(px,pw,base_power,tr,q,n,k,base+.75*(v-orig),er["width"])[er["gain"]]
            for name,v in heads.items()}


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    extra,src=scan()
    expected=json.loads((FIELD/"host-extra-labels"/"results.json").read_text())['recovered']
    assert src['recovered']==expected and len(extra)==3
    results={}
    for tag,chrono in (("spatial",False),("chronology",True)):
        initial=prepared(chrono)
        d,audit=extend(initial,extra,chrono)
        old=np.flatnonzero((initial["role"]=="train")&~initial["pseudo"])
        tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        val=np.flatnonzero(d["role"]=="validation");te=np.flatnonzero(d["role"]=="test")
        q=te if chrono else np.r_[val,te]
        assert len(tr)-len(old)==(2 if chrono else 3)
        # Preserve the coordinate system of the already trained feature normalizer.
        x=inputs(d,old)
        with np.load(FIELD/"host-domain"/("chrono-predictions.npz" if chrono else "spatial-predictions.npz")) as dom:
            np.testing.assert_array_equal(d["t"][te],dom["epochs"])
            prior=dom["pred"]
            if not chrono:
                np.testing.assert_array_equal(d["t"][val],dom["val_epochs"]);prior=np.concatenate((dom["val_pred"],prior))
        baseline=infer(tag,initial,x[:len(initial['t'])],old,q,chrono,prior,None)["existing"]
        with np.load(FIELD/"host-link-erasures"/f"{tag}.npz") as er:
            np.testing.assert_array_equal(d["t"][te],er["epochs"])
            np.testing.assert_allclose(baseline[-len(te):],er["pred"],rtol=0,atol=1e-6)
        continued=fit_heads(tag,x,d["xy"],d["t"],tr,None,q,target_dir=OUT,names=("all",))["all"]
        new=infer(tag,d,x,tr,q,chrono,prior,continued)
        cases=dict(original=baseline,reference_only=new["existing"],expanded_continuation=new["continued"])
        if not chrono:
            vs={k:report(p[:len(val)],d["xy"][val].numpy()) for k,p in cases.items()}
            base=vs["original"]
            eligible=[k for k,v in vs.items() if v["p95"]<=base["p95"] and v["median_tail_score"]<=base["median_tail_score"]]
            chosen=min(eligible,key=lambda k:vs[k]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=chosen,validation=vs,eligible=eligible),indent=2)+"\n")
            print("validation",chosen,{k:(round(v["p50"],3),round(v["p95"],3)) for k,v in vs.items()},flush=True)
        y=d["xy"][te].numpy()
        metrics={k:report(p[-len(te):],y) for k,p in cases.items()}
        for name,st in metrics.items():
            error=np.linalg.norm(cases[name][-len(te):]-y,axis=1)
            st["count_within_one_m"]=int((error<1).sum())
            st["median_shift_from_baseline_m"]=float(np.median(np.linalg.norm(cases[name][-len(te):]-baseline[-len(te):],axis=1)))
        results[tag]=dict(selected=chosen,original_measured_rows=len(old),expanded_measured_rows=len(tr),recovered=audit,metrics=metrics)
        (OUT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
        vals={}
        if not chrono:vals=dict(val_epochs=d["t"][val],val_truth=d["xy"][val].numpy(),val_pred=cases[chosen][:len(val)])
        np.savez_compressed(OUT/f"{tag}.npz",epochs=d["t"][te],truth=y,pred=cases[chosen][-len(te):],
            **{f"pred_{name}":p[-len(te):] for name,p in cases.items()},**vals)
        print(tag,chosen,{k:round(v['p50'],3) for k,v in metrics.items()},flush=True)


if __name__=="__main__":
    main()
