"""Pretrain the antisymmetric ordering/offset comparator within simulated environments."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from host_sim_metric import FIELD,ROOT,prepared,pack,packet_features,geometry
from host_ordinal import Compare,refs,inputs,invert,report,SEEDS

OUT=FIELD/"host-ordinal-sim"
STEPS=200
ORDINAL_FRACTION=.75


def simulator_rows():
    splits=json.loads((ROOT/"synthetic-splits.json").read_text())["splits"]
    rows=[];env=[];frame=[];visit=[]
    for role in ("train","val"):
        for path in splits[role]:
            with np.load(path) as d:
                vec,seen=packet_features(d);site=geometry(d);xy=d["target"][:,:2]
                assert (d["truth_source"]=="SIMULATED").all()
            order=site[:,1].argsort()
            order=np.r_[order[:2][np.argsort(site[order[:2],0])],order[2:][np.argsort(site[order[2:],0])]]
            for t in range(39,len(vec),12):
                if not seen[t-15:t+1].any(0).all():continue
                env.append(path);visit.append(0);frame.append(t)
                rows.append((len(rows),role,False,xy[t],vec[t-39:t+1][:,order],site[order]))
    with np.load(FIELD/"host-sim-metric-extended/persistent-rows.npz") as s:
        for i,t in enumerate(s["t"]):
            ep=int(t)//480
            env.append(f"persistent_{ep}");visit.append(int(t)%480//160);frame.append(int(t)%160)
            rows.append((len(rows),str(s["role"][i]),False,s["xy"][i],s["windows"][i],s["site"][i]))
    return pack(rows), np.array(env), np.array(visit), np.array(frame)


def banks(role,env,visit,ts,xy,roles):
    banks=[];ep_names=[]
    for episode in np.unique(env[roles==role]):
        use=np.flatnonzero(env==episode)
        assert (roles[use]==role).all()
        i,j=np.triu_indices(len(use),k=1)
        a,b=use[i],use[j]
        # Disjoint RF histories; on maps with multiple visits use cross-visit comparisons only.
        keep=visit[a]!=visit[b] if len(np.unique(visit[use]))>1 else abs(ts[a]-ts[b])>=40
        delta=np.linalg.norm(xy[a]-xy[b],axis=1)
        keep&=delta>.35
        if keep.sum()<2:continue
        banks.append(np.column_stack([a[keep],b[keep]]));ep_names.append(episode)
    return banks,ep_names


def draw(bank,rng,n):
    ids=rng.integers(len(bank),size=n)
    ab=np.stack([bank[i][rng.integers(len(bank[i]))] for i in ids])
    swap=rng.random(n)>.5
    ab[swap]=ab[swap,::-1]
    return ab.T


def objective(net,x,y,a,b,gen):
    pair=torch.cat([x[a],x[b]])
    z=net.single(pair+.035*torch.randn(pair.shape,generator=gen))
    sign,off,sigma=net.compare(z[:len(a)],z[len(a):])
    d=y[a]-y[b]
    target=(d/.6).sigmoid()
    return F.binary_cross_entropy_with_logits(sign,target)+.36*(torch.log(sigma)+torch.log1p(.5*((d-off)/sigma)**2)).mean()


def pretrain():
    data,env,visits,frames=simulator_rows()
    tr=np.flatnonzero(data["role"]=="train")
    x=inputs(data,tr);y=data["xy"]
    bt,train_names=banks("train",env,visits,frames,y.numpy(),data["role"])
    bv,val_names=banks("val",env,visits,frames,y.numpy(),data["role"])
    assert set(train_names).isdisjoint(val_names)
    # Fixed comparison pairs from fully held simulation episodes.
    va,vb=draw(bv,np.random.default_rng(9091),4096)
    states={};stats={}
    for seed in SEEDS:
        torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+10);rng=np.random.default_rng(seed+10)
        net=Compare(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.01)
        best=None
        for step in range(1,701):
            a,b=draw(bt,rng,192)
            loss=objective(net,x,y,a,b,g)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
            if step in (200,700):
                with torch.no_grad():
                    dg=y[va]-y[vb];z=net.single(x)
                    flag,offset,_=net.compare(z[va],z[vb])
                    score=float(F.binary_cross_entropy_with_logits(flag,(dg/.6).sigmoid())+.036*abs(offset-dg).mean())
                    known=torch.abs(dg)>.5
                    accuracy=float(((flag[known]>0)==(dg[known]>0)).float().mean())
                if best is None or score<best[0]:
                    best=score,dict(step=step,sign_accuracy_over_half_meter=accuracy,
                                    offset_mae=float(abs(offset-dg).mean()),held_episode_score=score),{k:t.clone() for k,t in net.state_dict().items()}
        _,stats[seed],states[seed]=best
        torch.save(states[seed],OUT/f"comparator-synthetic-{seed}.pt")
    audit=dict(training_episodes=len(bt),held_episodes=len(bv),persistent_training=sum(n.startswith("persistent") for n in train_names),
               persistent_held=sum(n.startswith("persistent") for n in val_names),
               training_unique_pairs=sum(len(a) for a in bt),held_unique_pairs=sum(len(a) for a in bv),
               shared_rf_frames_per_pair=0,cross_environment_pairs=0,held_evaluation_draws=len(va),checkpoints=stats)
    return states,audit


def field_fit(d,tr,queries,init,seed):
    x=inputs(d,tr);y=d["xy"]
    weights,allpairs,hard=refs(y[tr].numpy(),d["t"][tr])
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Compare(x.shape[-1])
    # Keep the exact same random generator state for sampling/noise used by the original ordinal recipe.
    noise=torch.Generator();noise.set_state(torch.get_rng_state())
    if init is not None:net.load_state_dict(init)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    for _ in range(STEPS):
        i=rng.choice(len(tr),192,p=weights);j=[]
        for n,qi in enumerate(i):
            options=hard[qi] if n%2==0 and len(hard[qi]) else allpairs[qi]
            j.append(rng.choice(options))
        loss=objective(net,x,y,tr[i],tr[j],noise)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
    return {name:invert(net,x,tr,ids,y[tr].numpy(),weights) for name,ids in queries.items()},net.state_dict()


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    pre,sa=pretrain()
    (OUT/"sim-validation.json").write_text(json.dumps(sa,indent=2)+"\n")
    result={}
    for part,chrono in (("spatial",False),("chronology",True)):
        ds=prepared(chrono=chrono);tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
        te=np.flatnonzero(ds["role"]=="test"); val=np.flatnonzero(ds["role"]=="validation")
        assert abs(ds["t"][tr,None]-ds["t"][te]).min()>=1e6
        with np.load(FIELD/"host-domain"/("chrono-predictions.npz" if chrono else "spatial-predictions.npz")) as s:
            np.testing.assert_array_equal(s["epochs"],ds["t"][te]);baseline=s["pred"]
            if not chrono:
                np.testing.assert_array_equal(s["val_epochs"],ds["t"][val]);bv=s["val_pred"]
        methods=("scratch","simulated")
        query=dict(test=te)
        if not chrono:query["val"]=val
        fronts={}
        for method in methods:
            per=[]
            for seed in SEEDS:
                q,state=field_fit(ds,tr,query,pre[seed] if method=="simulated" else None,seed)
                torch.save(state,OUT/f"{part}-{method}-{seed}.pt");per.append(q)
            fronts[method]={k:np.mean([p[k] for p in per],axis=0) for k in query}
        if not chrono:
            validation={}
            for method in methods:
                p=fronts[method]["val"]
                validation[method]=dict(pure=report(p,ds["xy"][val].numpy()),blend=report(.75*p+.25*bv,ds["xy"][val].numpy()))
            selected=min(methods,key=lambda m:validation[m]["blend"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=selected,steps=STEPS,ordinal_fraction=ORDINAL_FRACTION,
                                  validation=validation,sim=sa),indent=2)+"\n")
        metrics={};arrays=dict(epochs=ds["t"][te],truth=ds["xy"][te].numpy())
        for method in methods:
            pure=fronts[method]["test"];blend=.75*pure+.25*baseline
            metrics[method]=dict(pure=report(pure,arrays["truth"]),blend=report(blend,arrays["truth"]))
            arrays[method]=blend;arrays[method+"_pure"]=pure
            if not chrono:
                arrays["val_"+method]=.75*fronts[method]["val"]+.25*bv
        with np.load(FIELD/"host-ordinal"/f"{part}.npz") as saved:
            np.testing.assert_array_equal(saved["epochs"],ds["t"][te])
            np.testing.assert_allclose(arrays["scratch"],saved["pred"],rtol=0,atol=.0002)
        if not chrono: arrays.update(val_epochs=ds["t"][val],val_truth=ds["xy"][val].numpy())
        arrays["pred"]=arrays[selected]
        np.savez_compressed(OUT/f"{part}.npz",**arrays)
        result[part]=metrics
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(chosen=selected,results=result),indent=2))


if __name__=="__main__":
    main()
