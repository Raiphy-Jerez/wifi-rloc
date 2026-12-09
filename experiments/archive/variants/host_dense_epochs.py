"""Mass-matched 5 and 40 Hz RTK supervision with guarded Hermite interpolation."""
import csv
import json
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.distance import cdist

from dense_train import segment_allowed
from host_ordinal import Compare,invert,refs,inputs,report,SEEDS
from host_sim_metric import ROOT,FIELD,geometry,pack,packet_features,evaluate
from host_spectral import chrono_labels

OUT=FIELD/"host-dense-epochs"
ORD=FIELD/"host-ordinal"
BASE=FIELD/"host-domain"
METHODS=("5hz_linear","40hz_linear","40hz_hermite")


def field_registry():
    with (FIELD/"spatial-split.csv").open() as f:
        rows=list(csv.DictReader(f))
    roles={int(r["elapsed_us"]):r["role"] for r in rows}
    cells={tuple(map(int,(r["cell_x"],r["cell_y"]))) for r in rows if r["role"]=="train"}
    protect=np.array([[float(r["x_m"]),float(r["y_m"])] for r in rows if r["role"]!="train"])
    return roles,cells,protect


def assemble(chrono):
    rolemap,cells,protect=field_registry()
    if chrono:
        files=json.loads((ROOT/"field-splits.json").read_text())["splits"]
        paths=[(k,p) for k in ("train","test") for p in files[k]]
    else:
        paths=[(None,p) for p in json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]]
    rows=[];used={r:set() for r in ("train","test","validation","buffer")}
    records=[];pairs=0;delta_h=[]
    for part,path in paths:
        with np.load(path) as d:
            ts=d["elapsed_us"]; target=d["target"]; windows,seen=packet_features(d)
            anchor=geometry(d)
        ix=np.flatnonzero(np.isfinite(target).all(1))
        reg={int(ts[i]):(part if chrono else rolemap.get(int(ts[i]),"ignore"),target[i,:2],False) for i in ix}
        order=anchor[:,1].argsort()
        order=np.r_[order[:2][np.argsort(anchor[order[:2],0])],order[2:][np.argsort(anchor[order[2:],0])]]
        def window(i):
            lo=max(i-39,0); gap=np.flatnonzero(np.diff(ts[lo:i+1])!=25000)
            if len(gap):lo+=gap[-1]+1
            if i-lo<15 or not seen[i-15:i+1].any(0).all(): return None,None
            x=np.zeros((40,4,windows.shape[-1]),np.float32)
            x[-(i-lo+1):]=windows[lo:i+1][:,order]
            return x,set(ts[lo:i+1])
        for i in ix:
            role,xy,_=reg[ts[i]]
            if role=="ignore":continue
            x,frames=window(i)
            if frames is None:continue
            used[role].update(frames)
            if role=="buffer":continue
            rows.append((ts[i],role,False,xy,x,anchor[order]))
            records.append((-1,-1,xy))
        for left,right in zip(ix,ix[1:]):
            a,b=ts[left],ts[right]
            if reg[a][0]!="train" or reg[b][0]!="train":continue
            dt=(b-a)/1e6
            if not 0<dt<=1.05:continue
            x0,x1=target[[left,right],:2]
            v0,v1=target[[left,right],2:]
            v=(x1-x0)/dt
            if max(np.linalg.norm(z) for z in (v,v0,v1))>3. or np.linalg.norm(v-.5*(v0+v1))>.8:continue
            def trajectory(u):
                u=np.asarray(u)[:,None]
                linear=x0+u*(x1-x0)
                # Cubic Hermite reparameterized in seconds.
                curve=(2*u**3-3*u**2+1)*x0+(u**3-2*u**2+u)*dt*v0+(-2*u**3+3*u**2)*x1+(u**3-u**2)*dt*v1
                return linear,curve
            if not chrono:
                if not segment_allowed(x0,x1,cells,protect):continue
                # Quadratic Bezier hull on each 5ms subinterval bounds the smooth
                # cubic path departure from its chord by <0.2 mm at the velocity caps.
                probes=trajectory(np.linspace(0,1,201))[1]
                if any(tuple(v) not in cells for v in np.floor(probes/2).astype(int)):continue
                if cdist(probes,protect).min()<.651:continue
            supports=np.flatnonzero((ts>=a+155000)&(ts<b-95000))
            pair=[]
            for n,i in enumerate(supports):
                x,frames=window(i)
                if frames is None or any(frames & used[r] for r in ("test","validation","buffer")):continue
                u=(ts[i]-a-5000)/(dt*1e6)
                linear,curve=trajectory([u])
                pair.append((ts[i],x,frames,linear[0],curve[0],n))
            if not any(n%8==0 for *_,n in pair):continue
            for t,x,frames,linear,curve,n in pair:
                used["train"].update(frames)
                rows.append((t,"train",True,linear,x,anchor[order]))
                records.append((pairs,n,curve))
                delta_h.append(np.linalg.norm(curve-linear))
            pairs+=1
    for a in used:
        for b in used:
            if a!=b:assert not (used[a]&used[b])
    sort=np.argsort([r[0] for r in rows]); ds=pack([rows[i] for i in sort])
    records=[records[i] for i in sort]
    interval=np.array([r[0] for r in records]);ordinal=np.array([r[1] for r in records])
    hermite=np.array([r[2] for r in records])
    return ds,interval,ordinal,hermite,dict(intervals=pairs,shared_RF_frames=0,
        position_difference_hermite_linear_m_median=float(np.median(delta_h)),position_difference_hermite_linear_m_max=float(np.max(delta_h)))


def compare(data,interval,ordinal,curve,mode,scaled,epochs):
    role=data["role"];time=data["t"]
    train=np.flatnonzero(role=="train")
    orig=np.flatnonzero((role=="train")&(~data["pseudo"]))
    keep=train[(interval[train]<0)|(ordinal[train]%8==0)] if mode=="5hz_linear" else train
    y=data["xy"].numpy().copy() if mode!="40hz_hermite" else curve.copy()
    measured_xy=y[orig]
    cell=[tuple(i) for i in np.floor(measured_xy/2)]
    count=Counter(cell);meas_w=np.array([1/count[c] for c in cell]);meas_w/=meas_w.sum()
    # Each original RTK pair gets the same *total* pseudo query mass regardless
    # of its duration, common packet availability or sampling rate.
    sub=keep[interval[keep]>=0]
    by_pair={n:sub[interval[sub]==n] for n in np.unique(interval[sub])}
    pair_ids=np.array(list(by_pair)); trxy=torch.tensor(y,dtype=torch.float32)
    inv_weight=meas_w
    seeds=[]
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        net=Compare(scaled.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        for step in range(200):
            i=rng.choice(orig,192,p=meas_w)
            mask=rng.random(192)<.35
            for j in np.flatnonzero(mask):i[j]=rng.choice(by_pair[rng.choice(pair_ids)])
            keep_ref=[]
            for n,point in enumerate(i):
                diff=measured_xy-y[point]; dist=np.linalg.norm(diff,axis=1)
                ok=(abs(time[orig]-time[point])>=1050000)&(np.floor(measured_xy/2)!=np.floor(y[point]/2)).any(-1)
                if n%2==0 and np.any(ok&(dist>.3)&(dist<4.5)):ok &= (dist>.3)&(dist<4.5)
                keep_ref.append(rng.choice(orig[ok]))
            j=np.array(keep_ref)
            x=net.single(torch.cat((scaled[i],scaled[j]))+.035*torch.randn(384,scaled.shape[1]))
            sign,off,sigma=net.compare(x[:192],x[192:]);delta=trxy[i]-trxy[j]
            loss=F.binary_cross_entropy_with_logits(sign,(delta/.6).sigmoid())+.36*(torch.log(sigma)+torch.log1p(.5*((delta-off)/sigma)**2)).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        torch.save(net.state_dict(),OUT/f"{epochs}-{mode}-{seed}.pt")
        seeds.append(net)
    return (seeds,orig,measured_xy,inv_weight),dict(measured=len(orig),supplemental=len(sub),intervals=len(by_pair),total_sampling_mass_for_supplemental=.35)


def predict(fit,x,ids):
    nets,orig,y,weight=fit
    return np.mean([invert(n,x,orig,ids,y,weight) for n in nets],axis=0)


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    report_all={}
    for tag,chrono in (("spatial",False),("chrono",True)):
        ds,interval,order,curve,audit=assemble(chrono)
        orig=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"]);x=inputs(ds,orig)
        val=np.flatnonzero(ds["role"]=="validation");test=np.flatnonzero(ds["role"]=="test")
        bundle=ORD/("chronology.npz" if chrono else "spatial.npz")
        with np.load(bundle) as a:
            base=a["pred"];np.testing.assert_array_equal(a["epochs"],ds["t"][test])
            if not chrono:vbase=a["val_pred"]
        with np.load(BASE/f"{tag}-predictions.npz") as a:
            domain=a["pred"]
            if not chrono:vdomain=a["val_pred"]
        if not chrono:
            opts={"none":report(vbase,ds["xy"][val].numpy())};models={};valpred={"none":vbase}
            for mode in METHODS:
                model,details=compare(ds,interval,order,curve,mode,x,tag)
                models[mode]=model
                p=.75*predict(model,x,val)+.25*vdomain
                opts[mode]=report(p,ds["xy"][val].numpy());valpred[mode]=p
                audit[mode]=details
            choice=min(opts,key=lambda k:opts[k]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=choice,choices=opts,audit=audit),indent=2))
            model=models.get(choice)
        elif choice!="none":
            model,details=compare(ds,interval,order,curve,choice,x,tag);audit[choice]=details
        p=base if choice=="none" else .75*predict(model,x,test)+.25*domain
        payload=dict(epochs=ds["t"][test],pred=p,truth=ds["xy"][test].numpy())
        if not chrono:
            payload.update(val_epochs=ds["t"][val],val_pred=valpred[choice],val_truth=ds["xy"][val].numpy())
            if len(valpred)>2:
                print({k:v["median_tail_score"] for k,v in opts.items()},flush=True)
        np.savez_compressed(OUT/f"{tag}-predictions.npz",**payload)
        report_all[tag]=dict(test=report(p,payload["truth"]),baseline=report(base,payload["truth"]),audit=audit)
        (OUT/"results.json").write_text(json.dumps(dict(selected=choice,results=report_all),indent=2))
        print(tag,choice,report_all[tag]["test"],flush=True)


if __name__=="__main__":main()
