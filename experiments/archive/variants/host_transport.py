"""Survey-site counterfactual RF transport with small, cell-contained displacements."""
from collections import Counter
import csv
import json

import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from host_sim_metric import FIELD, Encoder, prepared, infer, evaluate
from dense_train import segment_allowed

OUT=FIELD/"host-transport"
DOMAIN=FIELD/"host-domain/region"
WIDTH=2.
JITTER=(.30,.65)
AUGWEIGHTS=(.22,.65)
SEED=73021


def fit_profiles(data, tr):
    measured=tr[~data["pseudo"][tr]]
    site=data["site"][measured[0]].numpy()
    pos=data["xy"][measured].numpy()
    x=data["windows"][measured].numpy()
    field=[]
    # Predict conditional medians for RSSI and raw LTF gain proxies independently.
    # A smooth normalized spatial kernel models per-channel residual shadow effects.
    for a in range(4):
        samples=x[:,:,a]
        ch=np.rint(samples[:,:,1]*5+5).astype(int)
        seen=samples[:,:,-1]>0
        logd=np.log10(np.sqrt(np.sum((pos-site[a])**2,axis=-1)+1.5**2))
        med=np.nanmedian(np.where(seen[:,:,None],samples[:,:,[0,2,3]],np.nan),axis=1)
        reg=np.c_[np.ones(len(logd)),logd]
        coeff=np.linalg.lstsq(reg,med,rcond=None)[0]
        # Stabilize repeat visits and large survey outliers with Huber reweighting.
        for col in range(3):
            b=coeff[:,col]
            for _ in range(5):
                scale=max(.1,np.median(abs(med[:,col]-reg@b))*1.483)
                wt=np.minimum(1.,1.4*scale/np.maximum(abs(med[:,col]-reg@b),1e-6))
                b=solve(reg.T@(wt[:,None]*reg)+np.eye(2)*.005,reg.T@(wt*med[:,col]),assume_a="pos")
            coeff[:,col]=b
        channel_profiles=[]
        for c in range(11):
            used=seen & (ch==c)
            good=used.any(1)
            med=np.nanmedian(np.where(used[good,:,None],samples[good,:][:,:,[0,2,3]],np.nan),axis=1)
            coords=pos[good]
            counts=Counter(map(tuple,np.floor(coords/WIDTH)))
            cw=np.array([1/counts[tuple(cell)] for cell in np.floor(coords/WIDTH)])
            channel_profiles.append((coords,med-reg[good]@coeff,cw))
        field.append((site[a],coeff,channel_profiles))
    return field


def geometry_adjustments(points,field):
    parts=[]
    for anchor,b,profile in field:
        distance=np.log10(np.sqrt(np.sum((points-anchor)**2,axis=1)+1.5**2))
        baseline=b[0]+distance[:,None]*b[1]
        channels=[]
        for coords,resid,cw in profile:
            kernel=np.exp(-cdist(points,coords,"sqeuclidean")/(2*2.5**2))*cw
            shadow=kernel@resid/(kernel.sum(1,keepdims=True)+.4)
            channels.append(baseline+shadow)
        parts.append(np.stack(channels,axis=1))
    return np.stack(parts,axis=1)


def extra(data,tr,maxdisp,chrono):
    measured=tr[~data["pseudo"][tr]]
    pos=data["xy"][measured].numpy()
    cells=set(map(tuple,np.floor(pos/WIDTH).astype(int)))
    protected=None
    if not chrono:
        with (FIELD/"spatial-split.csv").open() as f:
            rows=[r for r in csv.DictReader(f) if r["role"]!="train"]
        protected=np.array([[float(r["x_m"]),float(r["y_m"])] for r in rows])
    rng=np.random.default_rng(SEED)
    labels=[]; parents=[]
    for i,xy in enumerate(pos):
        cell=tuple(np.floor(xy/WIDTH).astype(int))
        for direction in rng.uniform(-np.pi,np.pi,5):
            reach=rng.uniform(maxdisp/2,maxdisp)
            offset=np.array([np.cos(direction),np.sin(direction)])*reach
            for sign in (-1,1):
                moved=xy+sign*offset
                if tuple(np.floor(moved/WIDTH))!=cell:
                    continue
                if protected is not None and not segment_allowed(xy,moved,cells,protected):
                    continue
                parents.append(measured[i]);labels.append(moved)
                break
            if parents and parents[-1]==measured[i]:
                break
    ids=np.array(parents)
    targets=np.stack(labels)
    if protected is not None:
        assert cdist(targets,protected).min()>=.65-1e-6
    field=fit_profiles(data,tr)
    delta=geometry_adjustments(targets,field)-geometry_adjustments(data["xy"][ids].numpy(),field)
    changed=data["windows"][ids].numpy().copy()
    ch=np.rint(changed[...,1]*5+5).astype(int).clip(0,10)
    for a in range(4):
        change=delta[np.arange(len(ids))[:,None],a,ch[:,:,a]]
        for column,feature in enumerate((0,2,3)):
            # Prediction is already in standardized packet units: RSSI /10, ADC dB /8.
            changed[:,:,a,feature]+=np.clip(change[:,:,column],-.7,.7)*changed[:,:,a,-1]
    audit=dict(measured_parents=len(pos),accepted=len(ids),max_displacement=float(np.linalg.norm(targets-data["xy"][ids].numpy(),axis=1).max()),
               largest_actual_rssi_shift_db=float(abs(changed[...,0]-data["windows"][ids].numpy()[...,0]).max()*10),
               p50_abs_rssi_shift_db=float(np.median(abs(changed[...,0]-data["windows"][ids].numpy()[...,0])[changed[...,-1]>0])*10),
               min_artificial_distance_to_reserved_positions=(float(cdist(targets,protected).min()) if protected is not None else None))
    return dict(windows=torch.from_numpy(changed),site=data["site"][ids],xy=torch.tensor(targets,dtype=torch.float32)),audit


def summarize(x):
    a=x.numpy()
    mask=a[...,-1]>0
    desc=np.where(mask[...,None],a[...,:18],np.nan)
    use=[0,2,3,4,5,14,16,17]
    # Field-only alternative uses unlearned, gain-tolerant RF summary features.
    med=np.nanmedian(desc,axis=1)
    q=np.nanquantile(desc[:,:,:,use],[.15,.85],axis=1)
    return [np.concatenate((med.reshape(len(a),-1), (q[1]-q[0]).reshape(len(a),-1)),axis=1)]


def enc(nets,data,form):
    if form=="raw":
        return summarize(data["windows"])
    feat=[]
    for net in nets:
        _,h,s=infer(net,data,np.arange(len(data["windows"])))
        feat.append(h)
    return feat+[s]


def scale(x,train):
    q=np.quantile(x[train],[.1,.9],axis=0)
    center=np.median(x[train],axis=0)
    z=np.clip((x-center)/np.maximum((q[1]-q[0])/2.563,.05),-5,5)
    return z/np.sqrt(x.shape[1])


def regress(native,aug,ids,targets,extra_targets,alpha,rt):
    n=len(native[0])
    d=0
    for col,x in enumerate(native):
        z=scale(np.vstack((x,aug[col])) if alpha else x,ids)
        selected=np.r_[ids,np.arange(n,len(z))] if alpha else ids
        d+=cdist(z,z[selected],"sqeuclidean")/len(native)
    widths=(1.4,.02)
    ker=np.exp(-d/(2*widths[0]**2))
    if alpha:
        target=np.vstack((targets,extra_targets))
        wt=np.r_[rt,np.full(len(extra_targets),alpha)]
    else:
        target=targets;wt=rt
    cells=list(map(tuple,np.floor(target/2)))
    count=Counter(cells)
    rw=np.sqrt([count[c] for c in cells])/wt
    mu=targets.mean(0)
    coeff=solve(ker[selected]+np.diag(widths[1]*rw),target-mu,assume_a="pos")
    return ker[:n]@coeff+mu


def run(tag):
    chrono=tag=="chrono"
    data=prepared(chrono=chrono)
    roles=data["role"];t=data["t"];xy=data["xy"].numpy()
    train,val,test=[np.flatnonzero(roles==role) for role in ("train","validation","test")]
    rt=np.where(data["pseudo"][train],.35,1)
    nets=[]
    for seed in (31,73):
        net=Encoder();net.load_state_dict(torch.load(DOMAIN/f"{tag}-{seed}-model.pt",weights_only=True))
        net.eval();nets.append(net)
    packed={step:extra(data,train,step,chrono) for step in JITTER}
    outputs=dict(epochs=t[test],truth=xy[test],val_epochs=t[val],val_truth=xy[val])
    metrics={}
    selection={"audit":{str(k):v[1] for k,v in packed.items()},"families":{}}
    for form in ("raw","domain"):
        fn=enc(nets,data,form)
        pred=regress(fn,None,train,xy[train],None,0,rt)
        choices=[((0.,0.),pred)]
        for disp,(synthetic,audit) in packed.items():
            af=enc(nets,synthetic,form)
            for strength in AUGWEIGHTS:
                pred=regress(fn,af,train,xy[train],synthetic["xy"].numpy(),strength,rt)
                choices.append(((disp,strength),pred))
        if not chrono:
            vals=[evaluate(p[val],xy[val]) for _,p in choices]
            best=min(range(len(choices)),key=lambda i:vals[i]["selection_score"])
            best_aug=min(range(1,len(choices)),key=lambda i:vals[i]["selection_score"])
            selection["families"][form]=dict(best=best,best_aug=best_aug,specs=[x[0] for x in choices],validation=vals)
        else:
            earlier=json.loads((OUT/"selection.json").read_text())["families"][form]
            best,best_aug=earlier["best"],earlier["best_aug"]
        for name,i in (("baseline",0),("best_augmented",best_aug),("selected",best)):
            key=form+"_"+name
            outputs[key]=choices[i][1][test]
            outputs["val_"+key]=choices[i][1][val]
    if not chrono:
        (OUT/"selection.json").write_text(json.dumps(selection,indent=2))
    for name,p in outputs.items():
        if name.startswith(("domain_","raw_")):
            metrics[name]=evaluate(p,xy[test])
    (OUT/f"{tag}-results.json").write_text(json.dumps(metrics,indent=2))
    np.savez_compressed(OUT/f"{tag}-predictions.npz",**outputs)
    for k,m in metrics.items():print(tag,k,[round(m[f],3) for f in ("p50","position_rmse","p95","p99","max")],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    run("spatial")
    run("chrono")
