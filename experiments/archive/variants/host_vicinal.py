"""Interpolate train-only latent RF representations using short local track segments."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.distance import cdist

from host_ordinal import refs,inputs,invert,Compare,report,SEEDS
from host_sim_metric import FIELD,prepared

OUT=FIELD/"host-latent-vicinal"


def make_segments(xy,t,mode):
    cell=np.floor(xy/2).astype(int)
    distance=cdist(xy,xy)
    if mode=="local":
        mask=(distance>=.3)&(distance<=2.)&(np.abs(t[:,None]-t)>12e6)
    else:
        mask=(distance>=.3)&(distance<=2.)&(np.abs(t[:,None]-t)==1e6)
    # Same training cell is convex and excludes reserved cells throughout the segment.
    mask &= (cell[:,None,:]==cell).all(2)
    i,j=np.where(np.triu(mask,1))
    if not len(i):
        raise ValueError("no eligible within-cell training segment")
    return i,j


def learn(d,x,tr,held,mode,seed,ep):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    net=Compare(x.shape[1]); opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    xy=d["xy"][tr];ts=d["t"][tr]
    w,pairs,hard=refs(xy.numpy(),ts)
    i0,i1=make_segments(xy.numpy(),ts,mode)
    xx=x[tr]
    for s in range(ep):
        i=rng.choice(len(tr),192,p=w)
        j=np.array([rng.choice(hard[a] if k%2==0 and len(hard[a]) else pairs[a]) for k,a in enumerate(i)])
        z=net.single(torch.cat((xx[i],xx[j]))+.035*torch.randn(2*len(i),xx.shape[1]))
        a,b=z.chunk(2);sign,off,sigma=net.compare(a,b);delta=xy[i]-xy[j]
        def objective(l,p,sig,y):
            return F.binary_cross_entropy_with_logits(l,(y/.6).sigmoid())+.36*(sig.log()+torch.log1p(.5*((y-p)/sig)**2)).mean()
        loss=objective(sign,off,sigma,delta)
        # Emphasize learning the interior of a measured RF segment while seeing alternative reference cells.
        which=rng.integers(len(i0),size=64)
        left,right=i0[which],i1[which]
        rr=rng.choice(len(tr),64,p=w)
        select=np.all((xy[left]/2).floor().numpy()==(xy[rr]/2).floor().numpy(),axis=1)
        if np.any(select):
            for k in np.flatnonzero(select):rr[k]=rng.choice(pairs[left[k]])
        fraction=torch.tensor(rng.uniform(.2,.8,(64,1)),dtype=torch.float32)
        za,zb,zc=net.single(torch.cat((xx[left],xx[right],xx[rr]))).chunk(3)
        zmix=za*fraction+zb*(1-fraction)
        target=xy[left]*fraction+xy[right]*(1-fraction)-xy[rr]
        prox=net.compare(zmix,zc)
        loss+=.4*objective(*prox,target)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
    return invert(net,x,tr,held,xy.numpy(),w),len(i0)


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    for tag in ("spatial","chrono"):
        d=prepared(chrono=tag=="chrono");tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        v,e=[np.flatnonzero(d["role"]==key) for key in ("validation","test")]
        x=inputs(d,tr)
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if tag=="spatial" else "chronology.npz")) as f: baseline=dict(f)
        with np.load(FIELD/"host-domain"/(tag+"-predictions.npz")) as f: domain=dict(f)
        tags=("local","temporal") if tag=="spatial" else (choice["kind"],)
        vals={}
        for kind in tags:
            views=[learn(d,x,tr,np.r_[v,e],kind,seed,200) for seed in SEEDS]
            n=views[0][1]
            base=np.concatenate((domain["val_pred"],domain["pred"])) if tag=="spatial" else domain["pred"]
            vals[kind]=.75*np.mean([p for p,_ in views],axis=0)+.25*base
            print(tag,kind,n,"segments",flush=True)
        if tag=="spatial":
            options=[]
            for kind,q in vals.items():
                for w in (0.,.5,1.):
                    pred=q[:len(v)]*w+baseline["val_pred"]*(1-w)
                    options.append(dict(kind=kind,weight=w,metrics=report(pred,baseline["val_truth"])))
            choice=min(options,key=lambda k:k["metrics"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(choice=choice,options=options),indent=2))
        alt=vals[choice["kind"]][-len(e):]
        pred=alt*choice["weight"]+baseline["pred"]*(1-choice["weight"])
        np.testing.assert_array_equal(baseline["epochs"],d["t"][e])
        m=dict(selected=report(pred,baseline["truth"]),alone=report(alt,baseline["truth"]))
        np.savez_compressed(OUT/(tag+".npz"),epochs=baseline["epochs"],truth=baseline["truth"],pred=pred,alone=alt)
        (OUT/(tag+".json")).write_text(json.dumps(m,indent=2))
        print(tag,choice,m,flush=True)


if __name__=="__main__":main()
