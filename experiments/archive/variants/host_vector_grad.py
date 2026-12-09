"""Train the local Jacobian of the RF->XY map from synthetic-radio motion contrasts."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from host_sim_metric import Encoder,FIELD,prepared,infer,SEEDS
from host_domain import prime
from host_ordinal import report
from host_overlap_flow import load


def near_pairs(t):
    # Consecutive *measured* training positions, strictly isolated shot pairs.
    distance=t[1:]-t[:-1]
    a=np.flatnonzero(distance==1_000_000)
    return np.stack((a,a+1),axis=1)


OUT=FIELD/"host-vector-grad"


def train(model,d,tr,yvel,alpha,seed,epochs):
    torch.manual_seed(seed+231);rng=np.random.default_rng(seed+55)
    t=d["t"][tr]
    xy=d["xy"][tr]
    ij=near_pairs(t)
    # Inverse Jacobian should be stable within a measured second. Match mean
    # reference velocity only on segments where it approximates measured displacement.
    pair_y=(xy[ij[:,1]]-xy[ij[:,0]])
    uv=torch.as_tensor((yvel[ij[:,1]]+yvel[ij[:,0]])*.5,dtype=xy.dtype)
    ok=(uv-pair_y).norm(dim=1)<.5
    keep=np.flatnonzero(ok.numpy())
    pairs=ij[keep]
    speed=pair_y[keep].norm(dim=1).numpy()
    # Preserve moving and static interval gradients, plus uniform spatial coverage.
    pw=.3+np.minimum(speed,2)
    pw/=pw.sum()
    _,inv,n=np.unique(np.floor(xy.numpy()/2),axis=0,return_inverse=True,return_counts=True)
    w=n[inv]**-.65;w/=w.sum()
    opt=torch.optim.AdamW(model.parameters(),lr=.00075,weight_decay=.004)
    states={}
    for step in range(1,max(epochs)+1):
        i=rng.choice(len(tr),48,p=w)
        j=rng.choice(len(pairs),32,p=pw)
        ids=tr[np.r_[i,pairs[j,0],pairs[j,1]]]
        pred,ranges,_,_=model(d["windows"][ids],d["site"][ids])
        target=d["xy"][ids]
        pos=(pred[:48]-target[:48]).norm(dim=1).mean()
        movement=pred[80:]-pred[48:80]
        ref=.5*pair_y[keep[j]]+.5*uv[keep[j]]
        motion=F.smooth_l1_loss(movement,ref,beta=.28)
        # Directional tangent penalties temper per-frame positional jitter.
        consistency=F.smooth_l1_loss(movement.norm(dim=1),ref.norm(dim=1),beta=.3)
        rloss=F.smooth_l1_loss(ranges[:48],(target[:48,None]-d["site"][ids[:48]]).norm(dim=2),beta=2.)
        loss=pos+.25*rloss+alpha*(motion+.3*consistency)
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        if step in epochs:states[step]={k:v.detach().clone() for k,v in model.state_dict().items()}
    return states


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    sim=prepared(sim=True)
    for tag in ("spatial","chrono"):
        d=prepared(chrono=tag=="chrono")
        tt,roles,_,_,vel,_=load(tag=="chrono")
        measured=np.flatnonzero(~d["pseudo"])
        np.testing.assert_array_equal(tt,d["t"][measured])
        tr=measured[roles=="train"]
        train_vel=vel[roles=="train"]
        v,e=[np.where(d["role"]==k)[0] for k in ("validation","test")]
        with np.load(FIELD/"host-domain"/(tag+"-transform.npz")) as f: tabs=[f[k] for k in ("channel","ranges","regions")]
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if tag=="spatial" else "chronology.npz")) as f: orig=dict(f)
        alphas=(0.,.65,2.) if tag=="spatial" else (cfg["alpha"],)
        steps=(160,440) if tag=="spatial" else (cfg["steps"],)
        out={}
        for seed in SEEDS:
            net=prime(d,sim,seed,"region",tag,tabs)
            init={k:v.detach().clone() for k,v in net.state_dict().items()}
            for alpha in alphas:
                net.load_state_dict(init)
                states=train(net,d,tr,train_vel,alpha,seed,steps)
                for ep,st in states.items():
                    net.load_state_dict(st)
                    out.setdefault((alpha,ep),[]).append(infer(net,d,np.r_[v,e])[0])
        if tag=="spatial":
            options=[]
            for (a,k),p in out.items():
                for b in (0.,.35,.7,1.):
                    q=b*np.mean(p,0)[:len(v)]+(1-b)*orig["val_pred"]
                    options.append(dict(alpha=a,steps=k,blend=b,metric=report(q,orig["val_truth"])))
            cfg=min(options,key=lambda c:c["metric"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=cfg,options=options),indent=2))
        pure=np.mean(out[cfg["alpha"],cfg["steps"]],0)[-len(e):]
        p=cfg["blend"]*pure+(1-cfg["blend"])*orig["pred"]
        m=dict(selected=report(p,orig["truth"]),pure=report(pure,orig["truth"]))
        np.testing.assert_array_equal(d["t"][e],orig["epochs"])
        np.savez_compressed(OUT/(tag+".npz"),epochs=orig["epochs"],truth=orig["truth"],pred=p)
        (OUT/(tag+".json")).write_text(json.dumps(m,indent=2))
        print(tag,cfg,m,flush=True)

if __name__=="__main__": main()
