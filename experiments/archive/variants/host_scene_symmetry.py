"""Learn from rigid changes to the local coordinate system during field adaptation."""

import json
import numpy as np
import torch
from torch.nn import functional as F

from host_sim_metric import OUT as SIM,prepared,Encoder,evaluate
OUT=SIM.parent/"host-scene-symmetry"
SEEDS=(31,73)


def scene(w,s,p,q,swap):
    c=s.mean(1,keepdim=True)
    s1=(s-c)@q+c
    p1=((p[:,None]-c)@q+c)[:,0]
    # Small field coordinate changes are legitimate only when antenna IDs and geometry
    # change coherently. Sorting matches the synthetic input's corner convention.
    order=s1[:,:,1].argsort(dim=-1)
    x1=s1[:,:,0].gather(1,order)
    parts=[i.gather(1,x.argsort(1)) for i,x in zip(order.chunk(2,dim=1),x1.chunk(2,dim=1))]
    order=torch.cat(parts,dim=1) if swap else torch.arange(4).expand(len(w),-1)
    rows=torch.arange(len(w))[:,None]
    w1=w.transpose(1,2)[rows,order].transpose(1,2)
    return w1,s1[rows,order],p1


def matrix(angle,reflection):
    c,s=np.cos(angle),np.sin(angle)
    return torch.tensor([[c,-s],[s,c]],dtype=torch.float32)@torch.diag(torch.tensor([1.,float(reflection)]))


def fit(seed,d,epochs,aug):
    torch.manual_seed(seed)
    net=Encoder()
    net.load_state_dict(torch.load(SIM/f"synthetic-seed-{seed}.pt",weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.003)
    rng=np.random.default_rng(seed+523)
    train=np.where(d["role"]=="train")[0]
    for e in range(epochs):
        for group in np.array_split(rng.permutation(train),int(np.ceil(len(train)/48))):
            w=d["windows"][group];s=d["site"][group];p=d["xy"][group]
            prediction,r,_,_=net(w,s)
            wt=torch.tensor(np.where(d["pseudo"][group],.35,1),dtype=torch.float32)
            def loss(xy,ran,target,site):
                pos=F.smooth_l1_loss(xy,target,beta=1.2,reduction="none").mean(-1)
                dist=(site-target[:,None]).norm(dim=-1)
                return ((pos+.35*F.smooth_l1_loss(ran,dist,beta=2,reduction="none").mean(1))*wt).sum()/wt.sum()
            total=loss(prediction,r,p,s)
            if aug:
                # The reparameterized coordinate system adds a training loss on the same RF example.
                angle= rng.integers(0,4)*np.pi/2+rng.uniform(-.10,.10)
                mat=matrix(angle,rng.choice((-1,1)))
                wa,sa,pa=scene(w,s,p,mat,True)
                pred,ra,_,_=net(wa,sa)
                total=.6*total+.4*loss(pred,ra,pa,sa)
            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),8)
            opt.step()
    return net


def infer(net,d,role,tta):
    ix=np.where(d["role"]==role)[0]
    result=[]
    with torch.no_grad():
        for group in np.array_split(ix,max(1,len(ix)//64)):
            w,s=d["windows"][group],d["site"][group]
            pred=net(w,s)[0]
            if tta:
                c=s.mean(1,keepdim=True)
                total=0.
                for a in range(4):
                    for f in (-1,1):
                        mat=matrix(a*np.pi/2,f)
                        wa,sa,_=scene(w,s,c[:,0],mat,True)
                        guess=net(wa,sa)[0]
                        total+=((guess[:,None]-c)@mat.T+c)[:,0]
                pred=pred*(1-tta)+tta*total/8
            result.extend(pred.numpy())
    return np.asarray(result)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    d=prepared()
    val=np.flatnonzero(d["role"]=="validation")
    best=None
    for aug in (False,True):
        for steps in (12,36):
            models=[fit(seed,d,steps,aug) for seed in SEEDS]
            for weight in ((0.,.4,1.) if aug else (0.,)):
                vp=np.mean([infer(net,d,"validation",weight) for net in models],0)
                met=evaluate(vp,d["xy"][val].numpy())
                score=met["p50"]+.25*met["p95"]
                if best is None or score<best[0]:
                    best=(score,dict(epochs=steps,aug=aug,tta=weight),models,met,vp)
    _,cfg,models,met,vp=best
    (OUT/"selection.json").write_text(json.dumps(dict(recipe=cfg,validation=met),indent=2))
    result={}
    for mode in ("spatial","chrono"):
        if mode=="chrono":
            d=prepared(chrono=True)
            models=[fit(seed,d,cfg["epochs"],cfg["aug"]) for seed in SEEDS]
        p=np.mean([infer(m,d,"test",cfg["tta"]) for m in models],0)
        i=np.flatnonzero(d["role"]=="test")
        truth=d["xy"][i].numpy()
        result[mode]=evaluate(p,truth)
        np.savez_compressed(OUT/(mode+".npz"),epochs=d["t"][i],pred=p,truth=truth)
        (OUT/"results.json").write_text(json.dumps(result,indent=2))
        print(mode,cfg,result[mode],flush=True)
if __name__=="__main__":
    main()
