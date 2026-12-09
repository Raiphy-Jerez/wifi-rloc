"""Transfer the antisymmetric comparator to a globally consistent coordinate potential."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from host_ordinal import inputs,refs,report,SEEDS,Compare
from host_sim_metric import FIELD,prepared

OUT=FIELD/"host-cycle-order"


class Consistent(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.anchor=Compare(n)
        self.potential=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2))
        self.weight=nn.Sequential(nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
    def forward(self,za,zb):
        sign,off,sd=self.anchor.compare(za,zb)
        delta=10*(self.potential(za)-self.potential(zb))
        scale=1+.5*(self.weight(za)+self.weight(zb)).sigmoid()
        return sign,off,sd,delta,scale


def fit(d,x,tr,q,tag,seed,schedule):
    torch.manual_seed(seed+712);rng=np.random.default_rng(seed)
    net=Consistent(x.shape[1])
    net.anchor.load_state_dict(torch.load(FIELD/"host-ordinal"/f"{tag}-{seed}-200.pt",weights_only=True))
    opt=torch.optim.AdamW([dict(params=net.anchor.parameters(),lr=.0002),dict(params=net.potential.parameters(),lr=.001),dict(params=net.weight.parameters(),lr=.001)],weight_decay=.01)
    xy=d["xy"][tr];w,neighbors,local=refs(xy.numpy(),d["t"][tr])
    preds={}
    for step in range(1,max(schedule)+1):
        net.train()
        a=rng.choice(len(tr),96,p=w)
        b=np.array([rng.choice(local[i] if j%2==0 and len(local[i]) else neighbors[i]) for j,i in enumerate(a)])
        c=np.array([rng.choice(neighbors[i]) for i in b])
        order=np.r_[a,b,c]
        z=net.anchor.single(x[tr[order]]+.025*torch.randn_like(x[tr[order]]))
        za,zb,zc=z.chunk(3)
        sig,off,sd,delta,scale=net(za,zb)
        y=xy[a]-xy[b]
        _,obc,_,dbc,_=net(zb,zc)
        _,oca,_,dca,_=net(zc,za)
        cycle=(off+obc+oca)
        loss=F.binary_cross_entropy_with_logits(sig,(y/.6).sigmoid())+.36*(sd.log()+torch.log1p(.5*((y-off)/sd)**2)).mean()
        loss+=.27*F.smooth_l1_loss(delta,y,beta=1.5)+.14*F.smooth_l1_loss(cycle,torch.zeros_like(cycle),beta=1.5)+.09*F.smooth_l1_loss(off,delta,beta=1.5)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        if step in schedule:
            net.eval()
            tt=torch.as_tensor(w[:,None],dtype=xy.dtype)
            preds[step]=[]
            with torch.no_grad():
                cal=net.anchor.single(x[tr]);uq=net.anchor.single(x[q])
                for z in uq:
                    _,offset,sigma,dd,scale=net(z.expand_as(cal),cal)
                    est=.5*(offset+dd)+xy
                    # Pair votes come from true support coordinates and RF offsets.
                    weights=tt/sigma.clamp_min(.65)
                    mu=(est*weights).sum(0)/weights.sum(0)
                    for _ in range(10):
                        robust=weights/(est-mu).norm(dim=-1,keepdim=True).clamp_min(1.)
                        mu=(robust*est).sum(0)/robust.sum(0)
                    preds[step].append(mu.numpy())
            preds[step]=np.array(preds[step])
    return preds


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    for tag in ("spatial","chronology"):
        d=prepared(chrono=tag=="chronology")
        tr=np.where((d["role"]=="train")&~d["pseudo"])[0]
        v,e=[np.where(d["role"]==k)[0] for k in ("validation","test")]
        x=inputs(d,tr)
        with np.load(FIELD/"host-ordinal"/(tag+".npz")) as f:baseline=dict(f)
        opts=(80,240) if tag=="spatial" else (cfg["steps"],)
        models=[fit(d,x,tr,np.r_[v,e],tag,s,opts) for s in SEEDS]
        per={k:np.mean([p[k] for p in models],0) for k in opts}
        if tag=="spatial":
            options=[]
            for k,z in per.items():
                for weight in (0.,.35,.7,1.):
                    p=weight*z[:len(v)]+(1-weight)*baseline["val_pred"]
                    options.append(dict(steps=k,weight=weight,validation=report(p,baseline["val_truth"])))
            cfg=min(options,key=lambda k:k["validation"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=cfg,candidates=options),indent=2))
        pure=per[cfg["steps"]][-len(e):]
        p=cfg["weight"]*pure+(1-cfg["weight"])*baseline["pred"]
        np.testing.assert_array_equal(baseline["epochs"],d["t"][e])
        res=dict(selected=report(p,baseline["truth"]),pure=report(pure,baseline["truth"]))
        (OUT/(tag+".json")).write_text(json.dumps(res,indent=2))
        np.savez_compressed(OUT/(tag+".npz"),pred=p,epochs=baseline["epochs"],truth=baseline["truth"])
        print(tag,cfg,res,flush=True)

if __name__=="__main__": main()
