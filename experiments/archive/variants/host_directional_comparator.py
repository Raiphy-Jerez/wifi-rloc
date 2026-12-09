"""Compare locations in projected coordinates, enforcing rotational consistency of signed offsets."""
import json
import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F
from host_ordinal import Compare, SEEDS, inputs, refs, report
from host_sim_metric import FIELD, prepared
from host_sweep_displacement import prior_for

OUT=FIELD/'host-directional-comparator'
ANGLES=np.arange(8)*np.pi/8
DIR=np.column_stack((np.cos(ANGLES),np.sin(ANGLES)))


class Bearings(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.encode=Compare(dim).single
        self.head=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,9))

    def compare(self,a,b):
        v=a-b; ctx=torch.cat(((a+b)/2,abs(v)),dim=-1)
        ab=self.head(torch.cat((v,ctx),dim=-1))
        ba=self.head(torch.cat((-v,ctx),dim=-1))
        odd=(ab-ba)/2
        # A first and third angular harmonic preserve opposite half-plane symmetry.
        # The projected metric offset always comes from one displacement vector.
        return odd[...,:4],10*odd[...,4:6],(ab[...,6:]+ba[...,6:])/2


def evaluate_directions(coeff,vec,scatter,angles):
    harmonics=torch.stack([angles.cos(),angles.sin(),(3*angles).cos(),(3*angles).sin()],1)
    double=torch.stack([torch.ones_like(angles),(2*angles).cos(),(2*angles).sin()],1)
    return coeff@harmonics.T,vec@harmonics[:,:2].T,.45+4.5*torch.sigmoid(scatter@double.T)


def fit(data,tr,x,tag):
    xy=data['xy'][tr];w,bank,local=refs(xy.numpy(),data['t'][tr])
    models=[]
    for seed in SEEDS:
        torch.manual_seed(seed+17);rng=np.random.default_rng(seed+17)
        base=Compare(x.shape[1]);base.load_state_dict(torch.load(FIELD/'host-motion-experts'/f'{tag}-{seed}-all.pt',weights_only=True))
        net=Bearings(x.shape[1]);net.encode.load_state_dict(base.single.state_dict())
        opt=torch.optim.AdamW([dict(params=net.encode.parameters(),lr=.00025),
                               dict(params=net.head.parameters(),lr=.001)],weight_decay=.012)
        for _ in range(320):
            i=rng.choice(len(tr),160,p=w)
            j=np.array([rng.choice(local[k] if pos%2==0 and len(local[k]) else bank[k]) for pos,k in enumerate(i)])
            z=torch.cat((x[tr[i]],x[tr[j]]))
            coeff,vec,scat=net.compare(*net.encode(z+.035*torch.randn_like(z)).chunk(2))
            angle=torch.rand(6)*np.pi
            logits,offset,scale=evaluate_directions(coeff,vec,scat,angle)
            true=(xy[i]-xy[j])@torch.stack((angle.cos(),angle.sin()))
            loss=F.binary_cross_entropy_with_logits(logits,torch.sigmoid(true/.6))
            loss+=.36*(scale.log()+torch.log1p(.5*((true-offset)/scale)**2)).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        models.append(net.eval())
        torch.save(net.state_dict(),OUT/f'{tag}-{seed}.pt')
    return models,w


def predict(nets,w,x,idx,tr,xy):
    xaxis,yaxis=[np.arange(v.min()-8,v.max()+8,.25) for v in xy.T]
    grid=np.stack(np.meshgrid(xaxis,yaxis),axis=-1).reshape(-1,2)
    projections=grid@DIR.T
    ref=xy@DIR.T
    axis=[np.arange(p.min()-.1,p.max()+.15,.1) for p in projections.T]
    angles=torch.tensor(ANGLES,dtype=torch.float32)
    products=[]
    with torch.inference_mode():
        for net in nets:
            z=net.encode(x)
            curves=[]
            for j in idx:
                logits,mu,sd=evaluate_directions(*net.compare(z[j].expand(len(tr),-1),z[tr]),angles)
                prob=expit(logits.numpy());mu=mu.numpy();sd=sd.numpy()
                curves.append([])
                for k,ax in enumerate(axis):
                    delta=ax[:,None]-ref[:,k]
                    exp=expit(delta)
                    sign=-np.log(np.clip(exp*prob[:,k]+(1-exp)*(1-prob[:,k]),.005,1))
                    metric=np.log1p(.5*((delta-mu[:,k])/sd[:,k].clip(.5,6))**2)
                    curves[-1].append((sign+.22*metric)@w)
            products.append(curves)
    result=[]
    for i in range(len(idx)):
        cost=np.zeros(len(grid))
        for a,ax in enumerate(axis):
            v=np.mean([curves[i][a] for curves in products],axis=0)
            cost+=np.interp(projections[:,a],ax,v)
        result.append(grid[cost.argmin()])
    return np.stack(result)


def setup(tag):
    d=prepared(chrono=tag=='chronology')
    tr=np.flatnonzero((d['role']=='train')&~d['pseudo'])
    va,te=[np.flatnonzero(d['role']==s) for s in ('validation','test')]
    assert np.min(np.abs(d['t'][tr,None]-d['t'][np.r_[va,te]]))>=1e6
    x=inputs(d,tr);nets,w=fit(d,tr,x,tag)
    return d,tr,va,te,x,nets,w


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    d,tr,va,te,x,nets,w=setup('spatial');y=d['xy'].numpy()
    pos=predict(nets,w,x,va,tr,y[tr]);coarse=prior_for('spatial',d,va)
    trials=[dict(gain=g,validation=report(coarse+g*(pos-coarse),y[va])) for g in (0.,.25,.65,1.)]
    selected=min(trials,key=lambda c:c['validation']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(selected=selected,trials=trials),indent=2)+'\n')
    print('validation gain',selected['gain'],flush=True)
    if not selected['gain']:return
    for tag in ('spatial','chronology'):
        if tag=='chronology':d,tr,_,te,x,nets,w=setup(tag);y=d['xy'].numpy()
        pos=predict(nets,w,x,te,tr,y[tr]);coarse=prior_for(tag,d,te)
        pred=coarse+selected['gain']*(pos-coarse)
        assert len(pred)==(38 if tag=='spatial' else 59) and np.isfinite(pred).all()
        stats={k:report(v,y[te]) for k,v in dict(selected=pred,standalone=pos,prior=coarse).items()}
        (OUT/f'{tag}.json').write_text(json.dumps(stats,indent=2)+'\n')
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][te],truth=y[te],pred=pred,standalone=pos)
        print(tag,stats['selected']['p50'],flush=True)

if __name__=='__main__':
    main()
