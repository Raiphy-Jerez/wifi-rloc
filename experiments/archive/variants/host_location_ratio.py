"""Estimate an RF/location likelihood ratio against a site-matched product of marginals."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from host_sim_metric import FIELD,prepared
from host_ordinal import inputs,report
from host_link_erasures import prepare as count_links,train_support,predict as over_slots

OUT=FIELD/'host-location-ratio'
SEEDS=(842,2273)


class Ratio(nn.Module):
    def __init__(self,width,anchors):
        super().__init__()
        self.register_buffer('anchors',anchors)
        self.radio=nn.Sequential(nn.Linear(width,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32))
        self.position=nn.Sequential(nn.Linear(22,64),nn.SiLU(),nn.Linear(64,32))

    def xy(self,p):
        offset=(p-self.anchors.mean(0))/10
        delta=p[:,None]-self.anchors[None]
        dist=(delta.square().sum(-1)+1.).sqrt()
        directions=delta/dist[:,:,None]
        z=torch.cat((offset,dist/10,dist.log(),directions.flatten(1),torch.sin(offset),torch.cos(offset)),dim=-1)
        return self.position(z)

    def scores(self,x,pos):
        return 8*F.normalize(self.radio(x),dim=-1)@F.normalize(self.xy(pos),dim=-1).T


def fit(tag,ds,tr,x,e,iterations,site,output=OUT):
    trxy=ds['xy'][tr]
    _,counts,n=np.unique(np.floor(trxy.numpy()/2),axis=0,return_inverse=True,return_counts=True)
    weights=1/n[counts];weights=weights/weights.sum()
    axes=[torch.arange(float(k.min())-8,float(k.max())+8,.25) for k in trxy.T]
    grid=torch.stack(torch.meshgrid(*axes,indexing='ij'),-1).reshape(-1,2)
    scores={s:[] for s in iterations}
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        m=Ratio(x.shape[1],site)
        optimizer=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.012)
        for step in range(1,max(iterations)+1):
            a=rng.choice(len(tr),96,p=weights)
            # Marginal-product negatives are sampled from the same distribution as the positives.
            # A temporally close or almost collocated negative cannot be labeled as a false location.
            neg=rng.choice(len(tr),104,p=weights)
            nr=trxy[neg]; pos=trxy[a]
            eligible=torch.tensor(np.abs(ds['t'][tr[a],None]-ds['t'][tr[neg]])>=1.05e6)
            eligible &= torch.cdist(pos,nr)>1.0
            observation=x[tr[a]]+.06*torch.randn_like(x[tr[a]])
            aligned=m.scores(observation,pos+.2*torch.randn_like(pos)).diagonal()
            shuffled=m.scores(observation,nr+.2*torch.randn_like(nr))
            loss=F.softplus(-aligned).mean()+(F.softplus(shuffled)*eligible).sum()/eligible.sum().clamp_min(1)
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),4);optimizer.step()
            if step in iterations:
                torch.save(m.state_dict(),output/f'{tag}-{seed}-{step}.pt')
                with torch.inference_mode():scores[step].append(m.scores(x[e],grid).numpy())
    return grid.numpy(),{k:np.mean(l,axis=0) for k,l in scores.items()}


def estimate(grid,ll,prior,gain):
    if gain==0:return prior
    offset=grid[None]-prior[:,None]
    u=gain*ll-(offset**2).sum(-1)/(2*2.25**2)
    w=np.exp(u-u.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
    return w@grid


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    for tag in ('spatial','chronology'):
        d=prepared(chrono=tag=='chronology')
        tr=np.flatnonzero((d['role']=='train') & ~d['pseudo'])
        v,e=[np.flatnonzero(d['role']==r) for r in ('validation','test')]; q=np.r_[v,e] if tag=='spatial' else e
        with np.load(FIELD/'host-motion-experts'/f'{tag}.npz') as f: base=dict(f)
        old=np.r_[base['val_pred'],base['pred']] if tag=='spatial' else base['pred']
        n,k,l=count_links(d);sy,w,prob,_=train_support(d,tr,n,k,l)
        er=json.loads((FIELD/'host-link-erasures/selection.json').read_text())['selected']
        prior=over_slots(sy,w,prob,tr,q,n,k,old,er['width'])[er['gain']]
        with np.load(FIELD/'host-link-erasures'/f'{tag}.npz') as a:
            np.testing.assert_array_equal(d['t'][e],a['epochs']);np.testing.assert_allclose(prior[-len(e):],a['pred'],atol=1e-7)
        steps=(240,700) if tag=='spatial' else (choice['step'],)
        grid,ll=fit(tag,d,tr,inputs(d,tr),q,steps,d['site'][tr[0]])
        if tag=='spatial':
            choices=[]
            for s,values in ll.items():
                for g in (0.,.35,1.,2.):
                    pred=estimate(grid,values[:len(v)],prior[:len(v)],g)
                    choices.append(dict(step=s,gain=g,metrics=report(pred,d['xy'][v].numpy())))
            choice=min(choices,key=lambda r:r['metrics']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=choice,choices=choices),indent=2)+'\n')
        pred=estimate(grid,ll[choice['step']][-len(e):],prior[-len(e):],choice['gain'])
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][e],pred=pred,truth=d['xy'][e].numpy())
        score=report(pred,d['xy'][e].numpy());(OUT/f'{tag}.json').write_text(json.dumps(score,indent=2)+'\n')
        print(tag,choice,score,flush=True)

if __name__=='__main__':main()
