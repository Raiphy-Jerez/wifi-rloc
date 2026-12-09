"""Compare each passive RF observation to surveyed reference radii from each anchor."""
import json
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F
from host_sim_metric import FIELD,prepared
from host_ordinal import inputs,refs,report,Compare,SEEDS
from host_link_erasures import prepare as count_links,train_support,predict as from_slots

OUT=FIELD/'host-radial-reference'


class Radial(nn.Module):
    def __init__(self,n,path):
        super().__init__()
        prior=Compare(n);prior.load_state_dict(torch.load(path,weights_only=True))
        self.single=prior.single
        self.body=nn.Sequential(*list(prior.joint.children())[:-1])
        self.output=nn.Linear(32,12)

    def compare(self,a,b):
        mid=(a+b)/2
        d=a-b
        pos=self.output(self.body(torch.cat((d,mid,d.abs()),dim=-1)))
        neg=self.output(self.body(torch.cat((-d,mid,d.abs()),dim=-1)))
        delta=(pos-neg)/2
        return delta[...,:4],delta[...,4:8]*8,.5+F.softplus((pos[...,8:]+neg[...,8:])/2)


def profiles(net,z,tr,ids,dist,weights):
    radii=np.arange(0,55,.08)
    dr=radii[:,None,None]-dist
    left=expit(dr/.85)
    costs=[]
    with torch.inference_mode():
        latent=net.single(z)
        for row in ids:
            l,d,s=net.compare(latent[row].expand(len(tr),-1),latent[tr])
            p=expit(l.numpy())[None]
            prob=np.maximum(left*p+(1-left)*(1-p),.005)
            loss=-np.log(prob)+.18*np.log1p(.5*((dr-d.numpy())/s.numpy())**2)
            costs.append(np.einsum('gta,t->ga',loss,weights))
    return np.stack(costs),radii


def fit(tag,d,x,tr,ids,site,steps):
    xy=d['xy'][tr].numpy();r=cdist(xy,site)
    radii=torch.tensor(r,dtype=torch.float32)
    w,neighbors,local=refs(xy,d['t'][tr]); bank={k:[] for k in steps}
    for seed in SEEDS:
        torch.manual_seed(seed+389);rng=np.random.default_rng(seed+389)
        model=Radial(x.shape[1],FIELD/'host-motion-experts'/f'{tag}-{seed}-all.pt')
        opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.01)
        for step in range(1,max(steps)+1):
            a=rng.choice(len(tr),144,p=w)
            b=np.array([rng.choice(local[u] if j%2 and len(local[u]) else neighbors[u]) for j,u in enumerate(a)])
            latent=model.single(x[tr[np.r_[a,b]]]+.035*torch.randn(2*len(a),x.shape[1]))
            l,m,s=model.compare(*latent.chunk(2));target=radii[a]-radii[b]
            loss=F.binary_cross_entropy_with_logits(l,(target/.75).sigmoid())
            loss+=.35*(s.log()+torch.log1p(.5*((target-m)/s)**2)).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),4);opt.step()
            if step in steps:
                torch.save(model.state_dict(),OUT/f'{tag}-{seed}-{step}.pt')
                prof,ax=profiles(model,x,tr,ids,r,w);bank[step].append(prof)
    return {k:np.mean(v,axis=0) for k,v in bank.items()},ax


def infer(curves,axis,site,xy,prior,strength):
    if strength==0:return prior
    axes=[np.arange(c.min()-9,c.max()+9,.25) for c in np.r_[xy,site].T]
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),-1).reshape(-1,2)
    rr=cdist(grid,site); guesses=[]
    for energy,p in zip(curves,prior):
        likelihood=sum(np.interp(rr[:,a],axis,energy[:,a]) for a in range(4))/4
        ll=-strength*likelihood-np.linalg.norm(grid-p,axis=1)**2/(2*2.4**2)
        weight=np.exp(ll-ll.max());guesses.append(weight@grid/weight.sum())
    return np.stack(guesses)


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    for tag in ('spatial','chronology'):
        d=prepared(chrono=tag=='chronology');tr=np.where((d['role']=='train')&~d['pseudo'])[0]
        v,e=[np.flatnonzero(d['role']==r) for r in ('validation','test')];q=np.r_[v,e] if tag=='spatial' else e
        with np.load(FIELD/'host-motion-experts'/f'{tag}.npz') as a:
            original=np.r_[a['val_pred'],a['pred']] if tag=='spatial' else a['pred']
        n,k,l=count_links(d);xy,w,prob,_=train_support(d,tr,n,k,l)
        cfg=json.loads((FIELD/'host-link-erasures/selection.json').read_text())['selected']
        prior=from_slots(xy,w,prob,tr,q,n,k,original,cfg['width'])[cfg['gain']]
        with np.load(FIELD/'host-link-erasures'/f'{tag}.npz') as lock:
            np.testing.assert_array_equal(d['t'][e],lock['epochs'])
            np.testing.assert_allclose(prior[-len(e):],lock['pred'],atol=1e-7)
        site=d['site'][tr[0]].numpy()
        steps=(200,550) if tag=='spatial' else (recipe['step'],)
        costs,axis=fit(tag,d,inputs(d,tr),tr,q,site,steps)
        if tag=='spatial':
            candidates=[]
            for step,energy in costs.items():
                for strength in (0.,5.,15.,40.):
                    guess=infer(energy[:len(v)],axis,site,xy,prior[:len(v)],strength)
                    candidates.append(dict(step=step,strength=strength,metrics=report(guess,d['xy'][v].numpy())))
            recipe=min(candidates,key=lambda c:c['metrics']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=recipe,choices=candidates),indent=2)+'\n')
        guess=infer(costs[recipe['step']][-len(e):],axis,site,xy,prior[-len(e):],recipe['strength'])
        m=report(guess,d['xy'][e].numpy())
        np.savez_compressed(OUT/f'{tag}.npz',pred=guess,truth=d['xy'][e].numpy(),epochs=d['t'][e])
        (OUT/f'{tag}.json').write_text(json.dumps(m,indent=2)+'\n'); print(tag,recipe,m,flush=True)

if __name__=='__main__':main()
