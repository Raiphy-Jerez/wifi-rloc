"""Train an RF-conditioned denoiser against out-of-fold and simulated spatial errors."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from host_ordinal import inputs,report
from host_sim_metric import FIELD,prepared
from host_link_erasures import prepare as count_links, train_support, predict as erasures

OUT=FIELD/'host-position-denoising'
SEEDS=(683,4421)


class Correct(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.radio=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,28))
        self.vector=nn.Sequential(nn.Linear(28+2+8+4+1,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,x,guess,site,scale):
        delta=guess[:,None]-site[None];ranges=delta.norm(dim=-1).clamp_min(.4)
        feature=torch.cat((self.radio(x), (guess-site.mean(0))/10, (delta/ranges[:,:,None]).flatten(1), ranges.log()/3, scale[:,None].log()),dim=1)
        return self.vector(feature)*scale[:,None]


def oof_rows(tag,t):
    foldname='chrono' if tag=='chronology' else tag
    rows=[]
    for i in range(3):
        with np.load(FIELD/'host-ord-balance'/f'{foldname}-fold-{i}'/'oof.npz') as f:
            rows.extend(zip(f['epochs'].tolist(),f['ord'],f['truth']))
    order={int(ep):(p,xy) for ep,p,xy in rows}
    assert set(order)==set(t)
    return tuple(np.stack([order[int(j)][i] for j in t]) for i in range(2))


def fit(name,d,tr,x,held,prior,steps):
    site=d['site'][tr[0]]
    y=d['xy'][tr]
    guesses,truth=oof_rows(name,d['t'][tr]);np.testing.assert_allclose(truth,y.numpy(),atol=1e-6)
    residual=torch.from_numpy((guesses-truth).astype('f'))
    _,idx,count=np.unique(np.floor(truth/2),axis=0,return_inverse=True,return_counts=True)
    weights=count[idx]**-.63;weights/=weights.sum()
    record={s:[] for s in steps}
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        net=Correct(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.00085,weight_decay=.012)
        for it in range(1,max(steps)+1):
            i=rng.choice(len(tr),128,p=weights)
            other=rng.choice(len(tr),128,p=weights)
            scale=torch.exp(torch.empty(len(i)).uniform_(np.log(.45),np.log(4.5)))
            noise=torch.randn(len(i),2)*scale[:,None]
            # One third uses cross-fitted error at THIS training fix; another third
            # permutes real residuals across training cells to reduce route memorization.
            eps=residual[i]/2.4*scale[:,None]
            perm=residual[other]/2.4*scale[:,None]
            noise[:42]=eps[:42]+.25*torch.randn_like(eps[:42])
            noise[42:85]=perm[42:85]+.25*torch.randn_like(eps[42:85])
            z=y[i]+noise
            delta=net(x[tr[i]]+.045*torch.randn_like(x[tr[i]]),z,site,scale)
            loss=F.smooth_l1_loss(delta/scale[:,None],-noise/scale[:,None],beta=.7)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
            if it in steps:
                torch.save(net.state_dict(),OUT/f'{name}-{seed}-{it}.pt')
                with torch.inference_mode():
                    s=torch.full((len(prior),),2.4)
                    shift=net(x[held],torch.tensor(prior,dtype=torch.float32),site,s).numpy()
                record[it].append(shift)
    return {s:np.mean(v,axis=0) for s,v in record.items()}


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    for tag in ('spatial','chronology'):
        d=prepared(chrono=tag=='chronology');roles=d['role']
        tr=np.flatnonzero((roles=='train')&~d['pseudo']);v,e=[np.flatnonzero(roles==r) for r in ('validation','test')]
        q=np.r_[v,e] if tag=='spatial' else e
        with np.load(FIELD/'host-motion-experts'/f'{tag}.npz') as f:base=dict(f)
        old=np.concatenate((base['val_pred'],base['pred'])) if tag=='spatial' else base['pred']
        n,k,level=count_links(d);sy,w,p,_=train_support(d,tr,n,k,level)
        ercfg=json.loads((FIELD/'host-link-erasures/selection.json').read_text())['selected']
        prior=erasures(sy,w,p,tr,q,n,k,old,ercfg['width'])[ercfg['gain']]
        with np.load(FIELD/'host-link-erasures'/f'{tag}.npz') as frozen:
            np.testing.assert_array_equal(frozen['epochs'],d['t'][e])
            np.testing.assert_allclose(frozen['pred'],prior[-len(e):],atol=1e-7)
        x=inputs(d,tr);steps=(160,480) if tag=='spatial' else (recipe['iterations'],)
        preds=fit(tag,d,tr,x,q,prior,steps)
        if tag=='spatial':
            choices=[]
            for step,shift in preds.items():
                for gain in (0.,.25,.5,1.):
                    pos=prior[:len(v)]+gain*shift[:len(v)]
                    choices.append(dict(iterations=step,gain=gain,metrics=report(pos,d['xy'][v].numpy())))
            recipe=min(choices,key=lambda a:a['metrics']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=recipe,choices=choices),indent=2)+'\n')
        pred=(prior+recipe['gain']*preds[recipe['iterations']])[-len(e):]
        result=report(pred,d['xy'][e].numpy())
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][e],pred=pred,truth=d['xy'][e].numpy())
        (OUT/f'{tag}.json').write_text(json.dumps(result,indent=2)+'\n')
        print(tag,recipe,result,flush=True)

if __name__=='__main__':main()
