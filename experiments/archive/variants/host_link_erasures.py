"""Model the conditional spatial information in missed scheduled transmissions."""
import json
from replay_inputs import hop_channel

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from scipy.linalg import solve
from scipy.optimize import minimize
from host_sim_metric import FIELD, prepared
from host_ordinal import report

OUT = FIELD/'host-link-erasures'


def prepare(d):
    windows=d['windows'].numpy(); seen=windows[..., -1]>0
    # Exclude leading history with no evidence and slot intervals when the receiver
    # heard no other anchor. Those frames cannot distinguish a link miss from radio downtime.
    eligible=(seen.sum(-1,keepdims=True)-seen)>0
    fixed=np.arange(40, dtype=int)-39
    hops=(hop_channel(d['t'][:,None]//25_000+fixed[None]))
    for a in range(4):
        actual=np.rint(windows[:,:,a,1]*5+6).astype(int)
        np.testing.assert_array_equal(actual[seen[:,:,a]],hops[seen[:,:,a]])
    counts=[]; hits=[]; levels=[]
    for a in range(4):
        for band in (np.arange(1,5), np.arange(5,8), np.arange(8,12)):
            m=eligible[:,:,a]&np.isin(hops,band); observed=m&seen[:,:,a]
            n=m.sum(1); k=observed.sum(1)
            whole=np.where(seen[:,:,a],windows[:,:,a,0],np.nan)
            power=np.nansum(np.where(observed,windows[:,:,a,0],0),axis=1)
            # Received power is already available to the position network. Condition
            # on power so this layer looks for independent information in missing beacons.
            lev=(power+2*np.nanmedian(whole,axis=1))/(k+2)
            counts.append(n); hits.append(k); levels.append(lev)
    return np.stack(counts,1),np.stack(hits,1),np.stack(levels,1)


def train_support(d, tr, counts, hits, levels):
    xy=d['xy'][tr].numpy(); cells, inv, freq=np.unique(np.floor(xy/2),axis=0,return_inverse=True, return_counts=True)
    w=freq[inv]**-.75; w*=len(w)/w.sum()
    norm=np.minimum(np.maximum(levels,-3),3)
    feat=np.stack((np.ones_like(levels),norm,norm*norm),axis=-1)
    coeff=[]
    for j in range(hits.shape[1]):
        x=feat[tr,j]; n=counts[tr,j]; k=hits[tr,j]
        def loss(b):
            h=x@b
            return np.sum(w*(n*np.logaddexp(0,h)-k*h))+.65*np.sum(b*b), x.T@(w*(n*expit(h)-k))+1.3*b
        fit=minimize(loss,np.zeros(3),jac=True,method='BFGS',options=dict(gtol=.0001))
        coeff.append(fit.x)
    base=expit(np.einsum('nkd,kd->nk',feat,np.stack(coeff)))
    return xy,w,base,np.stack(coeff)


def predict(xy,w,base,tr,qs,n,k,prior,length):
    # Integrate a locally smooth offset from the power-only expectation on the log-odds scale.
    axes=[np.arange(c.min()-9,c.max()+9,.35) for c in xy.T]
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,2)
    kern=np.exp(-cdist(grid,xy,'sqeuclidean')/(2*length**2))*w[None]
    observed=kern@k[tr]; expected=kern@(base[tr]*n[tr]); totals=kern@n[tr]
    pos=(observed+6)/(totals+12); ref=(expected+6)/(totals+12)
    shift=np.clip(logit(pos)-logit(ref),-2.5,2.5)
    scores={g:[] for g in (0.,.25,.75,1.5)}
    for j,q in enumerate(qs):
        p = expit(logit(np.clip(base[q],.005,.995))[None]+shift)
        # Use mean per eligible packet and effective sample size to account for correlated erasures.
        ll=(np.log(p)@k[q]+np.log1p(-p)@(n[q]-k[q]))/max(1,n[q].sum())*50
        delta=grid-prior[j]; diff=(delta**2).sum(1)/2**2/2
        for g in scores:
            if g==0: scores[g].append(prior[j]); continue
            logp=g*ll-diff
            posterior=np.exp(logp-logp.max()); posterior/=posterior.sum()
            scores[g].append(posterior@grid)
    return {g:np.array(v) for g,v in scores.items()}


def main():
    OUT.mkdir(exist_ok=True)
    for name in ('spatial','chronology'):
        d=prepared(chrono=name=='chronology'); roles=d['role']; tr=np.flatnonzero((roles=='train') & ~d['pseudo'])
        v,e=[np.flatnonzero(roles==r) for r in ('validation','test')]
        n,k,levels=prepare(d); xy,w,base,coef=train_support(d,tr,n,k,levels)
        with np.load(FIELD/'host-motion-experts'/f'{name}.npz') as f: ref=dict(f)
        np.testing.assert_array_equal(ref['epochs'],d['t'][e])
        if name=='spatial':
            q=np.r_[v,e];prior=np.concatenate([ref['val_pred'],ref['pred']]); lengths=(1.5,4.)
        else:
            q=e;prior=ref['pred'];lengths=(recipe['width'],)
        bank={width:predict(xy,w,base,tr,q,n,k,prior,width) for width in lengths}
        if name=='spatial':
            choices=[dict(width=width,gain=g,metrics=report(p[:len(v)],ref['val_truth'])) for width,group in bank.items() for g,p in group.items()]
            recipe=min(choices,key=lambda r:r['metrics']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=recipe,choices=choices),indent=2)+'\n')
        pred=bank[recipe['width']][recipe['gain']][-len(e):]
        result=dict(metrics=report(pred,ref['truth']),eligible_training_slots=int(n[tr].sum()),missed_training_slots=int((n[tr]-k[tr]).sum()),min_observed_fraction=float((k[tr].sum(0)/n[tr].sum(0)).min()))
        np.savez_compressed(OUT/f'{name}.npz',epochs=d['t'][e],pred=pred,truth=ref['truth'],train_epochs=d['t'][tr],coef=coef)
        (OUT/f'{name}.json').write_text(json.dumps(result,indent=2)+'\n')
        print(name,recipe,result,flush=True)

if __name__=='__main__':main()
