"""Calibrate an RF comparator's expected win fraction against the survey coordinate CDF."""
import json
import numpy as np
import torch
from scipy.special import expit
from scipy.optimize import isotonic_regression
from host_mixture import frozen_features
from host_ordinal import Compare, SEEDS, refs, report
from host_sim_metric import FIELD, prepared
from host_support_reliability import compare, fit_inner, input_tensor
from host_sweep_displacement import prior_for

OUT = FIELD/'host-rank-calibration'


def make_curves(y, t):
    w=refs(y,t)[0]
    # A smooth coordinate CDF provides unique inverse ranks on long unsampled intervals.
    axis=[np.linspace(v.min()-12,v.max()+12,901) for v in y.T]
    cdf=[expit((a[:,None]-v[None,:])/.8)@w for a,v in zip(axis,y.T)]
    return w,axis,cdf


def win_fraction(logit, w):
    return np.einsum('qra,r->qa',expit(logit),w)


def fold_calibration(data,train,blocks):
    ts=data['t'][train]
    y=data['xy'][train].numpy()
    cell,idx=np.unique(np.floor(y/4).astype(int),axis=0,return_inverse=True)
    group=np.random.default_rng(811).permutation(len(cell))[idx]%5
    outcomes=np.empty_like(y,dtype=float)
    predicted=np.empty_like(outcomes)
    folds=[]
    for k in range(5):
        held=np.flatnonzero(group==k)
        safe=np.min(np.abs(ts[:,None]-ts[held]),axis=1)>=1e6
        support=np.flatnonzero((group!=k)&safe)
        assert set(idx[support]).isdisjoint(idx[held])
        assert np.min(np.abs(ts[held,None]-ts[support]))>=1e6
        x=input_tensor(blocks,train[support])
        net=fit_inner(x[train[support]],y[support],ts[support],SEEDS[k%2])
        l,_,_=compare(net,x,train[held],train[support])
        w,axis,cdf=make_curves(y[support],ts[support])
        predicted[held]=win_fraction(l,w)
        outcomes[held]=np.column_stack([np.interp(v,a,f) for v,a,f in zip(y[held].T,axis,cdf)])
        folds.append(dict(query_count=len(held),support_count=len(support)))
    # Each 2m cell carries equal total weight even when the rover sat there for minutes.
    wt=refs(y,ts)[0]
    models=[]
    for pv,ov in zip(predicted.T,outcomes.T):
        scores,inv=np.unique(pv,return_inverse=True)
        mass=np.bincount(inv,weights=wt)
        means=np.bincount(inv,weights=wt*ov)/mass
        mapping=isotonic_regression(means,weights=mass).x
        models.append((scores,mapping))
    return models,predicted,outcomes,group,folds


def prep(tag):
    d=prepared(chrono=tag=='chronology')
    tr=np.flatnonzero((d['role']=='train') & ~d['pseudo'])
    va,te=[np.flatnonzero(d['role']==s) for s in ('validation','test')]
    assert np.min(np.abs(d['t'][tr,None]-d['t'][np.r_[va,te]]))>=1e6
    blocks=frozen_features(d)
    models,p,o,group,folds=fold_calibration(d,tr,blocks)
    x=input_tensor(blocks,tr)
    nets=[]
    for seed in SEEDS:
        net=Compare(x.shape[-1])
        # Matched to the 200-update single models used for the out-of-fold rank calibration.
        net.load_state_dict(torch.load(FIELD/'host-ordinal'/f'{tag}-{seed}-200.pt',weights_only=True))
        nets.append(net)
    curves=make_curves(d['xy'][tr].numpy(),d['t'][tr])
    saved={}
    for a,m in enumerate(models):
        saved[f'input_rank_{a}']=m[0]
        saved[f'output_rank_{a}']=m[1]
    np.savez_compressed(OUT/f'{tag}-calibration.npz',epochs=d['t'][tr],raw_oof=p,
                        target_oof=o,fold=group,**saved)
    (OUT/f'{tag}-folds.json').write_text(json.dumps(folds,indent=2)+'\n')
    return d,tr,va,te,(models,x,nets,curves)


def predict(pack,tr,q):
    models,x,nets,(w,axes,cdfs)=pack
    out={'calibrated':[], 'uncalibrated':[]}
    for net in nets:
        score=win_fraction(compare(net,x,q,tr)[0],w)
        ranks=np.column_stack([np.interp(p,*m) for m,p in zip(models,score.T)])
        # Applying calibration to each model before ensembling matches fold construction.
        for name, values in (('calibrated',ranks),('uncalibrated',score)):
            out[name].append(np.column_stack([np.interp(p,cdf,axis) for p,cdf,axis in zip(values.T,cdfs,axes)]))
    return {k:np.mean(v,axis=0) for k,v in out.items()}


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    d,tr,val,test,pack=prep('spatial')
    prior=prior_for('spatial',d,val)
    trial=[]
    for method,pos in predict(pack,tr,val).items():
        for gain in (0.,.25,.65,1.):
            candidate=prior+gain*(pos-prior)
            trial.append(dict(method=method,gain=gain,validation=report(candidate,d['xy'][val].numpy())))
    c=min(trial,key=lambda r:r['validation']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(selected=c,trials=trial),indent=2)+'\n')
    print('selection',c['method'],c['gain'],flush=True)
    if c['gain']==0:
        return
    for tag in ('spatial','chronology'):
        if tag=='chronology':
            d,tr,_,test,pack=prep(tag)
        prior=prior_for(tag,d,test)
        extra=predict(pack,tr,test)
        p=prior+c['gain']*(extra[c['method']]-prior)
        assert np.isfinite(p).all() and len(p)==(38 if tag=='spatial' else 59)
        y=d['xy'][test].numpy()
        scores={k:report(v,y) for k,v in dict(selected=p,incumbent=prior,**extra).items()}
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][test],truth=y,pred=p,**extra)
        (OUT/f'{tag}.json').write_text(json.dumps(scores,indent=2)+'\n')
        print(tag,scores['selected']['p50'],flush=True)


if __name__=='__main__':
    main()
