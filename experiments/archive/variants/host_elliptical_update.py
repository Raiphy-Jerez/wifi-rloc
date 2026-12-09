"""Use independent training-fold errors to calibrate the direction of continuous RF likelihood updates."""
import json
import numpy as np
import torch
from scipy.spatial.distance import cdist
from host_location_ratio import Ratio,SEEDS,estimate
from host_ordinal import inputs,report
from host_sim_metric import FIELD,prepared
from host_sweep_displacement import prior_for

OUT=FIELD/'host-elliptical-update'


def error_shape(d,tr,tag):
    parts=[]
    name='chrono' if tag=='chronology' else 'spatial'
    for j in range(3):
        with np.load(FIELD/'host-ord-balance'/f'{name}-fold-{j}/oof.npz') as f:
            parts.append((f['epochs'],f['ord'],f['truth']))
    ts,mu,y=[np.concatenate(x) for x in zip(*parts)]
    return shape_from_rows(ts,mu,y,d,tr)


def shape_from_rows(ts,mu,y,d,tr):
    order=ts.argsort();np.testing.assert_array_equal(ts[order],d['t'][tr]);np.testing.assert_allclose(y[order],d['xy'][tr].numpy())
    _,inv,n=np.unique(np.floor(y/2),axis=0,return_inverse=True,return_counts=True)
    wt=n[inv]**-.7;wt/=wt.sum()
    diff=y-mu
    # Huberize outer products using a radial 4 m transition across whole training cells.
    scale=np.minimum(1.,4/np.maximum(np.linalg.norm(diff,axis=1),.01))
    v=diff*scale[:,None]
    def cov(w):
        w=w/w.sum();m=w@v;s=v-m
        return (s.T*w)@s
    prior=cov(wt)
    def shape(coarse,mode):
        a=prior
        if mode=='local':
            w=wt*np.exp(-.5*np.sum((mu-coarse)**2,axis=1)/5.**2)
            mix=w.sum()/(w.sum()+.24)
            a=mix*cov(w)+(1-mix)*prior
        a=.75*a+.25*np.eye(2)*np.trace(a)/2+.01*np.eye(2)
        # Fix determinant. Only ellipse shape/orientation can change the area prior.
        return a/np.sqrt(np.linalg.det(a))
    return shape


def setup(tag):
    d=prepared(chrono=tag=='chronology')
    tr=np.flatnonzero((d['role']=='train')&~d['pseudo']);v,e=[np.flatnonzero(d['role']==s) for s in ('validation','test')]
    assert abs(d['t'][tr,None]-d['t'][np.r_[v,e]]).min()>=1e6
    x=inputs(d,tr);p=d['xy'][tr]
    axes=[torch.arange(float(a.min())-8,float(a.max())+8,.25) for a in p.T]
    g=torch.stack(torch.meshgrid(*axes,indexing='ij'),-1).reshape(-1,2)
    models=[]
    for seed in SEEDS:
        net=Ratio(x.shape[1],d['site'][tr[0]])
        net.load_state_dict(torch.load(FIELD/'host-location-ratio'/f'{tag}-{seed}-700.pt',weights_only=True))
        models.append(net.eval())
    shape=error_shape(d,tr,tag)
    def predict(q):
        base=prior_for(tag,d,q)
        with torch.inference_mode():
            ll=np.mean([net.scores(x[q],g).numpy() for net in models],0)
        grid=g.numpy()
        predictions={'incumbent':base,'circular':estimate(grid,ll,base,2.)}
        for mode in ('global','local'):
            pos=[]
            for coarse,scores in zip(base,ll):
                delta=grid-coarse
                inv=np.linalg.inv(shape(coarse,mode))
                lp=2*scores-.5*np.sum((delta@inv)*delta,axis=1)/2.25**2
                wt=np.exp(lp-lp.max());pos.append(wt@grid/wt.sum())
            predictions[mode]=np.stack(pos)
        return predictions
    return d,v,e,predict


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1)
    d,v,e,predict=setup('spatial')
    opt={k:report(p,d['xy'][v].numpy()) for k,p in predict(v).items()}
    c=min(opt,key=lambda k:opt[k]['median_tail_score'])
    ref=json.loads((FIELD/'host-location-ratio/selection.json').read_text())['selected']['metrics']
    np.testing.assert_allclose(opt['circular']['p50'],ref['p50'],atol=2e-5)
    (OUT/'selection.json').write_text(json.dumps(dict(selected=c,validation=opt),indent=2)+'\n');print(c,flush=True)
    if c in ('incumbent','circular'):return
    for tag in ('spatial','chronology'):
        if tag=='chronology':d,v,e,predict=setup(tag)
        ps=predict(e);y=d['xy'][e].numpy()
        with np.load(FIELD/'host-location-ratio'/f'{tag}.npz') as f:np.testing.assert_allclose(ps['circular'],f['pred'],atol=3e-5)
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][e],truth=y,pred=ps[c])
        print(tag,report(ps[c],y)['p50'],flush=True)

if __name__=='__main__':
    main()
