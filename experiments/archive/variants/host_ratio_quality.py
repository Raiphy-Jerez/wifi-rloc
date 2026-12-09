"""Learn the influence of local likelihood evidence from purged out-of-fold training cases."""
import json
import numpy as np
import torch
from scipy.special import expit
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from host_location_ratio import OUT as RATIO,fit,estimate
from host_sim_metric import FIELD,prepared
from host_ordinal import inputs,report
from host_ord_balance import folds
from host_link_erasures import prepare as count_links,train_support,predict as over_slots

OUT=FIELD/'host-ratio-quality'


def summary(grid,ll,prior,anchors):
    dist=cdist(prior,grid,'sqeuclidean')
    weights=2*ll-dist/(2*2.25**2)
    weights-=weights.max(1,keepdims=True)
    prob=np.exp(weights)
    prob/=prob.sum(1,keepdims=True)
    pos=prob@grid
    residual=grid[None]-pos[:,None]
    cov=np.einsum('ni,nij,nik->njk',prob,residual,residual)
    eig=np.linalg.eigvalsh(cov)
    logstd=np.log(np.maximum(eig,.05))/2
    score=np.ptp(ll,axis=1)
    agreement=ll[np.arange(len(ll)),dist.argmin(1)]-ll.max(1)
    hull=ConvexHull(anchors)
    side=(prior@hull.equations[:,:2].T+hull.equations[:,2]).max(1)
    return pos-prior,np.column_stack((logstd,score,agreement,side,np.linalg.norm(pos-prior,axis=1)))


def calibration(x,truth,base,delta,mode):
    features=x[:,:4] if mode=='shape' else x
    center=np.median(features,axis=0);scale=np.maximum(np.std(features,axis=0),.2)
    z=np.clip((features-center)/scale,-3,3)
    _,inv,freq=np.unique(np.floor(truth/2),axis=0,return_inverse=True,return_counts=True)
    weights=freq[inv]**-.5;weights/=weights.sum()
    def objective(beta):
        strength=expit(beta[-1]+z@beta[:-1])[:,None]
        err=np.linalg.norm((base+strength*delta)-truth,axis=1)
        return weights@np.sqrt(.25+err**2)+.075*np.sum(beta[:-1]**2)+.002*beta[-1]**2
    sol=minimize(objective,np.zeros(features.shape[1]+1),method='L-BFGS-B')
    return center,scale,sol.x


def coeff(fit,x):
    center,scale,beta=fit
    return expit(beta[-1]+np.clip((x[:,:len(center)]-center)/scale,-3,3)@beta[:-1])[:,None]


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    for name in ('spatial','chronology'):
        d=prepared(chrono=name=='chronology');ft='chrono' if name=='chronology' else name
        site=d['site'][0]; chunks=[]
        for i,ds in folds(d):
            tr=np.flatnonzero((ds['role']=='train')&~ds['pseudo']);q=np.flatnonzero(ds['role']=='test')
            with np.load(FIELD/'host-ord-balance'/f'{ft}-fold-{i}/oof.npz') as a:
                t=a['epochs'];coarse=a['ord'];y=a['truth']
            np.testing.assert_array_equal(ds['t'][q],t)
            fmap=OUT/f'{name}-fold-{i}.npz'
            if not fmap.exists():
                grid,ll=fit(f'{name}-fold-{i}',ds,tr,inputs(ds,tr),q,(700,),site,OUT)
                delta,feat=summary(grid,ll[700],coarse,site.numpy())
                np.savez_compressed(fmap,epochs=t,truth=y,base=coarse,delta=delta,feat=feat)
            with np.load(fmap) as a: chunks.append(dict(a))
        feats,truth,ref,change=[np.concatenate([a[k] for a in chunks]) for k in ('feat','truth','base','delta')]
        tr=np.flatnonzero((d['role']=='train')&~d['pseudo']);v,e=[np.flatnonzero(d['role']==r) for r in ('validation','test')]
        q=np.r_[v,e] if name=='spatial' else e
        assert set(np.concatenate([a['epochs'] for a in chunks]))==set(d['t'][tr])
        with np.load(FIELD/'host-motion-experts'/f'{name}.npz') as a:old=np.r_[a['val_pred'],a['pred']] if len(v) else a['pred']
        n,k,l=count_links(d);xy,w,p,_=train_support(d,tr,n,k,l)
        cfg=json.loads((FIELD/'host-link-erasures/selection.json').read_text())['selected']
        prior=over_slots(xy,w,p,tr,q,n,k,old,cfg['width'])[cfg['gain']]
        with np.load(FIELD/'host-link-erasures'/f'{name}.npz') as a:np.testing.assert_allclose(prior[-len(e):],a['pred'],atol=1.e-6)
        grid,ll=fit(f'{name}-replay',d,tr,inputs(d,tr),q,(700,),site,OUT)
        delta,x=summary(grid,ll[700],prior,site.numpy())
        with np.load(RATIO/f'{name}.npz') as a:np.testing.assert_allclose((prior+delta)[-len(e):],a['pred'],atol=1.e-4)
        predictions={'prior':prior,'active':prior+delta}
        for mode in ('shape','coverage'):
            fitted=calibration(feats,truth,ref,change,mode)
            predictions[mode]=prior+coeff(fitted,x)*delta
            np.savez_compressed(OUT/f'{name}-{mode}.npz',center=fitted[0],scale=fitted[1],coef=fitted[2])
        if name=='spatial':
            scores={k:report(p[:len(v)],d['xy'][v].numpy()) for k,p in predictions.items()}
            method=min(scores,key=lambda k:scores[k]['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=method,choices=scores),indent=2)+'\n')
        pred=predictions[method][-len(e):]; metrics=report(pred,d['xy'][e].numpy())
        (OUT/f'{name}.json').write_text(json.dumps(metrics,indent=2)+'\n')
        np.savez_compressed(OUT/f'{name}.npz',pred=pred,truth=d['xy'][e].numpy(),epochs=d['t'][e])
        print(name,method,metrics,flush=True)

if __name__=='__main__':main()
