"""A coordinate-function prior on site geometry, sampled via Gaussian processes and Laplace sign updates."""
import json
import numpy as np
from scipy.special import expit
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
from host_sim_metric import FIELD,prepared
from host_ordinal import inputs,report
from host_link_erasures import prepare as count_links,train_support,predict as observed_slots

OUT=FIELD/'host-cell-function-prior'


def grid_features(x,tr,xy,band):
    # Geometric conditional auto-calibration: learn an RF kernel from synthetic-only features
    # and measured pairwise cells, with a broad linear mean to permit extrapolation.
    center=np.mean(x[tr],axis=0)
    _,s,v=np.linalg.svd(x[tr]-center,full_matrices=False)
    z=(x-center)@v[:16].T/(s[:16]/np.sqrt(len(tr))+.25)
    z=np.clip(z,-6,6)
    _,inv,n=np.unique(np.floor(xy/2),axis=0,return_inverse=True,return_counts=True)
    wt=n[inv]**-.65
    ph=np.c_[np.ones(len(x)),z[:,:7]]
    mean=ph@np.linalg.solve(ph[tr].T@(ph[tr]*wt[:,None])+np.diag([.2]+[15]*7),ph[tr].T@(xy*wt[:,None]))
    lev=np.exp(-cdist(z,z[tr],'sqeuclidean')/(2*band**2*z.shape[1]))
    return lev,mean,wt


def probability(x,tr,xy,query,band):
    k,m,w=grid_features(x,tr,xy,band)
    # Two cumulative ordinal Gaussian processes: separately predict whether the
    # site coordinates exceed knots, sharing the covariance but retaining knot uncertainty.
    K=k[tr]+.06*np.eye(len(tr))
    factor=cho_factor(K)
    invK=cho_solve(factor,np.eye(len(tr)))
    out=[]
    for axis in range(2):
        thresholds=np.arange(np.floor(xy[:,axis].min())-4,np.ceil(xy[:,axis].max())+4,.5)
        outcomes=(xy[:,axis,None]>thresholds).astype(float)
        init=np.clip((m[tr,axis,None]-thresholds)/2.,-6,6)
        held=np.clip((m[query,axis,None]-thresholds)/2.,-6,6)
        surv=[]
        for j,h in enumerate(thresholds):
            latent=init[:,j].copy()
            for _ in range(7):
                prob=expit(latent);v=prob*(1-prob)*w
                # Posterior mode of latent log odds under the Gaussian RF-similarity prior.
                grad=(outcomes[:,j]-prob)*w-(invK@(latent-init[:,j]))/9
                hessian=invK/9+np.diag(v)
                delta=cho_solve(cho_factor(hessian),grad)
                latent+=np.clip(delta,-2,2)
            co=invK@(latent-init[:,j])
            mu=held[:,j]+k[query]@co
            # Correct logit temperature for how much posterior mass lies beyond the support.
            v=np.maximum(expit(latent)*(1-expit(latent))*w,1.e-7)
            vv=cho_solve(cho_factor(9*K+np.diag(1/v)),(9*k[query]).T)
            ps=np.maximum(.001,9-((9*k[query])*vv.T).sum(1))
            surv.append(expit(mu/np.sqrt(1+np.pi*ps/8)))
        surv=np.stack(surv,axis=1)
        # Rearrangement yields a monotonically decreasing survival curve for each query.
        surv=np.sort(surv,axis=1)[:,::-1]
        out.append((thresholds,surv))
    return out


def estimate(tbl,prior,mix):
    if mix==0:return prior
    out=[]
    for axis,(grid,surv) in enumerate(tbl):
        density=np.maximum(1.e-4,np.diff(np.c_[np.ones(len(prior)),surv,np.zeros(len(prior))],axis=1)*-1)
        pts=np.r_[grid-.25,grid[-1]+.25]
        # Trained survival curves carry limited information in unobserved regions; use
        # tempered likelihood with the reference RF measurement, then read its median.
        likelihood=density**mix*np.exp(-.5*((pts[None]-prior[:,axis,None])/2.3)**2)
        mass=np.cumsum(likelihood,axis=1)-.5*likelihood
        levels=mass/likelihood.sum(1,keepdims=True)
        out.append([np.interp(.5,p,pts) for p in levels])
    return np.stack(out,axis=1)


def main():
    OUT.mkdir(exist_ok=True)
    for tag in ('spatial','chronology'):
        d=prepared(chrono=tag=='chronology');tr=np.where((d['role']=='train')&~d['pseudo'])[0]
        v,e=[np.flatnonzero(d['role']==r) for r in ('validation','test')];q=np.r_[v,e] if tag=='spatial' else e
        with np.load(FIELD/'host-motion-experts'/f'{tag}.npz') as a:old=np.r_[a['val_pred'],a['pred']] if tag=='spatial' else a['pred']
        n,k,l=count_links(d);xy,w,prob,_=train_support(d,tr,n,k,l)
        er=json.loads((FIELD/'host-link-erasures/selection.json').read_text())['selected']
        prior=observed_slots(xy,w,prob,tr,q,n,k,old,er['width'])[er['gain']]
        with np.load(FIELD/'host-link-erasures'/f'{tag}.npz') as a:
            np.testing.assert_array_equal(d['t'][e],a['epochs']);np.testing.assert_allclose(prior[-len(e):],a['pred'],atol=1.e-7)
        x=inputs(d,tr).numpy();widths=(.85,1.7) if tag=='spatial' else (cfg['width'],)
        gains=(0.,.5,1.,2.) if tag=='spatial' else (cfg['gain'],)
        bank={}
        for width in widths:
            tbl=probability(x,tr,xy,q,width)
            for g in gains:bank[width,g]=estimate(tbl,prior,g)
        if tag=='spatial':
            candidates=[dict(width=key[0],gain=key[1],metrics=report(val[:len(v)],d['xy'][v].numpy())) for key,val in bank.items()]
            cfg=min(candidates,key=lambda c:c['metrics']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=cfg,choices=candidates),indent=2)+'\n')
        pred=bank[cfg['width'],cfg['gain']][-len(e):]
        score=report(pred,d['xy'][e].numpy())
        (OUT/f'{tag}.json').write_text(json.dumps(score,indent=2)+'\n')
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][e],truth=d['xy'][e].numpy(),pred=pred)
        print(tag,cfg,score,flush=True)

if __name__=='__main__':main()
