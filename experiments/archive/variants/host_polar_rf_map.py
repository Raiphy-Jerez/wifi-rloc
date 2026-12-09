"""Compare a Cartesian and antenna-relative log-polar map with matched RF statistics and fit."""
import json
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
from host_ordinal import report
from host_sim_metric import FIELD,prepared
from host_sweep_displacement import prior_for

OUT=FIELD/'host-polar-rf-map'


def observed(w):
    hit=w[..., -1]>0
    selected=w[..., [0,2,4,14,17]].astype(float)
    return np.nanmedian(np.where(hit[...,None],selected,np.nan),axis=1)


def coordinates(p,a,which):
    delta=p-a
    r=np.sqrt((delta**2).sum(1)+1.)
    return delta/4. if which=='cartesian' else np.column_stack((np.log(r)/.45,
                                                                 delta/(r[:,None]*.43)))


def fit(p,z,site,kind):
    _,inv,count=np.unique(np.floor(p/2),axis=0,return_inverse=True,return_counts=True)
    wt=count[inv]**-.65;wt/=wt.mean()
    models=[]
    for a in range(4):
        center=np.median(z[:,a],axis=0)
        q=np.quantile(z[:,a],[.1,.9],axis=0)
        sd=np.maximum((q[1]-q[0])/2.56,.05)
        obs=np.clip((z[:,a]-center)/sd,-6,6)
        logd=np.log10(np.sqrt(np.sum((p-site[a])**2,axis=1)+1))
        phi=np.column_stack((np.ones(len(p)),logd))
        beta=np.linalg.solve((phi.T*wt)@phi+np.diag([.1,3]),(phi.T*wt)@obs)
        coords=coordinates(p,site[a],kind)
        k=np.exp(-cdist(coords,coords,'sqeuclidean')/2)
        alpha=cho_solve(cho_factor(k+np.diag(.5/wt)),obs-phi@beta)
        residual=obs-phi@beta-k@alpha
        cov=(residual.T*wt)@residual/wt.sum()
        cov=.6*cov+.4*np.diag(np.diag(cov))+.2*np.eye(cov.shape[0])
        models.append((coords,alpha,beta,center,sd,np.linalg.inv(cov)))
    return models


def model_mu(p,site,kind,models):
    means=[]
    for a,(coord,alpha,beta,_,_,_) in enumerate(models):
        phi=np.column_stack((np.ones(len(p)),np.log10(np.sqrt(np.sum((p-site[a])**2,axis=1)+1))))
        k=np.exp(-cdist(coordinates(p,site[a],kind),coord,'sqeuclidean')/2)
        means.append(k@alpha+phi@beta)
    return np.stack(means,axis=1)


def check(p,z,site,t):
    _,inv=np.unique(np.floor(p/4),axis=0,return_inverse=True)
    folds=np.random.default_rng(819).permutation(inv.max()+1)[inv]%4
    out=np.zeros((len(t),2))
    for b in range(4):
        q=folds==b
        s=(folds!=b)&(np.abs(t[:,None]-t[q]).min(1)>=1e6)
        for j,mode in enumerate(('cartesian','polar')):
            models=fit(p[s],z[s],site,mode);forecast=model_mu(p[q],site,mode,models)
            y=np.stack([np.clip((z[q,a]-m[3])/m[4],-6,6) for a,m in enumerate(models)],1)
            out[q,j]=np.abs(y-forecast).mean((1,2))
    per=np.stack([np.bincount(inv,weights=v)/np.bincount(inv) for v in out.T],1)
    return dict(cells=len(per),cell_forecast_mae=per.mean(0).tolist(),
                polar_wins=int((per[:,1]<per[:,0]).sum()))


def infer(p,rf,site,training_rf,prior,gains):
    axes=[np.arange(v.min()-9,v.max()+9,.35) for v in p.T]
    grid=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
    bank=[]
    for kind in ('cartesian','polar'):
        models=fit(p,training_rf,site,kind)
        mu=model_mu(grid,site,kind,models)
        bank.append((mu,models))
    result={g:[] for g in gains}
    for z,b in zip(rf,prior):
        likelihood=[]
        for mu,models in bank:
            cost=np.zeros(len(grid))
            for a,m in enumerate(models):
                delta=mu[:,a]-np.clip((z[a]-m[3])/m[4],-6,6)
                dev=np.sum((delta@m[5])*delta,axis=1)
                cost+=4.5*np.log1p(np.maximum(dev,0)/4)
            likelihood.append(-cost)
        delta=likelihood[1]-likelihood[0]
        for g in gains:
            if g==0: result[g].append(b);continue
            lw=-.5*np.sum((grid-b)**2,axis=1)/2.**2+g*delta
            wt=np.exp(lw-lw.max())
            result[g].append(wt@grid/wt.sum())
    return {g:np.stack(v) for g,v in result.items()}


def setup(tag):
    d=prepared(chrono=tag=='chronology');tr=np.flatnonzero((d['role']=='train')&~d['pseudo'])
    v,e=[np.flatnonzero(d['role']==s) for s in ('validation','test')]
    assert np.min(np.abs(d['t'][tr,None]-d['t'][np.r_[v,e]]))>=1e6
    return d,tr,v,e,observed(d['windows'].numpy()),d['xy'][tr].numpy(),d['site'][tr[0]].numpy()


def main():
    OUT.mkdir(exist_ok=True)
    d,tr,v,e,z,p,site=setup('spatial');a=check(p,z[tr],site,d['t'][tr])
    (OUT/'training.json').write_text(json.dumps(a,indent=2)+'\n');print(a,flush=True)
    if a['cell_forecast_mae'][1]>=a['cell_forecast_mae'][0]:return
    prior=prior_for('spatial',d,v)
    opt=[dict(gain=g,val=report(pred,d['xy'][v].numpy())) for g,pred in infer(p,z[v],site,z[tr],prior,(0.,.125,.5)).items()]
    c=min(opt,key=lambda row:row['val']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(selected=c,choices=opt),indent=2)+'\n')
    print('gain',c['gain'],flush=True)
    if not c['gain']:return
    for tag in ('spatial','chronology'):
        if tag=='chronology':d,tr,v,e,z,p,site=setup(tag)
        g=c['gain'];pred=infer(p,z[e],site,z[tr],prior_for(tag,d,e),(g,))[g]
        y=d['xy'][e].numpy()
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][e],truth=y,pred=pred)
        print(tag,report(pred,y)['p50'],flush=True)

if __name__=='__main__':
    main()
