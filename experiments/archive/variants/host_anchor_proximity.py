"""Use a train-calibrated known-anchor proximity event in a continuously valued RF position posterior."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from scipy.spatial.distance import cdist
from host_ordinal import report
from host_sim_metric import prepared,FIELD
from host_sweep_displacement import prior_for

OUT=FIELD/'host-anchor-proximity'
RADIUS=2.


def features(d):
    w=d['windows'].numpy();ok=w[..., -1]>0
    r=np.where(ok,w[...,0],np.nan)
    med=np.nanmedian(r,1);high=np.nanquantile(r,.8,axis=1)
    out=[]
    for a in range(4):
        others=np.delete(med,a,axis=1)
        s=np.where(ok[:,:,a,None],w[:,:,a][:,:,[2,4,14,17]],np.nan)
        out.append(np.column_stack([med[:,a],high[:,a],med[:,a]-others.max(1),
               med[:,a]-others.mean(1),high[:,a]-med[:,a],ok[:,:,a].mean(1),np.nanmedian(s,axis=1)]))
    return np.stack(out,axis=1)


def classify(z,near,weights):
    x=z.reshape(-1,z.shape[-1]);y=near.reshape(-1).astype(float)
    w=np.repeat(weights,z.shape[1]);w*=len(w)/w.sum()
    lo,mid,hi=np.quantile(x,[.1,.5,.9],axis=0)
    sd=np.maximum((hi-lo)/2.56,.04)
    def basis(z):
        a=np.clip((z-mid)/sd,-4,4)
        return np.concatenate((np.ones_like(a[...,:1]),a,np.maximum(a[...,:4],0)),axis=-1)
    xt=basis(x)
    reg=np.r_[.01,np.full(xt.shape[1]-1,2.)]
    def loss(b):
        h=xt@b
        return w@(np.logaddexp(0,h)-y*h)+np.sum(reg*b*b),xt.T@(w*(expit(h)-y))+2*reg*b
    beta=minimize(loss,np.zeros(xt.shape[1]),jac=True,method='L-BFGS-B').x
    return lambda z:expit(basis(z)@beta),np.average(near,weights=weights,axis=0)


def weights(p):
    _,inv,n=np.unique(np.floor(p/2),axis=0,return_inverse=True,return_counts=True)
    return n[inv]**-.8


def setup(tag):
    d=prepared(chrono=tag=='chronology')
    tr=np.flatnonzero((d['role']=='train')&~d['pseudo'])
    v,e=[np.flatnonzero(d['role']==k) for k in ('validation','test')]
    assert abs(d['t'][tr,None]-d['t'][np.r_[v,e]]).min()>=1e6
    site=d['site'][tr[0]].numpy();xy=d['xy'][tr].numpy()
    z=features(d);near=cdist(xy,site)<RADIUS
    return d,tr,v,e,site,z,near


def check(d,tr,z,near):
    t=d['t'][tr];xy=d['xy'][tr].numpy()
    # One separate calibration per held 4 m training neighborhood; exclude overlapping RF histories.
    cells,inv=np.unique(np.floor(xy/4),axis=0,return_inverse=True)
    f=np.random.default_rng(601).permutation(len(cells))[inv]%5
    pr=np.empty_like(near,dtype=float);null=pr.copy()
    for b in range(5):
        q=np.flatnonzero(f==b)
        s=np.flatnonzero((f!=b)&(abs(t[:,None]-t[q]).min(1)>=1.e6))
        fit,fr=classify(z[tr[s]],near[s],weights(xy[s]))
        pr[q]=fit(z[tr[q]]);null[q]=fr.clip(.01,.99)
    brier=((pr-near)**2).mean(1);base=((null-near)**2).mean(1)
    pred=pr>.5
    risk=np.average(brier,weights=weights(xy));old=np.average(base,weights=weights(xy))
    return dict(near_cases=int(near.sum()),detected=int((pred&near).sum()),false_positive=int((pred&~near).sum()),
                false_negative=int((~pred&near).sum()),balanced_cell_brier=float(risk),constant=float(old),
                gain=float(old-risk))


def predict(d,ids,model,frequency,z,site,prior,gains):
    axes=[np.arange(min(s.min(),u.min())-9,max(s.max(),u.max())+9,.18)
          for s,u in zip(site.T,d['xy'][(d['role']=='train')&~d['pseudo']].numpy().T)]
    grid=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
    near=expit((RADIUS-cdist(grid,site))/.45)
    # Convert classifier posteriors to likelihood ratios. Uninformative scores have zero contribution.
    score=logit(model(z[ids]).clip(.005,.995))-logit(frequency.clip(.005,.995))
    estimates={g:[] for g in gains}
    for coarse,s in zip(prior,score):
        logp=-.5*np.sum((grid-coarse)**2,axis=1)/2.**2
        ll=np.log1p(near*np.expm1(s)).sum(1)
        for g in gains:
            if g==0: estimates[g].append(coarse);continue
            lp=logp+g*ll;w=np.exp(lp-lp.max())
            estimates[g].append(w@grid/w.sum())
    return {g:np.stack(p) for g,p in estimates.items()}


def main():
    OUT.mkdir(exist_ok=True)
    d,tr,v,e,site,z,near=setup('spatial')
    audit=check(d,tr,z,near)
    (OUT/'training.json').write_text(json.dumps(audit,indent=2)+'\n');print(audit,flush=True)
    if audit['gain']<=0:return
    model,fr=classify(z[tr],near,weights(d['xy'][tr].numpy()))
    vp=prior_for('spatial',d,v)
    opts=[dict(gain=g,val=report(p,d['xy'][v].numpy())) for g,p in predict(d,v,model,fr,z,site,vp,(0.,.35,1.)).items()]
    c=min(opts,key=lambda e:e['val']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(selected=c,choices=opts),indent=2)+'\n')
    print('gain',c['gain'],flush=True)
    if not c['gain']:return
    for tag in ('spatial','chronology'):
        if tag=='chronology':
            d,tr,v,e,site,z,near=setup(tag)
            model,fr=classify(z[tr],near,weights(d['xy'][tr].numpy()))
        base=prior_for(tag,d,e);g=c['gain'];p=predict(d,e,model,fr,z,site,base,(g,))[g]
        y=d['xy'][e].numpy()
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][e],pred=p,truth=y,probability=model(z[e]))
        print(tag,report(p,y)['p50'],flush=True)


if __name__=='__main__':
    main()
