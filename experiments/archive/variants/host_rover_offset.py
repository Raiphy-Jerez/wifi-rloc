"""Explore whether a residual component rotates with walking course; no pose was measured."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch

from host_ordinal import report
from host_overlap_flow import load as field_flow
from host_sim_metric import FIELD
from host_spectral import load_registry

OUT = FIELD/'host-rover-offset'
CAP=.5  # Statistical sensitivity radius in meters. No assertion about built assembly dimensions.


def course(v):
    speed=np.linalg.norm(v,axis=1)
    return v/np.maximum(speed,.001)[:,None]


def basis(v):
    along=course(v)
    port=np.stack((-along[:,1],along[:,0]),axis=1)
    return np.stack((along,port),axis=2)


def area_center(xy,residual,v):
    # Within-cell centering absorbs site-specific RF map errors; require significant course diversity.
    X=basis(v)
    moving=np.linalg.norm(v,axis=1)>.35
    cells=np.floor(xy/2).astype(int)
    blocks=[]
    for cell in np.unique(cells[moving],axis=0):
        idx=np.flatnonzero(moving&(cells==cell).all(1))
        if len(idx)<3:continue
        direction=course(v[idx]);u=np.min(direction@direction.T)
        if u>np.cos(np.deg2rad(60)):continue
        mat=X[idx]-X[idx].mean(0)
        err=residual[idx]-residual[idx].mean(0)
        blocks.append((idx,mat,err))
    if not blocks:return np.zeros(2),dict(eligible_cells=0,eligible_epochs=0,unclipped=[0.,0.])
    A=np.vstack([a.reshape(-1,2)/np.sqrt(len(idx)) for idx,a,y in blocks])
    b=np.hstack([y.ravel()/np.sqrt(len(idx)) for idx,a,y in blocks])
    # Penalization is zero-centered and weak. Iterative Huber adjustment limits individual map outliers.
    w=np.ones(len(b))
    for _ in range(8):
        coeff=solve(A.T@(A*w[:,None])+.10*np.eye(2),A.T@(b*w),assume_a='pos')
        w=np.minimum(1.,1.5/np.maximum(abs(b-A@coeff),.001))
    clipped=coeff*min(1.,CAP/max(np.linalg.norm(coeff),.001))
    return clipped,dict(eligible_cells=len(blocks),eligible_epochs=sum(len(row[0]) for row in blocks),unclipped=coeff.tolist())


def heading_fit(x,v,train,query):
    q=np.nanpercentile(x[train],[10,50,90],axis=0)
    scaled=np.clip((np.where(np.isfinite(x),x,q[1])-q[1])/np.maximum((q[2]-q[0])/2.563,.025),-5,5)
    kernel=np.exp(-cdist(scaled,scaled[train],'sqeuclidean')/(2*1.4**2*x.shape[1]))
    w=solve(kernel[train]+.20*np.eye(len(train)),v[train]-v[train].mean(0),assume_a='pos')
    return kernel[query]@w+v[train].mean(0)


def fit(chrono):
    ts,r,y,x,vel,_=field_flow(chrono)
    tr=np.flatnonzero(r=='train')
    cap=np.full(len(ts),-1)
    for i,(_,path) in enumerate(load_registry(chrono)[1]):
        with np.load(path) as d:
            t=d['elapsed_us'];cap[(ts>=t.min())&(ts<=t.max())]=i
    assert (cap>=0).all()
    tag='chrono' if chrono else 'spatial';fold=np.full(len(ts),-1);oof=np.zeros_like(y)
    for j in range(3):
        with np.load(FIELD/f'host-ord-balance/{tag}-fold-{j}/oof.npz') as f:
            take=np.searchsorted(ts,f['epochs'])
            assert (r[take]=='train').all() and (fold[take]<0).all()
            np.testing.assert_array_equal(ts[take],f['epochs'])
            np.testing.assert_allclose(y[take],f['truth'])
            fold[take]=j;oof[take]=f['ord']
    assert (fold[tr]>=0).all()
    proxy_v=np.zeros_like(vel)
    for held in np.unique(cap[tr]):
        q=tr[cap[tr]==held];support=tr[cap[tr]!=held]
        # Position-specific radio effects can leak even across different field captures; exclude the query cell.
        cells=np.floor(y/2).astype(int)
        for c in np.unique(cells[q],axis=0):
            take=q[(cells[q]==c).all(1)];train=support[(cells[support]!=c).any(1)]
            assert len(train)>20
            proxy_v[take]=heading_fit(x,vel,train,take)
    held_ix=np.flatnonzero(r!='train')
    proxy_v[held_ix]=heading_fit(x,vel,tr,held_ix)
    residual=y-oof
    model={};modeldiag={}
    for name,infer_v in (('measured_course',vel),('rf_course',proxy_v)):
        coef,diag=area_center(y[tr],residual[tr],infer_v[tr]);outer=[]
        for c in np.unique(cap[tr]):
            keep=tr[cap[tr]!=c]
            b,_=area_center(y[keep],residual[keep],infer_v[keep])
            q=tr[cap[tr]==c];m=np.linalg.norm(infer_v[q],axis=1)>.35
            prop=basis(infer_v[q])@b
            base=np.sum(residual[q][m]**2,axis=1);alt=np.sum((residual[q]-prop)[m]**2,axis=1)
            outer.append(dict(capture=int(c),heading_supported_q=int(m.sum()),coef=b.tolist(),
                baseline_mse=float(base.mean()) if len(base) else None,applied_mse=float(alt.mean()) if len(alt) else None))
        model[name]=coef;modeldiag[name]=dict(**diag,clipped=coef.tolist(),leave_capture_out=outer)
    m=(np.linalg.norm(vel[tr],axis=1)>.35)&(np.linalg.norm(proxy_v[tr],axis=1)>.35)
    err=np.rad2deg(np.arccos(np.clip((course(vel[tr][m])*course(proxy_v[tr][m])).sum(1),-1,1)))
    info=dict(matched_moving_training_epochs=int(m.sum()),median_rf_vs_rtk_course_error_deg=float(np.median(err)),
              p90_rf_vs_rtk_course_error_deg=float(np.percentile(err,90)),fit=modeldiag)
    return ts,r,proxy_v,model,info


def correction(proxy_v,coef):
    # Taper poorly observed course below usual walking speed; retain a 50 cm maximum change at every fix.
    speed=np.linalg.norm(proxy_v,axis=1)
    sense=np.clip((speed-.25)/.4,0.,1.)
    delta=(basis(proxy_v)@coef)*sense[:,None]
    assert np.linalg.norm(delta,axis=1).max()<=CAP+.00001
    return delta


def run(tag,choice=None):
    ts,roles,v,model,diag=fit(tag=='chronology')
    vi,ti=[np.flatnonzero(roles==r) for r in ('validation','test')]
    with np.load(FIELD/'host-ordinal'/f'{tag}.npz') as f:base=dict(f)
    np.testing.assert_array_equal(ts[ti],base['epochs'])
    if choice is None:
        np.testing.assert_array_equal(ts[vi],base['val_epochs'])
        options=[]
        for name,b in model.items():
            delta=correction(v[vi],b)
            for scale in (0.,.5,1.):
                pred=base['val_pred']+scale*delta
                options.append(dict(model=name,scale=scale,validation=report(pred,base['val_truth'])))
        choice=min(options,key=lambda c:(c['validation']['median_tail_score'],c['scale']))
        active=min((c for c in options if c['scale']>0),key=lambda c:c['validation']['median_tail_score'])
        choice=dict(selected=choice,active=active)
        (OUT/'selection.json').write_text(json.dumps(dict(**choice,candidates=options),indent=2))
    preds={key:base['pred']+cfg['scale']*correction(v[ti],model[cfg['model']]) for key,cfg in choice.items()}
    scores={name:report(p,base['truth']) for name,p in dict(original=base['pred'],**preds).items()}
    (OUT/f'{tag}.json').write_text(json.dumps(dict(scores=scores,training=diag),indent=2))
    np.savez_compressed(OUT/f'{tag}.npz',epochs=ts[ti],truth=base['truth'],**preds,rf_velocity=v[ti])
    print(tag,choice,diag,scores['selected']['p50'],flush=True)
    return choice


if __name__=='__main__':
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1)
    run('chronology',run('spatial'))
