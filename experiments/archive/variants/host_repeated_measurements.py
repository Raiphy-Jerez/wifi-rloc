"""Correct RF-to-position regression for within-window measurement error using disjoint sweeps."""
import json
from replay_inputs import hop_channel

import numpy as np
from scipy.linalg import eigh, solve
from host_sim_metric import FIELD, prepared
from host_ordinal import report
from host_sweep_displacement import prior_for

OUT=FIELD/'host-repeated-measurements'


def paired_features(d):
    w=d['windows'].numpy()
    hit=w[..., -1]>0
    ch=np.rint(w[...,1]*5+6).astype(int)
    expected=hop_channel(d['t'][:,None]//25000+np.arange(-39,1))
    present=hit.any(-1)
    # Derive only the known channel sequence and ordinal of a reception within its 1-s history.
    assert (np.where(hit,ch,0).max(-1)[present]==expected[present]).all()
    sweep=np.floor_divide(np.arange(40),11)[None]
    half=(sweep+expected%2)%2
    parts=[]
    for j in range(2):
        values=[]
        for a in range(4):
            for lo,hi in ((1,4),(5,7),(8,11)):
                consider=(half==j)&(expected>=lo)&(expected<=hi)&present
                select=consider&hit[...,a]
                n=select.sum(1);v=w[:,:,a][:,:,[0,2,4,14,17]]
                avg=(v*select[...,None]).sum(1)/np.maximum(n,1)[:,None]
                values.extend([np.where(n[:,None]>0,avg,np.nan),((n+.5)/(consider.sum(1)+1))[:,None]])
        parts.append(np.column_stack(values))
    return np.stack(parts,axis=1)


def fit_basis(pair,xy):
    cells,inv,count=np.unique(np.floor(xy/2),axis=0,return_inverse=True,return_counts=True)
    weights=count[inv]**-.7;weights/=weights.sum()
    lo,mid,hi=np.nanquantile(pair.reshape(-1,pair.shape[-1]),[.1,.5,.9],axis=0)
    scale=np.maximum((hi-lo)/2.56,.07)
    z=np.clip((np.where(np.isfinite(pair),pair,mid)-mid)/scale,-5,5)
    avg=z.mean(1)
    center=weights@avg
    cov=((avg-center).T*weights)@(avg-center)
    vals,V=eigh(cov)
    p=V[:,-14:]/np.sqrt(vals[-14:]+.18)
    return weights,mid,scale,center,p


def proj(pair,params):
    _,mid,scale,center,p=params
    return (np.clip((np.where(np.isfinite(pair),pair,mid)-mid)/scale,-5,5)-center)@p


def local_regression(z,xy,xq,base,w,strength):
    res=[]
    for obs,coarse in zip(xq,base):
        local=w*np.exp(-.5*np.sum((xy-coarse)**2,axis=1)/6.**2)
        local/=local.sum()
        m=z.mean(1);mean=local@m
        ybar=local@xy
        cov=((m-mean).T*local)@(m-mean)
        delta=(z[:,0]-z[:,1])/2
        dc=local@delta
        noise=((delta-dc).T*local)@(delta-dc)
        native=cov-strength*noise
        ev,vec=eigh(native)
        # Never invert a direction with near-zero estimated location signal.
        fixed=(vec*np.maximum(ev,0))@vec.T+np.eye(len(ev))*.18
        coef=solve(fixed,((m-mean).T*local)@(xy-ybar),assume_a='pos')
        res.append(ybar+(obs.mean(0)-mean)@coef)
    return np.stack(res)


def check():
    rng=np.random.default_rng(818)
    y=rng.normal(0,1,(18000,1))
    xy=np.column_stack((y[:,0],np.zeros(len(y))))
    z=y[:,None,:]+rng.normal(0,1.2,(len(y),2,1))
    q=np.array([[[1.],[1.]]])
    w=np.ones(len(xy))/len(xy)
    raw=local_regression(z,xy,q,[[0.,0.]],w,0)[0,0]
    iv=local_regression(z,xy,q,[[0.,0.]],w,1)[0,0]
    assert .4<raw<.65 and .72<iv<1. and iv>raw+.15
    np.testing.assert_allclose(local_regression(z[:,::-1],xy,q,[[0.,0.]],w,1)[0,0],iv,atol=1e-9)
    return dict(noisy_ordinary_slope=float(raw),noisy_corrected_slope=float(iv),true_slope=1.)


def prepare(tag):
    d=prepared(chrono=tag=='chronology')
    tr=np.flatnonzero((d['role']=='train')&~d['pseudo'])
    v,e=[np.flatnonzero(d['role']==r) for r in ('validation','test')]
    assert np.min(abs(d['t'][tr,None]-d['t'][np.r_[v,e]]))>=1e6
    pair=paired_features(d);xy=d['xy'][tr].numpy()
    params=fit_basis(pair[tr],xy);z=proj(pair,params)
    np.savez_compressed(OUT/f'{tag}-fit.npz',epochs=d['t'][tr],w=params[0],center=params[1],scale=params[2],
                        proj_center=params[3],basis=params[4],xy=xy,z=z[tr])
    return d,tr,v,e,z,params[0],xy


def main():
    control=check();OUT.mkdir(exist_ok=True)
    d,tr,v,e,z,w,xy=prepare('spatial');vp=prior_for('spatial',d,v)
    choices=[]
    for s in (0.,.5,1.):
        raw=local_regression(z[tr],xy,z[v],vp,w,s)
        for gain in (0.,.25,.65,1.):
            choices.append(dict(measurement_error_correction=s,gain=gain,validation=report(vp+gain*(raw-vp),d['xy'][v].numpy())))
    c=min(choices,key=lambda r:r['validation']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(control=control,selected=c,choices=choices),indent=2)+'\n')
    print(c['measurement_error_correction'],c['gain'],flush=True)
    if not c['gain']:return
    for tag in ('spatial','chronology'):
        if tag=='chronology':d,tr,v,e,z,w,xy=prepare(tag)
        prior=prior_for(tag,d,e)
        raw=local_regression(z[tr],xy,z[e],prior,w,c['measurement_error_correction'])
        ordinary=local_regression(z[tr],xy,z[e],prior,w,0)
        pred=prior+c['gain']*(raw-prior)
        y=d['xy'][e].numpy()
        assert len(pred)==(38 if tag=='spatial' else 59) and np.isfinite(pred).all()
        stats={k:report(p,y) for k,p in dict(selected=pred,ordinary=prior+c['gain']*(ordinary-prior)).items()}
        (OUT/f'{tag}.json').write_text(json.dumps(stats,indent=2)+'\n')
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][e],truth=y,pred=pred,ordinary=ordinary)
        print(tag,stats['selected']['p50'],flush=True)

if __name__=='__main__':
    main()
