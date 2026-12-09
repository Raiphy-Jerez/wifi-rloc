"""Infer XY from the joint likelihood of two full frequency sweeps and their difference."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from host_epoch_alignment import FIX_DELTA_US, interp, setup
from host_sim_metric import FIELD, packet_features, prepared
from host_spectral import FRAME, load_registry
from host_ordinal import report

OUT = FIELD / 'host-sweep-displacement'
COLUMNS = [0,2,4,5,14,17]


def query_sweeps(data, query, chronological):
    wanted = set(data['t'][query])
    result = {}
    for _, path in load_registry(chronological)[1]:
        with np.load(path) as file:
            tt = file['elapsed_us']
            packet, seen = packet_features(file)
            ages = np.rint(file['meta'][:,:4,-1] * FRAME).astype(int)
        for i in np.flatnonzero(np.isin(tt,list(wanted))):
            if i < 21 or np.any(np.diff(tt[i-21:i+1])!=FRAME):
                continue
            values, dt = [], []
            for sl in (slice(i-21,i-10),slice(i-10,i+1)):
                mask = seen[sl]
                if mask.sum(0).min() < 6:
                    break
                samples = packet[sl][:,:,COLUMNS]
                values.append(np.stack([np.median(samples[mask[:,a],a],axis=0) for a in range(4)]).ravel())
                dt.append(np.mean((tt[sl,None]-ages[sl]-tt[i]-FIX_DELTA_US)[mask])/1e6)
            if len(values)==2:
                result[tt[i]] = (np.array(values),np.array(dt))
    return result


def prior_for(tag, data, query):
    if tag == 'spatial':
        with (FIELD/'host-erasure-replay/reserved.csv').open() as stream:
            table = {int(r['rf_elapsed_us']):[float(r['x_m']),float(r['y_m'])] for r in csv.DictReader(stream)}
    else:
        with np.load(FIELD/'host-link-erasures/chronology.npz') as file:
            table = dict(zip(file['epochs'],file['pred']))
    return np.array([table[t] for t in data['t'][query]])


def design(pos, centers, width):
    delta = pos[:,None,:]-centers[None,:,:]
    rad = np.exp(-np.sum(delta*delta,axis=-1)/(2*width**2))
    basis = np.column_stack((np.ones(len(pos)),pos/10,rad))
    gx = np.column_stack((np.zeros(len(pos)),np.full(len(pos),.1),np.zeros(len(pos)),-rad*delta[:,:,0]/width**2))
    gy = np.column_stack((np.zeros(len(pos)),np.zeros(len(pos)),np.full(len(pos),.1),-rad*delta[:,:,1]/width**2))
    return basis,gx,gy


def fit_position_map(training, width):
    raw=training['rf']; t=training['rf_time']
    points=np.stack([interp(training['p'],t[:,k]) for k in range(2)],axis=1)
    mid=points.mean(1); travel=points[:,1]-points[:,0]
    cells,inv,count=np.unique(np.floor(mid/2),axis=0,return_inverse=True,return_counts=True)
    centers=np.stack([np.mean(mid[inv==k],axis=0) for k in range(len(cells))])
    d0=design(points[:,0],centers,width)[0]
    d1=design(points[:,1],centers,width)[0]
    mean_d=(d0+d1)/2; diff_d=d1-d0
    center=np.median(raw.reshape(-1,raw.shape[-1]),axis=0)
    scale=np.maximum(np.diff(np.quantile(raw.reshape(-1,raw.shape[-1]),[.1,.9],axis=0),axis=0)[0]/2.56,.07)
    raw=np.clip((raw-center)/scale,-6,6)
    # Estimate separate covariance for mean and change, paired at exactly the same frequencies.
    xm=raw.mean(1); xd=raw[:,1]-raw[:,0]
    weights=count[inv]**-.75
    prior=np.diag(np.r_[.01,.5,.5,np.full(len(centers),1.)])
    a=mean_d.T@(weights[:,None]*mean_d)
    b=mean_d.T@(weights[:,None]*xm)
    # Differences identify a gradient, with a ridge to avoid amplifying spatially coherent fades.
    beta=cho_solve(cho_factor(a+3*diff_d.T@(weights[:,None]*diff_d)+prior),
                   b+3*diff_d.T@(weights[:,None]*xd))
    em=xm-mean_d@beta; ed=xd-diff_d@beta
    def precision(err):
        cov=(err.T*weights)@err/weights.sum()
        cov=.55*cov+.45*np.diag(np.diag(cov))+.12*np.eye(cov.shape[0])
        return np.linalg.inv(cov)
    return center,scale,centers,beta,precision(em),precision(ed),int((np.linalg.norm(travel,axis=1)>.1).sum())


def infer(model, width, values, prior, strengths, directions, reverse=False):
    center,scale,centers,beta,pm,pd,_=model
    axes=[np.arange(v.min()-8,v.max()+8,.35) for v in centers.T]
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,2)
    phi,gx,gy=design(grid,centers,width)
    mu=phi@beta; jac=np.stack((gx@beta,gy@beta),axis=1)
    # Local linear expansion at the tested endpoint for both past sweep centroids.
    # Velocity is an unknown nuisance at each query; integrate a uniform heading prior.
    angle=np.arange(directions)*2*np.pi/directions
    heading=np.column_stack((np.cos(angle),np.sin(angle)))
    velocity=np.vstack(([[0.,0.]],.65*heading,1.35*heading))
    prior_v=np.r_[.2,np.full(2*directions,.8/(2*directions))]
    slopes=np.einsum('gaf,va->vgf',jac,velocity)
    def costs(base,inv):
        # Efficient expansion of (x-s)^T P (x-s) for each possible trajectory.
        const=np.einsum('gf,gf->g',base@inv,base)
        cross=np.einsum('gf,vgf->vg',base@inv,slopes)
        quadratic=(slopes@inv*slopes).sum(-1)
        return const,cross,quadratic
    outputs={g:[] for g in strengths}
    for val,coarse in zip(values,prior):
        if val is None:
            for g in strengths:outputs[g].append(coarse)
            continue
        rf,dt=val
        z=np.clip((rf-center)/scale,-6,6)
        mean=z.mean(0)-mu
        diff=(z[1]-z[0])*(-1 if reverse else 1)
        mc,mx,mq=costs(mean,pm)
        dc,dx,dq=costs(np.broadcast_to(diff,mu.shape),pd)
        tmean=dt.mean();gap=dt[1]-dt[0]
        avg=np.maximum(mc[None]-2*tmean*mx+tmean**2*mq,0)
        grad=np.maximum(dc[None]-2*gap*dx+gap**2*dq,0)
        pl=-np.sum((grid-coarse)**2,axis=1)/(2*2.15**2)
        for strength in strengths:
            if strength==0:outputs[strength].append(coarse);continue
            # Reduce the influence of an atypical multipath signature in either sweep.
            evidence=-.5*(4+len(diff))*np.log1p(avg/4)
            if directions>1:
                evidence-=.5*(4+len(diff))*np.log1p(grad/4)
            pooled=logsumexp(np.log(prior_v)[:,None]+strength*evidence,axis=0)
            w=np.exp(pl+pooled-(pl+pooled).max())
            outputs[strength].append((w@grid)/w.sum())
    return {g:np.asarray(o) for g,o in outputs.items()}


def main():
    OUT.mkdir(exist_ok=True)
    for tag in ('spatial','chronology'):
        chrono=tag=='chronology';data=prepared(chrono=chrono)
        tr=np.where((data['role']=='train')&~data['pseudo'])[0]
        v,e=[np.where(data['role']==k)[0] for k in ('validation','test')]
        training=setup(chrono)
        assert set(training['t'])<=set(data['t'][tr])
        q=np.r_[v,e]; prior=prior_for(tag,data,q)
        windows=query_sweeps(data,q,chrono)
        probes=np.flatnonzero(np.isin(data['t'],training['t'][:6]))
        checks=query_sweeps(data,probes,chrono)
        for t,rf,dt in zip(training['t'][:6],training['rf'][:6],training['rf_time'][:6]):
            np.testing.assert_allclose(checks[t][0],rf,atol=1e-6)
            np.testing.assert_allclose(checks[t][1],dt,atol=1e-8)
        widths=(2.5,5.) if not chrono else (chosen['width'],)
        models={k:fit_position_map(training,k) for k in widths}
        if not chrono:
            qs=[windows.get(t) for t in data['t'][v]]
            choices=[]
            for width in widths:
                for strength,p in infer(models[width],width,qs,prior[:len(v)],(0.,.10,.35),8).items():
                    choices.append(dict(width=width,strength=strength,validation=report(p,data['xy'][v].numpy())))
            chosen=min(choices,key=lambda c:c['validation']['median_tail_score'])
            active=min((c for c in choices if c['strength']>0),key=lambda c:c['validation']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(chosen=chosen,active=active,choices=choices),indent=2))
        width=active['width'];model=models.get(width) or fit_position_map(training,width)
        qs=[windows.get(t) for t in data['t'][e]]
        value=active['strength']
        current=prior[-len(e):]
        full=infer(model,width,qs,current,(value,),8)[value]
        flipped=infer(model,width,qs,current,(value,),8,True)[value]
        pos=full if chosen['strength'] else current
        np.savez_compressed(OUT/f'{tag}.npz',pred=pos,active=full,reversed_order=flipped,truth=data['xy'][e].numpy(),epochs=data['t'][e])
        stats={k:report(p,data['xy'][e].numpy()) for k,p in [('selected',pos),('active',full),('reversed_order',flipped)]}
        stats.update(sweep_pairs=len(training['t']),moving_pairs=model[-1],evaluated=len(e),paired_queries=len(windows.keys() & set(data['t'][e])))
        (OUT/f'{tag}.json').write_text(json.dumps(stats,indent=2)+'\n')
        print(tag,chosen['strength'],stats['selected']['p50'],stats['active']['p50'],flush=True)


if __name__=='__main__':main()
