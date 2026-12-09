"""Test a causal Kalman filter with position bias and measured cross-covariance of RF motion and position errors."""
import json
import numpy as np
import torch
from scipy.linalg import block_diag
from host_learned_dynamics import controls,sequences,fold
from host_sweep_displacement import prior_for
from host_sim_metric import FIELD
from host_ordinal import report

OUT=FIELD/'host-correlated-fix-filter'
I=np.eye(2)
H=np.block([[I,np.zeros((2,2)),I],[np.zeros((2,2)),I,np.zeros((2,2))]])


def stable(a,floor):
    ev,vec=np.linalg.eigh(.5*(a+a.T))
    return (vec*np.maximum(ev,floor))@vec.T


def setup(tag):
    d=controls(tag=='chronology')
    v,e=[np.flatnonzero(d['role']==s) for s in ('validation','test')]
    if tag=='spatial':
        for q in (v,e):
            d['obs'][q]=prior_for(tag,{'t':d['epochs']},q)
    else:d['obs'][e]=prior_for(tag,{'t':d['epochs']},e)
    return d,v,e


def calibration(d):
    tr=np.flatnonzero(d['role']=='train')
    # Cross-fitted position and RF-velocity predictions, with their targets supplied only
    # for training rows. Only differences from the same cross-fit model enter serial scatter.
    xy=d['y'][tr]; epos=d['obs'][tr]-xy;evel=d['motion'][tr]-d['velocity'][tr]
    es=np.column_stack((epos,evel))
    _,inv,n=np.unique(np.floor(xy/2),axis=0,return_inverse=True,return_counts=True)
    w=n[inv]**-.6;w/=w.sum()
    center=w@es
    def covariance(values,sw):
        mu=sw@values
        return (values-mu).T@(sw[:,None]*(values-mu))
    z=es-center
    full=covariance(z,w)
    i=np.arange(len(xy)-1)
    same=d['runs'][tr[i]]==d['runs'][tr[i+1]]
    same &= (d['epochs'][tr[i+1]]-d['epochs'][tr[i]]==1e6)
    labels=np.array([fold('train',t) for t in d['epochs'][tr]])
    i=i[same&(labels[:-1]==labels[1:])]
    assert len(i)>20
    wp=1/np.sqrt(n[inv[i]]*n[inv[i+1]])
    wp/=wp.sum()
    increments=es[i+1]-es[i]
    fast=stable(.5*covariance(increments,wp),.015)
    fast=.8*fast+.2*np.diag(np.diag(fast))
    bias=stable(full[:2,:2]-fast[:2,:2],.10)
    bias=.7*bias+.3*np.eye(2)*np.trace(bias)/2
    disp=d['velocity'][tr[i+1]]-d['velocity'][tr[i]]
    acc=stable(covariance(disp,wp),.045)
    # Estimate a finite AR coefficient from lag-two versus lag-one position residual products.
    valid=set(i);j=np.array([a for a in i if a+1 in valid],dtype=int)
    assert len(j)>12
    wp=w[j]/w[j].sum()
    one=np.sum(wp*np.sum(z[j,:2]*z[j+1,:2],axis=1))
    two=np.sum(wp*np.sum(z[j,:2]*z[j+2,:2],axis=1))
    rho=float(np.clip(two/max(one,.01),.2,.94))
    return fast,bias,acc,rho,dict(training=len(tr),one_second_pairs=len(i),two_second_triples=len(j),
                  bias_persistence=rho,position_bias_sd=np.sqrt(np.diag(bias)).tolist(),
                  motion_position_fast_covariance=fast[:2,2:].tolist())


def estimate(d,role,param,correlated):
    fast,bias,acc,rho,_=param
    F=np.block([[I,I,np.zeros((2,2))],[np.zeros((2,2)),I,np.zeros((2,2))],[np.zeros((2,2)),np.zeros((2,2)),rho*I]])
    G=np.block([[.5*I],[I]])
    proc=block_diag(G@acc@G.T+np.eye(4)*.005, (1-rho**2)*bias)
    rv=fast.copy()
    if not correlated:
        rv[:2,2:]=0;rv[2:,:2]=0;rv[:2,:2]+=bias
        proc[4:,4:]=0;F[4:,4:]=0
    predictions=[];prior_depth=[]
    for seq in sequences(d,role):
        first=seq[0];z=np.r_[d['obs'][first],d['motion'][first]]
        state=np.r_[z,[0.,0.]]
        bc=bias if correlated else np.zeros((2,2))
        # At reset position is observed position minus unknown bias, inducing negative covariance.
        L=np.block([[I,np.zeros((2,2)),-I],[np.zeros((2,2)),I,np.zeros((2,2))],[np.zeros((2,2)),np.zeros((2,2)),I]])
        cov=L@block_diag(rv,bc)@L.T
        predictions.append(state[:2].copy());prior_depth.append(1)
        for step,i in enumerate(seq[1:],2):
            pred=F@state;cov=F@cov@F.T+proc
            obs=np.r_[d['obs'][i],d['motion'][i]]
            kal=np.linalg.solve(H@cov@H.T+rv,H@cov).T
            state=pred+kal@(obs-H@pred)
            residual=np.eye(6)-kal@H
            cov=residual@cov@residual.T+kal@rv@kal.T
            predictions.append(state[:2].copy());prior_depth.append(step)
    return np.array(predictions),np.array(prior_depth)


def main():
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    d,v,e=setup('spatial');par=calibration(d);choices=[]
    (OUT/'spatial-calibration.json').write_text(json.dumps(par[-1],indent=2)+'\n')
    for mode in (False,True):
        pred,depth=estimate(d,'validation',par,mode);base=d['obs'][v]
        assert np.allclose(pred[depth==1],base[depth==1])
        for g in (0.,.35,1.):
            choices.append(dict(correlated=mode,gain=g,val=report(base+g*(pred-base),d['y'][v])))
    c=min(choices,key=lambda d:d['val']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(selected=c,trials=choices),indent=2)+'\n')
    print(c['correlated'],c['gain'],flush=True)
    if not c['gain']:return
    for tag in ('spatial','chronology'):
        if tag=='chronology':
            d,v,e=setup(tag);par=calibration(d)
            (OUT/'chronology-calibration.json').write_text(json.dumps(par[-1],indent=2)+'\n')
        base=d['obs'][e];pred,depth=estimate(d,'test',par,c['correlated'])
        pred=base+c['gain']*(pred-base)
        assert len(pred)==(38 if tag=='spatial' else 59) and np.isfinite(pred).all()
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['epochs'][e],truth=d['y'][e],pred=pred,depth=depth)
        print(tag,report(pred,d['y'][e])['p50'],flush=True)

if __name__=='__main__':
    main()
