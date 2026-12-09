"""Estimate an optimistic local spatial resolution using train-only empirical RF gradients.
This linear Gaussian sensitivity diagnostic is neither a hard accuracy floor nor test performance.
"""
import json
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from host_ordinal import inputs
from host_sim_metric import FIELD,prepared
from host_ord_balance import folds
from host_ray_attenuation import observation

OUT=FIELD/'host-local-radio-information'


def calc(pos,features,stamps,query,raw):
    dist=cdist(query,pos); floor,inv,cnt=np.unique(np.floor(pos/2),axis=0,return_inverse=True,return_counts=True)
    visit_weights=1/cnt[inv]
    # Anchor-conditioned absolute RSSI vs a multivariate calibrated RF model. Standardize
    # only on training coordinates and cap the number of latent channels.
    center=np.median(features,axis=0);s=np.quantile(features,[.1,.9],axis=0)
    scale=np.maximum((s[1]-s[0])/2.56,.05)
    z=np.clip((features-center)/scale,-6,6);zt=np.clip((raw-center)/scale,-6,6)
    _,sv,v=np.linalg.svd((z-z.mean(0))*np.sqrt(visit_weights[:,None]),full_matrices=False)
    basis=v[:min(8,z.shape[1])].T
    z=z@basis; zt=zt@basis
    model_mean=[]; model_error=[]; jacobians=[];sigma=[]; leverage=[]
    for p,row in zip(query,dist):
        w=np.exp(-.5*(row/3.)**2)*visit_weights;w=w/w.sum()
        delta=pos-p
        b=np.c_[np.ones(len(pos)),delta]
        penalty=np.diag([1.e-8,.08,.08])
        est=solve(b.T@(b*w[:,None])+penalty,b.T@(w[:,None]*z),assume_a='pos')
        res=z-b@est
        var=res.T@(w[:,None]*res)
        var=.65*var+.35*np.diag(np.diag(var))+.06*np.eye(var.shape[0])
        info=est[1:]@solve(var,est[1:].T,assume_a='pos')
        eig=np.linalg.eigvalsh(info)
        # Eigenvalues below this threshold produce finite diagnostic values for plotting.
        # Raw eigenvalues retained to expose weakly determined cases.
        cr=1/np.maximum(eig,.0001)
        model_mean.append(est[0]);sigma.append(np.sqrt(cr.sum()))
        jacobians.append(eig);leverage.append(1/(w@w))
    mu=np.stack(model_mean);model_error=np.linalg.norm(zt-mu,axis=1)/np.sqrt(zt.shape[1])
    baseline=np.linalg.norm(zt-np.average(z,axis=0,weights=visit_weights),axis=1)/np.sqrt(zt.shape[1])
    return np.asarray(sigma),np.stack(jacobians),np.asarray(leverage),model_error,baseline


def main():
    OUT.mkdir(exist_ok=True);d=prepared(chrono=False)
    all_results={}
    for name in ('rssi','rssi_hops','embedding'):
        rows=[]
        for j,sub in folds(d):
            tr=np.flatnonzero((sub['role']=='train') & ~sub['pseudo']);q=np.flatnonzero(sub['role']=='test')
            pos=sub['xy'][tr].numpy();y=sub['xy'][q].numpy()
            if name=='embedding':obs=inputs(sub,tr).numpy()
            elif name=='rssi':obs=np.median(observation(sub),axis=-1)
            else:obs=observation(sub).reshape(len(sub['role']),12)
            sc,eig,lev,res,control=calc(pos,obs[tr],sub['t'][tr],y,obs[q])
            rows.append((sub['t'][q],sc,eig,lev,res,control))
        t,sc,eig,lev,err,base=(np.concatenate(v) for v in zip(*rows))
        assert len(np.unique(t))==len(t)==278
        all_results[name]=dict(held_training_fixes=len(t),median_local_horizontal_scale_m=float(np.median(sc)),
            local_scale_p10_p90_m=np.quantile(sc,[.10,.90]).tolist(),
            median_weak_to_strong_eigenvalue_ratio=float(np.median(eig[:,0]/np.maximum(eig[:,1],.00001))),
            normalised_held_radio_rmse=float(np.sqrt(np.mean(err**2))),
            normalised_constant_baseline_rmse=float(np.sqrt(np.mean(base**2))),
            median_local_effective_training_fixes=float(np.median(lev)))
        np.savez_compressed(OUT/f'{name}.npz',training_oof_epochs=t,rms_scale=sc,information_eigenvalues=eig,effective_support=lev,held_radio_error=err,constant_error=base)
    (OUT/'results.json').write_text(json.dumps(all_results,indent=2)+'\n')
    print(all_results,flush=True)

if __name__=='__main__':main()
