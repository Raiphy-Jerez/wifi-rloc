"""Invert a multivariate RF Gaussian process with correlated predictive residuals."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from combined_history import ROOT, evaluate

OUT=ROOT/"host-gp-inverse"


def basis(data):
    # Four anchor-specific median, interquantile, and trend summary groups from one second of causal RF.
    masks=~data["train_aug"]
    x=data["train_x"][masks].reshape(-1,4,3,27)
    columns=[0,1,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26]
    def vec(a):
        a=a.reshape(-1,4,3,27)
        return a[:,:,:2,columns].reshape(len(a),-1)
    x=vec(x)
    center=np.median(x,axis=0)
    q=np.percentile(x,[10,90],axis=0)
    scale=np.maximum((q[1]-q[0])/2.563,.04)
    xx=np.clip((x-center)/scale,-6,6)
    mean=xx.mean(0)
    _,_,U=np.linalg.svd(xx-mean,full_matrices=False)
    def project(t):
        return (np.clip((vec(t)-center)/scale,-6,6)-mean)@U[:16].T
    z=(xx-mean)@U[:16].T
    normal=np.maximum(z.std(0),.01)
    return z/normal,project(data["validation_x"])/normal,project(data["test_x"])/normal


def process(xy,rf,grid,width,noise):
    D=cdist(xy,xy,"sqeuclidean")
    kernel=np.exp(-D/(2*width**2))
    factor=cho_factor(kernel+noise*np.eye(len(xy)),lower=True)
    alpha=cho_solve(factor,rf)
    diag=np.diag(cho_solve(factor,np.eye(len(xy))))
    # Analytical leave-one-observation-out residuals avoid fitting the covariance on smoothed-in-sample errors.
    # Only the real 1 Hz training fixes appear in the Gram matrix.
    residual=alpha/diag[:,None]
    cov=np.cov(residual.T)
    cov=.8*cov+.2*np.diag(np.diag(cov))+.005*np.eye(cov.shape[0])
    cross=np.exp(-cdist(xy,grid,"sqeuclidean")/(2*width**2))
    mean=cross.T@alpha
    scaled=solve_triangular(factor[0],cross,lower=True)
    var=np.maximum(1-(scaled**2).sum(0),0)
    return mean,var,cov


def likelihood(y,mu,var,cov,n):
    mu=mu[:,:n]; y=y[:,:n]
    eig,rot=np.linalg.eigh(cov[:n,:n])
    # Independent residual observation noise plus distance-dependent GP epistemic covariance.
    scale=np.maximum(eig[None,:]+var[:,None],.01)
    error=(y@rot)[:,None]-(mu@rot)[None,:]
    d2=(error**2/scale[None]).sum(-1)
    # Student likelihood allows rare correlated fading residuals; include normalization for variance.
    return -.5*np.log(scale).sum(-1)[None,:]-(5+n)/2*np.log1p(d2/5)


def information(probs,grid,xy):
    idx=cdist(xy,grid).argmin(1)
    density=probs[np.arange(len(xy)),idx]
    mass=(probs*(probs>=density[:,None])).sum(1)
    return dict(coverage_68=float(np.mean(mass<=.68)),coverage_90=float(np.mean(mass<=.90)),
                nominal_90_area_m2=float(np.mean([np.searchsorted(np.cumsum(np.sort(p)[::-1]),.9)+1 for p in probs]))*.25)


def posterior(logit,grid,base,prior_sd,strength):
    score=logit*strength
    if prior_sd is not None:
        score=score-cdist(base,grid,"sqeuclidean")/(2*prior_sd**2)
    p=np.exp(score-logsumexp(score,axis=1,keepdims=True))
    return p@grid,p


def run(chronology):
    split="chronology" if chronology else "spatial"
    with np.load(ROOT/"host-forest"/(split+"-cache.npz")) as f:data=dict(f)
    with np.load(ROOT/"host-domain"/(("chrono" if chronology else "spatial")+"-predictions.npz")) as f:base=dict(f)
    np.testing.assert_array_equal(base["epochs"],data["test_epochs"])
    if not chronology:np.testing.assert_array_equal(base["val_epochs"],data["validation_epochs"])
    xy=data["train_xy"][~data["train_aug"]]
    train,val,test=basis(data)
    axis=[np.arange(np.floor(v.min())-6,np.ceil(v.max())+6.1,.5) for v in xy.T]
    grid=np.stack(np.meshgrid(*axis),axis=-1).reshape(-1,2)
    best=None; pure=None
    if not chronology:
        for width in (1.8,3.7,6.0):
            for noise in (.2,1.):
                mu,var,cov=process(xy,train,grid,width,noise)
                for dim in (6,12,16):
                    logit=likelihood(val,mu,var,cov,dim)
                    for sd in (None,1.,2.5,5.):
                        for st in (.25,.65,1.):
                            pred,prob=posterior(logit,grid,base["val_pred"],sd,st)
                            met=evaluate(pred,data["validation_xy"])
                            cfg=dict(width=width,noise=noise,dim=dim,prior_sd=sd,strength=st)
                            row=(met["selection_score"],cfg,met,pred)
                            if best is None or row[0]<best[0]:best=row
                            if sd is None and (pure is None or row[0]<pure[0]):pure=row
        raw=evaluate(base["val_pred"],data["validation_xy"])
        if raw["selection_score"]<=best[0]:
            best=(raw["selection_score"],{"baseline_only":True},raw,base["val_pred"])
        selection=dict(choice=best[1],validation=best[2],standalone=pure[1],standalone_validation=pure[2],baseline_validation=raw)
        valpred=best[3]
        (OUT/"selection.json").write_text(json.dumps(selection,indent=2))
    else:
        selection=json.loads((OUT/"selection.json").read_text())
        valpred=np.empty((0,2))
    outputs={}
    cubes={}
    for name in ("choice","standalone"):
        cfg=selection[name]
        if cfg.get("baseline_only"):
            outputs[name]=base["pred"]
            continue
        mu,var,cov=process(xy,train,grid,cfg["width"],cfg["noise"])
        logit=likelihood(test,mu,var,cov,cfg["dim"])
        pred,probs=posterior(logit,grid,base["pred"],cfg["prior_sd"],cfg["strength"])
        outputs[name]=pred
        # Calibrate credible-set coverage on validation only through a scalar posterior temperature.
        # The spatial temperature is frozen for the chronological check.
        if not chronology:
            val_log=likelihood(val,mu,var,cov,cfg["dim"])
            _,vp=posterior(val_log,grid,base["val_pred"],cfg["prior_sd"],cfg["strength"])
            candidates=[]
            for T in (.5,.75,1.,1.5,2.,3.,5.):
                vv=vp**(1/T);vv/=vv.sum(1,keepdims=True)
                info=information(vv,grid,data["validation_xy"])
                score=abs(info["coverage_90"]-.9)+abs(info["coverage_68"]-.68)
                candidates.append((score,T,info))
            _,temp,vinfo=min(candidates,key=lambda p:p[0])
            (OUT/(name+"-calibration.json")).write_text(json.dumps(dict(temperature=temp,validation=vinfo),indent=2))
        else:
            temp=json.loads((OUT/(name+"-calibration.json")).read_text())["temperature"]
        calibrated=probs**(1/temp);calibrated/=calibrated.sum(1,keepdims=True)
        cubes[name]=information(calibrated,grid,data["test_xy"])
    stats=dict(choice=evaluate(outputs["choice"],data["test_xy"]),standalone=evaluate(outputs["standalone"],data["test_xy"]),
               baseline=evaluate(base["pred"],data["test_xy"]),uncertainty=cubes,train_fixes=len(xy))
    (OUT/(split+"-results.json")).write_text(json.dumps(stats,indent=2))
    np.savez_compressed(OUT/(split+"-predictions.npz"),epochs=data["test_epochs"],pred=outputs["choice"],
                        truth=data["test_xy"],standalone=outputs["standalone"],val_pred=valpred,
                        val_epochs=data["validation_epochs"] if not chronology else np.empty(0))
    print(split,stats,flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    run(False)
    run(True)
