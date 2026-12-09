"""Diagnostic only: condition a frozen RF estimate on reference-derived horizontal ranges."""
import json
from itertools import combinations
import numpy as np
from combined_history import ROOT

OUT=ROOT/'host-range-information'
COLORS=('blue','green','red','yellow')
SUBSETS=[np.array(s) for n in (1,2,3,4) for s in combinations(range(4),n)]
SCALES=(.25,1.,3.)
DRAWS=32


def stats(e):
    e=np.asarray(e).ravel()
    return dict(rmse=float(np.sqrt(np.mean(e*e))),p50=float(np.median(e)),p95=float(np.quantile(e,.95)),
                p99=float(np.quantile(e,.99)),max=float(np.max(e)))


def exact(observed,anchor,prior):
    # One circle or two intersections retain a prior-dependent ambiguity. Choose
    # the nearest admissible XY to the independent frozen RF estimate.
    if len(anchor)==1:
        radial=prior-anchor[0]
        length=np.linalg.norm(radial,axis=-1,keepdims=True)
        unit=np.divide(radial,length,out=np.broadcast_to([1.,0.],radial.shape).copy(),where=length>1e-12)
        return anchor[0]+observed[:,0,None]*unit
    if len(anchor)==2:
        d=np.linalg.norm(anchor[1]-anchor[0]);u=(anchor[1]-anchor[0])/d
        h=(observed[:,0]**2-observed[:,1]**2+d*d)/(2*d)
        baseline=anchor[0]+h[:,None]*u
        side=np.sqrt(np.maximum(0.,observed[:,0]**2-h*h))[:,None]*np.array([-u[1],u[0]])
        ac,bc=baseline+side,baseline-side
        return np.where((np.linalg.norm(ac-prior,axis=1)<=np.linalg.norm(bc-prior,axis=1))[:,None],ac,bc)
    matrix=2*(anchor[1:]-anchor[0])
    rhs=observed[:,:1]**2-observed[:,1:]**2+np.sum(anchor[1:]**2,axis=1)-np.sum(anchor[0]**2)
    return np.linalg.lstsq(matrix,rhs.T,rcond=None)[0].T


def noisy(obs,sites,prior,noise,prior_sd):
    # Multi-start damped Gauss-Newton. Preserve mirror ambiguity using starts on
    # each side of the first anchor pair and compare the complete posterior.
    if len(sites)==1:
        d=prior-sites[0]
        r=np.linalg.norm(d,axis=1)
        u=np.divide(d,r[:,None],out=np.broadcast_to([1.,0.],d.shape).copy(),where=r[:,None]>1e-10)
        fitted=np.maximum(0.,(obs[:,0]/noise**2+r/prior_sd**2)/(1/noise**2+1/prior_sd**2))
        return sites[0]+u*fitted[:,None]
    d=np.linalg.norm(sites[1]-sites[0]);u=(sites[1]-sites[0])/d
    h=(obs[:,0]**2-obs[:,1]**2+d*d)/(2*d)
    baseline=sites[0]+h[:,None]*u
    side=np.sqrt(np.maximum(.01,obs[:,0]**2-h*h))[:,None]*np.array([-u[1],u[0]])
    candidates=np.stack((prior,baseline+side,baseline-side))
    def cost(points):
        dist=np.linalg.norm(points[:,:,None]-sites,axis=-1)
        return ((dist-obs[None])**2).sum(-1)/noise**2+((points-prior[None])**2).sum(-1)/prior_sd**2
    for _ in range(16):
        delta=candidates[:,:,None]-sites
        dist=np.linalg.norm(delta,axis=-1)
        jac=delta/np.maximum(dist[...,None],1e-8)
        hess=np.einsum('pnki,pnkj->pnij',jac,jac)/noise**2+np.eye(2)/prior_sd**2
        grad=np.einsum('pnki,pnk->pni',jac,dist-obs[None])/noise**2+(candidates-prior)/prior_sd**2
        step=np.linalg.solve(hess,grad[...,None])[...,0]
        previous=cost(candidates)
        for fraction in (1.,.5,.125):
            new=candidates-fraction*step
            loss=cost(new)
            use=loss<previous
            candidates=np.where(use[...,None],new,candidates)
            previous=np.minimum(previous,loss)
    winner=cost(candidates).argmin(0)
    return candidates[winner,np.arange(len(obs))]


def geometry(xy,sites):
    if len(sites)==1:return dict(rank=1,gdop="unbounded from one range")
    d=xy[:,None]-sites
    j=d/np.maximum(np.linalg.norm(d,axis=2,keepdims=True),1e-12)
    eig=np.linalg.eigvalsh(j.transpose(0,2,1)@j)
    finite=(eig>1e-10).all(1)
    g=np.sqrt((1/eig[finite]).sum(1))
    return dict(rank_deficient=int((~finite).sum()),local_gdop_median=float(np.median(g)),local_gdop_p95=float(np.percentile(g,95)))


def section(xy,est,anchors,prior_sd,seed):
    xy=xy.astype(float);est=est.astype(float)
    dist=np.linalg.norm(xy[:,None]-anchors,axis=-1)
    rng=np.random.default_rng(seed);z=rng.normal(size=(DRAWS,*dist.shape))
    result={}
    for count in (1,2,3,4):
        byset={};arrays={k:[] for k in (0.,*SCALES)}
        for s in [s for s in SUBSETS if len(s)==count]:
            name=' + '.join(COLORS[i] for i in s)
            sites=anchors[s];r=dist[:,s]
            solved=exact(r,sites,est)
            e=np.linalg.norm(solved-xy,axis=1)
            rec=dict(geometry=geometry(xy,sites),exact=stats(e))
            if count==2: rec['wrong_mirror_fixes']=int((e>.001).sum())
            arrays[0.].append(e)
            for sigma in SCALES:
                obs=np.maximum(0.,r[None]+sigma*z[:,:,s])
                base=np.tile(est,(DRAWS,1))
                predicted=noisy(obs.reshape(-1,count),sites,base,sigma,prior_sd)
                errors=np.linalg.norm(predicted-np.tile(xy,(DRAWS,1)),axis=1)
                rec[str(sigma)]=stats(errors)
                arrays[sigma].append(errors)
            byset[name]=rec
        result[count]=dict(all_combinations={str(k):stats(es) for k,es in arrays.items()},by_anchor=byset)
    return dict(count=len(xy),rf_baseline=stats(np.linalg.norm(est-xy,axis=1)),ranges=result)


def main():
    OUT.mkdir(exist_ok=True)
    anchors=np.array(json.loads((ROOT/"layout.json").read_text())["anchors"])[:,:2]
    with np.load(ROOT/"host-ordinal/spatial.npz") as v:
        errors=v['val_pred']-v['val_truth']
    # Isotropic Gaussian RF prior fitted on reserved validation only. The noise
    # standard deviations describe the explicitly injected observation process.
    prior_sd=float(np.sqrt(np.mean(errors**2)))
    results={}
    for name,seed in [('spatial',48271),('chronology',98452)]:
        with np.load(ROOT/"host-ordinal"/(name+".npz")) as p:
            results[name]=section(p['truth'],p['pred'],anchors,prior_sd,seed)
    (OUT/"oracle-diagnostic.json").write_text(json.dumps(dict(scope="oracle only: ranges computed from held-out truth",
        prior_sd_m=prior_sd,noise_sd_m=SCALES,monte_carlo_draws_per_fix_and_subset=DRAWS,results=results),indent=2))
    print("validation RF prior SD",prior_sd)
    for part,data in results.items():
        for count,group in data["ranges"].items():
            print(part,count,[(k,round(st["p50"],3),round(st["p95"],3)) for k,st in group["all_combinations"].items()])


if __name__=="__main__":
    main()
