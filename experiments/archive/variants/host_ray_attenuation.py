"""Fit common spatial shadowing along anchor-to-rover rays and invert the RF likelihood."""
import json
import numpy as np
from scipy.linalg import solve
from scipy.special import erf
from scipy.spatial.distance import cdist
from host_sim_metric import FIELD,prepared
from host_ordinal import report

OUT=FIELD/'host-ray-attenuation'


def observation(d):
    rf=d['windows'].numpy()
    valid=rf[...,-1]>0
    level=np.where(valid,10*rf[...,0]-60,np.nan)
    ch=np.rint(5*rf[...,1]+6).astype(int)
    full=np.nanmedian(level,axis=1)
    out=[]
    # Coarse hop-band medians dilute isolated fades; retain common power.
    for lo,hi in ((1,4),(5,7),(8,11)):
        with np.errstate(invalid='ignore'):
            values=np.nanmedian(np.where((ch>=lo)&(ch<=hi),level,np.nan),axis=1)
        out.append(np.where(np.isfinite(values),values,full))
    return np.stack(out,axis=-1)


def basis(xy,anchors,knots,width):
    diff=xy[:,None]-anchors
    dist=np.maximum(np.linalg.norm(diff,axis=2),1.e-6)
    design=np.stack((np.ones_like(dist),np.log10(np.sqrt(dist**2+1.2**2))),axis=2)
    # Exact integrated Gaussian basis along the finite line segment.
    offset=knots[None,:,:]-anchors[:,None,:]
    projected=np.einsum('nak,ajk->naj',diff/dist[...,None],offset)
    perp2=np.maximum((offset**2).sum(2)[None]-projected**2,0)
    s2=np.sqrt(2)*width
    path=width*np.sqrt(np.pi/2)*np.exp(-perp2/(2*width**2))*(erf((dist[...,None]-projected)/s2)+erf(projected/s2))
    return design,path


def fit(xy,site,rf,spacing,strength):
    axes=[np.arange(v.min()-2,v.max()+2+spacing,spacing) for v in np.concatenate((xy,site)).T]
    knots=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,2)
    design,path=basis(xy,site,knots,.65*spacing)
    n,a,c=rf.shape
    # Each antenna/band has its own power intercept and slope. A single shadowing
    # field spans all twelve link/band measurements, unlike an endpoint fingerprint.
    blocks=np.zeros((n,a,c,2*a*c))
    shared=np.broadcast_to(path[:,:,None],(n,a,c,len(knots)))
    for i in range(a):
        for j in range(c): blocks[:,i,j,2*(i*c+j):2*(i*c+j)+2]=design[:,i]
    features=np.concatenate((blocks,shared),axis=-1).reshape(n*a*c,-1)
    _,inv,cnt=np.unique(np.floor(xy/2),axis=0,return_inverse=True,return_counts=True)
    weights=np.repeat(cnt[inv]**-.65,a*c); labels=rf.ravel()
    reg=np.r_[np.tile([.15,2.],a*c),np.full(len(knots),strength)]
    target=np.r_[np.tile([-43.,-21.],a*c),np.zeros(len(knots))]
    wt=weights.copy()
    for _ in range(5):
        coeff=solve(features.T@(wt[:,None]*features)+np.diag(reg),features.T@(wt*labels)+reg*target,assume_a='pos')
        residual=features@coeff-labels
        wt=weights*np.minimum(1,4/np.maximum(abs(residual),1.e-8))
    sd=np.maximum(1.5,np.median(abs(residual.reshape(n,a,c)),axis=0)*1.483)
    return coeff[:2*a*c].reshape(a,c,2),coeff[2*a*c:],knots,sd


def forward(pos,site,spacing,model):
    levels,atten,knots,sd=model
    d,ray=basis(pos,site,knots,.65*spacing)
    return np.einsum('naj,acj->nac',d,levels)+(ray@atten)[:,:,None]


def predict(xy,site,rf,model,spacing,prior,variants):
    bounds=np.concatenate([xy,site])
    axes=[np.arange(a.min()-10,a.max()+10,.3) for a in bounds.T]
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,2)
    means=forward(grid,site,spacing,model)
    pred={gain:[] for gain in variants}
    for obs,coarse in zip(rf,prior):
        diff=obs[None]-means
        # Approximate marginalization over current receiver power reference.
        bias=np.clip(np.median(diff,axis=(1,2)), -4,4)*.45
        residual=(diff-bias[:,None,None])/model[-1][None]
        scores=np.log1p(.5*residual**2).mean(axis=(1,2))
        delta=(grid-coarse[None])**2
        coarse_cost=delta.sum(1)/(2*2**2)
        for gain in variants:
            if gain==0:
                pred[gain].append(coarse)
            else:
                ll=-gain*scores-coarse_cost
                p=np.exp(ll-ll.max())
                pred[gain].append(p@grid/p.sum())
    return {g:np.array(p) for g,p in pred.items()}


def main():
    OUT.mkdir(exist_ok=True)
    for name in ('spatial','chronology'):
        d=prepared(chrono=name=='chronology'); xy=d['xy'].numpy()
        tr=np.flatnonzero((d['role']=='train')&~d['pseudo'])
        v,e=[np.flatnonzero(d['role']==r) for r in ('validation','test')]
        # The preceding experiment's validation-chosen setting is already locked.
        from host_link_erasures import prepare as er_aggregate,train_support as er_fit,predict as er_predict
        with np.load(FIELD/'host-motion-experts'/f'{name}.npz') as f: base=dict(f)
        er_cfg=json.loads((FIELD/'host-link-erasures/selection.json').read_text())['selected']
        n,k,l=er_aggregate(d); sy,w,prob,_=er_fit(d,tr,n,k,l)
        q=np.r_[v,e] if name=='spatial' else e
        old=np.concatenate((base['val_pred'],base['pred'])) if name=='spatial' else base['pred']
        prior=er_predict(sy,w,prob,tr,q,n,k,old,er_cfg['width'])[er_cfg['gain']]
        with np.load(FIELD/'host-link-erasures'/f'{name}.npz') as lock:
            np.testing.assert_array_equal(d['t'][e],lock['epochs'])
            np.testing.assert_allclose(prior[-len(e):],lock['pred'],atol=1e-7,rtol=0)
        site=d['site'][tr[0]].numpy(); rf=observation(d)
        widths=(3.,6.) if name=='spatial' else (recipe['knot_spacing'],)
        settings=(7.,75.) if name=='spatial' else (recipe['ridge'],)
        gains=(0.,1.,3.,6.) if name=='spatial' else (recipe['strength'],)
        fits={}; scores={}
        for width in widths:
            for regular in settings:
                m=fit(xy[tr],site,rf[tr],width,regular)
                fits[width,regular]=m
                guesses=predict(xy[tr],site,rf[q],m,width,prior,gains)
                for g,p in guesses.items():scores[width,regular,g]=p
        if name=='spatial':
            opts=[dict(knot_spacing=k[0],ridge=k[1],strength=k[2],metrics=report(p[:len(v)],xy[v])) for k,p in scores.items()]
            recipe=min(opts,key=lambda x:x['metrics']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=recipe,choices=opts),indent=2)+'\n')
        width,reg,gain=recipe['knot_spacing'],recipe['ridge'],recipe['strength']
        pred=scores[width,reg,gain][-len(e):]
        m=fits[width,reg]
        np.savez_compressed(OUT/f'{name}.npz',epochs=d['t'][e],truth=xy[e],pred=pred,intercept_slope=m[0],shadow=m[1],knots=m[2],noise=m[3])
        metrics=report(pred,xy[e]);(OUT/f'{name}.json').write_text(json.dumps(metrics,indent=2)+'\n')
        print(name,recipe,metrics,flush=True)

if __name__=='__main__':main()
