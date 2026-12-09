"""Use dependence between beacon dropouts conditional on the observed marginal loss rates."""
from itertools import combinations
import json
from replay_inputs import hop_channel

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import gammaln, logsumexp
from host_ordinal import report
from host_sim_metric import FIELD, prepared
from host_sweep_displacement import prior_for

OUT=FIELD/'host-conditional-fades'


def tables(d, kind):
    """A fixed-margins binary contingency table for each link pair and frequency band."""
    got=d['windows'].numpy()[...,-1]>0
    channel=hop_channel(d['t'][:,None]//25_000+np.arange(-39,1))
    tables=[]
    for band in ((1,4),(5,7),(8,11)):
        use=(channel>=band[0])&(channel<=band[1])
        if kind=='concurrent':
            for a,b in combinations(range(4),2):
                # A third link confirms that this frame was observed even if both targets were lost.
                live=got[...,sorted({0,1,2,3}-{a,b})].any(-1) & use
                x,y=~got[...,a],~got[...,b]
                tables.append(np.stack([live.sum(1),(x&live).sum(1),(y&live).sum(1),(x&y&live).sum(1)],1))
        else:
            for a in range(4):
                live=got[...,sorted({0,1,2,3}-{a})].any(-1)&use
                # Pair the final two complete sweeps at recurring channels, disjoint pairs only.
                l0,l1=live[:,-22:-11],live[:,-11:]
                x,y=~got[:,-22:-11,a],~got[:,-11:,a]
                ok=l0&l1
                tables.append(np.stack([ok.sum(1),(x&ok).sum(1),(y&ok).sum(1),(x&y&ok).sum(1)],1))
    return np.stack(tables,axis=1)


def margins(arr):
    n,a,b,k=arr.transpose(2,0,1).astype(float)
    mean=a*b/np.maximum(n,1)
    var=a*b*(n-a)*(n-b)/(np.maximum(n,1)**2*np.maximum(n-1,1))
    return k-mean,var


def fit(training,points):
    _,inv,freq=np.unique(np.floor(points/2),axis=0,return_inverse=True,return_counts=True)
    wt=freq[inv]**-.65
    resid,var=margins(training)
    return points,wt,resid,var


def odds(pack,grid):
    points,wt,r,v=pack
    kern=np.exp(-cdist(grid,points,'sqeuclidean')/(2*3.5**2))*wt
    # Score and information of Fisher's noncentral hypergeometric model at log odds zero.
    # At low local effective counts, shrink to a shared training-only dropout interaction.
    global_odds=np.clip((wt@r)/(wt@v+2),-1.5,1.5)
    return np.clip((kern@r+3*global_odds)/(kern@v+3),-2.5,2.5),global_odds


def logchoose(n,k):
    return gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)


def conditional_logp(row,theta):
    # Exact normalizer over permissible overlaps. Each column can have different margins.
    out=np.zeros(theta.shape[:-1])
    for j,(n,a,b,k) in enumerate(row):
        lo=max(0,a+b-n); hi=min(a,b)
        if lo==hi:
            continue
        ks=np.arange(lo,hi+1)
        base=logchoose(a,ks)+logchoose(n-a,b-ks)
        h=theta[...,j,None]
        out+=h[...,0]*k+base[k-lo]-logsumexp(base+ks*h,axis=-1)
    return out


def test_tables():
    import itertools
    row=[(8,3,4,2)]
    for h in (-2.,0.,2.):
        values=np.array([np.exp(conditional_logp([(8,3,4,k)],np.array([h]))) for k in range(4)])
        np.testing.assert_allclose(values.sum(),1.,atol=1e-12)
    a,b=np.array([[0,0,1,1,1,0,0,0]],bool),np.array([[1,0,1,1,0,1,0,0]],bool)
    cov=np.array([(a & b[:,order]).sum() for order in itertools.permutations(range(8))])
    r,v=margins(np.array([[row[0]]]))
    np.testing.assert_allclose([2-r.item(),v.item()],[np.mean(cov),np.var(cov)])


def inner_check(tables,xy,t):
    # Compare spatially varying odds at the known training location against a global odds model.
    cells,inv=np.unique(np.floor(xy/4),axis=0,return_inverse=True)
    group=np.random.default_rng(911).permutation(len(cells))[inv]%5
    delta=np.zeros(len(t))
    for k in range(5):
        q=np.flatnonzero(group==k)
        s=np.flatnonzero((group!=k)&(np.min(abs(t[:,None]-t[q]),axis=1)>=1e6))
        assert set(inv[q]).isdisjoint(inv[s])
        local,global_odds=odds(fit(tables[s],xy[s]),xy[q])
        delta[q]=[conditional_logp(tables[i],o)-conditional_logp(tables[i],global_odds) for i,o in zip(q,local)]
    per_cell=np.bincount(inv,weights=delta)/np.bincount(inv)
    return dict(mean_delta_nats=float(delta.mean()),cell_mean_delta_nats=float(per_cell.mean()),
                positive_cells=int((per_cell>0).sum()),n_cells=len(cells),
                moveable_tables=int((margins(tables)[1]>0).sum()))


def infer(pack,rows,priors,gains):
    pos=pack[0]
    x,y=[np.arange(v.min()-9,v.max()+9,.35) for v in pos.T]
    grid=np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    local,_=odds(pack,grid)
    estimates={g:[] for g in gains}
    for row,center in zip(rows,priors):
        ll=conditional_logp(row,local)
        for gain in gains:
            if gain:
                lp=-((grid-center)**2).sum(1)/(2*2.**2)+gain*ll
                w=np.exp(lp-lp.max());pred=w@grid/w.sum()
            else:pred=center
            estimates[gain].append(pred)
    return {g:np.asarray(p) for g,p in estimates.items()}


def main():
    test_tables()
    OUT.mkdir(exist_ok=True)
    candidates=[]
    d=prepared()
    tr=np.flatnonzero((d['role']=='train') & ~d['pseudo'])
    va=np.flatnonzero(d['role']=='validation')
    y=d['xy'].numpy();prior=prior_for('spatial',d,va)
    audits={}
    for kind in ('concurrent','recurring'):
        arr=tables(d,kind)
        audits[kind]=inner_check(arr[tr],y[tr],d['t'][tr])
        if audits[kind]['cell_mean_delta_nats']<=0:
            continue
        for gain,p in infer(fit(arr[tr],y[tr]),arr[va],prior,(0.,.25,1.)).items():
            candidates.append(dict(kind=kind,gain=gain,metric=report(p,y[va])))
    pick=min(candidates,key=lambda c:c['metric']['median_tail_score']) if candidates else None
    (OUT/'selection.json').write_text(json.dumps(dict(train_only=audits,selected=pick,validation=candidates),indent=2)+'\n')
    print(audits,pick and (pick['kind'],pick['gain']),flush=True)
    if pick is None or pick['gain']==0:
        return
    for tag in ('spatial','chronology'):
        if tag=='chronology': d=prepared(chrono=True)
        tr=np.flatnonzero((d['role']=='train') & ~d['pseudo']);q=np.flatnonzero(d['role']=='test')
        assert np.min(abs(d['t'][tr,None]-d['t'][q]))>=1e6
        arr=tables(d,pick['kind']);y=d['xy'].numpy();prior=prior_for(tag,d,q)
        p=infer(fit(arr[tr],y[tr]),arr[q],prior,(pick['gain'],))[pick['gain']]
        scores=report(p,y[q]);np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][q],truth=y[q],pred=p)
        (OUT/f'{tag}.json').write_text(json.dumps(scores,indent=2)+'\n')
        print(tag,scores['p50'],flush=True)

if __name__=='__main__':
    main()
