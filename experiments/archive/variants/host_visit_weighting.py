"""Balance independent returns within a survey cell in continued pairwise training and voting."""
import json
from collections import Counter,defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from host_ordinal import SEEDS,Compare,inputs,refs,report,invert
from host_sim_metric import FIELD,prepared
from host_sweep_displacement import prior_for

OUT=FIELD/'host-visit-weighting'


def visit_mass(xy,t):
    # Elapsed time or a file restart alone cannot create a new visit. Require
    # a measured intermediate training point >2 m from both endpoints.
    cells=np.floor(xy/2).astype(int)
    ids=np.empty(len(t),int);previous={};parts=defaultdict(list)
    for j,point in enumerate(cells):
        cell=tuple(point)
        prior=previous.get(cell)
        if prior is None:
            ids[j]=j
        else:
            intermediate=xy[prior+1:j]
            departed=(np.linalg.norm(intermediate-xy[j],axis=1)>2)&(np.linalg.norm(intermediate-xy[prior],axis=1)>2)
            ids[j]=j if t[j]-t[prior]>=2e6 and departed.any() else ids[prior]
        previous[cell]=j;parts[cell].append(ids[j])
    distinct={c:len(set(v)) for c,v in parts.items()}
    visits=Counter(ids)
    w=np.array([1./(len(parts)*distinct[tuple(c)]*visits[i]) for c,i in zip(cells,ids)])
    np.testing.assert_allclose(w.sum(),1)
    for c,v in parts.items():
        np.testing.assert_allclose([w[ids==visit].sum() for visit in set(v)],1/(len(parts)*distinct[c]))
    return ids,w,dict(training=len(t),cells=len(parts),visits=len(visits),cells_with_returns=sum(n>1 for n in distinct.values()))


def train(d,tr,x,tag):
    xy=d['xy'][tr];t=d['t'][tr]
    _,w,stats=visit_mass(xy.numpy(),t);ordinary,pairs,close=refs(xy.numpy(),t)
    stats['reference_total_variation']=float(.5*np.abs(ordinary-w).sum())
    (OUT/f'{tag}-training.json').write_text(json.dumps(stats,indent=2)+'\n')
    original=[];fitted=[]
    def weights(index):
        # Existing sampler is uniform within each eligible reference set. Adjust only the
        # within-cell bias from dwell duration by the new:old ratio.
        q=w[index]/ordinary[index]
        return q/q.sum() if len(q) else q
    bank=[[(p,weights(p)) for p in options] for options in (pairs,close)]
    for seed in SEEDS:
        net=Compare(x.shape[-1]);net.load_state_dict(torch.load(FIELD/'host-ordinal'/f'{tag}-{seed}-200.pt',weights_only=True))
        torch.manual_seed(seed+3);rng=np.random.default_rng(seed+3)
        opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.01)
        for step in range(110):
            a=rng.choice(len(tr),160,p=w)
            b=[]
            for j,i in enumerate(a):
                ref,proba=bank[int(j%2==0 and len(close[i])>0)][i]
                b.append(rng.choice(ref,p=proba))
            rf=torch.cat([x[tr[a]],x[tr[b]]]);emb=net.single(rf+.035*torch.randn_like(rf))
            sign,offset,sigma=net.compare(*emb.chunk(2))
            delta=xy[a]-xy[b]
            loss=F.binary_cross_entropy_with_logits(sign,(delta/.6).sigmoid())
            loss+=.36*(sigma.log()+torch.log1p(.5*((delta-offset)/sigma)**2)).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        torch.save(net.state_dict(),OUT/f'{tag}-{seed}.pt')
        fitted.append(net.eval());old=Compare(x.shape[-1]);old.load_state_dict(torch.load(FIELD/'host-motion-experts'/f'{tag}-{seed}-all.pt',weights_only=True));original.append(old.eval())
    def predict(q):
        read=lambda models,wt:np.mean([invert(net,x,tr,q,xy.numpy(),wt) for net in models],0)
        ref=read(original,ordinary)
        return dict(votes=read(original,w)-ref,training_and_votes=read(fitted,w)-ref)
    return predict


def setup(tag):
    d=prepared(chrono=tag=='chronology')
    tr=np.flatnonzero((d['role']=='train')&~d['pseudo'])
    v,e=[np.flatnonzero(d['role']==r) for r in ('validation','test')]
    assert abs(d['t'][tr,None]-d['t'][np.r_[v,e]]).min()>=1e6 and (np.diff(d['t'][tr])>0).all()
    return d,v,e,train(d,tr,inputs(d,tr),tag)


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1)
    d,v,e,change=setup('spatial')
    vp=prior_for('spatial',d,v)
    trials=[]
    for mode,delta in change(v).items():
        for g in (0.,.25,.75):
            trials.append(dict(mode=mode,gain=g,val=report(vp+g*delta,d['xy'][v].numpy())))
    c=min(trials,key=lambda r:r['val']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(selected=c,choices=trials),indent=2)+'\n')
    print(c['mode'],c['gain'],flush=True)
    if not c['gain']:return
    for tag in ('spatial','chronology'):
        if tag=='chronology':d,v,e,change=setup(tag)
        pred=prior_for(tag,d,e)+c['gain']*change(e)[c['mode']]
        y=d['xy'][e].numpy();assert len(pred)==(38 if tag=='spatial' else 59) and np.isfinite(pred).all()
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][e],pred=pred,truth=y)
        print(tag,report(pred,y)['p50'],flush=True)

if __name__=='__main__':
    main()
