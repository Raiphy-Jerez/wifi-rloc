"""Localize by reconstructing a causal RF fingerprint from nearby surveyed examples."""
import json

import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from host_ordinal import Compare, SEEDS, inputs, report
from host_sim_metric import FIELD, prepared
from host_sweep_displacement import prior_for

OUT = FIELD / 'host-local-reconstruction'


def representation(data, train, tag, checkpoints=None):
    features = inputs(data, train)
    blocks = []
    for seed in SEEDS:
        net = Compare(features.shape[1])
        path = checkpoints[seed] if checkpoints else FIELD/'host-motion-experts'/f'{tag}-{seed}-all.pt'
        net.load_state_dict(torch.load(path,weights_only=True))
        with torch.no_grad():
            blocks.append(net.single(features).numpy())
    # Include measured signal/CSI spread across frequencies. Channel numbers enter
    # through packet metadata rather than absolute time or a fixed sweep phase.
    win = data['windows'].numpy()
    channels = np.rint(6 + win[..., 1]*5).astype(int)
    summaries = []
    for lo,hi in ((1,4),(5,7),(8,11)):
        seen = (win[..., -1]>0) & (channels>=lo) & (channels<=hi)
        count = seen.sum(1)
        columns = win[..., [0,2,4,14,17]]
        means = (columns*seen[...,None]).sum(1) / np.maximum(count[...,None],1)
        summaries.append(np.where(count[...,None]>0,means,np.nan).reshape(len(win),-1))
    blocks.append(np.concatenate(summaries,axis=1))
    normalized = []
    for block,weight in zip(blocks,(.4,.4,.2)):
        lower,center,upper = np.nanquantile(block[train],[.1,.5,.9],axis=0)
        value = (np.where(np.isfinite(block),block,center)-center)/np.maximum((upper-lower)/2.56,.05)
        normalized.append(np.clip(value,-5,5)*np.sqrt(weight/block.shape[1]))
    return np.column_stack(normalized)


def reconstruct(ref, positions, queries, coarse, k, ridge):
    out, neighbor_mean, residuals, neg = [], [], [], []
    cells = np.floor(positions/2)
    for measurement, prior in zip(queries,coarse):
        distance = np.mean((ref-measurement)**2,axis=1)*ref.shape[1]
        # The radio estimate supplies a broad 6 m spatial prior on support choice.
        cost = distance + np.sum((positions-prior)**2,axis=1)/36.
        # Retain one representative per cell so long surveys cannot fill the dictionary.
        order = np.argsort(cost,kind='stable')
        _,first = np.unique(cells[order],axis=0,return_index=True)
        selected = order[np.sort(first)[:k]]
        diff = ref[selected]-measurement
        gram = diff@diff.T
        penalty = ridge*max(float(np.trace(gram)/len(gram)),1e-6)
        weights = solve(gram+penalty*np.eye(len(gram)),np.ones(len(gram)),assume_a='pos')
        weights /= weights.sum()
        np.testing.assert_allclose(weights.sum(),1,atol=1e-8)
        # Allow modest extrapolation and bound leverage in poorly observed directions.
        negative = -weights[weights<0].sum()
        uniform = np.ones(len(weights))/len(weights)
        if negative > .35:
            weights = uniform + .35/negative*(weights-uniform)
        out.append(weights@positions[selected])
        neighbor_mean.append(positions[selected].mean(0))
        residuals.append(np.linalg.norm(weights@diff))
        neg.append(float(-weights[weights<0].sum()))
    return np.stack(out),np.stack(neighbor_mean),np.array(residuals),np.array(neg)


def materialize(tag):
    d = prepared(chrono=tag=='chronology')
    tr = np.flatnonzero((d['role']=='train') & ~d['pseudo'])
    va,te = [np.flatnonzero(d['role']==r) for r in ('validation','test')]
    assert np.min(np.abs(d['t'][tr,None]-d['t'][np.r_[va,te]]))>=1e6
    x = representation(d,tr,tag)
    return d,tr,va,te,x


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    d,tr,val,test,x = materialize('spatial')
    y = d['xy'].numpy()
    vbase = prior_for('spatial',d,val)
    trials = []
    for k in (6,12):
        for ridge in (.1,1.):
            p,uniform,resid,neg = reconstruct(x[tr],y[tr],x[val],vbase,k,ridge)
            for strength in (0.,.25,.65,1.):
                stats = report(vbase+strength*(p-vbase),y[val])
                trials.append(dict(k=k,ridge=ridge,strength=strength,validation=stats,
                                   unweighted_cell_mean=report(uniform,y[val])['p50'],
                                   reconstruction_p50=float(np.median(resid)),
                                   negative_mass_p95=float(np.percentile(neg,95))))
    selected=min(trials,key=lambda a:a['validation']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(selected=selected,trials=trials),indent=2)+'\n')
    print('validation',selected,flush=True)
    if selected['strength']==0:
        return
    for tag in ('spatial','chronology'):
        if tag=='chronology':
            d,tr,_,test,x=materialize(tag)
            y=d['xy'].numpy()
        coarse=prior_for(tag,d,test)
        p,u,r,n=reconstruct(x[tr],y[tr],x[test],coarse,selected['k'],selected['ridge'])
        pred=coarse+selected['strength']*(p-coarse)
        assert np.isfinite(pred).all() and len(test)==(38 if tag=='spatial' else 59)
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][test],truth=y[test],pred=pred,
                            reconstructed=p,unweighted=u,prior=coarse,residual=r,negative_mass=n)
        scores={key:report(value,y[test]) for key,value in {'selected':pred,'prior':coarse,'standalone':p}.items()}
        (OUT/f'{tag}.json').write_text(json.dumps(scores,indent=2)+'\n')
        print(tag,scores['selected']['p50'],flush=True)

if __name__=='__main__':
    main()
