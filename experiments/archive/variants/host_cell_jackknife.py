"""Estimate geographic sampling bias via a balanced delete-group jackknife."""
import json
import numpy as np
import torch
import host_ordinal as ordinal
from host_mixture import frozen_features
from host_sim_metric import FIELD,prepared
from host_link_erasures import prepare as count_links,train_support,predict as erasures

OUT=FIELD/'host-cell-jackknife'


def train_groups(d,tr,query):
    xy=d['xy'][tr].numpy();cell,inv=np.unique(np.floor(xy/2),axis=0,return_inverse=True)
    # Stratify removals across survey sectors. Every training cell is omitted exactly
    # once in each four-group partition; each fit uses both fixed ordinal seeds.
    middle=np.median(cell,axis=0)
    sector=(cell[:,0]>=middle[0]).astype(int)+2*(cell[:,1]>=middle[1]).astype(int)
    rows=[]
    for split_seed in (751,2481):
        rng=np.random.default_rng(split_seed);group=np.empty(len(cell),int)
        offset=0
        for s in np.unique(sector):
            order=rng.permutation(np.flatnonzero(sector==s))
            group[order]=(np.arange(len(order))+offset)%4
            offset=(offset+len(order))%4
        for j in range(4):
            hold=(group[inv]==j);sub=dict(d,role=d['role'].copy())
            sub['role'][tr[hold]]='omitted'
            rows.append(ordinal.fit(sub,query,(200,))[200])
    return np.stack(rows),len(cell)


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    for tag in ('spatial','chronology'):
        d=prepared(chrono=tag=='chronology'); tr=np.where((d['role']=='train')&~d['pseudo'])[0]
        v,e=[np.flatnonzero(d['role']==r) for r in ('validation','test')]
        q=np.r_[v,e] if tag=='spatial' else e
        blocks=frozen_features(d);ordinal.frozen_features=lambda _:blocks
        with np.load(FIELD/'host-motion-experts'/f'{tag}.npz') as f:base=dict(f)
        old=np.r_[base['val_pred'],base['pred']] if tag=='spatial' else base['pred']
        n,k,l=count_links(d);pos,w,prob,_=train_support(d,tr,n,k,l)
        ec=json.loads((FIELD/'host-link-erasures/selection.json').read_text())['selected']
        prior=erasures(pos,w,prob,tr,q,n,k,old,ec['width'])[ec['gain']]
        with np.load(FIELD/'host-link-erasures'/f'{tag}.npz') as frozen:
            np.testing.assert_array_equal(d['t'][e],frozen['epochs'])
            np.testing.assert_allclose(prior[-len(e):],frozen['pred'],atol=1.e-7)
        path=OUT/f'{tag}-folds.npz'
        if path.exists():
            with np.load(path) as f:
                np.testing.assert_array_equal(d['t'][q],f['epochs']); subsets=f['subsets'];full=f['full']
        else:
            subsets,ncells=train_groups(d,tr,q);full=ordinal.fit(d,q,(200,))[200]
            np.savez_compressed(path,subsets=subsets,full=full,cells=ncells,epochs=d['t'][q])
        mean=subsets.mean(0)
        # d=1/4 of the cells omitted. Pseudovalue = full + 3*(full-mean).
        # Also try bagging as a control: identical priors and normalized coefficient.
        correction=.75*(full-mean)
        if tag=='spatial':
            choices=[]
            for gain in (0.,-1.,.5,1.5,3.):
                estimate=prior[:len(v)]+gain*correction[:len(v)]
                choices.append(dict(gain=gain,metrics=ordinal.report(estimate,d['xy'][v].numpy())))
            recipe=min(choices,key=lambda x:x['metrics']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=recipe,choices=choices),indent=2)+'\n')
        pred=(prior+recipe['gain']*correction)[-len(e):]
        metrics=ordinal.report(pred,d['xy'][e].numpy())
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][e],truth=d['xy'][e].numpy(),pred=pred)
        (OUT/f'{tag}.json').write_text(json.dumps(metrics,indent=2)+'\n')
        print(tag,recipe,metrics,flush=True)

if __name__=='__main__':main()
