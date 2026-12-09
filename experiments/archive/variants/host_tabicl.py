"""Evaluate a frozen tabular foundation model locally on causal field RF histories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from tabicl import TabICLRegressor
import torch

from host_link_erasures import prepare as count_links, train_support, predict as apply_erasure
from host_ordinal import inputs, report
from host_sim_metric import FIELD, prepared

OUT = FIELD / 'host-tabicl'
SHA = '0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a'


def tabulate(data, train):
    window = data['windows'].numpy()
    seen = window[..., -1] > 0
    rss = np.where(seen, window[..., 0], np.nan)
    lo, median, hi = np.nanpercentile(rss, [20, 50, 80], axis=1)
    signal = np.column_stack((median, hi-lo, seen.mean(1)))
    features = inputs(data, train).numpy()
    pca = PCA(n_components=12, svd_solver='full').fit(features[train])
    return np.column_stack((signal, pca.transform(features))).astype('f')


def baseline(tag, data, train, query, validation, test):
    with np.load(FIELD / 'host-motion-experts' / f'{tag}.npz') as f:
        origin = np.vstack((f['val_pred'], f['pred'])) if len(validation) else f['pred']
    n,k,l = count_links(data)
    xy,w,p,_ = train_support(data,train,n,k,l)
    cfg = json.loads((FIELD/'host-link-erasures/selection.json').read_text())['selected']
    prior = apply_erasure(xy,w,p,train,query,n,k,origin,cfg['width'])[cfg['gain']]
    with np.load(FIELD/'host-link-erasures'/f'{tag}.npz') as f:
        np.testing.assert_array_equal(f['epochs'],data['t'][test])
        np.testing.assert_allclose(prior[-len(test):],f['pred'],atol=1e-6)
    return prior


def main(weights):
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=SHA:
        raise ValueError('unexpected checkpoint')
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    for tag in ('spatial','chronology'):
        d = prepared(chrono=tag=='chronology')
        tr = np.flatnonzero((d['role']=='train') & ~d['pseudo'])
        val,test = [np.flatnonzero(d['role']==r) for r in ('validation','test')]
        q = np.r_[val,test]
        assert np.min(np.abs(d['t'][tr,None]-d['t'][q]))>=1_000_000
        x = tabulate(d,tr)
        y = d['xy'].numpy()
        prior = baseline(tag,d,tr,q,val,test)
        scaler = StandardScaler().fit(x[tr])
        z = scaler.transform(x)
        scratch = Ridge(alpha=12).fit(z[tr],y[tr]).predict(z[q])
        estimates = []
        for k in range(2):
            m = TabICLRegressor(n_estimators=4, kv_cache=True, model_path=weights,
                                allow_auto_download=False, device='cpu',
                                n_jobs=2, random_state=329, use_amp=False)
            m.fit(x[tr],y[tr,k])
            # Every query is evaluated independently against training context only.
            estimates.append(np.array([m.predict(x[i:i+1])[0] for i in q]))
            print(tag, 'axis', k, 'done', flush=True)
        guesses = {'foundation':np.stack(estimates,1), 'ridge':scratch}
        if tag=='spatial':
            choices = []
            for source,p in guesses.items():
                for strength in (0.,.35,.7,1.):
                    blended = prior[:len(val)] + strength*(p[:len(val)]-prior[:len(val)])
                    choices.append(dict(source=source, strength=strength,
                                        validation=report(blended,y[val])))
            c = min(choices,key=lambda row:row['validation']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=c,choices=choices),indent=2)+'\n')
        pred = prior + c['strength']*(guesses[c['source']]-prior)
        scores = {name:report(p[-len(test):],y[test]) for name,p in dict(**guesses, selected=pred, incumbent=prior).items()}
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][test],truth=y[test],pred=pred[-len(test):],
                            foundation=guesses['foundation'][-len(test):],ridge=scratch[-len(test):])
        (OUT/f'{tag}.json').write_text(json.dumps(scores,indent=2)+'\n')
        print(tag,c['source'],c['strength'],{k:v['p50'] for k,v in scores.items()},flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('weights',type=Path)
    main(ap.parse_args().weights)
