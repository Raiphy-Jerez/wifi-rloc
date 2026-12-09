"""Measure which anchor-proximity detections transfer beyond the original anchor/capture."""
import json
import numpy as np
from scipy.spatial.distance import cdist
from host_anchor_proximity import setup,classify,weights,OUT
from host_spectral import load_registry


def counts(probs,truth,anchors,cell):
    sel=probs>.5
    groups=[]
    for c in np.unique(cell,axis=0):
        i=np.all(cell==c,axis=1)
        groups.append(float(((probs[i]-truth[i])**2).mean()))
    return dict(references=int(len(probs)),opportunities=truth.size,actual_near=int(truth.sum()),
                true_detections=int((sel&truth).sum()),false_detections=int((sel&~truth).sum()),
                cell_mean_brier=float(np.mean(groups)),near_by_anchor={s:int(k) for s,k in zip(anchors,truth.sum(0))})


def main():
    d,tr,v,e,site,z,near=setup('spatial')
    xy=d['xy'][tr].numpy();tt=d['t'][tr];z=z[tr]
    # Resolve canonical spatial sort against the logged wire ordering in the field CLI.
    from host_spectral import FIELD
    archive=json.loads((FIELD/'layout.json').read_text())
    geometry=np.asarray(archive['anchors'])[:,:2]
    order=cdist(site,geometry).argmin(1)
    assert len(set(order))==4 and cdist(site,geometry).min(1).max()<.01
    from history_rf import NAMES as COLORS
    colors=np.char.lower(np.asarray(COLORS))[order]
    capture=np.full(len(tt),-1)
    for k,(_,path) in enumerate(load_registry(False)[1]):
        with np.load(path) as f:
            take=np.isin(tt,f['elapsed_us'])
            assert np.all(capture[take]==-1)
            capture[take]=k
    assert (capture>=0).all()
    cells=np.floor(xy/2).astype(int);report={}
    for mode in ('held_capture','held_capture_and_anchor'):
        prob=np.full_like(near,np.nan,dtype=float)
        for k in np.unique(capture):
            q=capture==k
            s=~q&(abs(tt[:,None]-tt[q]).min(1)>=1e6)
            for a in range(4):
                allowed=np.arange(4)!=a if mode=='held_capture_and_anchor' else np.ones(4,bool)
                fn,_=classify(z[s][:,allowed],near[s][:,allowed],weights(xy[s]))
                prob[q,a]=fn(z[q,a])
        assert np.isfinite(prob).all()
        report[mode]=counts(prob,near,colors,cells)
        report[mode]['by_capture']={int(k):counts(prob[capture==k],near[capture==k],colors,cells[capture==k]) for k in np.unique(capture)}
        np.savez_compressed(OUT/f'{mode}.npz',epochs=tt,actual_near=near,prob=prob,capture=capture,training_cells=cells)
    (OUT/'transfer.json').write_text(json.dumps(report,indent=2)+'\n')
    print([(k,v['true_detections'],v['false_detections'],v['actual_near']) for k,v in report.items()],flush=True)

if __name__=='__main__':
    main()
