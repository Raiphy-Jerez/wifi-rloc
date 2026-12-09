"""Assign measured reference votes by Voronoi area in the surveyed support hull."""
import json
import numpy as np
import torch
from scipy.spatial import ConvexHull, cKDTree
from host_ordinal import Compare, SEEDS, inputs, refs, report
from host_ot import weighted_invert
from host_sim_metric import FIELD, prepared
from host_sweep_displacement import prior_for

OUT=FIELD/'host-survey-quadrature'


def area_weights(xy,step,origin=(0.,0.)):
    # Aggregate near-identical survey points first, so RTK jitter during a dwell
    # cannot give one random dwell sample a large part of a boundary polygon.
    _,inv,counts=np.unique(np.floor((xy-origin)/.75),axis=0,return_inverse=True,return_counts=True)
    nodes=np.array([xy[inv==i].mean(0) for i in range(len(counts))])
    hull=ConvexHull(xy)
    axes=[np.arange(v.min()+step/2,v.max(),step) for v in xy.T]
    points=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
    inside=(points@hull.equations[:,:2].T+hull.equations[:,2]<=1.e-9).all(1)
    clear,index=cKDTree(nodes).query(points[inside])
    # Quadrature covers the empirically supported domain. A soft radius prevents one
    # frontier reference from taking the area of a large unmeasured interior hole.
    density=np.exp(-.5*(clear/3.5)**2)
    mass=np.bincount(index,weights=density,minlength=len(counts));mass/=mass.sum()
    return mass[inv]/counts[inv]


def setup(tag):
    d=prepared(chrono=tag=='chronology')
    tr=np.flatnonzero((d['role']=='train')&~d['pseudo']);va,te=[np.flatnonzero(d['role']==r) for r in ('validation','test')]
    assert abs(d['t'][tr,None]-d['t'][np.r_[va,te]]).min()>=1e6
    x=inputs(d,tr);xy=d['xy'][tr].numpy();w=refs(xy,d['t'][tr])[0]
    # Four fixed bin origins average the spatial quantization of the 0.75 m grouping.
    origins=[(0,0),(0,.375),(.375,0),(.375,.375)]
    calc=lambda s:np.mean([area_weights(xy,s,np.asarray(o)) for o in origins],0)
    area=calc(.10);fine=calc(.06)
    assert np.all(area>=0) and np.isclose(area.sum(),1)
    nets=[]
    for seed in SEEDS:
        net=Compare(x.shape[-1])
        net.load_state_dict(torch.load(FIELD/'host-motion-experts'/f'{tag}-{seed}-all.pt',weights_only=True))
        nets.append(net.eval())
    np.savez_compressed(OUT/f'{tag}-training.npz',epochs=d['t'][tr],area_weights=area,old_weights=w,
                        fine_grid_l1=np.abs(area-fine).sum())
    def delta(q):
        def read(weights):
            m=np.broadcast_to(weights,(len(q),len(weights)))
            return np.mean([weighted_invert(net,x,tr,q,xy,m) for net in nets],0)
        return read(area)-read(w)
    return d,va,te,delta


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    d,va,te,delta=setup('spatial')
    vp=prior_for('spatial',d,va)
    diff=delta(va)
    trials=[dict(gain=g,score=report(vp+g*diff,d['xy'][va].numpy())) for g in (0.,.25,.75)]
    c=min(trials,key=lambda r:r['score']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(selected=c,trials=trials),indent=2)+'\n')
    print('gain',c['gain'],flush=True)
    if not c['gain']:return
    for tag in ('spatial','chronology'):
        if tag=='chronology':d,va,te,delta=setup(tag)
        p=prior_for(tag,d,te)+c['gain']*delta(te)
        y=d['xy'][te].numpy()
        assert len(y)==(38 if tag=='spatial' else 59) and np.isfinite(p).all()
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][te],truth=y,pred=p)
        print(tag,report(p,y)['p50'],flush=True)

if __name__=='__main__':
    main()
