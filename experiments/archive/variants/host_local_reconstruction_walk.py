"""Verify the validation-selected local dictionary against all four existing held walk blocks."""
import json
import numpy as np
import torch
from itertools import product
from host_local_reconstruction import representation,reconstruct,OUT
from host_sim_metric import pack, FIELD
from host_ordinal import report, SEEDS
import host_domain_capture
import host_walk_folds as walk


def main():
    torch.set_num_threads(2)
    config=json.loads((OUT/'selection.json').read_text())['selected']
    assert (config['k'],config['ridge'],config['strength'])==(12,.1,1.)
    with np.load(FIELD/'host-location-ratio-walk/predictions.npz') as f:ref=dict(f)
    captures=host_domain_capture.fileset();protocol=walk.declare()
    allp=[];checks=[]
    for k in range(4):
        hold,train=walk.parts(captures,k,protocol)
        d=pack(sorted(hold['rows']+train['rows'],key=lambda r:r[0]))
        tr=np.flatnonzero((d['role']=='train')&~d['pseudo']);q=np.flatnonzero(d['role']=='test')
        take=ref['block']==k
        np.testing.assert_array_equal(d['t'][q],ref['epochs'][take])
        np.testing.assert_allclose(d['xy'][q].numpy(),ref['truth'][take])
        # Guard against accidentally consuming coordinates for a held fix.
        d['xy'][q]=float('nan')
        paths={seed:walk.OUT/f'block{k}/ordinal-{seed}-310.pt' for seed in SEEDS}
        x=representation(d,tr,None,checkpoints=paths)
        r=ref['erasure'][take]
        p,flat,residual,mass=reconstruct(x[tr],d['xy'][tr].numpy(),x[q],r,config['k'],config['ridge'])
        _,idx=np.unique(d['t'][q],return_index=True)
        assert len(idx)==len(p)==45 and np.isfinite(p).all()
        allp.extend(p)
        checks.append(dict(block=k,selected=report(p,ref['truth'][take]),incumbent=report(r,ref['truth'][take]),
                           training=len(tr),shared_frames=len(hold['ts']&train['ts'])))
    p=np.array(allp);y=ref['truth'];base=ref['erasure'];blocks=ref['block']
    e0,e1=[np.linalg.norm(z-y,axis=1) for z in (base,p)]
    assert len(y)==len(np.unique(ref['epochs']))==180 and not any(c['shared_frames'] for c in checks)
    bootstrap=[]
    for b in product(range(4),repeat=4):
        g=np.concatenate([np.flatnonzero(blocks==i) for i in b])
        bootstrap.append(np.median(e1[g])-np.median(e0[g]))
    groups={}
    for name,sel in dict(all=np.ones(180,bool),outside_original_tests=ref['outside_both_registries'],
                         inside=ref['inside'],outside=~ref['inside']).items():
        groups[name]=dict(selected=report(p[sel],y[sel]),incumbent=report(base[sel],y[sel]),
                          within_one_m=int(sum(e1[sel]<=1)),incumbent_within_one_m=int(sum(e0[sel]<=1)),
                          improved=int(sum(e1[sel]<e0[sel])))
    np.savez_compressed(OUT/'walk.npz',epochs=ref['epochs'],truth=y,pred=p,incumbent=base,block=blocks)
    (OUT/'walk.json').write_text(json.dumps(dict(groups=groups,folds=checks,
           paired_block_bootstrap_interval_m=np.percentile(bootstrap,[2.5,97.5]).tolist()),indent=2)+'\n')
    print('walk median incumbent/candidate',np.median(e0),np.median(e1),flush=True)

if __name__=='__main__':
    main()
