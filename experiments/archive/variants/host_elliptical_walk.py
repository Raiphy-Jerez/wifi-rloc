"""Four blocked refits of the validation-selected uncertainty ellipse."""
import json
from pathlib import Path
from itertools import product
import numpy as np
import torch
import host_walk_folds as walk
import host_domain_capture
import host_ord_balance as inner
from host_elliptical_update import OUT,shape_from_rows
from host_location_ratio import Ratio, SEEDS,estimate
from host_ordinal import inputs,report
from host_sim_metric import pack,FIELD,prepared

WORK=OUT/'walk-refits'


def simulation():
    folder=FIELD/'host-sim-metric-extended'
    simple=prepared(sim=True)
    big=prepared(sim=True,synthetic_manifest=folder/'extended-splits.json')
    with np.load(folder/'persistent-rows.npz') as f:
        for k,v in big.items():
            a=f[k]
            big[k]=torch.cat((v,torch.from_numpy(a).to(v.dtype))) if isinstance(v,torch.Tensor) else np.concatenate((v,a))
    return simple,big,inner.summarize(simple)[0]


def inner_predictions(d,block,sim,big,summary):
    pieces=[]
    for j,ds in inner.folds(d):
        folder=WORK/f'block{block}-fold{j}';folder.mkdir(exist_ok=True)
        output=folder/'oof.npz'
        q=np.where(ds['role']=='test')[0];tr=np.flatnonzero(ds['role']=='train')
        if not output.exists():
            assert abs(ds['t'][tr,None]-ds['t'][q]).min()>=1e6
            fd,_=inner.summarize(ds,field=True);tabs=inner.corrections(summary,fd)
            ordinal=inner.fit_ordinal(ds,q,[200])[200]
            estimates=[]
            for seed in inner.SEEDS:
                inner.extend.OUT=folder
                net=inner.extend.pretrain_partition(big,ds,seed,'inner')
                aug=inner.adapt(sim,tabs,'region',seed)
                opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.002)
                rng=np.random.default_rng(seed+934)
                for _ in range(6):inner.train_epoch(net,opt,aug,np.arange(len(aug['role'])),rng)
                cfg=json.loads((inner.DOMAIN/'region'/f'spatial-{seed}-selection.json').read_text())
                estimates.append(inner.fit_field(net,ds,[cfg['epoch']],seed,True,cfg['method'])[-1])
            mu=.75*ordinal+.25*np.mean(estimates,0)
            np.savez_compressed(output,epochs=ds['t'][q],truth=ds['xy'][q].numpy(),pred=mu)
        with np.load(output) as f:
            np.testing.assert_array_equal(f['epochs'],ds['t'][q]);pieces.append((f['epochs'],f['pred'],f['truth']))
        print('inner refit',block,j,flush=True)
    return [np.concatenate(v) for v in zip(*pieces)]


def main():
    torch.set_num_threads(2);WORK.mkdir(exist_ok=True)
    selection=json.loads((OUT/'selection.json').read_text())['selected'];assert selection=='global'
    dataset=host_domain_capture.fileset();protocol=walk.declare();sim,big,summary=simulation()
    with np.load(FIELD/'host-location-ratio-walk/predictions.npz') as src:data=dict(src)
    pred=[];ids=[];audits=[]
    for block in range(4):
        held,trcap=walk.parts(dataset,block,protocol)
        d=pack(sorted(held['rows']+trcap['rows'],key=lambda r:r[0]))
        tr=np.where((d['role']=='train')&~d['pseudo'])[0];q=np.where(d['role']=='test')[0]
        sel=data['block']==block;np.testing.assert_array_equal(d['t'][q],data['epochs'][sel])
        assert not held['ts']&trcap['ts']
        d['xy'][q]=float('nan')
        t,p,y=inner_predictions(d,block,sim,big,summary);shape=shape_from_rows(t,p,y,d,tr)
        x=inputs(d,tr);xy=d['xy'][tr];site=d['site'][tr[0]]
        axes=[torch.arange(float(c.min())-8,float(c.max())+8,.25) for c in xy.T]
        g=torch.stack(torch.meshgrid(*axes,indexing='ij'),-1).reshape(-1,2)
        scores=[]
        for seed in SEEDS:
            net=Ratio(x.shape[1],site);net.load_state_dict(torch.load(FIELD/'host-location-ratio-walk'/f'block{block}-{seed}-700.pt',weights_only=True))
            with torch.inference_mode():scores.append(net.scores(x[q],g).numpy())
        ll=np.mean(scores,axis=0);grid=g.numpy()
        basis=data['erasure'][sel]
        np.testing.assert_allclose(estimate(grid,ll,basis,2.),data['pred'][sel],atol=3e-5)
        inv=np.linalg.inv(shape(basis[0],selection));results=[]
        for coarse,v in zip(basis,ll):
            delta=grid-coarse;lp=2*v-.5*np.sum((delta@inv)*delta,axis=1)/2.25**2
            w=np.exp(lp-lp.max());results.append(w@grid/w.sum())
        pred.extend(results);ids.extend(d['t'][q]);audits.append(dict(block=block,minimum_support_gap_seconds=float(abs(d['t'][tr,None]-d['t'][q]).min()/1e6),inner_rows=len(t),shared_frames=0))
        np.savez_compressed(WORK/f'block{block}.npz',epochs=d['t'][q],pred=results,shape=np.linalg.inv(inv))
        print('outer evaluated',block,flush=True)
    pred=np.array(pred);y=data['truth'];np.testing.assert_array_equal(ids,data['epochs'])
    assert len(y)==len(set(ids))==180 and np.isfinite(pred).all()
    ref=data['pred'];e=np.linalg.norm(pred-y,axis=1);e0=np.linalg.norm(ref-y,axis=1)
    out={}
    for label,s in dict(all=np.ones(180,bool),inside=data['inside'],outside=~data['inside'],outside_initial_tests=data['outside_both_registries']).items():
        out[label]={k:report(p[s],y[s]) for k,p in [('elliptical',pred),('circular',ref),('erasure',data['erasure'])]}
    dif=[]
    for blocks in product(range(4),repeat=4):
        i=np.concatenate([np.flatnonzero(data['block']==b) for b in blocks]);dif.append(np.median(e[i])-np.median(e0[i]))
    np.savez_compressed(OUT/'walk.npz',epochs=ids,pred=pred,truth=y,block=data['block'])
    (OUT/'walk.json').write_text(json.dumps(dict(groups=out,block_bootstrap_delta_m=np.quantile(dif,[.025,.975]).tolist(),audit=audits),indent=2)+'\n')
    print('walk medians',float(np.median(e)),float(np.median(e0)),flush=True)

if __name__=='__main__':main()
