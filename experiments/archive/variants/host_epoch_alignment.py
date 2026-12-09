"""Test RTK solution epoch versus the motion represented by causal RF histories."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch

from host_sim_metric import FIELD, prepared, packet_features
from host_spectral import load_registry, FRAME
from host_mixture import frozen_features
from host_ordinal import report

OUT = FIELD / 'host-epoch-alignment'
ORD = FIELD / 'host-ordinal'
FLOW = FIELD / 'host-overlap-flow'
PHYSICAL_LAGS = (-.375, -.25, -.125, 0., .125, .25, .375)
FIX_DELTA_US = 5_000


def safe_segments(xyz, cells, reserved):
    for a, b in zip(xyz[:-1], xyz[1:]):
        count = max(2, int(np.ceil(np.linalg.norm(a-b)/.025))+1)
        points = np.linspace(a, b, count)
        if any(tuple(c) not in cells for c in np.floor(points/2).astype(int)):
            return False
        if len(reserved):
            # A distance to the entire preassigned cell uses only its ID, never test/validation XY.
            displacement = np.maximum(abs(points[:,None]-(reserved+.5)*2)-1, 0)
            if np.linalg.norm(displacement, axis=2).min() < .665:
                return False
    return True


def interp(xyz, dt):
    # Only interpolate between immediately consecutive measured training solutions.
    if np.max(np.abs(dt)) > 1.00001:
        raise ValueError('requested epoch outside measured training bracket')
    t = np.asarray(dt)[...,None]
    return xyz[...,1,:]+np.where(t >= 0, (xyz[...,2,:]-xyz[...,1,:])*t,
                                  (xyz[...,1,:]-xyz[...,0,:])*t)


def setup(chrono):
    ds = prepared(chrono)
    measured = ~ds['pseudo']
    ts = ds['t'][measured]
    roles = ds['role'][measured]
    train = ts[roles=='train']
    allowed = set(train)
    # Access only training labels to construct alignment candidates.
    center = {int(t):p for t,p in zip(train,ds['xy'][measured][roles=='train'].numpy())}
    cells = {tuple(c) for c in np.floor(np.stack(list(center.values()))/2).astype(int)}
    reserved = set()
    if not chrono:
        with (FIELD/'spatial-split.csv').open() as stream:
            for row in csv.DictReader(stream):
                if row['role'] in ('validation','test'):
                    reserved.add((int(row['cell_x']),int(row['cell_y'])))
    reserved=np.asarray(sorted(reserved),int).reshape(-1,2)
    features=[b[measured] for b in frozen_features(ds)]
    rows=[]
    age={}
    used={r:set() for r in ('train','test','validation')}
    train_fix_delta=set()
    for run,(_,path) in enumerate(load_registry(chrono)[1]):
        with np.load(path) as data:
            tt=data['elapsed_us']
            packet,seen=packet_features(data)
            time_by_anchor=tt[:,None]-np.rint(data['meta'][:,:4,-1]*FRAME).astype(int)
        with (Path(path).parent/'truth.csv').open() as f:
            fix_epochs={int(row['elapsed_us']) for row in csv.DictReader(f)}
        by_time={int(t):i for i,t in enumerate(tt)}
        for t,role in zip(ts,roles):
            if t not in by_time:
                continue
            idx=by_time[t]
            lo=max(0,idx-39)
            skips=np.flatnonzero(np.diff(tt[lo:idx+1])!=FRAME)
            if len(skips):lo+=skips[-1]+1
            used[role].update(tt[lo:idx+1])
            # Scheduled per-anchor epoch from packet metadata, strictly inside current history.
            age[t]=np.mean(((t+FIX_DELTA_US)-time_by_anchor[lo:idx+1])[seen[lo:idx+1]])*1.e-6
            if t not in allowed or t-1_000_000 not in allowed or t+1_000_000 not in allowed:continue
            if t-1_000_000 not in by_time or t+1_000_000 not in by_time:continue
            xyz=np.array([center[t+shift] for shift in (-1_000_000,0,1_000_000)])
            if not chrono and not safe_segments(xyz,cells,reserved):continue
            if len(tt[lo:idx+1]) < 22:continue
            for shift in (-1_000_000,0,1_000_000):
                assert int(t+shift+FIX_DELTA_US) in fix_epochs
            train_fix_delta.add(FIX_DELTA_US)
            periods=(slice(idx-21,idx-10),slice(idx-10,idx+1))
            values=[]
            centers=[]
            for window in periods:
                mask=seen[window]
                if (mask.sum(0)<6).any():break
                # RSSI; spectral spread / power; two sanitized phase-coherence bands.
                selected=packet[window][:,:,[0,2,4,5,14,17]]
                value=np.array([np.median(selected[mask[:,a],a,:],0) for a in range(4)])
                values.append(value.ravel())
                centers.append(np.mean((time_by_anchor[window]-(t+FIX_DELTA_US))[mask])*1.e-6)
            if len(values)==2:
                rows.append((t,run,xyz,values,centers,age[t]))
    for role in used:
        for other in used:
            if role!=other:assert used[role].isdisjoint(used[other])
    t,run,p,rf,rf_time,avg_age=map(np.array,zip(*sorted(rows,key=lambda row:row[0])))
    assert train_fix_delta=={FIX_DELTA_US}
    return dict(t=t,run=run,p=p,rf=rf,rf_time=rf_time,age=avg_age,
                all_age=np.array([age[t] for t in ts]),all_t=ts,all_roles=roles,
                all_x=features,all_y=ds['xy'][measured].numpy(),reserved_cell_count=len(reserved))


def physical_alignment(d,hold_capture=False):
    # Estimate an independently trained forward field for two consecutive 11-channel sweeps.
    # Exclude all forward-model rows crossing the held training trajectory's cell or temporal neighborhood.
    p=d['p']; rf=d['rf']; dt=d['rf_time']; t=d['t']
    speed=np.linalg.norm(p[:,2]-p[:,0],axis=1)/2
    a=p[:,1]-p[:,0];b=p[:,2]-p[:,1]
    angle=np.rad2deg(np.arccos(np.clip((a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),.001),-1,1)))
    moving=speed>.35
    turning=(angle>=20)&(np.linalg.norm(a,axis=1)>.35)&(np.linalg.norm(b,axis=1)>.35)
    # Shifted query segments stay within these occupied cells for any lag in the search.
    paths=[set(map(tuple,np.floor(np.concatenate((np.linspace(v[0],v[1],16),np.linspace(v[1],v[2],16)))/2).astype(int))) for v in p]
    predictions={lag:np.full((len(p),2,rf.shape[-1]),np.nan) for lag in PHYSICAL_LAGS}
    observed=np.full_like(rf,np.nan)
    eligible=np.zeros(len(t),bool)
    for i in np.flatnonzero(moving):
        tr=np.array([j for j in range(len(t)) if abs(t[i]-t[j])>3_000_000 and paths[j].isdisjoint(paths[i]) and (not hold_capture or d['run'][i]!=d['run'][j])])
        if len(tr)<12:continue
        eligible[i]=True
        phi=rf[tr].reshape(-1,rf.shape[-1]);q=np.percentile(phi,[10,50,90],axis=0)
        scale=np.maximum((q[2]-q[0])/2.563,.075)
        phi=np.clip((phi-q[1])/scale,-5,5)
        observed[i]=np.clip((rf[i]-q[1])/scale,-5,5)
        for lag in PHYSICAL_LAGS:
            xy=np.stack([interp(p,dt[:,j]+lag) for j in range(2)],axis=1)
            xt=xy[tr].reshape(-1,2);xx=xy[i]
            # Fixed bandwidths express a smooth background and shorter-range field.
            # Density weighting prevents a stationary survey cell from dominating a fold.
            cells=np.floor(xt/2).astype(int)
            count=Counter(map(tuple,cells))
            penalty=np.array([.15*np.sqrt(count[tuple(c)]) for c in cells])
            def kernel(x):
                dsq=cdist(x,xt,'sqeuclidean')
                return .4*np.exp(-dsq/(2*2.5**2))+.6*np.exp(-dsq/(2*6**2))
            weights=solve(kernel(xt)+np.diag(penalty),phi-phi.mean(0),assume_a='pos')
            predictions[lag][i]=kernel(xx)@weights+phi.mean(0)
    evaluated=np.flatnonzero(eligible)
    if len(evaluated)<5:raise ValueError('insufficient moving guarded training fixes')
    per_epoch={}
    diag=[]
    for lag,pred in predictions.items():
        dp=np.diff(pred[evaluated],axis=1)[:,0]
        dz=np.diff(observed[evaluated],axis=1)[:,0]
        # Per-epoch signed change loss; retain absolute field error separately.
        change=np.mean(np.abs(dp-dz),axis=1)
        level=np.abs(pred[evaluated]-observed[evaluated]).mean(axis=(1,2))
        per_epoch[lag]=change
        diag.append(dict(seconds=lag,differential_mae=float(change.mean()),level_mae=float(level.mean()),
                         turn_differential_mae=float(change[turning[evaluated]].mean()) if turning[evaluated].any() else None))
    selected=min(diag,key=lambda r:r['differential_mae'])['seconds']
    # Capture-level resampling retains neighboring trajectory samples together.
    by_run=d['run'][evaluated]; runs=np.unique(by_run)
    rng=np.random.default_rng(37);winners=Counter()
    for _ in range(600):
        picks=rng.choice(runs,len(runs),replace=True)
        ix=np.concatenate([np.flatnonzero(by_run==r) for r in picks])
        winners[min(PHYSICAL_LAGS,key=lambda lag:per_epoch[lag][ix].mean())]+=1
    held_captures=[]
    for r in runs:
        inner=by_run!=r
        selected_inside=min(PHYSICAL_LAGS,key=lambda lag:per_epoch[lag][inner].mean())
        held_captures.append(dict(capture=int(r),selected_on_other_captures_seconds=selected_inside,
                                  held_count=int((~inner).sum()),selected_loss=float(per_epoch[selected_inside][~inner].mean()),
                                  zero_loss=float(per_epoch[0.][~inner].mean())))
    return dict(guarded_train_triplets=len(p),moving_out_of_cell=len(evaluated),turning_count=int(turning[evaluated].sum()),
                lag_validation_by_held_capture=held_captures,
                moving_capture_count=len(runs),physical_lag_s=selected,candidates=diag,
                capture_bootstrap_lag_winner_counts=winners,guarded_fix_epochs=t.tolist(),
                mean_two_sweep_offsets_s=dt[evaluated].mean(0).tolist(),raw_cross_role_frame_overlap=0,
                nearest_rtk_epoch_minus_frame_us=FIX_DELTA_US,protected_cell_count=d['reserved_cell_count'])


def source_window_displacement(d,physical_lag):
    # The fitted mapping predicts the site's motion between the representation time
    # and the RTK evaluation epoch. Both sides of each training bracket are guarded.
    t=d['t'];tr=np.searchsorted(d['all_t'],t);assert np.array_equal(d['all_t'][tr],t)
    blocks=[]
    for v,w in zip(d['all_x'],(.15,.3,.15,.3,.1)):
        q=np.percentile(v[tr],[10,50,90],axis=0)
        blocks.append(np.clip((v-q[1])/np.maximum((q[2]-q[0])/2.56,.07),-5,5)*np.sqrt(w/v.shape[1]))
    x=np.concatenate(blocks,axis=1);y=d['p'][:,1]
    shifted=interp(d['p'],physical_lag-d['age'])
    kernel=np.exp(-cdist(x,x[tr],'sqeuclidean')/(2*1.4**2))
    cell=Counter(map(tuple,np.floor(y/2)))
    reg=np.diag([.07*np.sqrt(cell[tuple(c)]) for c in np.floor(y/2)])
    mean=(shifted-y).mean(axis=0)
    return kernel@solve(kernel[tr]+reg,shifted-y-mean,assume_a='pos')+mean


def run(tag,settings=None):
    spatial=tag=='spatial'
    d=setup(not spatial)
    if spatial:
        diag=physical_alignment(d)
        (OUT/'physical-training.json').write_text(json.dumps(diag,indent=2))
        (OUT/'capture-training.json').write_text(json.dumps(physical_alignment(d,hold_capture=True),indent=2))
        values=sorted({0.,diag['physical_lag_s']})
    else:values=[settings['lag']]
    with np.load(ORD/f'{tag}.npz') as f:base=dict(f)
    with np.load(FLOW/f'{tag}-predictions.npz') as f:flow=dict(f)
    te=np.flatnonzero(d['all_roles']=='test');va=np.flatnonzero(d['all_roles']=='validation')
    np.testing.assert_array_equal(base['epochs'],d['all_t'][te])
    np.testing.assert_array_equal(base['epochs'],flow['epochs'])
    def correct(lag,kind,ix):
        velocity=flow['val_velocity' if kind=='val' else 'velocity']
        return source_window_displacement(d,lag)[ix]+(d['all_age'][ix]-lag)[:,None]*velocity
    if spatial:
        np.testing.assert_array_equal(base['val_epochs'],d['all_t'][va])
        np.testing.assert_array_equal(base['val_epochs'],flow['val_epochs'])
        scores=[]
        for lag in values:
            change=correct(lag,'val',va)
            for weight in (0,.5,1):
                vp=base['val_pred']+weight*change
                scores.append(dict(lag=lag,weight=weight,metrics=report(vp,base['val_truth'])))
        settings=min(scores,key=lambda r:(r['metrics']['median_tail_score'],abs(r['lag']),r['weight']))
        (OUT/'selection.json').write_text(json.dumps(dict(selected=settings,choices=scores),indent=2))
    # Only the validation-selected correction is evaluated at original test RTK epochs.
    pred=base['pred']+settings['weight']*correct(settings['lag'],'test',te)
    np.testing.assert_allclose(d['all_y'][te],base['truth'])
    assert np.isfinite(pred).all()
    result=dict(selected=report(pred,base['truth']),original=report(base['pred'],base['truth']),
                guarded_training_fixes=len(d['p']),history_age_s_quantiles=np.percentile(d['all_age'][te],[0,50,100]).tolist(),
                position_training_label_shift_s=settings['lag'],correction_weight=settings['weight'],coverage=len(te))
    np.savez_compressed(OUT/f'{tag}.npz',epochs=base['epochs'],truth=base['truth'],pred=pred)
    (OUT/f'{tag}.json').write_text(json.dumps(result,indent=2))
    print(tag,settings['lag'],settings['weight'],result,flush=True)
    return settings


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    run('chronology', run('spatial'))
