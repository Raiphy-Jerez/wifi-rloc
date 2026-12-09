"""Causal DTW matching of RF changes against split-isolated, measured field trajectories."""
import json
from collections import Counter
import numpy as np
from scipy.spatial.distance import cdist
import torch

from host_sim_metric import FIELD,prepared,packet_features
from host_spectral import load_registry,FRAME
from host_ordinal import report,OUT as ORD
from host_topology import comparisons

OUT=FIELD/'host-sequence-retrieval'
CHUNK=8 # 200 ms
DEPTH=(5,15,25)


def build(chrono):
    d=prepared(chrono)
    ids=np.flatnonzero(~d['pseudo'])
    ts=d['t'][ids];role=d['role'][ids]
    fix={int(t):r for t,r in zip(ts,role)}
    # Include only real measured training fix vertices. Each role owns at most 1s of causal reception per vertex.
    blocks=[];seen_frames={r:set() for r in set(role)};sums={};count={}
    for cap,(_,path) in enumerate(load_registry(chrono)[1]):
        with np.load(path) as f:
            t=f['elapsed_us'];raw,mask=packet_features(f);ch=f['channel']
        owned=np.full(len(t),'',dtype='<U10')
        for i,tt in enumerate(t):
            if tt not in fix:continue
            lo=max(i-39,0);br=np.flatnonzero(np.diff(t[lo:i+1])!=FRAME)
            if len(br):lo+=br[-1]+1
            r=fix[tt];assert all(x in ('',r) for x in owned[lo:i+1])
            owned[lo:i+1]=r;seen_frames[r].update(t[lo:i+1])
        # Remove static hopping transfer using only training RF; never use location, fix/callback/receive time as a feature.
        keep=[0,2,4,5,6,8,11,13,14,17]
        val=raw[:,:,keep].astype(float)
        for a in range(4):
            for c in range(1,12):
                take=(owned=='train')&mask[:,a]&(ch==c)
                sums[a,c]=sums.get((a,c),0)+val[take,a].sum(0)
                count[a,c]=count.get((a,c),0)+take.sum()
        blocks.append((cap,t,owned,val,mask,ch))
    for a in seen_frames:
        for b in seen_frames:
            if a!=b:assert seen_frames[a].isdisjoint(seen_frames[b])
    ticks={};epoch_to_cap={};registered={}
    for cap,t,owned,val,mask,ch in blocks:
        for a in range(4):
            for c in range(1,12):
                assert count[a,c]>0
                val[ch==c,a]-=sums[a,c]/count[a,c]
        for i,tt in enumerate(t):
            if tt in fix:epoch_to_cap[int(tt)]=cap
            if (tt//FRAME)%CHUNK!=CHUNK-1 or i<CHUNK-1:continue
            sl=slice(i-CHUNK+1,i+1);r=owned[i]
            if not r or not (owned[sl]==r).all() or t[i]-t[i-CHUNK+1]!=(CHUNK-1)*FRAME:continue
            m=mask[sl];z=val[sl]
            feat=[]
            for a in range(4):
                vals=z[m[:,a],a]
                feat.extend(np.median(vals,axis=0) if len(vals) else np.full(z.shape[-1],np.nan))
            ticks[int(tt)]=(r,cap,np.array(feat))
        for i,tt in enumerate(t):
            if tt in fix:
                registered[int(tt)]=int(t[i])
    assert len(registered)==len(ts)
    keys=np.array(sorted(ticks));arr=np.stack([ticks[t][2] for t in keys])
    train_chunks=np.array([ticks[t][0]=='train' for t in keys])
    q=np.nanpercentile(arr[train_chunks],[10,50,90],axis=0)
    scale=np.maximum((q[2]-q[0])/2.563,.08)
    vals=np.clip((np.where(np.isfinite(arr),arr,q[1])-q[1])/scale,-5,5)
    # Preserve link strength, subband amplitude shape and decorrelation with fixed total influence per family.
    vals*=np.tile(np.sqrt([.4,.07,.05,.05,.055,.055,.055,.055,.105,.105]),4)/2
    # Within a chunk, missing links have the training center. Retain reliability separately, with no chronological proxies.
    availability=np.isfinite(arr).reshape(len(arr),4,-1).all(-1).sum(1)
    ix={int(t):j for j,t in enumerate(keys)}
    def sequence(t,side):
        r=fix[t];cap=epoch_to_cap[t];res=[]
        for k in range(33):
            stamp=t+side*k*CHUNK*FRAME
            if stamp not in ticks or ticks[stamp][:2]!=(r,cap):break
            if availability[ix[stamp]]<3:break
            res.append(ix[stamp])
        return res
    paths={t:(sequence(t,-1),sequence(t,1)) for t in ts}
    assert all(ts[i] not in ticks or keys[paths[ts[i]][0][0]]==ts[i] for i in range(len(ts)) if paths[ts[i]][0])
    return d,ts,role,ids,vals,paths,epoch_to_cap


def dtw_batch(q,refs):
    """Start- and endpoint-constrained DTW. Allow local speed changes within a band."""
    # q and reference rows run from their endpoint backwards. Direction is encoded in signed differences.
    n,m=len(q),refs.shape[1];nf=len(refs)
    level=cdist(q,refs.reshape(-1,refs.shape[-1]),'sqeuclidean').reshape(n,nf,m).transpose(0,2,1)
    deriv=cdist(np.diff(q,axis=0,prepend=q[:1]),np.diff(refs,axis=1,prepend=refs[:,:1]).reshape(-1,refs.shape[-1]),'sqeuclidean').reshape(n,nf,m).transpose(0,2,1)
    # Robustify packet loss, residual AGC jumps, and rapid channel-dependent changes.
    local=np.sqrt(np.maximum(level,0)+.001)+.55*np.sqrt(np.maximum(deriv,0)+.001)
    prev=np.full((m+1,nf),np.inf);prev[0]=0
    for i in range(1,n+1):
        now=np.full_like(prev,np.inf)
        lo=max(1,int(np.floor((i-1)*(m-1)/max(1,n-1)))-2+1)
        hi=min(m,int(np.ceil((i-1)*(m-1)/max(1,n-1)))+2+1)
        for j in range(lo,hi+1):
            now[j]=local[i-1,j-1]+np.minimum(prev[j-1],np.minimum(prev[j],now[j-1])+.12)
        prev=now
    return prev[m]/max(n,m)


def retrieve(data,held,depth):
    d,t,roles,ids,vals,paths,cap=data
    tr=np.flatnonzero(roles=='train')
    y=d['xy'][ids[tr]].numpy()
    directory={}
    seen=[];costs=[];point=[];flips=[]
    for i in held:
        qa=paths[t[i]][0][:depth];n=len(qa)
        # At least 600ms required to claim observed signature evolution.
        if n<3:
            seen.append(n);costs.append(np.full(len(tr),np.inf));point.append(np.full(len(tr),np.inf));flips.append(np.zeros(len(tr),bool));continue
        if n not in directory:
            groups={}
            for m in sorted({n,max(3,round(.8*n)),round(1.2*n)}):
                for rev in (0,1):
                    subset=[j for j,k in enumerate(tr) if len(paths[t[k]][rev])>=m]
                    if subset:
                        groups[m,rev]=(subset,np.stack([vals[paths[t[tr[j]]][rev][:m]] for j in subset]))
            directory[n]=groups
        q=vals[qa];cost=np.full(len(tr),np.inf);pointcost=np.full(len(tr),np.inf);flip=np.zeros(len(tr),bool)
        for (m,rev),(subset,ref) in directory[n].items():
            idx=np.array(subset)
            score=dtw_batch(q,ref)
            better=score<cost[idx];cost[idx[better]]=score[better];flip[idx[better]]=bool(rev)
            # Endpoint-only retrieval with identical admissible reference endpoints.
            pointcost[idx]=np.linalg.norm(q[0]-ref[:,0],axis=1)
        seen.append(n);costs.append(cost);point.append(pointcost);flips.append(flip)
    return np.stack(costs),np.stack(point),np.array(seen),np.stack(flips)


def proposal(penalty,y,offset,base,temp=.35):
    cells=np.floor(y/2);count=Counter(map(tuple,cells));cellw=np.array([1/count[tuple(c)] for c in cells])
    out=[];gate=[];closest=[]
    for score,off,old in zip(penalty,offset,base):
        use=np.isfinite(score)
        if use.sum()<5:
            out.append(old);gate.append(0.);closest.append(-1);continue
        centered=score[use]-score[use].min()
        # Temperature defined relative to the available RF distance contrast of this particular query.
        # Preserve a free-position alternative at every epoch and downweight ambiguous/disagreeing retrievals.
        s=max(.15,np.quantile(centered,.25));w=cellw[use]*np.exp(-centered/(temp*s));w/=w.sum()
        loc=y[use]+off[use]
        point=w@loc
        spread=np.sqrt(w@(np.linalg.norm(loc-point,axis=1)**2))
        g=1/(1+(spread/3.)**2)
        out.append(old+g*(point-old));gate.append(g);closest.append(np.flatnonzero(use)[np.argmin(score[use])])
    return np.stack(out),np.array(gate),np.array(closest)


def run(tag,config=None):
    data=build(tag=='chronology')
    d,t,role,ids,vals,paths,cap=data
    train=np.flatnonzero(role=='train');test=np.flatnonzero(role=='test');val=np.flatnonzero(role=='validation')
    y=d['xy'][ids[train]].numpy()
    with np.load(ORD/f'{tag}.npz') as f:prior=dict(f)
    def compute(held,base,depth):
        # Independently trained spatial-offset model allows each reference template to predict a point off-path.
        # For an unknown held location use only RSSI/CSI model outputs, avoiding any route or time priors.
        co=comparisons(d,ids[train],ids[held],tag)
        offsets=co[:,1]
        p,endpoint,n,rev=retrieve(data,held,depth)
        out={}
        for name,score in [('dtw',p),('endpoint',endpoint)]:
            out[name]=[proposal(score,y,offsets,base,temp) for temp in (.3,.8)]
        return out,n,rev
    def sel(arr,base,weight):return base+weight*(arr-base)
    if config is None:
        np.testing.assert_array_equal(t[val],prior['val_epochs'])
        candidates=[]
        for depth in DEPTH:
            info,n,rev=compute(val,prior['val_pred'],depth)
            for temp in range(2):
                for weight in (0.,.33,.67,1.):
                    pred=sel(info['dtw'][temp][0],prior['val_pred'],weight)
                    score=report(pred,prior['val_truth'])
                    candidates.append(dict(depth=depth,temp=temp,weight=weight,metrics=score))
        best=min(candidates,key=lambda r:(r['metrics']['median_tail_score'],r['weight']))
        active=min((r for r in candidates if r['weight']>0),key=lambda r:r['metrics']['median_tail_score'])
        config=dict(selected=best,active=active)
        (OUT/'selection.json').write_text(json.dumps(dict(**config,candidates=candidates),indent=2))
    np.testing.assert_array_equal(t[test],prior['epochs'])
    active=config['active'];selected=config['selected']
    assert selected['weight']==0 or active==selected
    info,n,rev=compute(test,prior['pred'],active['depth'])
    g,gate,nearest=info['dtw'][active['temp']]
    query_y=prior['truth'];idx=np.flatnonzero(nearest>=0)
    best_ref=np.maximum(nearest,0)
    ref_dist=np.linalg.norm(y[best_ref]-query_y,axis=1)
    any_dist=cdist(query_y,y).min(1)
    # After all predictions are locked, audit geometric coverage at the measured 1 Hz checkpoints.
    # Cold-start 200 ms subwindows have no separate RTK samples and cannot certify path overlap.
    seq_coverage=[]
    train_xy={int(t[k]):pos for k,pos in zip(train,y)}
    test_xy={int(t[k]):pos for k,pos in zip(test,query_y)}
    for j in idx:
        span=int((n[j]-1)//5+1)
        if span<2:continue
        steps=np.arange(span)*1_000_000
        qtimes=t[test[j]]-steps
        if not all(int(stamp) in test_xy for stamp in qtimes):continue
        qxy=np.stack([test_xy[int(stamp)] for stamp in qtimes]);possible=[]
        retrieved_path=None
        for rr,k in enumerate(train):
            for back in (0,1):
                if len(paths[t[k]][back])<1+5*(span-1):continue
                tt=t[k]+(1 if back else -1)*steps
                if not all(int(stamp) in train_xy for stamp in tt):continue
                err=float(np.linalg.norm(qxy-np.stack([train_xy[int(stamp)] for stamp in tt]),axis=1).max())
                possible.append(err)
                if rr==nearest[j] and back==int(rev[j,rr]):retrieved_path=err
        if possible:seq_coverage.append((span,min(possible),retrieved_path))
    geometry_metrics=dict(multi_fix_trajectories=len(seq_coverage),any_training_path_within_2m=sum(e[1]<=2 for e in seq_coverage),
                          retrieved_path_available=sum(e[2] is not None for e in seq_coverage),
                          selected_training_path_within_2m=sum(e[2] is not None and e[2]<=2 for e in seq_coverage))
    archive={}
    met={}
    for name,p in (('base',prior['pred']),('selected',sel(g,prior['pred'],selected['weight'])),
                   ('active_dtw',sel(g,prior['pred'],active['weight'])),
                   ('endpoint_control',sel(info['endpoint'][active['temp']][0],prior['pred'],active['weight']))):
        met[name]=report(p,query_y);archive[name]=p
    audit=dict(training_fixes=len(train),query_fixes=len(test),query_usable=int(len(idx)),raw_cross_role_frames=0,
        sequential_seconds_quantiles=np.quantile(n*CHUNK*FRAME/1e6,[0,.25,.5,.75,1.]).tolist(),
        multi_second_count=int((n>5).sum()),reversed_best_match=int(rev[idx,nearest[idx]].sum()),mean_proposal_weight=float(gate.mean()),
        closest_template_endpoint_within_2m=int((ref_dist[idx]<=2).sum()),geometry_eligible_any_ref_within_2m=int((any_dist<=2).sum()),
        retrospective_path_geometry=geometry_metrics,closest_template_endpoint_median_m=float(np.median(ref_dist[idx])),nearest_possible_ref_median_m=float(np.median(any_dist)))
    np.savez_compressed(OUT/f'{tag}.npz',epochs=t[test],truth=query_y,**archive,history_chunks=n,reversed=rev,free_weight=1-gate)
    (OUT/f'{tag}.json').write_text(json.dumps(dict(position=met,audit=audit),indent=2))
    print(tag,selected['weight'],active['depth'],active['weight'],met['selected']['p50'],audit,flush=True)
    return config


if __name__=='__main__':
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1)
    run('chronology',run('spatial'))
