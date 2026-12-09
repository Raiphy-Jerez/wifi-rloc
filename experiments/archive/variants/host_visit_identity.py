"""Training-only matched identifiability audit across witnessed departures and returns."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.sparse import csc_matrix
from scipy.special import expit
from scipy.spatial.distance import cdist

from host_repeat_site import training
from host_sim_metric import FIELD
from host_spectral import packet_features, summarize

OUT = FIELD/'host-visit-identity'
BANDS = ((.3,1.),(1.,3.),(3.,float('inf')))
GROUPS = ('shape','corr','diff','level')
CALIPER_DB = .75


def load_train():
    rows=training()
    # All query/support rows are drawn exclusively from the frozen training role.
    ts=np.array([r[2] for r in rows])
    assert len(ts)==len(set(ts))==278 and (np.diff(ts)>0).all()
    xy=np.array([r[4] for r in rows]);cap=np.array([r[0] for r in rows])
    sites=np.floor(xy/2).astype(int)
    survey=json.loads((FIELD/'survey-holds.json').read_text())['holds']
    marked={}
    for h in survey:
        for _,lo,hi in h['elapsed_spans_us']:
            left,right = map(int, (lo,hi))
            marked.update({int(t):h['color'] for t in ts[(ts>=left)&(ts<right)]})
    rssi=[]; features=defaultdict(list)
    for path in dict.fromkeys(r[1] for r in rows):
        with np.load(path) as d:
            seen=d['mask'][:,:4]
            db=np.rint(d['meta'][:,:4,0]*100)
            channel=d['channel']
            packet=packet_features(d['raw'][:,:4],d['length'][:,:4])
        for r in (r for r in rows if r[1]==path):
            w=r[3]
            mask=seen[w]
            assert mask.any(0).all()
            profile=summarize({k:v[w] for k,v in packet.items()}, mask, db[w],channel[w])
            rssi.append(np.nanmedian(np.where(mask,db[w],np.nan),axis=0))
            for name in GROUPS:features[name].append(profile[name].reshape(4,11,-1))
    return ts,xy,cap,sites,np.stack(rssi),{k:np.stack(v) for k,v in features.items()},marked


def get_visits(ts,xy,cap,sites,marked):
    """New pass requires an observed departure; GPS gaps and capture restarts alone never create one."""
    visits=np.empty(len(ts),int);last={};episode={}
    for i,site in enumerate(map(tuple,sites)):
        color=marked.get(ts[i])
        if color:
            # Marked surveys at the same anchor are a single setup, even across a recorder restart.
            key=('survey',color)
        else:
            previous=last.get(site)
            if previous is None:
                key=('cell',site,0)
            else:
                idx=np.arange(previous+1,i)
                # Separate genuinely independent passes. Close adjacent cells can be occupied simultaneously
                # by different parts of a 1s walk, so enforce another temporal guard in the detector.
                departed=len(idx)>0 and np.any((np.linalg.norm(xy[idx]-xy[previous],axis=1)>2)&
                                                 (np.linalg.norm(xy[idx]-xy[i],axis=1)>2))
                key=('cell',site,i) if departed else episode[previous]
            last[site]=i
        episode[i]=key
    keys={k:i for i,k in enumerate(dict.fromkeys(episode.values()))}
    for i,k in episode.items():visits[i]=keys[k]
    return visits


def build_pairs(ts,xy,cap,sites,rssi,visits):
    dist=cdist(xy,xy);dsig=cdist(rssi,rssi)/2
    p={};stats={}
    for b,(lo,hi) in enumerate(BANDS):
        i0,j0=np.nonzero(np.triu((dist>=lo)&(dist<hi),1))
        count=len(i0);dwell=int((visits[i0]==visits[j0]).sum())
        separated=ts[j0]-ts[i0]>=10e6
        i0,j0=i0[separated],j0[separated]
        usable=[]
        for i,j in zip(i0,j0):
            if visits[i]==visits[j]:continue
            mid=np.arange(i+1,j)
            if not np.any((dist[i,mid]>2)&(dist[j,mid]>2)):continue
            usable.append((int(i),int(j)))
        for i,j in usable:p[i,j]=b
        unique_visit_pairs={tuple(sorted((visits[i],visits[j]))) for i,j in usable}
        stats[b]=dict(raw_fix_pairs=count,within_identical_visit=dwell,witnessed_return_pairs=len(usable),
                      distinct_visit_pairs=len(unique_visit_pairs),
                      cross_capture_pairs=sum(int(cap[i]!=cap[j]) for i,j in usable))
    return p,stats,dist,dsig


def match(pairs,b,visits,cap,sites,ts,dsig):
    # One closest RSSI-matched negative per ordered query/positive endpoint.
    edges=defaultdict(list)
    for (i,j),band in pairs.items():
        if band==b:
            edges[i].append(j);edges[j].append(i)
    preliminary=[]
    for (a,bp),band in pairs.items():
        if band!=0:continue
        for i,j in ((a,bp),(bp,a)):
            neg=[k for k in edges[i] if len({visits[i],visits[j],visits[k]})==3 and
                 abs(ts[j]-ts[k])>=10e6 and bool(cap[i]==cap[j])==bool(cap[i]==cap[k])]
            if not neg:continue
            k=min(neg,key=lambda k:(abs(dsig[i,k]-dsig[i,j]),ts[k]))
            gap=abs(dsig[i,k]-dsig[i,j])
            if gap<=CALIPER_DB:preliminary.append((i,j,k,float(gap)))
    # Keep one representative per distinct triple of visits.
    dedup={}
    for i,j,k,gap in preliminary:
        key=tuple(visits[[i,j,k]])
        if key not in dedup or gap<dedup[key][-1]:dedup[key]=(i,j,k,gap)
    return list(dedup.values()),len(preliminary)


def packed(rows,visits,sites):
    # Exact upper limit on mutually disjoint triplets AMONG this deterministic matching protocol's candidates.
    if not rows:return [],0
    groups=defaultdict(list)
    for l,(i,j,k,_) in enumerate(rows):
        groups['cell',*sites[i]].append(l)
        for v in visits[[i,j,k]]:groups['visit',v].append(l)
    a=np.zeros((len(groups),len(rows)))
    for ix,s in enumerate(groups.values()):a[ix,s]=1
    constr=LinearConstraint(csc_matrix(a),np.zeros(len(groups)),np.ones(len(groups)))
    obj=-np.ones(len(rows))+np.array([r[-1] for r in rows])*1e-5
    res=milp(obj,integrality=np.ones(len(rows)),bounds=Bounds(0,1),constraints=constr)
    if not res.success:raise RuntimeError(res.message)
    chosen=np.flatnonzero(res.x>.5)
    return [rows[i] for i in chosen],len(chosen)


def pair_vectors(pairs,X,rssi):
    left=np.array([k[0] for k in pairs]);right=np.array([k[1] for k in pairs])
    cols={}
    def dist(src,g):
        # Keep separate link-level distances; do not use absolute time, site, anchor coordinates or IDs as pair labels.
        v=np.abs(src[left]-src[right])
        if v.ndim==4:
            link=v.mean(axis=(2,3))
            return np.c_[np.sort(link,axis=1),np.percentile(v,[25,75],axis=(1,2,3)).T]
        return np.c_[np.sort(v,axis=1),np.sqrt(np.mean(v**2,axis=1))]
    cols['rssi']=dist(rssi,'rssi')
    for g in GROUPS:cols[g]=dist(X[g],g)
    return cols


def fit_paired(delta):
    # Penalized conditional logistic model; signed difference compares the same query against 2 candidates.
    m=np.median(abs(delta),axis=0)
    z=np.clip(delta/np.maximum(m,.025),-6,6)
    def obj(w):
        s=z@w
        return np.logaddexp(0,-s).mean()+.35*(w@w)/2,-(z.T@expit(-s))/len(z)+.35*w
    w=minimize(obj,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':60}).x
    return w,m


def score(rows,ts,cap,visits,sites,pairids,vec,strict=False):
    trip=np.array([r[:3] for r in rows]);cells=[{tuple(x) for x in sites[s]} for s in trip]
    captures=[set(cap[s]) for s in trip]
    visits_by=[set(visits[s]) for s in trip]
    keys=[(pairids[tuple(sorted((i,j)))],pairids[tuple(sorted((i,k)))]) for i,j,k in trip]
    a,b=np.asarray(keys).T
    d={g:v[b]-v[a] for g,v in vec.items()}
    modes={'rssi':('rssi',),'active_csi':GROUPS,'rssi_and_csi':('rssi',*GROUPS),**{g:(g,) for g in GROUPS}}
    out=[]
    training_cache={}
    for ix,(i,j,k) in enumerate(trip):
        # Remove all measurements from every cell in either candidate. Training triplets also
        # cannot share a visit or neighboring endpoint even if an endpoint crosses a cell edge.
        held=(cells[ix],visits_by[ix],captures[ix],ts[trip[ix]])
        train=[]
        for n,s in enumerate(trip):
            if cells[n]&held[0] or visits_by[n]&held[1]:continue
            if strict and captures[n]&held[2]:continue
            if np.abs(ts[s,None]-held[3]).min()<2e6:continue
            train.append(n)
        if len(train)<4:continue
        results={}
        for name,groups in modes.items():
            delta=np.concatenate([d[g] for g in groups],axis=1)
            trainkey=(tuple(train),name)
            if trainkey not in training_cache:training_cache[trainkey]=fit_paired(delta[train])
            w,m=training_cache[trainkey]
            s=np.clip(delta[ix]/np.maximum(m,.025),-6,6)@w
            results[name]=float((s>0)+.5*(s==0))
        out.append(dict(index=ix,fit_triplets=len(train),results=results))
    return out


def summary(out,rows,sites,caps):
    if not out:return dict(count=0)
    site=defaultdict(list);cap=defaultdict(list)
    for r in out:
        i,j,k,_=rows[r['index']]
        site[tuple(sites[i])].append(r['results'])
        cap[caps[i]].append(r['results'])
    rng=np.random.default_rng(8212)
    answer={}
    for method in out[0]['results']:
        per_site=[np.mean([r[method] for r in obs]) for obs in site.values()]
        per_cap=[np.mean([r[method] for r in obs]) for obs in cap.values()]
        boot=rng.choice(per_site,(1000,len(site))).mean(1)
        boot_cap=rng.choice(per_cap,(1000,len(cap))).mean(1)
        dif=[np.mean([r[method]-r['rssi'] for r in obs]) for obs in site.values()]
        paired=rng.choice(dif,(1000,len(site))).mean(1)
        answer[method]=dict(wins=float(sum(r['results'][method] for r in out)),cell_macro=float(np.mean(per_site)),
                            site_bootstrap_interval=np.percentile(boot,[2.5,97.5]).tolist() if len(site)>1 else None,
                            capture_bootstrap_interval=np.percentile(boot_cap,[2.5,97.5]).tolist() if len(cap)>1 else None,
                            paired_site_gain_vs_rssi=float(np.mean(dif)),paired_site_gain_interval=np.percentile(paired,[2.5,97.5]).tolist() if len(site)>1 else None,
                            capture_macro=float(np.mean(per_cap)),capture_scores={str(c):float(np.mean([r[method] for r in obs])) for c,obs in cap.items()})
    return dict(count=len(out),query_cells=len(site),query_captures=len(cap),models=answer)


def main():
    ts,xy,cap,sites,rssi,X,marked=load_train();visits=get_visits(ts,xy,cap,sites,marked)
    pairs,counts,dx,dr=build_pairs(ts,xy,cap,sites,rssi,visits)
    # Compute only the pair comparisons referenced by matched triplets.
    matched={b:match(pairs,b,visits,cap,sites,ts,dr) for b in (1,2)}
    needed=sorted({tuple(sorted((r[0],i))) for choices,_ in matched.values() for r in choices for i in r[1:3]})
    pairids={k:i for i,k in enumerate(needed)}
    vs=defaultdict(list)
    for start in range(0,len(needed),24):
        for k,v in pair_vectors(needed[start:start+24],X,rssi).items():vs[k].append(v)
    vec={g:np.concatenate(v) for g,v in vs.items()}
    result=dict(train_epochs=len(ts),all_passes=len(set(visits)),marked_survey_epochs=len(marked),marked_anchor_setups=len(set(marked.values())),
                bands=['0.3 to <1m','1 to <3m','3m and farther'],count_by_band=counts,models={})
    for b,(choices,precount) in matched.items():
        pack,n=packed(choices,visits,sites)
        selected={tuple(r[:3]) for r in pack}
        info=dict(rssi_caliper_dB=CALIPER_DB,eligible_triples_before_visit_collapse=precount,matched_visit_triples=len(choices),
                  maximum_disjoint_with_unique_query_sites=n,median_rssi_mismatch_dB=float(np.median([r[-1] for r in choices])),
                  packed_crossfit={})
        for name,strict in (('cell',False),('cell_and_capture',True)):
            out=score(choices,ts,cap,visits,sites,pairids,vec,strict)
            packed_out=[r for r in out if tuple(choices[r['index']][:3]) in selected]
            info[name]=summary(out,choices,sites,cap)
            info['packed_crossfit'][name]=summary(packed_out,choices,sites,cap)
            feasible=[choices[r['index']] for r in out]
            audit_pack,n_feasible=packed(feasible,visits,sites)
            chosen_feasible={tuple(row[:3]) for row in audit_pack}
            info['packed_crossfit'][name+'_eligible_repack']=summary([r for r in out if tuple(choices[r['index']][:3]) in chosen_feasible],choices,sites,cap)
            assert info['packed_crossfit'][name+'_eligible_repack']['count']==n_feasible
            with (OUT/f'band{b}-{name}.csv').open('w') as f:
                w=csv.writer(f);w.writerow(['query_elapsed_us','near_elapsed_us','control_elapsed_us','query_visit','near_visit','control_visit','query_capture','query_cell_x','query_cell_y','near_m','control_m','rssi_delta_db','fit_count','in_disjoint_packing','rssi_win','csi_win','combined_win',*[g+'_win' for g in GROUPS]])
                for r in out:
                    i,j,k,g=choices[r['index']]
                    w.writerow([*ts[[i,j,k]],*visits[[i,j,k]],cap[i],*sites[i],dx[i,j],dx[i,k],g,r['fit_triplets'],(i,j,k) in selected,*r['results'].values()])
        result['models'][b]=info
    (OUT/'audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    main()
