"""Training-only revisit test using multiscale phase products invariant to gain and timing slopes."""
import csv
import json
import numpy as np
from host_repeat_site import training
from host_spectral import FIELD, K
from host_visit_identity import packed

OUT=FIELD/'host-phase-closure'
LAGS=((2,4),(3,9),(6,13),(11,17))


def packet_closure(h):
    unit=h/np.maximum(abs(h),1e-12)
    scale=np.maximum(np.mean(abs(h),axis=-1,keepdims=True),1e-9)
    norm=abs(h)/scale
    blocks=[]
    for a,b in LAGS:
        base=K[np.isin(K+a,K)&np.isin(K+b,K)&np.isin(K+a+b,K)]
        idx=[np.searchsorted(K,base+f) for f in (0,a,b,a+b)]
        phase=unit[...,idx[0]]*unit[...,idx[3]]*(unit[...,idx[1]]*unit[...,idx[2]]).conj()
        reliability=np.minimum.reduce([norm[...,i] for i in idx]).clip(0,1)
        for subset in np.array_split(np.arange(len(base)),3):
            weight=reliability[...,subset]
            blocks.append((phase[...,subset]*weight).sum(-1)/np.maximum(weight.sum(-1),1e-10))
    return np.stack(blocks,axis=-1)


def describe():
    rows=training()
    result={}
    for path in dict.fromkeys(r[1] for r in rows):
        with np.load(path) as d:
            raw=d['raw'][:,:4,128:256]
            mask=d['mask'][:,:4]
            ch=d['channel']
        for _,_,t,w,*_ in (r for r in rows if r[1]==path):
            z=(raw[w,...,1::2].astype(np.float32)+1j*raw[w,...,::2])[...,K%64]
            cl=packet_closure(z)
            per=[]
            for channel in range(1,12):
                seen=(ch[w]==channel)[:,None]&mask[w]
                total=seen.sum(0)[:,None]
                per.append(np.where(total>0,(cl*seen[...,None]).sum(0)/np.maximum(total,1),np.nan))
            result[t]=np.stack(per)
    return result


def distance(left,right):
    sq=np.abs(left-right)**2
    # Each of the four antennas has equal weight irrespective of packet dropouts.
    return np.sqrt(np.nanmean(np.nanmean(sq,axis=(0,2))))


def check():
    rng=np.random.default_rng(502)
    z=rng.normal(size=(10,len(K)))+1j*rng.normal(size=(10,len(K)))
    gain=rng.uniform(.1,5,size=(10,1))
    shift=rng.uniform(-4,4,size=(10,1))
    slope=rng.uniform(-.6,.6,size=(10,1))
    invariant=float(np.max(abs(packet_closure(z)-packet_closure(z*gain*np.exp(1j*(shift+slope*K))))))
    assert invariant<1e-10
    h=np.ones(len(K))
    ref=packet_closure(h)
    np.testing.assert_allclose(ref,1)
    two_path=packet_closure(h+.7*np.exp(1j*.15*K))
    sensitivity=float(np.max(abs(ref-two_path)))
    assert sensitivity>.1
    return dict(max_nuisance_change=invariant,max_two_path_change=sensitivity)


def main():
    OUT.mkdir(exist_ok=True)
    result=dict(controls=check(),distance_bands={})
    descr=describe()
    for band in (1,2):
        with (FIELD/'host-visit-identity'/f'band{band}-cell_and_capture.csv').open() as f:
            rows=list(csv.DictReader(f))
        keys=sorted({int(r[s+'_elapsed_us']) for r in rows for s in ('query','near','control')})
        ids={t:i for i,t in enumerate(keys)}
        visits=np.full(len(ids),-1)
        sites=np.zeros((len(ids),2),dtype=int)
        for r in rows:
            for s in ('query','near','control'):
                i=ids[int(r[s+'_elapsed_us'])]
                v=int(r[s+'_visit'])
                assert visits[i] in (-1,v)
                visits[i]=v
            i=ids[int(r['query_elapsed_us'])]
            sites[i]=[int(r['query_cell_x']),int(r['query_cell_y'])]
        items=[(*[ids[int(r[s+'_elapsed_us'])] for s in ('query','near','control')],float(r['rssi_delta_db'])) for r in rows]
        reps,n=packed(items,visits,sites)
        scores=[]
        for i,j,k,gap in reps:
            near=distance(descr[keys[i]],descr[keys[j]])
            far=distance(descr[keys[i]],descr[keys[k]])
            scores.append(dict(query_epoch=keys[i],near_epoch=keys[j],alternative_epoch=keys[k],
                               near_distance=float(near),alternative_distance=float(far),rssi_mismatch_db=gap))
        wins=sum(r['near_distance']<r['alternative_distance'] for r in scores)
        result['distance_bands'][band]=dict(disjoint_triplets=n,nearer_identified=wins,details=scores)
    (OUT/'train-only.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['controls'],[(k,v['nearer_identified'],v['disjoint_triplets']) for k,v in result['distance_bands'].items()],flush=True)

if __name__=='__main__':
    main()
