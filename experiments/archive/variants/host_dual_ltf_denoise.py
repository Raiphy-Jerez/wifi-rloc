"""Learn training-only LLTF-to-HT amplitude/slope response; fill withheld HT carriers."""
import json
from collections import defaultdict
from unittest.mock import patch
import numpy as np
import torch
from host_spectral import K,load_registry
import host_sim_metric as pipe
from host_ordinal import SEEDS,inputs,report,refs,invert
from host_support_reliability import fit_inner
from host_sweep_displacement import prior_for

OUT=pipe.FIELD/'host-dual-ltf-denoise'
RAW=pipe.packet_features
TARGET=np.isin(K,np.r_[np.arange(-23,-1,4),np.arange(3,26,4)])
LEFT=np.searchsorted(K,K[TARGET]-1)
RIGHT=np.searchsorted(K,K[TARGET]+1)


def groups(d,tr,tag):
    allowed=set(d['t'][tr])
    allrows=[]
    for run,(_,path) in enumerate(load_registry(tag=='chronology')[1]):
        with np.load(path) as f:
            t=f['elapsed_us'];ch=f['channel'];seen=f['mask'][:,:4]; raw=f['raw'][:,:4,:256]
        take=np.zeros(len(t),bool)
        for i in np.flatnonzero(np.isin(t,list(allowed))):
            low=max(i-39,0);gap=np.flatnonzero(np.diff(t[low:i+1])!=25000)
            if len(gap):low+=gap[-1]+1
            take[low:i+1]=True
        for a in range(4):
            for c in range(1,12):
                idx=np.flatnonzero(seen[:,a]&take&(ch==c))
                # Bounded, deterministic sampling over each available capture; no held frames.
                if len(idx)>250:idx=idx[np.linspace(0,len(idx)-1,250,dtype=int)]
                if len(idx):allrows.append((run,a,c,raw[idx,a]))
    return allrows


def spectra(raw):
    z=raw[...,1::2].astype(np.float32)+1j*raw[...,::2].astype(np.float32)
    return z[...,K%64],z[...,64+K%64]


def align(l,h,mask):
    # Only retained HT bins may determine the complex gain or packet slope.
    v=h[...,mask]*l[...,mask].conj()
    k=K[mask]
    consecutive=np.diff(k)==1
    step=v[...,1:]*v[...,:-1].conj()
    weight=np.sqrt(abs(step))
    slope=np.angle((step/(abs(step)+1e-9)*weight)[...,consecutive].sum(-1))
    rot=np.exp(1j*slope[...,None]*K)
    reference=l*rot
    gain=(h[...,mask]*reference[...,mask].conj()).sum(-1)/np.maximum((abs(reference[...,mask])**2).sum(-1),1)
    return reference*gain[...,None]


def fit_templates(rows):
    grouped=defaultdict(list)
    for _,a,c,r in rows:
        l,h=spectra(r);aligned=align(l,h,np.ones(len(K),bool))
        ratio=h*aligned.conj()/np.maximum(abs(aligned)**2,1)
        bad=(abs(aligned)<np.maximum(np.median(abs(aligned),axis=-1,keepdims=True)*.3,1.))
        ratio=np.where(bad,np.nan,ratio)
        grouped[a,c].append(ratio)
    templates={}
    for k,rs in grouped.items():
        r=np.concatenate(rs)
        resp=np.nanmedian(r.real,axis=0)+1j*np.nanmedian(r.imag,axis=0)
        resp=np.where(np.isfinite(resp),resp,1)
        templates[k]=.15+.85*resp
    return templates


def masked_errors(r,template):
    l,h=spectra(r)
    target=h[:,TARGET]
    aligned=align(l*template,h,~TARGET)[:,TARGET]
    xh=(h[:,LEFT]+h[:,RIGHT])/2
    power=np.maximum((abs(target)**2).mean(-1),1)
    def per(pred):
        return (abs(pred-target)**2).mean(-1)/power
    return np.stack([per(xh),per(aligned),per(.5*xh+.5*aligned)],axis=1)


def leave_capture_out(rows):
    byrun={}
    for run in sorted({r[0] for r in rows}):
        templates=fit_templates([r for r in rows if r[0]!=run])
        v=np.concatenate([masked_errors(r,templates[a,c]) for f,a,c,r in rows if f==run])
        byrun[run]=dict(n=len(v),median=np.median(v,axis=0).tolist(),
                        mean_clipped=np.minimum(v,2.).mean(0).tolist(),
                        improved_by_blend=float(np.mean(v[:,2]<v[:,0])))
    return byrun


def corrected(data,templates):
    raw=data['raw'][:,:4,:256]; ht=raw[...,128:].copy().astype(np.float32)
    seen=data['mask'][:,:4];ch=data['channel']
    for a in range(4):
        for c in range(1,12):
            idx=np.flatnonzero(seen[:,a]&(ch==c))
            if not len(idx):continue
            l,h=spectra(raw[idx,a]);align_l=align(l*templates[a,c],h,np.ones(len(K),bool))
            # Limit correction when LTFs disagree strongly. Raw HT bin stays dominant.
            rel=np.mean(abs(align_l-h)**2,axis=-1)/np.maximum(np.mean(abs(h)**2,axis=-1),1)
            weight=.35*np.exp(-4*rel)
            blend=h+weight[:,None]*(align_l-h)
            ht[idx[:,None],a,2*(K%64)]=blend.imag
            ht[idx[:,None],a,2*(K%64)+1]=blend.real
    joined=np.concatenate([raw[...,:128],ht],axis=-1)
    return RAW(dict(raw=joined,mask=data['mask'],meta=data['meta'],channel=ch,length=data['length']))


def control():
    rng=np.random.default_rng(1033);l=rng.normal(size=(23,len(K)))+1j*rng.normal(size=(23,len(K)))
    h=l*(1.7-.2j)*np.exp(1j*.21*K)
    guess=align(l,h,~TARGET)
    np.testing.assert_allclose(guess,h,atol=1e-7)
    h[:,TARGET]+=100
    np.testing.assert_allclose(align(l,h,~TARGET),guess,atol=1e-9)


def setup(tag):
    d=pipe.prepared(chrono=tag=='chronology')
    tr=np.flatnonzero((d['role']=='train')&~d['pseudo'])
    v,e=[np.flatnonzero(d['role']==r) for r in ('validation','test')]
    assert np.min(abs(d['t'][tr,None]-d['t'][np.r_[v,e]]))>=1e6
    rows=groups(d,tr,tag)
    return d,tr,v,e,rows


def train(d,tr,tag,rows):
    templates=fit_templates(rows)
    with patch.object(pipe,'packet_features',lambda data:corrected(data,templates)):
        corrected_data=pipe.prepared(chrono=tag=='chronology')
    np.testing.assert_array_equal(d['t'],corrected_data['t'])
    z=inputs(corrected_data,tr);p=d['xy'][tr].numpy();t=d['t'][tr]
    models=[fit_inner(z[tr],p,t,seed) for seed in SEEDS]
    def both(q):
        pred=np.mean([invert(net,z,tr,q,p,refs(p,t)[0]) for net in models],0)
        with np.load(pipe.FIELD/'host-ordinal'/f'{tag}.npz') as original:
            original_guess=original['standalone'] if np.all(d['role'][q]=='test') else None
        if original_guess is None:
            from host_ordinal import Compare
            x0=inputs(d,tr);p0=[]
            for seed in SEEDS:
                m=Compare(x0.shape[1]);m.load_state_dict(torch.load(pipe.FIELD/'host-ordinal'/f'{tag}-{seed}-200.pt',weights_only=True))
                p0.append(invert(m,x0,tr,q,p,refs(p,t)[0]))
            original_guess=np.mean(p0,axis=0)
        return pred-original_guess
    return both


def main():
    control();OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    d,tr,v,e,rows=setup('spatial')
    audit=leave_capture_out(rows)
    (OUT/'masked-carriers.json').write_text(json.dumps(audit,indent=2)+'\n')
    better=sum(r['mean_clipped'][2]<r['mean_clipped'][0] for r in audit.values())
    print('held-capture masked-carrier gains',better,len(audit),flush=True)
    if better<=len(audit)/2:return
    delta=train(d,tr,'spatial',rows);base=prior_for('spatial',d,v)
    correction=delta(v)
    opts=[dict(gain=g,val=report(base+g*correction,d['xy'][v].numpy())) for g in (0.,.25,.75)]
    c=min(opts,key=lambda x:x['val']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(selected=c,choices=opts),indent=2)+'\n')
    if not c['gain']:return
    for tag in ('spatial','chronology'):
        if tag=='chronology':
            d,tr,v,e,rows=setup(tag);delta=train(d,tr,tag,rows)
        pred=prior_for(tag,d,e)+c['gain']*delta(e)
        np.savez_compressed(OUT/f'{tag}.npz',pred=pred,epochs=d['t'][e],truth=d['xy'][e].numpy())
        print(tag,report(pred,d['xy'][e].numpy())['p50'],flush=True)

if __name__=='__main__':
    main()
