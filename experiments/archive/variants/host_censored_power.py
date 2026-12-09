"""Infer link-power maps jointly from reported RSSI and scheduled but undecoded packets."""
import json
from replay_inputs import hop_channel

import numpy as np
import torch
from scipy.special import ndtr, log_ndtr
from scipy.spatial.distance import cdist
from host_spectral import FIELD
from host_ordinal import report
from host_sim_metric import prepared
from host_sweep_displacement import prior_for

OUT=FIELD/'host-censored-power'


def aggregate(d):
    w=d['windows'].numpy();seen=w[..., -1]>0;power=10*w[...,0]-60
    hop=hop_channel(d['t'][:,None]//25000+np.arange(-39,1))
    stats=[]
    for a in range(4):
        live=seen[...,np.arange(4)!=a].any(-1)
        for lo,hi in ((1,4),(5,7),(8,11)):
            m=live&(hop>=lo)&(hop<=hi);ok=m&seen[...,a]
            stats.append(np.stack([m.sum(1),ok.sum(1),(ok*power[...,a]).sum(1),
                                   (ok*power[...,a]**2).sum(1)],1))
    return np.stack(stats,axis=1).astype(np.float64)


def basis(p,knots):
    return np.column_stack([np.ones(len(p)),(p-knots.mean(0))/15,
                            np.exp(-cdist(p,knots,'sqeuclidean')/(2*3.5**2))])


def fit(stats,pos,windows,train,mode):
    cells,idx,n=np.unique(np.floor(pos/2),axis=0,return_inverse=True,return_counts=True)
    knots=np.stack([pos[idx==i].mean(0) for i in range(len(n))])
    wt=torch.tensor(n[idx]**-.7,dtype=torch.float64);wt=wt/wt.mean()
    # Work in 10 dB units above -60 so linear optimization is well conditioned.
    x=torch.tensor(basis(pos,knots));v=torch.tensor(stats)
    trials,hits,db,db2=v.unbind(2)
    sx=(db+60*hits)/10;ss=(db2+120*db+3600*hits)/100
    sigma=torch.nn.Parameter(torch.zeros(12,dtype=torch.float64))
    beta=torch.nn.Parameter(torch.zeros(x.shape[1],12,dtype=torch.float64))
    thresh=torch.nn.Parameter(torch.zeros(12,dtype=torch.float64))
    miss=torch.nn.Parameter(torch.zeros(12,dtype=torch.float64))
    train_win=windows[train];seen=train_win[...,-1]>0
    recv=(seen.sum(-1,keepdims=True)-seen)>0
    ch=np.rint(train_win[...,1]*5+6).astype(int)
    observed=[];group=[];weight=[]
    for a in range(4):
        for b,(lo,hi) in enumerate(((1,4),(5,7),(8,11))):
            row,frame=np.nonzero(recv[...,a]&seen[...,a]&(ch[...,a]>=lo)&(ch[...,a]<=hi))
            observed.extend(train_win[row,frame,a,0]);group.extend([3*a+b]*len(row));weight.extend(wt[row].tolist())
    observed=torch.tensor(observed,dtype=torch.float64)
    group=torch.as_tensor(group);weight=torch.tensor(weight,dtype=torch.float64)
    # Pack received powers by integer dBm: sufficient to evaluate the probit detection term.
    bins=torch.round(observed*10).long()+110
    assert int(bins.min())>=0 and int(bins.max())<200
    hist=torch.bincount(group*200+bins,weights=weight,minlength=2400).reshape(12,200)
    powers=(torch.arange(200,dtype=torch.float64)-110)/10
    opt=torch.optim.Adam([beta,sigma,thresh,miss],lr=.035)
    denominator=(wt[:,None]*trials).sum()
    for step in range(245):
        if step==175:opt.param_groups[0]['lr']=.014
        mu=x@beta
        sd=.18+1.0*torch.sigmoid(sigma)
        dropout=.005+.4*torch.sigmoid(miss)
        threshold=-3.5+2.5*torch.sigmoid(thresh)
        loss=hits*sd.log()+(ss-2*mu*sx+hits*mu**2)/(2*sd**2)
        if mode=='censored':
            pd=(1-dropout)*torch.special.ndtr((mu-threshold)/torch.sqrt(sd**2+.32**2))
            loss-=hits*torch.log1p(-dropout)+(trials-hits)*torch.log1p(-pd.clamp(max=1-1e-9))
            recv_ll=(hist*torch.special.log_ndtr((powers[None]-threshold[:,None])/.32)).sum()
        else:
            loss-=hits*torch.log1p(-dropout)+(trials-hits)*dropout.log()
            recv_ll=0.
        obj=((loss*wt[:,None]).sum()-recv_ll)/denominator+.004*beta[1:].square().sum()/12+.0003*thresh.square().mean()
        opt.zero_grad();obj.backward();opt.step()
    return dict(knots=knots,beta=beta.detach().numpy(),sd=sd.detach().numpy(),drop=dropout.detach().numpy(),
                threshold=threshold.detach().numpy(),censored=mode=='censored')


def likelihood(model,positions,table):
    mu=basis(positions,model['knots'])@model['beta']
    s=model['sd'];floor=model['drop'];thr=model['threshold']
    n,k,db,sq=table.T
    sy=(db+60*k)/10;sy2=(sq+120*db+3600*k)/100
    gaussian=-.5*(sy2-2*sy*mu+k*mu**2)/s**2-k*np.log(s)
    pd=(1-floor)*ndtr((mu-thr)/np.sqrt(s**2+.32**2)) if model['censored'] else 1-floor
    # Conditional on specific reported powers, their detection term is constant over candidate positions.
    return (gaussian+k*np.log1p(-floor)+(n-k)*np.log1p(-pd)).sum(1)


def validation_ll(model,positions,tables,windows,ids,power):
    value=np.array([likelihood(model,positions[i:i+1],tab)[0] for i,tab in enumerate(tables)])
    if power and model['censored']:
        x=windows[ids];hit=x[..., -1]>0;ch=np.rint(x[...,1]*5+6).astype(int)
        for a in range(4):
            live=hit[...,np.arange(4)!=a].any(-1)
            for b,(lo,hi) in enumerate(((1,4),(5,7),(8,11))):
                selected=live&hit[...,a]&(ch[...,a]>=lo)&(ch[...,a]<=hi)
                value+=np.sum(selected*log_ndtr((x[:,:,a,0]-model['threshold'][3*a+b])/.32),axis=1)
    return value


def audit(d,train,tables):
    xy=d['xy'][train].numpy();t=d['t'][train];w=d['windows'].numpy()
    cells,inv=np.unique(np.floor(xy/4),axis=0,return_inverse=True)
    fold=np.random.default_rng(7403).permutation(len(cells))[inv]%4
    delta=np.zeros(len(t))
    for j in range(4):
        q=np.flatnonzero(fold==j);s=np.flatnonzero((fold!=j)&(abs(t[:,None]-t[q]).min(1)>=1e6))
        scores=[]
        for mode in ('independent','censored'):
            model=fit(tables[train[s]],xy[s],w,train[s],mode)
            scores.append(validation_ll(model,xy[q],tables[train[q]],w,train[q],True))
        delta[q]=(scores[1]-scores[0])/np.maximum(tables[train[q],:,0].sum(1),1)
    percell=np.bincount(inv,weights=delta)/np.bincount(inv)
    return dict(cells=len(cells),cell_mean_gain_nats_per_opportunity=float(percell.mean()),
                positive_cells=int(sum(percell>0)),per_fold=[float(delta[fold==j].mean()) for j in range(4)])


def decode(models,rows,prior,gains):
    pos=models[0]['knots'];axes=[np.arange(v.min()-9,v.max()+9,.30) for v in pos.T]
    grid=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
    updates={g:[] for g in gains}
    for tab,p in zip(rows,prior):
        ll=likelihood(models[1],grid,tab)-likelihood(models[0],grid,tab)
        # Strength in units of independent observations per observation window.
        ll/=max(1,tab[:,0].sum())
        for g in updates:
            if g==0:updates[g].append(p);continue
            score=-np.sum((grid-p)**2,axis=1)/(2*2.**2)+g*ll
            wt=np.exp(score-score.max());updates[g].append(wt@grid/wt.sum())
    return {k:np.stack(v) for k,v in updates.items()}


def setup(tag):
    d=prepared(chrono=tag=='chronology')
    tr=np.flatnonzero((d['role']=='train')&~d['pseudo'])
    va,e=[np.flatnonzero(d['role']==r) for r in ('validation','test')]
    assert abs(d['t'][tr,None]-d['t'][np.r_[va,e]]).min()>=1e6
    return d,tr,va,e,aggregate(d)


def models_for(d,tr,tabs):
    return [fit(tabs[tr],d['xy'][tr].numpy(),d['windows'].numpy(),tr,mode) for mode in ('independent','censored')]


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1)
    d,tr,va,e,tabs=setup('spatial')
    check=audit(d,tr,tabs)
    (OUT/'training-audit.json').write_text(json.dumps(check,indent=2)+'\n');print(check,flush=True)
    if check['cell_mean_gain_nats_per_opportunity']<=0:return
    model=models_for(d,tr,tabs)
    base=prior_for('spatial',d,va)
    candidates=[dict(gain=g,val=report(v,d['xy'][va].numpy())) for g,v in decode(model,tabs[va],base,(0.,15.,45.)).items()]
    selected=min(candidates,key=lambda c:c['val']['median_tail_score'])
    (OUT/'selection.json').write_text(json.dumps(dict(selected=selected,candidates=candidates),indent=2)+'\n')
    print('validation',selected['gain'],flush=True)
    if not selected['gain']:return
    for tag in ('spatial','chronology'):
        if tag=='chronology':
            d,tr,va,e,tabs=setup(tag);model=models_for(d,tr,tabs)
        base=prior_for(tag,d,e);gain=selected['gain']
        p=decode(model,tabs[e],base,(gain,))[gain]
        assert len(p)==(38 if tag=='spatial' else 59) and np.isfinite(p).all()
        for i,m in enumerate(model):np.savez_compressed(OUT/f'{tag}-model{i}.npz',**m)
        np.savez_compressed(OUT/f'{tag}.npz',epochs=d['t'][e],truth=d['xy'][e].numpy(),pred=p)
        print(tag,report(p,d['xy'][e].numpy())['p50'],flush=True)

if __name__=='__main__':
    main()
