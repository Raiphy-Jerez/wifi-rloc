"""Fit a per-anchor discrete channel-state likelihood with train-only CSI dictionaries."""
import json
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from host_sim_metric import FIELD,prepared
from host_ordinal import report
from host_link_erasures import prepare as count_links,train_support,predict as from_slots

OUT=FIELD/'host-radio-codebook'
CHANNEL_GROUPS=(range(1,5),range(5,8),range(8,12))


def dictionary(ds,tr,k):
    w=ds['windows'].numpy();seen=w[...,18]>0
    ch=np.rint(w[...,1]*5+6).astype(int)
    fields=(0,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17)
    hists=[];calib={};rng=np.random.default_rng(90631)
    for a in range(4):
        for ci,band in enumerate(CHANNEL_GROUPS):
            use=seen[:,:,a]&np.isin(ch[:,:,a],list(band))
            train_packet=w[tr,:,a][use[tr]][:,fields]
            lo,cen,hi=np.quantile(train_packet,[.1,.5,.9],axis=0)
            scale=np.maximum((hi-lo)/2.56,.07)
            sample=np.clip((train_packet-cen)/scale,-5,5)
            # Equalize weight of RSSI, spectral envelope, within-packet shape and correlation groups.
            metric=np.sqrt(np.r_[2.,.4,.4,.4,.4,np.full(8,.16),np.full(4,.3)])
            sample*=metric
            centers,_=kmeans2(sample,k,iter=26,minit='++',seed=rng)
            spread=max(np.median(cdist(sample,centers,'sqeuclidean').min(1)),.04)
            which=np.where(use)
            rf=np.clip((w[:,:,a][which][:,fields]-cen)/scale,-5,5)*metric
            d=cdist(rf,centers,'sqeuclidean')
            prob=np.exp(-(d-d.min(1,keepdims=True))/max(.02,.65*spread));prob/=prob.sum(1,keepdims=True)
            hist=np.zeros((len(w),k));np.add.at(hist,which[0],prob)
            hists.append(hist)
            for suffix,value in [('center',cen),('scale',scale),('words',centers),('spread',spread)]:
                calib[f'{a}_{ci}_{suffix}']=value
    return np.stack(hists,axis=1),calib


def position(hist,tr,q,xy,prior,width,gains):
    axes=[np.arange(c.min()-9,c.max()+9,.35) for c in xy.T]
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,2)
    _,inv,count=np.unique(np.floor(xy/2),axis=0,return_inverse=True,return_counts=True)
    w=count[inv]**-.7
    global_counts=np.einsum('i,iac->ac',w,hist[tr])+.75
    marginal=global_counts/global_counts.sum(-1,keepdims=True)
    similar=np.exp(-cdist(grid,xy,'sqeuclidean')/(2*width**2))*w[None]
    h=(similar@hist[tr].reshape(len(xy),-1)).reshape(len(grid),*marginal.shape)
    # Empirical Bayes estimate per dictionary; absent support falls back to its marginal.
    p=(h+16*marginal)/(h.sum(-1,keepdims=True)+16)
    ratio=np.log(p/marginal)
    # Keep a band that delivered one packet from dominating a complete channel sweep.
    level=hist[q].sum(-1,keepdims=True)
    obs=hist[q]/np.maximum(level,1)*np.minimum(level/5,1)
    evidence=(obs.reshape(len(q),-1)@ratio.reshape(len(grid),-1).T)/12
    coarse=cdist(prior,grid,'sqeuclidean')/(2*2.15**2)
    bank={}
    for gain in gains:
        if gain==0: bank[gain]=prior;continue
        ll=gain*evidence-coarse
        px=np.exp(ll-ll.max(1,keepdims=True));bank[gain]=(px@grid)/px.sum(1,keepdims=True)
    return bank


def main():
    OUT.mkdir(exist_ok=True)
    for tag in ('spatial','chronology'):
        ds=prepared(chrono=tag=='chronology'); tr=np.flatnonzero((ds['role']=='train')&~ds['pseudo'])
        v,e=[np.flatnonzero(ds['role']==r) for r in ('validation','test')];q=np.r_[v,e] if tag=='spatial' else e
        with np.load(FIELD/'host-motion-experts'/f'{tag}.npz') as a:old=np.r_[a['val_pred'],a['pred']] if tag=='spatial' else a['pred']
        n,k,l=count_links(ds);xy,w,p,_=train_support(ds,tr,n,k,l)
        er=json.loads((FIELD/'host-link-erasures/selection.json').read_text())['selected']
        prior=from_slots(xy,w,p,tr,q,n,k,old,er['width'])[er['gain']]
        with np.load(FIELD/'host-link-erasures'/f'{tag}.npz') as a:
            np.testing.assert_array_equal(ds['t'][e],a['epochs']);np.testing.assert_allclose(prior[-len(e):],a['pred'],atol=1.e-7)
        counts=(8,24) if tag=='spatial' else (cfg['k'],)
        widths=(2.,5.) if tag=='spatial' else (cfg['width'],)
        gains=(0.,2.,7.) if tag=='spatial' else (cfg['gain'],)
        preds={}
        for count in counts:
            h,code=dictionary(ds,tr,count)
            np.savez_compressed(OUT/f'{tag}-{count}.npz',train_epochs=ds['t'][tr],train_xy=xy,train_hist=h[tr],**code)
            for width in widths:
                for gain,pred in position(h,tr,q,xy,prior,width,gains).items():preds[count,width,gain]=pred
        if tag=='spatial':
            records=[dict(k=c[0],width=c[1],gain=c[2],metrics=report(vp[:len(v)],ds['xy'][v].numpy())) for c,vp in preds.items()]
            cfg=min(records,key=lambda o:o['metrics']['median_tail_score'])
            (OUT/'selection.json').write_text(json.dumps(dict(selected=cfg,choices=records),indent=2)+'\n')
        pred=preds[cfg['k'],cfg['width'],cfg['gain']][-len(e):]
        score=report(pred,ds['xy'][e].numpy());(OUT/f'{tag}.json').write_text(json.dumps(score,indent=2)+'\n')
        np.savez_compressed(OUT/f'{tag}.npz',epochs=ds['t'][e],truth=ds['xy'][e].numpy(),pred=pred)
        print(tag,cfg,score,flush=True)

if __name__=='__main__':main()
