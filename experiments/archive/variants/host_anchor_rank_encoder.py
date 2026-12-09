"""Make a site comparator insensitive to channel-dependent receiver gain using robust anchor ranks."""
import json
import numpy as np
import torch
from scipy.stats import rankdata
from host_ordinal import inputs,refs,invert,Compare,report,SEEDS
from host_sim_metric import FIELD,prepared
from torch.nn import functional as F

OUT=FIELD/"host-anchor-ranks"


def rank_feats(dataset):
    x=dataset["windows"].numpy()
    # Use within-frame ranks of four simultaneously visible anchors; the reference
    # trial uses the same gridding and labels. Quantiles ignore absent radios.
    groups=[]
    for low in range(0,len(x),48):
        w=x[low:low+48]; valid=w[...,-1].astype(bool)
        features=w[...,[0,2,3,4,5,14,15,16,17]]
        rr=np.where(valid[...,None],features,np.nan)
        maski=valid[:,:,:,None]&valid[:,:,None,:]
        # Pairwise order probabilities and power gaps for the same physical hop.
        delta=rr[:,:,:,None]-rr[:,:,None,:]
        weak=np.nan_to_num((np.tanh(delta*2)+1)/2)
        vals=np.concatenate([weak,np.nan_to_num(np.log1p(np.abs(delta))*np.sign(delta))],axis=-1)
        c=np.rint(w[...,1]*5+6)
        ch=np.max(np.where(valid,c,0),axis=2)
        case=[]
        for band in ((1,11),(1,3),(4,7),(8,11)):
            chosen=maski&(((ch>=band[0])&(ch<=band[1]))[:,:,None,None])
            n=chosen.sum(1)
            feature=(vals*chosen[...,None]).sum(1)/np.maximum(n,1)[...,None]
            aa,bb=np.triu_indices(4,k=1)
            case.append(feature[:,aa,bb].reshape(len(w),-1))
        groups.append(np.concatenate(case,axis=1))
    return np.concatenate(groups)


def model(d,x,tr,held,steps,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    xy=d["xy"][tr]
    w,glob,hard=refs(xy.numpy(),d["t"][tr])
    net=Compare(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    res={}
    for step in range(1,max(steps)+1):
        ix=rng.choice(len(tr),192,p=w)
        jx=np.array([rng.choice(hard[i] if j%2==0 and len(hard[i]) else glob[i]) for j,i in enumerate(ix)])
        z=net.single(torch.cat((x[tr[ix]],x[tr[jx]]))+.035*torch.randn(384,x.shape[1]))
        logits,off,sig=net.compare(*z.chunk(2))
        delta=xy[ix]-xy[jx]
        loss=F.binary_cross_entropy_with_logits(logits,(delta/.6).sigmoid())+.36*(sig.log()+torch.log1p(.5*((delta-off)/sig)**2)).mean()
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        if step in steps: res[step]=invert(net,x,tr,held,xy.numpy(),w)
    return res


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    for tag in ("spatial","chrono"):
        d=prepared(chrono=tag=="chrono")
        tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        v,e=[np.flatnonzero(d["role"]==r) for r in ("validation","test")]
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if tag=="spatial" else "chronology.npz")) as f: baseline=dict(f)
        original=inputs(d,tr)
        rank=rank_feats(d)
        q=np.quantile(rank[tr],[.1,.5,.9],axis=0)
        z=np.clip((rank-q[1])/np.maximum((q[2]-q[0])/2.56,.08),-5,5)
        _,s,vt=np.linalg.svd(z[tr],full_matrices=False)
        scores=(z@vt[:24].T)/(s[:24]/np.sqrt(len(tr))+.15)
        a=torch.tensor(scores,dtype=torch.float32)
        x=torch.cat((original,a),dim=1)
        epochs=(200,550) if tag=="spatial" else (recipe["epoch"],)
        res=[model(d,x,tr,np.r_[v,e],epochs,seed) for seed in SEEDS]
        ps={k:np.mean([v[k] for v in res],axis=0) for k in epochs}
        if tag=="spatial":
            choices=[]
            for k,p in ps.items():
                for f in (0.,.35,.7,1.):
                    val=f*p[:len(v)]+(1-f)*baseline["val_pred"]
                    choices.append(dict(epoch=k,weight=f,val=report(val,baseline["val_truth"])))
            recipe=min(choices,key=lambda c:c["val"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=recipe,candidates=choices),indent=2))
        p=recipe["weight"]*ps[recipe["epoch"]][-len(e):]+(1-recipe["weight"])*baseline["pred"]
        np.testing.assert_array_equal(d["t"][e],baseline["epochs"])
        m=report(p,baseline["truth"])
        (OUT/(tag+".json")).write_text(json.dumps(m,indent=2))
        np.savez_compressed(OUT/(tag+".npz"),epochs=baseline["epochs"],truth=baseline["truth"],pred=p)
        print(tag,recipe,m,flush=True)

if __name__=="__main__":main()
