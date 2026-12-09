"""Learn comparator support reliability from blocked held-out training neighborhoods."""
import json
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from scipy.linalg import solve
from scipy.special import expit

from host_ordinal import Compare, refs, SEEDS, OUT as ORIGINAL, report
from host_mixture import frozen_features
from host_sim_metric import prepared,FIELD
from combined_history import ROOT

OUT=FIELD/"host-support-reliability"


def input_tensor(blocks,support):
    arrays=[]
    for v in blocks:
        q=np.percentile(v[support],[10,50,90],axis=0)
        arrays.append(np.clip((v-q[1])/np.maximum((q[2]-q[0])/2.56,.05),-5,5))
    return torch.tensor(np.concatenate(arrays,axis=1),dtype=torch.float32)


def fit_inner(x,xy,t,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Compare(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    w,pair,hard=refs(xy,t)
    for step in range(200):
        i=rng.choice(len(x),192,p=w)
        j=np.array([rng.choice(hard[a] if n%2==0 and len(hard[a]) else pair[a]) for n,a in enumerate(i)])
        ins=torch.cat((x[i],x[j]))
        z=net.single(ins+.035*torch.randn_like(ins))
        sign,off,sd=net.compare(z[:len(i)],z[len(i):])
        d=torch.tensor(xy[i]-xy[j],dtype=torch.float32)
        loss=F.binary_cross_entropy_with_logits(sign,(d/.6).sigmoid())+.36*(torch.log(sd)+torch.log1p(.5*((d-off)/sd)**2)).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
    return net


def compare(net,x,q,refs):
    with torch.no_grad():
        z=net.single(x)
        products=[]
        for i in q:
            a,b,c=net.compare(z[i].expand(len(refs),-1),z[refs])
            products.append(np.stack([a.numpy(),b.numpy(),c.numpy()]))
        v=np.stack(products)
    return v[:,0],v[:,1],v[:,2]


def factors(logit,offset,sigma,axis):
    l=logit[:,:,axis];o=offset[:,:,axis];s=sigma[:,:,axis]
    return np.stack([np.log(s),np.clip(abs(l),0,5),abs(o)/10,
                     np.minimum(2,abs(expit(l)-expit(o/1.5))),
                     np.log(s)*np.clip(abs(l),0,5)],axis=-1)


def learn(tr,xpos,t,blocks):
    # Entire 4m neighborhoods withheld from each inner model and scaler. Temporal neighbors purged.
    cells=np.floor(xpos/4).astype(int)
    unique,inv=np.unique(cells,axis=0,return_inverse=True)
    rng=np.random.default_rng(811)
    folds=rng.permutation(len(unique))[inv]%5
    ysum=np.zeros_like(xpos,dtype=float)
    cnt=np.zeros(len(tr),float)
    predictors=[[],[]]; response=[[],[]]; casew=[]
    for fold in range(5):
        qi=np.flatnonzero(folds==fold)
        eligible=np.min(abs(t[:,None]-t[qi]),axis=1)>=1e6
        si=np.flatnonzero((folds!=fold)&eligible)
        assert set(map(tuple,cells[qi])).isdisjoint(set(map(tuple,cells[si])))
        assert np.min(abs(t[qi,None]-t[si]))>=1e6
        x=input_tensor(blocks,tr[si])
        net=fit_inner(x[tr[si]],xpos[si],t[si],SEEDS[fold%2])
        l,o,s=compare(net,x,tr[qi],tr[si])
        actual=xpos[qi,None,:]-xpos[si]
        # Squared loss is clipped to limit dominance by gross comparator errors.
        cost=np.log1p(.5*((actual-o)/3)**2)+.5*np.abs(expit(l)-expit(actual/.6))
        qcells=list(map(tuple,np.floor(xpos[qi]/2)));qcount=Counter(qcells)
        wi=np.array([1/qcount[c] for c in qcells]);wi/=wi.sum()
        ysum[si]+=(cost*wi[:,None,None]).sum(0)
        cnt[si]+=1
        casew.extend(np.repeat(wi/len(si),len(si)))
        for a in range(2):
            predictors[a].append(factors(l,o,s,a).reshape(-1,5))
            response[a].extend(cost[:,:,a].ravel())
    anchor_cost=(ysum+np.median(ysum[cnt>0]/cnt[cnt>0,None],axis=0)*2)/(cnt[:,None]+2)
    coef=[];centers=[];scales=[]
    sw=np.asarray(casew)/sum(casew)
    for a in range(2):
        z=np.concatenate(predictors[a])
        y=np.array(response[a])
        mean=sw@z
        scale=np.maximum(np.sqrt(sw@(z-mean)**2),.04)
        z=np.clip((z-mean)/scale,-5,5)
        w=solve((z.T*sw)@z+.1*np.eye(z.shape[1]),(z.T*sw)@(y-sw@y),assume_a="pos")
        coef.append(w);centers.append(mean);scales.append(scale)
    return anchor_cost,np.stack(coef),np.stack(centers),np.stack(scales),dict(folds=5,supports=len(tr),
                 min_support_folds=int(cnt.min()),max_support_folds=int(cnt.max()),no_shared_raw_frames=True)


def decode(components,points,w,training,gain):
    l,o,s=components
    rc,coef,center,scale,_=training
    guesses=[]
    for a in range(2):
        loc=np.arange(points[:,a].min()-8,points[:,a].max()+8,.05)
        d=loc[:,None]-points[:,a]
        thresholds=expit(d)
        raw=factors(l,o,s,a)
        adaptive=np.clip((raw-center[a])/scale[a],-5,5)@coef[a]
        penalty=(rc[:,a]-np.median(rc[:,a]))[None,:]+adaptive
        wt=w[None,:]*np.exp(-gain*np.clip(penalty,-1.5,1.5));wt/=wt.sum(1,keepdims=True)
        out=[]
        for j in range(len(l)):
            flags=expit(l[j,:,a])
            sign=-np.log(np.clip(thresholds*flags+(1-thresholds)*(1-flags),.005,1))@wt[j]
            err=(d-o[j,:,a])/np.clip(s[j,:,a],.5,6)
            cost=sign+.22*(np.log1p(.5*err**2)@wt[j])
            out.append(loc[np.argmin(cost)])
        guesses.append(out)
    return np.stack(guesses,axis=1)


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    ordinal=json.loads((ORIGINAL/"selection.json").read_text())["selected"]
    for part,chrono in (("spatial",False),("chronology",True)):
        ds=prepared(chrono=chrono)
        tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
        va=np.flatnonzero(ds["role"]=="validation")
        te=np.flatnonzero(ds["role"]=="test")
        xy=ds["xy"].numpy()
        ts=ds["t"]
        blocks=frozen_features(ds)
        fitting=learn(tr,xy[tr],ts[tr],blocks)
        atomic=input_tensor(blocks,tr)
        refw=refs(xy[tr],ts[tr])[0]
        nets=[]
        for seed in SEEDS:
            net=Compare(atomic.shape[-1])
            net.load_state_dict(torch.load(ORIGINAL/f"{part}-{seed}-{ordinal['step']}.pt",weights_only=True))
            nets.append(net)
        with np.load(FIELD/"host-domain"/("chrono-predictions.npz" if chrono else "spatial-predictions.npz")) as f:
            base=f["pred"];vbase=None if chrono else f["val_pred"]
        fraction=ordinal["ordinal_fraction"]
        if not chrono:
            choices=[]
            cv=[compare(net,atomic,va,tr) for net in nets]
            for gain in (0,.5,1.5,3):
                guess=fraction*np.mean([decode(c,xy[tr],refw,fitting,gain) for c in cv],axis=0)+(1-fraction)*vbase
                met=report(guess,xy[va]);choices.append((met["median_tail_score"],gain,met,guess))
            _,gain,vmet,vpred=min(choices,key=lambda v:v[0])
            (OUT/"selection.json").write_text(json.dumps(dict(gain=gain,validation=vmet,choices=[dict(gain=g,validation=m) for _,g,m,_ in choices]),indent=2))
        else:
            vpred=np.empty((0,2))
        ct=[compare(net,atomic,te,tr) for net in nets]
        def predict(g):
            return fraction*np.mean([decode(c,xy[tr],refw,fitting,g) for c in ct],axis=0)+(1-fraction)*base
        guess=predict(gain)
        with np.load(ORIGINAL/(part+".npz")) as old:
            np.testing.assert_array_equal(old["epochs"],ts[te])
            np.testing.assert_allclose(predict(0),old["pred"],rtol=0,atol=.05)
            original=report(old["pred"],xy[te])
        stats=dict(configured_gain=gain,test=report(guess,xy[te]),original=original,cv=fitting[-1],
                   support_cost_quartiles=np.quantile(fitting[0],[.25,.5,.75],axis=0).tolist())
        (OUT/(part+"-results.json")).write_text(json.dumps(stats,indent=2))
        np.savez_compressed(OUT/(part+"-calibration.npz"),support_ts=ts[tr],support_cost=fitting[0],coefficient=fitting[1],
                            center=fitting[2],scale=fitting[3],gain=gain)
        np.savez_compressed(OUT/(part+"-predictions.npz"),epochs=ts[te],truth=xy[te],pred=guess,val_epochs=ts[va],val_pred=vpred)
        print(part,stats,flush=True)


if __name__=="__main__":
    main()
