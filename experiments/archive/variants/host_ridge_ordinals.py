"""Fit smooth conditional log odds of relative position by antisymmetric random feature maps."""
import json
import numpy as np
from scipy.linalg import solve
from scipy.special import expit
from host_sim_metric import FIELD,prepared
from host_ordinal import inputs,refs,report

OUT=FIELD/"host-ridge-ordinals"
SEED=72355


def pairs(rng,weights,opts,local,n):
    i=rng.choice(len(opts),n,p=weights)
    j=np.array([rng.choice(local[a] if len(local[a]) and k%2==0 else opts[a]) for k,a in enumerate(i)])
    return i,j


def representation(x,train):
    q=np.mean(x[train],axis=0)
    _,s,p=np.linalg.svd(x[train]-q,full_matrices=False)
    return ((x-q)@p[:18].T)/(s[:18]/np.sqrt(len(train))+.2)


def fmap(z,a,b,base,phase,bandwidth):
    xa,xb=z[a],z[b]
    center=(xa+xb)/2
    def single(d):
        h=np.concatenate((d,center,abs(d)),axis=-1)@base
        return np.cos(h/bandwidth+phase)
    dif=(single(xa-xb)-single(xb-xa))/2
    return np.column_stack((dif,(xa-xb)*.22))


def train(x,xy,t,width):
    rng=np.random.default_rng(SEED);tr=np.arange(len(x))
    w,pairs0,local=refs(xy,t)
    i,j=pairs(rng,w,pairs0,local,16000)
    base=rng.normal(0,1/np.sqrt(54),(54,256));phase=rng.uniform(-np.pi,np.pi,256)
    phi=fmap(x,i,j,base,phase,width)
    dy=xy[i]-xy[j]
    # Fitted slope for each axis separately, directly using logistic Brier/score
    # at zero threshold. Ridge stabilizes highly dependent pair samples.
    penalty=8.
    coeff=[];bfit=[]
    for k in range(2):
        target=expit(dy[:,k]/.7)
        beta=np.zeros(phi.shape[-1])
        for _ in range(7):
            prob=expit(phi@beta)
            var=np.clip(prob*(1-prob),.002,.25)
            jac=phi.T@(var[:,None]*phi)+np.eye(len(beta))*penalty
            grad=phi.T@(target-prob)-penalty*beta
            beta+=solve(jac,grad,assume_a="pos")
        coeff.append(beta)
        reg=np.eye(phi.shape[1])*14
        beta2=solve(phi.T@phi+reg,phi.T@dy[:,k],assume_a="pos")
        for _ in range(3):
            wr=1/np.maximum(abs(phi@beta2-dy[:,k])/2.,1)
            beta2=solve(phi.T@(wr[:,None]*phi)+reg,phi.T@(wr*dy[:,k]),assume_a="pos")
        bfit.append(beta2)
    return base,phase,np.stack(coeff,axis=1),np.stack(bfit,axis=1),w


def guess(z,query,tr,trxy,model,bw):
    base,phase,coeff,offcoef,w=model; result=[]
    for i in query:
        ph=fmap(z,np.full(len(tr),i),tr,base,phase,bw)
        sig=expit(ph@coeff);off=ph@offcoef;p=[]
        for k in range(2):
            grid=np.arange(trxy[:,k].min()-8,trxy[:,k].max()+8,.1)
            delta=grid[:,None]-trxy[:,k]
            align=expit(delta)*sig[:,k]+expit(-delta)*(1-sig[:,k])
            score=(-np.log(np.maximum(align,1e-8))+.15*np.log1p(.5*((delta-off[:,k])/2.5)**2))@w
            p.append(grid[score.argmin()])
        result.append(p)
    return np.array(result)


def main():
    OUT.mkdir(exist_ok=True)
    for tag in ("spatial","chronology"):
        d=prepared(chrono=tag=="chronology")
        tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"]);v,e=[np.flatnonzero(d["role"]==r) for r in ("validation","test")]
        z=representation(inputs(d,tr).numpy(),tr)
        xy=d["xy"][tr].numpy()
        with np.load(FIELD/"host-motion-experts"/(tag+".npz")) as f: prior=dict(f)
        opts=(.7,1.4,2.8) if tag=="spatial" else (recipe["width"],)
        saved={}
        for bw in opts:
            model=train(z[tr],xy,d["t"][tr],bw)
            saved[bw]=guess(z,np.r_[v,e],tr,xy,model,bw)
        if tag=="spatial":
            choices=[]
            for bw,p in saved.items():
                for k in (0.,.33,.67,1.):
                    q=p[:len(v)]*k+prior["val_pred"]*(1-k)
                    choices.append(dict(width=bw,fraction=k,val=report(q,prior["val_truth"])))
            recipe=min(choices,key=lambda c:c["val"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=recipe,candidates=choices),indent=2))
        p=recipe["fraction"]*saved[recipe["width"]][-len(e):]+(1-recipe["fraction"])*prior["pred"]
        met=report(p,prior["truth"])
        np.testing.assert_array_equal(prior["epochs"],d["t"][e])
        (OUT/(tag+".json")).write_text(json.dumps(met,indent=2))
        np.savez_compressed(OUT/(tag+".npz"),epochs=prior["epochs"],truth=prior["truth"],pred=p)
        print(tag,recipe,met,flush=True)

if __name__=="__main__":main()
