"""Marginalize a shared latent body-shadow angle independent of vehicle motion."""
import json
from collections import Counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
import torch

from host_sim_metric import prepared,FIELD
from host_ordinal import report


OUT=FIELD/"host-body-shadow"
ANGLES=np.arange(32)*2*np.pi/32


def observations(w):
    # Simultaneously observed packets allow a common-gain interpretation.
    signal=np.asarray(w)[...,0]*10-60
    mask=np.asarray(w)[...,-1]>0
    co=mask.all(-1)
    aggregate=[]
    for i in range(len(w)):
        if co[i].sum()>=3:
            aggregate.append(np.median(signal[i,co[i]],axis=0))
        else:
            aggregate.append([np.median(signal[i,mask[i,:,a],a]) for a in range(4)])
    return np.array(aggregate,dtype=float),co.sum(-1)


def design(xy,anchors):
    d=anchors[None]-xy[:,None]
    ranges=np.sqrt((d*d).sum(-1)+1.5**2)
    loss=-10*np.log10(ranges)
    bearing=np.arctan2(d[...,1],d[...,0])[:,None,:]
    az=bearing-ANGLES[None,:,None]
    terms=np.stack((np.cos(az),np.sin(az),np.cos(2*az),np.sin(2*az)),axis=-1)
    return loss,terms


def fit(xy,rssi,anchor,with_shadow):
    radial,f=design(xy,anchor)
    cells=list(map(tuple,np.floor(xy/2)))
    ct=Counter(cells)
    weight=np.array([1/np.sqrt(ct[c]) for c in cells])
    weight/=weight.mean()
    tx=torch.tensor(rssi,dtype=torch.float32);x=torch.tensor(radial,dtype=torch.float32);basis=torch.tensor(f,dtype=torch.float32)
    w=torch.tensor(weight,dtype=torch.float32)
    offset=torch.nn.Parameter(torch.tensor(np.median(rssi-2*radial,axis=0),dtype=torch.float32))
    beta=torch.nn.Parameter(torch.zeros(4))
    # Positive first cosine fixes the arbitrary global angle gauge.
    amp=torch.nn.Parameter(torch.tensor([.3,.0,.15,-.1]))
    logs=torch.nn.Parameter(torch.full((4,),-.2))
    gen_gain=torch.nn.Parameter(torch.tensor(-.4))
    opt=torch.optim.Adam([offset,beta,amp,logs,gen_gain],lr=.035)
    for step in range(320):
        exponent=1.+3.5*beta.sigmoid()
        sigma=1.+7*logs.sigmoid()
        gain=.3+4*gen_gain.sigmoid()
        h=torch.stack((9*amp[0].sigmoid(),0*amp[1],6*amp[2].tanh(),6*amp[3].tanh()))
        if not with_shadow:h=0*h
        mu=offset+x*exponent
        delta=tx[:,None]-mu[:,None]-(basis@h)
        cov=torch.diag(sigma.square())+gain.square()*torch.ones((4,4))
        iv=torch.linalg.inv(cov)
        ll=-.5*torch.einsum("nha,ab,nhb->nh",delta,iv,delta)
        loss=-(w*torch.logsumexp(ll,dim=1)).mean()+.5*torch.logdet(cov)
        loss+=.04*((exponent-2.4)**2).mean()+.003*h.square().sum()
        opt.zero_grad();loss.backward();opt.step()
    return dict(offset=offset.detach().numpy(),exponent=exponent.detach().numpy(),harmonics=h.detach().numpy(),
                covariance=cov.detach().numpy())


def grid_model(grid,anchor,model):
    path,features=design(grid,anchor)
    expected=model["offset"]+path*model["exponent"]
    mean=expected[:,None]+features@model["harmonics"]
    white=np.linalg.inv(np.linalg.cholesky(model["covariance"])).T
    return mean@white,white


def locate(x,grid,data,prior,sigma):
    if sigma==0:return prior.copy()
    mu,white=data
    flat=mu.reshape(-1,4)
    outs=[]
    for signal,p in zip(x,prior):
        # Correlated common-mode gain is integrated analytically and heading is marginalized.
        d2=cdist((signal@white)[None],flat,"sqeuclidean").reshape(len(grid),-1)
        lk=logsumexp(-d2*.5,axis=1)
        if sigma>0:
            lk-=((grid-p)**2).sum(1)/(2*sigma**2)
        prob=np.exp(lk-lk.max())
        outs.append(prob@grid/prob.sum())
    return np.array(outs)


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    result={}
    for part,chrono in (("spatial",False),("chronology",True)):
        d=prepared(chrono=chrono)
        tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"]);te=np.flatnonzero(d["role"]=="test")
        val=np.flatnonzero(d["role"]=="validation")
        xy=d["xy"][tr].numpy()
        site=d["site"][tr[0]].numpy()
        np.testing.assert_allclose(d["site"][tr].numpy(),np.broadcast_to(site,(len(tr),4,2)))
        obs,simultaneous=observations(d["windows"])
        axes=[np.arange(np.floor(v.min())-4,np.ceil(v.max())+4,.40) for v in xy.T]
        grid=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
        prior=FIELD/"host-ordinal"/f"{part}.npz"
        with np.load(prior) as s:
            np.testing.assert_array_equal(s["epochs"],d["t"][te]);pt=s["pred"]
            if not chrono:
                np.testing.assert_array_equal(s["val_epochs"],d["t"][val]);pv=s["val_pred"]
        pars={};grids={}
        for use in ("radial","latent_heading"):
            pars[use]=fit(xy,obs[tr],site,use=="latent_heading")
            grids[use]=grid_model(grid,site,pars[use])
            np.savez_compressed(OUT/f"{part}-{use}.npz",**pars[use])
        if not chrono:
            trial={}
            for use,g in grids.items():
                for sigma in (0,1.25,2.5,5,-1):
                    v=locate(obs[val],grid,g,pv,sigma)
                    trial[(use,sigma)]=dict(model=use,sigma=sigma,validation=report(v,d["xy"][val].numpy()))
            key=min(trial,key=lambda k:trial[k]["validation"]["median_tail_score"])
            constrained=min((k for k in trial if k[0]=="latent_heading" and k[1]!=0),
                            key=lambda k:trial[k]["validation"]["median_tail_score"])
            control=min((k for k in trial if k[0]=="radial" and k[1]!=0),key=lambda k:trial[k]["validation"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(primary=trial[key],best_heading=trial[constrained],radial=trial[control],
                 candidates=list(trial.values())),indent=2)+"\n")
            vp=locate(obs[val],grid,grids[key[0]],pv,key[1])
        truth=d["xy"][te].numpy();out={};rep={}
        for name,(use,scale) in (("selected",key),("heading",constrained),("radial",control),
                                  ("heading_alone",("latent_heading",-1)),("prior",("radial",0))):
            out[name]=locate(obs[te],grid,grids[use],pt,scale);rep[name]=report(out[name],truth)
        archive=dict(epochs=d["t"][te],truth=truth,pred=out["selected"],**out)
        if not chrono:archive.update(val_epochs=d["t"][val],val_truth=d["xy"][val].numpy(),val_pred=vp)
        np.savez_compressed(OUT/f"{part}-predictions.npz",**archive)
        rep["heading_harmonics_db"]=pars["latent_heading"]["harmonics"].tolist()
        rep["median_all_four_coobserved_frames"]=float(np.median(simultaneous[te]))
        rep["using_per_anchor_fallback"]=int((simultaneous[te]<3).sum())
        result[part]=rep
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
