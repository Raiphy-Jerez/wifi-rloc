"""Site-level approximate Bayesian simulation inferred from training-only RF distance summaries."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import cdist
from simulator.rf_channel import RFEnvironment
from host_sim_metric import FIELD,prepared,pack,packet_features
from host_ordinal import SEEDS,Compare,inputs,report
from host_ordinal_sim import field_fit,objective,draw,OUT as PRETRAIN

OUT=FIELD/"host-abc-site"
SIM_SEED=42683
N_PRIOR=12288
KEEP=40
N_WORLD=30


def summaries(xy,dbm,anchors):
    # Robust squared-distance-bin summaries, per-anchor centered strength and
    # coarse angular variation. Training cells are weighted equally via medians.
    horizontal=cdist(xy,anchors)
    dbm=np.atleast_3d(dbm) if dbm.ndim==2 else dbm
    terms=[]
    for a in range(4):
        d=horizontal[:,a]; q=np.quantile(d,[0.,.25,.5,.75,1.])
        for i in range(4):
            valid=(d>=q[i]) & (d<=q[i+1] if i==3 else d<q[i+1])
            terms.append(np.median(dbm[valid,a],axis=0))
        # Equally populated angular bins reduce orientation effects from uneven coverage.
        angle=np.arctan2(xy[:,1]-anchors[a,1],xy[:,0]-anchors[a,0])
        for subset in np.array_split(np.argsort(angle),3):terms.append(np.median(dbm[subset,a],axis=0))
    return np.array(terms)


def observations(ds,tr):
    w=ds["windows"][tr].numpy(); sig=np.where(w[...,-1]>0,w[...,0]*10-60.,np.nan)
    dbm=np.nanmedian(sig,axis=1); xy=ds["xy"][tr].numpy(); site=ds["site"][tr[0]].numpy()
    cell=np.floor(xy/2)
    bins=np.unique(cell,axis=0)
    sites=[];val=[]
    for b in bins:
        ix=(cell==b).all(1)
        sites.append(np.median(xy[ix],axis=0));val.append(np.median(dbm[ix],axis=0))
    return np.array(sites),np.array(val),site


def worlds(seed,n):
    rng=np.random.default_rng(seed)
    return dict(exponent=rng.uniform(1.65,3.4,n),height=rng.uniform(.55,1.65,n),
                reflection=rng.uniform(.12,.85,n),mobile_height=rng.uniform(.7,1.9,n),
                ref_phase=rng.uniform(-.45,.45,n),
                common_gain=rng.normal(-4,5,n),tx=rng.normal(0,3.5,(n,4)),
                spatial_scale=rng.uniform(0.,4.,n),wave=rng.normal(0,.28,(n,4,2,2)),
                phase=rng.uniform(-np.pi,np.pi,(n,4,2)))


def approximate(world,xy,anchors):
    horizontal=cdist(xy,anchors)
    h=world["height"][None,None,:]; mh=world["mobile_height"][None,None,:]
    direct=np.sqrt(horizontal[:,:,None]**2+(h-mh)**2+.02)
    bounce=np.sqrt(horizontal[:,:,None]**2+(h+mh)**2+.02)
    phi=2*np.pi*(bounce-direct)*2.437e9/299792458+world["ref_phase"][None,None,:]
    refl=world["reflection"][None,None,:]*(direct/bounce)**(world["exponent"][None,None,:]/2)
    # Coarse expectation over within-bin path/height jitter broadens two-ray ripples.
    interference=10*np.log10(np.maximum(1+refl**2-1.3*refl*np.cos(phi),.02))
    gain=world["tx"].T[None,:,:]+world["common_gain"]
    shade=np.cos(np.einsum("px,wakx->pawk",xy,world["wave"])+world["phase"].transpose(1,0,2)[None,:,:,:]).sum(3)
    return -36.-10*world["exponent"]*np.log10(direct)+interference+gain+world["spatial_scale"]*shade


def select_worlds(xy,dbm,site,seed,query=False):
    rng=np.random.default_rng(seed)
    world=worlds(seed,N_PRIOR)
    perm=rng.permutation(len(xy))
    # Independent cells of the training subset for a posterior predictive check.
    seen,check=perm[::2],perm[1::2]
    centered=summaries(xy[seen],dbm[seen],site)[:,0]
    check_s=summaries(xy[check],dbm[check],site)[:,0]
    scores=[];validation=[]
    for i in range(0,N_PRIOR,256):
        sub={k:v[i:i+256] for k,v in world.items()}
        prediction=approximate(sub,xy,site)
        t=summaries(xy[seen],prediction[seen],site)-centered[:,None]
        o=summaries(xy[check],prediction[check],site)-check_s[:,None]
        scores.extend(np.sqrt(np.mean(t**2,axis=0)));validation.extend(np.sqrt(np.mean(o**2,axis=0)))
    scores=np.array(scores);validation=np.array(validation)
    choose=np.argsort(scores)[:KEEP]
    audit=dict(prior_n=N_PRIOR,keep=KEEP,training_cells=len(seen),diagnostic_cells=len(check),
               sample_prior_check_RMSE_dB=float(np.median(validation)),sample_ABC_check_RMSE_dB=float(np.median(validation[choose])),
               accepted_summary_rmse_db=np.quantile(scores[choose],[.1,.5,.9]).tolist(),parameters={})
    for key in ("exponent","height","reflection","mobile_height","common_gain","spatial_scale"):
        audit["parameters"][key]=dict(prior_10_50_90=np.quantile(world[key],[.1,.5,.9]).tolist(),
                                     posterior_10_50_90=np.quantile(world[key][choose],[.1,.5,.9]).tolist())
    # Fit only after the predictive diagnostic has evaluated the ABC over untouched training cells.
    target=summaries(xy,dbm,site)[:,0]
    all_scores=[]
    for i in range(0,N_PRIOR,256):
        sub={k:v[i:i+256] for k,v in world.items()}
        all_scores.extend(np.sqrt(((summaries(xy,approximate(sub,xy,site),site)-target[:,None])**2).mean(0)))
    choose=np.argsort(all_scores)[:KEEP]
    return world,choose,audit


def simulate(task):
    seed,pars,site=task;rng=np.random.default_rng(seed)
    anchors=np.c_[site,np.zeros(len(site))]
    env=RFEnvironment(rng,anchors,rng.choice(["open","moderate"]),"full")
    env.exponent=float(pars["exponent"]);env.anchors[:,2]=pars["height"]
    env.ground_gain=float(pars["reflection"]);env.ground_phase=float(pars["ref_phase"])
    env.tx_gain[:4]=pars["tx"];env.rx_gain=float(pars["common_gain"])
    xr=[site[:,a].max()-site[:,a].min() for a in range(2)]
    center=site.mean(0);ep=[]
    # Training trajectories at new, generic points spanning the site and its perimeter.
    for j in range(24):
        pt=center+rng.uniform(-.75,.75,2)*xr
        ang=rng.uniform(-np.pi,np.pi); orient=ang+rng.uniform(-np.pi,np.pi)
        t=np.arange(40)/40.;xy=pt+np.outer(t-.5,[np.cos(ang),np.sin(ang)])*rng.uniform(.2,1.7)
        pos_z=float(pars["mobile_height"]+rng.normal(0,.075))
        r,pit=rng.normal(0,.20,2)
        raw=np.zeros((40,4,256),np.int8);m=np.zeros((40,4),bool);sig=np.zeros((40,4,1),'f')
        ch=(np.arange(40)+rng.integers(11))%11+1
        for i in range(40):
            shade=pars["spatial_scale"]*np.cos(pars["wave"]@xy[i]+pars["phase"]).sum(-1)
            for a in range(4):
                iq,level,noise,ok=env.channel(a,np.r_[xy[i],pos_z],(r,pit,orient+.08*np.sin(t[i]*2)),ch[i],j*4+t[i])
                raw[i,a]=iq;m[i,a]=ok;sig[i,a,0]=(level+shade[a])/100
        v,m=packet_features(dict(raw=raw,length=np.full((40,4),256),mask=m,channel=ch,meta=sig))
        if m[-16:].any(0).all():ep.append((j,xy[-1],v,site))
    return ep


def augment(world,choose,site,part,mode):
    file=OUT/f"{part}-{mode}-worlds.npz"
    if not file.exists():
        rng=np.random.default_rng(SIM_SEED)
        inds=rng.choice(choose,N_WORLD,replace=False)
        tasks=[(SIM_SEED+101*i,{k:v[n] for k,v in world.items()},site) for i,n in enumerate(inds)]
        with ProcessPoolExecutor(max_workers=6) as pool:
            eps=list(pool.map(simulate,tasks))
        rows=[];env=[]
        for sn,ep in enumerate(eps):
            for j,xy,v,anc in ep:
                rows.append((sn*24+j,"train",False,xy,v,anc));env.append(sn)
        ds=pack(rows);np.savez_compressed(file,env=env,**{k:np.asarray(v) for k,v in ds.items()})
    with np.load(file) as data:
        ds=dict(data);env=ds.pop("env")
    for k in ("xy","windows","site"):ds[k]=torch.from_numpy(ds[k]).float()
    tr=np.arange(len(env));x=inputs(ds,tr);xy=ds["xy"]
    pairbank=[]
    for n in np.unique(env):
        ids=np.flatnonzero(env==n);a,b=np.triu_indices(len(ids),1)
        pairbank.append(np.stack([ids[a],ids[b]],1))
    states={}
    for seed in SEEDS:
        torch.manual_seed(seed);net=Compare(x.shape[-1]);net.load_state_dict(torch.load(PRETRAIN/f"comparator-synthetic-{seed}.pt",weights_only=True))
        opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.01);gen=torch.Generator().manual_seed(seed+7);rng=np.random.default_rng(seed+1)
        for _ in range(250):
            a,b=draw(pairbank,rng,192);loss=objective(net,x,xy,a,b,gen)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        states[seed]=net.state_dict()
    return states


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2);results={}
    for part in ("spatial","chronology"):
        ds=prepared(chrono=part=="chronology");tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
        val=np.flatnonzero(ds["role"]=="validation");test=np.flatnonzero(ds["role"]=="test")
        centers,rssi,site=observations(ds,tr)
        world,chosen,audit=select_worlds(centers,rssi,site,SIM_SEED)
        (OUT/f"{part}-abc.json").write_text(json.dumps(audit,indent=2))
        # Require the simulator discrepancy to predict held-back training-cell summaries more closely than the prior.
        if audit["sample_ABC_check_RMSE_dB"]>=audit["sample_prior_check_RMSE_dB"]:
            raise ValueError("Training-only ABC diagnostic failed; site parameters uninformative")
        with np.load(PRETRAIN/f"{part}.npz") as parent:
            np.testing.assert_array_equal(parent["epochs"],ds["t"][test]); baseline=parent["simulated"]
            if part=="spatial": vb=parent["val_simulated"]
        with np.load(FIELD/"host-domain"/("spatial-predictions.npz" if part=="spatial" else "chrono-predictions.npz")) as d:
            control=d["pred"]
            if part=="spatial":vc=d["val_pred"]
        preds=dict(generic=baseline);vpred=dict(generic=vb) if part=="spatial" else {}
        for mode,allowed in (("unconditioned",np.arange(N_PRIOR)),("site_posterior",chosen)):
            states=augment(world,allowed,site,part,mode)
            cache={name:[] for name in ("test","val")}
            queries={"test":test}
            if len(val):queries["val"]=val
            for seed in SEEDS:
                p,_=field_fit(ds,tr,queries,states[seed],seed)
                for name,g in p.items():cache[name].append(g)
            preds[mode]=.75*np.mean(cache["test"],0)+.25*control
            if len(val):vpred[mode]=.75*np.mean(cache["val"],0)+.25*vc
        if part=="spatial":
            metrics={k:report(p,ds["xy"][val].numpy()) for k,p in vpred.items()}
            choice=min(metrics,key=lambda name:metrics[name]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(chosen=choice,validation=metrics),indent=2))
        y=ds["xy"][test].numpy()
        results[part]=dict(chosen=choice,scores={k:report(p,y) for k,p in preds.items()})
        bundle=dict(epochs=ds["t"][test],truth=y,**preds,pred=preds[choice])
        if part=="spatial":bundle.update(val_epochs=ds["t"][val],val_truth=ds["xy"][val].numpy(),val_pred=vpred[choice])
        np.savez_compressed(OUT/f"{part}.npz",**bundle)
        (OUT/"results.json").write_text(json.dumps(results,indent=2))
        print(part,choice,audit["sample_ABC_check_RMSE_dB"],results[part],flush=True)


if __name__=="__main__":
    main()
