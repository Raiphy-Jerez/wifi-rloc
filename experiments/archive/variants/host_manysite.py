"""Pretrain site-conditioned attention across full multi-transect surveyed simulations."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.distance import cdist

from simulator.rf_channel import RFEnvironment
from host_sim_metric import FIELD,packet_features
from host_context import field_load,scalers,scale,summaries,report

OUT=FIELD/"host-manysite"
SITES=54
SEEDS=(411,771)
VISITS=3
ROWS=5


def simulate(site_id):
    rng=np.random.default_rng(92791+site_id)
    edge=rng.uniform(14,24,2)
    anchors=np.array([[0,0,0],[edge[0],0,0],[0,edge[1],0],[*edge,0]])
    anchors[:,:2]+=rng.uniform(-1.5,1.5,(4,2))
    ordered=np.argsort(anchors[:,1]); order=np.r_[ordered[:2][np.argsort(anchors[ordered[:2],0])],
                                           ordered[2:][np.argsort(anchors[ordered[2:],0])]]
    env=RFEnvironment(rng,anchors,rng.choice(["open","moderate","clutter"],p=[.4,.45,.15]),"full")
    env.tx_gain[:4]+=rng.normal(0,2,4)
    # One spatial shadow process and one reflector/antenna/front-end realization per entire site.
    waves=rng.normal(0,.19,(4,6,2));phase=rng.uniform(-np.pi,np.pi,(4,6));power=rng.uniform(.3,1.35,(4,6))
    blocker=rng.uniform(.5,5.,4)
    # The 25 row/column intersections span a margin outside the site's nominal rectangle.
    # Each row is a trajectory with five nonoverlapping one-second segments sampled at 5 sites.
    margin=rng.uniform(2.5,6.)
    drift=rng.uniform(-.7,.7,2)
    path=[]
    nodes=np.array(np.meshgrid(np.linspace(-margin,edge[0]+margin,ROWS),
                             np.linspace(-margin,edge[1]+margin,ROWS),indexing="xy")).transpose(1,2,0)
    nodes+=rng.normal(0,.55,nodes.shape)
    for visit in range(VISITS):
        rows = nodes if visit%2==0 else nodes.transpose(1,0,2)
        for line in rng.permutation(ROWS):
            row=rows[line]
            forward=bool(rng.integers(2))
            if not forward:row=row[::-1]
            direction=row[-1]-row[0];direction/=np.linalg.norm(direction)
            visit_yaw=rng.uniform(-np.pi,np.pi)
            heading=np.arctan2(direction[1],direction[0])
            height=rng.uniform(.7,1.9)
            for station,base in enumerate(row):
                # Revisit near each survey station, often displaced from the original point.
                point=base+rng.normal(0,1.05,2)
                t=np.arange(40)/40
                speed=rng.uniform(.2,2.0)
                xy=point+(t[:,None]-.5)*speed*direction+np.sin(t[:,None]*np.pi)*drift*.18
                yaw=heading+visit_yaw+rng.normal(0,.2)+np.sin(t*np.pi)*rng.uniform(-.3,.3)
                roll=rng.normal(0,.15);pitch=rng.normal(0,.15)
                channels=(np.arange(40)+rng.integers(11))%11+1
                raw=np.zeros((40,4,256),np.int8);mask=np.zeros((40,4),bool)
                meta=np.zeros((40,4,1),np.float32)
                for i in range(40):
                    az=np.arctan2(anchors[:,1]-xy[i,1],anchors[:,0]-xy[i,0])
                    shadow=(power*np.cos(waves@xy[i]+phase)).sum(1)-blocker*np.maximum(0,-np.cos(az-yaw[i]))
                    for a in range(4):
                        iq,rssi,noise,ok=env.channel(a,np.r_[xy[i],height],(roll,pitch,yaw[i]),channels[i],
                                                     (visit*ROWS+line)*30+station*4+t[i])
                        raw[i,a]=iq;meta[i,a,0]=(rssi+shadow[a])/100;mask[i,a]=ok
                d=dict(raw=raw,length=np.full((40,4),256),mask=mask,channel=channels,meta=meta)
                vec,valid=packet_features(d)
                if valid[-16:].any(0).all():
                    path.append((visit,line,station,summaries(vec[:,order][None])[0],xy[-1],anchors[order,:2]))
    return path


def bank():
    path=OUT/"sites.npz"
    if not path.exists():
        with ProcessPoolExecutor(max_workers=8) as pool:
            scenes=list(pool.map(simulate,range(SITES)))
        labels=[];vis=[];rows=[];station=[];x=[];y=[];anchors=[]
        for s,items in enumerate(scenes):
            for v,l,node,f,xy,site in items:
                labels.append(s);vis.append(v);rows.append(l);station.append(node);x.append(f);y.append(xy);anchors.append(site)
        np.savez_compressed(path,site=labels,visit=vis,line=rows,node=station,x=x,y=y,anchors=anchors)
    with np.load(path) as f:return dict(f)


class Localizer(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.anchor=nn.Sequential(nn.Linear(n,40),nn.SiLU(),nn.Linear(40,16),nn.LayerNorm(16))
        self.fuse=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,48))
        self.attention=nn.Linear(48,48)
        self.offset=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,8))
        self.head=nn.Sequential(nn.Linear(48,16),nn.SiLU(),nn.Linear(16,4))
        self.temp=nn.Parameter(torch.full((4,),-.8))

    def forward(self,x,context,query,y,weights=None):
        z=self.fuse(self.anchor(x[torch.cat((context,query))]).flatten(1))
        sup,q=z[:len(context)],z[len(context):]
        keys=F.normalize(self.attention(sup).reshape(-1,4,12),dim=-1)
        queries=F.normalize(self.attention(q).reshape(-1,4,12),dim=-1)
        logits=(torch.einsum("qhd,shd->qhs",queries,keys)-1)/(.02+.15*torch.sigmoid(self.temp)[None,:,None])
        if weights is not None:logits=logits+weights[None,None,:]
        att=logits.softmax(-1)
        delta=q[:,None]-sup[None]
        pair=torch.cat([delta, abs(delta)],axis=-1)
        offset=self.offset(pair).reshape(len(q),len(sup),4,2).transpose(1,2)
        value=y[context][None,None]+3*torch.tanh(offset)
        output=(att[...,None]*value).sum(2)
        return (output*self.head(q).softmax(1)[...,None]).sum(1),logits.mean(1)


def task_loss(model,x,xy,ctx,q,weight=None):
    guess,logits=model(x,ctx,q,xy,weight)
    teacher=(-torch.cdist(xy[q],xy[ctx]).square()/(2*2**2)).softmax(1)
    return F.smooth_l1_loss(guess,xy[q],beta=2)+.18*(-teacher*logits.log_softmax(1)).sum(1).mean()


def sample_scene(data,rng,sites):
    site=rng.choice(sites);visit=rng.integers(VISITS)
    target=np.flatnonzero((data["site"]==site)&(data["visit"]==visit))
    support=np.flatnonzero((data["site"]==site)&(data["visit"]!=visit))
    return rng.choice(support,size=min(len(support),rng.integers(12,34)),replace=False),rng.choice(target,size=min(10,len(target)),replace=False)


def pretrain(data,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    train_sites=np.flatnonzero(np.arange(SITES)%9>=2);val_sites=np.arange(0,SITES,9);test_sites=np.arange(1,SITES,9)
    scaled=np.empty_like(data["x"])
    # Per-site scaling based on independent support visits at evaluation time.
    # Use global simulation-train statistics here, with gains randomized in training.
    mid,sd=scalers(data["x"][np.isin(data["site"],train_sites)])
    x=scale(data["x"],mid,sd);y=torch.tensor(data["y"],dtype=torch.float32)
    net=Localizer(x.shape[-1]);init={n:v.detach().clone() for n,v in net.state_dict().items()}
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.008);best=None
    raw=None
    for step in range(1001):
        if step in (0,300,650,1000):
            rr=np.random.default_rng(311);errors=[]
            with torch.no_grad():
                for _ in range(120):
                    ctx,q=sample_scene(data,rr,val_sites)
                    p,_=net(x,torch.tensor(ctx),torch.tensor(q),y)
                    errors.extend(torch.linalg.norm(p-y[q],dim=-1).tolist())
            met=float(np.mean(errors))
            if step==0:raw=met
            if step and (best is None or met<best[0]):
                best=met,step,{n:v.detach().clone() for n,v in net.state_dict().items()}
        if step==1000:break
        loss=0.
        for _ in range(3):
            c,q=sample_scene(data,rng,train_sites)
            loss+=task_loss(net,x,y,torch.tensor(c),torch.tensor(q))/3
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
    net.load_state_dict(best[2])
    errors=[];random_errors=[]
    random_net=Localizer(x.shape[-1]);random_net.load_state_dict(init)
    rr=np.random.default_rng(671)
    with torch.no_grad():
        for _ in range(150):
            ctx,q=sample_scene(data,rr,test_sites)
            for model,series in ((net,errors),(random_net,random_errors)):
                p,_=model(x,torch.tensor(ctx),torch.tensor(q),y)
                series.extend(torch.linalg.norm(p-y[q],dim=-1).tolist())
    return init,best[2],dict(validation_initial_mean=raw,validation_trained_mean=best[0],
                             synthetic_test_initial_mean=float(np.mean(random_errors)),synthetic_test_mean=float(np.mean(errors)),
                             selected_step=best[1],test_sites=len(test_sites))


def adapt(data,state,seed,held,steps):
    x,y,t,pseudo,roles=data;tr=np.flatnonzero(roles=="train")
    ctr,sd=scalers(x[tr]);xx=scale(x,ctr,sd);yy=torch.tensor(y,dtype=torch.float32)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Localizer(x.shape[-1]);net.load_state_dict(state)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.008)
    cells=np.floor(y[tr]/2);unique,inv=np.unique(cells,axis=0,return_inverse=True)
    w=np.log(np.where(pseudo[tr],.35,1.)/np.sqrt(np.bincount(inv)[inv]))
    dt=np.abs(t[tr,None]-t[tr]);space=cdist(y[tr],y[tr])
    disjoint=(dt>=1.05e6)&(space>=.65)
    measured=np.flatnonzero(~pseudo[tr]);pred={}
    assert np.min(np.abs(t[held,None]-t[tr]))>=1.e6-1.
    for step in range(max(steps)+1):
        if step in steps:
            with torch.no_grad():
                pp=[]
                for h in np.array_split(held,max(1,len(held)//12)):
                    pp.append(net(xx,torch.tensor(tr),torch.tensor(h),yy,torch.tensor(w,dtype=torch.float32))[0].numpy())
                pred[step]=np.concatenate(pp)
        if step==max(steps):break
        qcells=rng.choice(len(unique),5,replace=False)
        q=measured[np.isin(inv[measured],qcells)]
        if len(q)>12:q=rng.choice(q,12,replace=False)
        ok=np.flatnonzero((~np.isin(inv,qcells))&disjoint[q].all(0))
        if len(q)==0 or len(ok)<12:continue
        c=rng.choice(ok,min(len(ok),100),replace=False)
        loss=task_loss(net,xx,yy,torch.tensor(tr[c]),torch.tensor(tr[q]),torch.tensor(w[c],dtype=torch.float32))
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
    return pred


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    synth=bank()
    init={};trained={};aud={}
    for seed in SEEDS:
        init[seed],trained[seed],aud[seed]=pretrain(synth,seed)
    audit=dict(corpus=dict(sites=SITES,training=42,validation=6,test=6,visits=VISITS,transects=ROWS,stations=ROWS,
                           windows=len(synth["x"]),mean_coverage_m=np.mean([np.ptp(synth["y"][synth["site"]==s],axis=0)
                                                                        for s in range(SITES)],axis=0).tolist()),
               seeds=aud)
    (OUT/"simulation.json").write_text(json.dumps(audit,indent=2))
    vdata=field_load(False);vt=np.flatnonzero(vdata[-1]=="validation");yval=vdata[1][vt]
    selectors={};val_preds={}
    for mode,weights in (("synthetic",trained),("scratch",init)):
        predictions=[adapt(vdata,weights[s],s,vt,(75,250,600)) for s in SEEDS]
        vals={k:np.mean([p[k] for p in predictions],0) for k in (75,250,600)}
        k=min(vals,key=lambda k:report(vals[k],yval)["median_tail_score"])
        val_preds[mode]=vals[k]
        selectors[mode]=dict(steps=k,validation=report(vals[k],yval))
    (OUT/"selection.json").write_text(json.dumps(selectors,indent=2))
    summary={}
    for part,src in (("spatial",vdata),("chronology",field_load(True))):
        held=np.flatnonzero(src[-1]=="test")
        tv=src[2][held];yy=src[1][held]
        payload=dict(epochs=tv,truth=yy)
        summary[part]={}
        for mode,weights in (("synthetic",trained),("scratch",init)):
            k=selectors[mode]["steps"]
            estimate=np.mean([adapt(src,weights[s],s,held,(k,))[k] for s in SEEDS],0)
            payload[mode]=estimate;summary[part][mode]=report(estimate,yy)
        if part=="spatial":payload.update(val_epochs=vdata[2][vt],val_truth=yval,val_pred=val_preds["synthetic"])
        np.savez_compressed(OUT/f"{part}.npz",**payload)
    (OUT/"results.json").write_text(json.dumps(summary,indent=2))
    print(audit,selectors,summary,flush=True)


if __name__=="__main__":
    main()
