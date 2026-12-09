"""Scale paired site-conditioned pretraining with train-only field calibration."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import cdist
from simulator.rf_channel import RFEnvironment
from host_sim_metric import FIELD,packet_features
from host_context import field_load,scalers,scale,summaries,report
from host_manysite import Localizer,task_loss,adapt
from host_outside import signed_edge_distance

OUT=FIELD/"host-manysite-scale"
SEEDS=(411,771)
COUNT=324


def simulate_site(seed):
    rng=np.random.default_rng(11082751+seed)
    edges=rng.uniform(12,29,2)
    anchor=np.array([[0,0,0],[edges[0],0,0],[0,edges[1],0],[*edges,0]])
    shear=rng.uniform(-.22,.22);theta=rng.uniform(-.3,.3)
    T=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])@np.array([[1.,shear],[0,1]])
    anchor[:,:2]=anchor[:,:2]@T.T+rng.uniform(-1.5,1.5,(4,2))
    env=RFEnvironment(rng,anchor,rng.choice(["open","moderate","clutter"],p=[.45,.4,.15]),"full",
                      dict(path_loss_exponent=[1.7,3.1],independent_loss_probability=[0,.10]))
    env.tx_gain[:4]+=rng.normal(0,1.6,4)
    shadow=rng.uniform(.08,1.6,(4,5));wave=rng.normal(0,.16,(4,5,2));phi=rng.uniform(-3.14,3.14,(4,5))
    blocker=rng.uniform(.5,6.,4)
    order=np.argsort(anchor[:,1]);order=np.r_[order[:2][np.argsort(anchor[order[:2],0])],order[2:][np.argsort(anchor[order[2:],0])]]
    center=anchor[:,:2].mean(0)+rng.normal(0,1.2,2)
    semi=edges*rng.uniform(.45,.8,2)
    targets=[]
    for visit in range(3):
        pts=[];family=[]
        # Survey stops near anchors and offset landmarks; all field labels remain unknown.
        for a in anchor:
            pts.append(a[:2]+rng.normal(0,.4,2));family.append(0)
        for a in range(4):
            p=anchor[a,:2]*.46+center*.54+rng.normal(0,.55,2);pts.append(p);family.append(0)
        # Overlapping loop, figure eight, and a return pass. The same static map persists.
        for loop in range(2):
            for u in range(10):
                phase=(u/10+(visit*.017))*2*np.pi
                sign=-1 if visit==1 else 1
                phase*=sign
                v=np.array([np.cos(phase),np.sin((1+loop)*phase)])*semi
                pts.append(center+v@T.T+rng.normal(0,.5,2));family.append(loop+1)
        pts=np.array(pts)
        yaw0=rng.uniform(-np.pi,np.pi);alt=rng.uniform(.65,1.8)
        for i,(p,fam) in enumerate(zip(pts,family)):
            t=np.arange(40)/40
            heading=np.arctan2(*(pts[(i+1)%len(pts)]-p)[::-1])
            velocity=.03 if fam==0 else rng.uniform(.5,1.9)
            direction=np.array([np.cos(heading),np.sin(heading)])
            xy=p+velocity*(t[:,None]-.5)*direction+rng.normal(0,.04,2)
            yaw=heading+yaw0+np.sin(t*1.5+.3*i)*.2
            ch=(np.arange(40)+rng.integers(11))%11+1
            raw=np.zeros((40,4,256),np.int8);mask=np.zeros((40,4),bool);meta=np.zeros((40,4,1),np.float32)
            roll,pitch=rng.normal(0,.16,2)
            for j in range(40):
                ast=np.arctan2(anchor[:,1]-xy[j,1],anchor[:,0]-xy[j,0])
                extra=(shadow*np.cos(wave@xy[j]+phi)).sum(1)-blocker*np.maximum(0,-np.cos(ast-yaw[j]))
                for a in range(4):
                    iq,dbm,noise,ok=env.channel(a,np.r_[xy[j],alt],(roll,pitch,yaw[j]),ch[j],(40*visit+i)*6+t[j])
                    raw[j,a]=iq;meta[j,a,0]=(dbm+extra[a])/100;mask[j,a]=ok
            packet,visible=packet_features(dict(raw=raw,length=np.full((40,4),256),mask=mask,channel=ch,meta=meta))
            if visible[-16:].any(0).all():
                targets.append((visit,fam,summaries(packet[:,order][None])[0],xy[-1]))
    visit,fam,x,y=zip(*targets)
    return dict(visit=visit,family=fam,x=x,y=y,site=np.full(len(x),seed),
                anchor=np.broadcast_to(anchor[order,:2],(len(x),4,2)))


def bank():
    OUT.mkdir(exist_ok=True)
    source=OUT/"corpus";source.mkdir(exist_ok=True)
    def missing():
        return [k for k in range(COUNT) if not (source/f"{k:03}.npz").exists()]
    jobs=missing()
    if jobs:
        with ProcessPoolExecutor(max_workers=min(14,len(jobs))) as pool:
            for idx,ep in zip(jobs,pool.map(simulate_site,jobs,chunksize=1)):
                path=source/f"{idx:03}.npz"; tmp=source/f"{idx:03}-tmp.npz"
                np.savez_compressed(tmp,**ep);os.replace(tmp,path)
    items=[]
    for k in range(COUNT):
        with np.load(source/f"{k:03}.npz") as d:items.append(dict(d))
    return {k:np.concatenate([ep[k] for ep in items]) for k in items[0]}


def tasks(bank,rng,sites):
    site=rng.choice(sites);visit=rng.integers(3)
    p=bank["index"][site];vis=bank["visit"][p];family=bank["family"][p]
    support=p[vis!=visit];survey=support[bank["family"][support]==0];walk=support[bank["family"][support]>0]
    q=rng.choice(p[vis==visit],10,replace=False)
    ctx=np.r_[rng.choice(survey, min(len(survey),rng.integers(3,10)),replace=False),
              rng.choice(walk,min(len(walk),rng.integers(8,24)),replace=False)]
    return torch.tensor(ctx),torch.tensor(q)


def calibration(bank,train_sites,field):
    ids=np.isin(bank["site"],train_sites)
    x=bank["x"].astype('f')
    s=np.percentile(x[ids],[15,50,85],axis=0)
    actual=field[0][field[-1]=="train"]
    q=np.percentile(actual,[15,50,85],axis=0)
    ratio=np.clip((q[2]-q[0])/np.maximum(s[2]-s[0],.035),.65,1.55)
    shift=q[1]-s[1]
    # Moderate rank-preserving correction and a random coefficient shared within each synthetic site.
    alpha=np.random.default_rng(512).uniform(.35,.8,COUNT).astype('f')
    w=alpha[bank["site"],None,None]
    x=x+w*(shift+(x-s[1])*(ratio-1))
    mid,sd=scalers(x[ids])
    return scale(x,mid,sd),dict(field_examples=len(actual),synthetic_examples=int(ids.sum()),
                                 field_median=q[1].tolist(),synthetic_median=s[1].tolist())


def train_sim(bank,small,field,seed):
    ids=np.arange(COUNT)
    # Common validation and test site groups across the corpus-size comparison.
    val_sites=ids[ids%12==0]; test_sites=ids[ids%12==1]
    train_sites=ids[ids%12>=2]
    if small:train_sites=train_sites[:45]
    x,profile=calibration(bank,train_sites,field)
    y=torch.tensor(bank["y"],dtype=torch.float32)
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    net=Localizer(x.shape[-1]);start={k:v.clone().detach() for k,v in net.state_dict().items()}
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.008)
    best=None
    @torch.no_grad()
    def evaluate_group(sites):
        rr=np.random.default_rng(4114);err=[]
        for _ in range(180):
            c,q=tasks(bank,rr,sites)
            g,_=net(x,c,q,y);err.extend(torch.linalg.norm(g-y[q],dim=1).tolist())
        return float(np.mean(err))
    for step in range(1,1251):
        opt.zero_grad()
        for _ in range(3):
            c,q=tasks(bank,rng,train_sites);loss=task_loss(net,x,y,c,q)/3;loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        if step in (350,750,1250):
            score=evaluate_group(val_sites)
            if best is None or score<best[0]:best=(score,step,{k:v.clone().detach() for k,v in net.state_dict().items()})
    net.load_state_dict(best[2])
    return start,best[2],dict(validation_mean=best[0],step=best[1],test_mean=evaluate_group(test_sites),
                              training_sites=len(train_sites),validation_sites=len(val_sites),test_sites=len(test_sites),summary=profile)


def main():
    torch.set_num_threads(1)
    data=bank()
    data["index"]=[np.flatnonzero(data["site"]==s) for s in range(COUNT)]
    bounds=np.array([np.ptp(data["y"][p],axis=0) for p in data["index"]])
    ext=sum(int((signed_edge_distance(data["y"][p],data["anchor"][p[0]])<0).sum()) for p in data["index"])
    (OUT/"corpus.json").write_text(json.dumps(dict(sites=COUNT,windows=len(data["x"]),coverage_mean_m=bounds.mean(0).tolist(),
                                               outside_labels=ext,visits=3,points_per_visit=28),indent=2))
    allres={}
    for part in ("spatial","chronology"):
        field=field_load(part=="chronology")
        val=np.flatnonzero(field[-1]=="validation");test=np.flatnonzero(field[-1]=="test")
        selectors={};seed_stats={};sims={};vp={}
        for mode in ("small","large"):
            states={}
            seed_stats[mode]={}
            for seed in SEEDS:
                ck=OUT/f"{part}-{mode}-{seed}-sim.pt";js=OUT/f"{part}-{mode}-{seed}-sim.json"
                if ck.exists() and js.exists():
                    states[seed]=torch.load(ck,weights_only=True);seed_stats[mode][seed]=json.loads(js.read_text())
                else:
                    start,state,profile=train_sim(data,mode=="small",field,seed)
                    seed_stats[mode][seed]=profile;states[seed]=state
                    torch.save(state,ck);js.write_text(json.dumps(profile,indent=2))
            if part=="spatial":
                checkpoints=(75,250,600)
                fit=[adapt(field,states[s],s,val,checkpoints) for s in SEEDS]
                choices={k:np.mean([f[k] for f in fit],axis=0) for k in checkpoints}
                selected=min(choices,key=lambda k:report(choices[k],field[1][val])["median_tail_score"])
                selectors[mode]=dict(steps=selected,validation=report(choices[selected],field[1][val]))
                vp[mode]=choices[selected]
            else:
                selected=json.loads((OUT/"selection.json").read_text())[mode]["steps"]
            sims[mode]=np.mean([adapt(field,states[s],s,test,(selected,))[selected] for s in SEEDS],axis=0)
        with np.load(FIELD/f"host-manysite/{part}.npz") as base:
            np.testing.assert_array_equal(base["epochs"],field[2][test]);sims["prior"]=base["synthetic"]
            if part=="spatial":
                np.testing.assert_array_equal(base["val_epochs"],field[2][val]);vp["prior"]=base["val_pred"]
                selectors["prior"]=dict(validation=report(vp["prior"],field[1][val]))
                selected_family=min(selectors,key=lambda k:selectors[k]["validation"]["median_tail_score"])
                selectors["selected_family"]=selected_family
                (OUT/"selection.json").write_text(json.dumps(selectors,indent=2))
        allres[part]={k:report(p,field[1][test]) for k,p in sims.items()}
        allres[part]["selected_family"]=selected_family
        (OUT/"results.json").write_text(json.dumps(allres,indent=2))
        payload=dict(epochs=field[2][test],truth=field[1][test],**sims)
        if part=="spatial":payload.update(val_epochs=field[2][val],val_truth=field[1][val],val_pred=vp[selected_family])
        np.savez_compressed(OUT/f"{part}.npz",**payload)
        print(part,selected_family,allres[part],flush=True)


if __name__=="__main__":
    main()
