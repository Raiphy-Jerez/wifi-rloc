"""Train on symmetric interior/exterior simulations, choose on validation, score whole field partitions."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import torch
from scipy.spatial import ConvexHull

from simulator.rf_channel import RFEnvironment
from host_sim_metric import (FIELD, OUT as BASE, SEEDS,Encoder,prepared,pack,packet_features,infer,
                             train_epoch,fit_field,evaluate)

OUT=FIELD/"host-outside"
SCENES=144
BANDS=((-10.,-5.),(-5.,-1.),(-1.,1.),(1.,4.),(4.,6.))


def signed_edge_distance(xy,anchors):
    hull=ConvexHull(anchors[:,:2])
    vertices=anchors[hull.vertices,:2]
    delta=np.roll(vertices,-1,axis=0)-vertices
    rel=xy[:,None,:]-vertices
    u=np.clip((rel*delta).sum(2)/(delta*delta).sum(1),0.,1.)
    dist=np.linalg.norm(rel-delta*u[:,:,None],axis=2).min(1)
    interior=(xy@hull.equations[:,:2].T+hull.equations[:,2]<=1e-8).all(1)
    return np.where(interior,dist,-dist)


def simulate(seed):
    rng=np.random.default_rng(990818+seed)
    edge=rng.uniform(16.,22.,2)
    anchors=np.array([[0,0,0],[edge[0],0,0],[0,edge[1],0],[*edge,0]])
    anchors[:,:2]+=rng.uniform(-1.5,1.5,(4,2))
    a,b=BANDS[seed%len(BANDS)]
    search=rng.uniform(-10,edge+10,(1000,2))
    signed=signed_edge_distance(search,anchors)
    initial=search[(a<=signed)&(signed<b)][0]
    orientation=rng.uniform(-np.pi,np.pi)
    frames=160
    t=np.arange(frames)/40.
    course=orientation+np.sin(t*rng.uniform(.1,.8)+rng.uniform(-3,3))*rng.uniform(0,.7)
    speed=rng.uniform(0.,2.)*(.7+.3*np.cos(t*rng.uniform(.05,1)))
    xy=initial+np.cumsum(np.stack((np.cos(course),np.sin(course)),1)*speed[:,None]/40.,axis=0)
    xy-=xy[len(t)//2]-initial
    yaw=course+rng.uniform(-np.pi,np.pi)+rng.uniform(-.35,.35)*np.sin(1.2*t)
    yaw=yaw[:,None]
    roll=rng.normal(0,.20)+.1*np.sin(t);pitch=rng.normal(0,.15)+.06*np.cos(t)
    alt=rng.uniform(.6,2.)
    e=RFEnvironment(rng,anchors,rng.choice(["open","moderate","clutter"],p=[.55,.35,.1]),"full",
                    dict(path_loss_exponent=[1.75,3.05],independent_loss_probability=[.01,.1]))
    e.rx_gain+=rng.normal(0,2.)
    e.tx_gain[:4]+=rng.normal(0,1.7,4)
    shadow=rng.uniform(.0,3.,(4,3))
    field=rng.normal(0,.17,(4,3,2))
    phase=rng.uniform(-np.pi,np.pi,(4,3))
    occlusion=rng.uniform(0,4,4)
    raw=np.zeros((frames,4,256),np.int8);mask=np.zeros((frames,4),bool);meta=np.zeros((frames,4,1),np.float32)
    channels=(np.arange(frames)+rng.integers(11))%11+1
    for i in range(frames):
        az=np.arctan2(anchors[:,1]-xy[i,1],anchors[:,0]-xy[i,0])
        shadow_db=(shadow*np.cos(field@xy[i]+phase)).sum(1)-occlusion*np.maximum(0,-np.cos(az-yaw[i,0]))
        for j in range(4):
            iq,rssi,noise,visible=e.channel(j,np.r_[xy[i],alt],(roll[i],pitch[i],yaw[i,0]),channels[i],t[i])
            adjusted=rssi+shadow_db[j]
            snr=adjusted-noise
            # Random extra spatial shadowing can erase weak far-range beacons.
            visible=visible and rng.random()<1/(1+np.exp(-np.clip((snr-5)/2.5,-100,100)))
            raw[i,j]=iq; mask[i,j]=visible; meta[i,j,0]=adjusted/100
    data=dict(raw=raw,meta=meta,mask=mask,channel=channels,length=np.full((frames,4),256))
    rf,seen=packet_features(data)
    order=anchors[:,1].argsort()
    order=np.r_[order[:2][np.argsort(anchors[order[:2],0])],order[2:][np.argsort(anchors[order[2:],0])]]
    rows=[]
    for i in range(39,len(t),8):
        if not seen[i-15:i+1].any(0).all():
            continue
        rows.append((seed*frames+i,"val" if (seed//5)%6==0 else "train",False,xy[i],
                     rf[i-39:i+1][:,order],anchors[order,:2]))
    return rows


def augmented():
    bank=OUT/"exterior-windows.npz"
    if not bank.exists():
        with ProcessPoolExecutor(max_workers=6) as pool:
            rows=[row for part in pool.map(simulate,range(SCENES)) for row in part]
        data=pack(rows)
        np.savez_compressed(bank,**{k:np.asarray(v) for k,v in data.items()})
    data=prepared(sim=True)
    with np.load(bank) as archive:
        sides=np.array([signed_edge_distance(x[None],s)[0] for x,s in zip(archive["xy"],archive["site"])])
        audit={}
        for role in ("train","val"):
            use=archive["role"]==role
            audit[role]=dict(count=int(use.sum()),outside=int(((sides<0)&use).sum()),
                             farther_than_5m=int(((sides < -5)&use).sum()),min=float(sides[use].min()))
        for key,v in data.items():
            arr=archive[key]
            data[key]=torch.cat((v,torch.from_numpy(arr).to(v.dtype))) if isinstance(v,torch.Tensor) else np.concatenate((v,arr))
    (OUT/"simulation-audit.json").write_text(json.dumps(audit,indent=2))
    return data


def synthetic_fit(seed,data):
    torch.manual_seed(seed)
    net=Encoder()
    net.load_state_dict(torch.load(BASE/f"synthetic-seed-{seed}.pt",weights_only=True))
    tr=np.flatnonzero(data["role"]=="train"); val=np.flatnonzero(data["role"]=="val")
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.002)
    rng=np.random.default_rng(8210+seed)
    best=None
    for ep in range(1,13):
        train_epoch(net,opt,data,tr,rng,sim=True)
        if ep in (4,8,12):
            metric=evaluate(infer(net,data,val)[0],data["xy"][val].numpy())
            if best is None or metric["selection_score"]<best[0]:
                best=metric["selection_score"],ep,{k:v.detach().clone() for k,v in net.state_dict().items()}
    torch.save(best[-1],OUT/f"pretrained-{seed}.pt")


def main():
    OUT.mkdir(exist_ok=True)
    cfg0=dict(scenes=SCENES,seeds=list(SEEDS),bands_m=BANDS,validation_rule="RMSE + 0.25 P95",
              methods=("original", "expanded"),
              bounds="Generic random 16-22 m rectangles with yaw/body shadow, ground reflection, 10 m margin")
    (OUT/"protocol.json").write_text(json.dumps(cfg0,indent=2))
    torch.set_num_threads(2)
    sim=augmented()
    for seed in SEEDS:
        synthetic_fit(seed,sim)
    selected={}
    for part in ("spatial","chrono"):
        field=prepared(chrono=part=="chrono")
        val=np.flatnonzero(field["role"]=="validation"); test=np.flatnonzero(field["role"]=="test")
        preds=[];vpreds=[]
        for seed in SEEDS:
            torch.manual_seed(seed); model=Encoder()
            model.load_state_dict(torch.load(OUT/f"pretrained-{seed}.pt",weights_only=True))
            if part=="spatial":
                ep,method,m,vp,_,p=fit_field(model,field,(4,12,24,48),seed)
                selected[seed]=(ep,method)
                vpreds.append(vp)
            else:
                ep,method=selected[seed]
                _,_,m,_,_,p=fit_field(model,field,(ep,),seed,True,method)
            torch.save(m,OUT/f"{part}-{seed}.pt")
            preds.append(p)
        candidate=np.mean(preds,0)
        with np.load(BASE/f"synthetic-{part}-predictions.npz") as archive:
            np.testing.assert_array_equal(field["t"][test],archive["epochs"])
            baseline=archive["pred"]
            if part=="spatial":
                vp=np.mean(vpreds,0); yv=field["xy"][val].numpy()
                np.testing.assert_array_equal(field["t"][val],archive["val_epochs"])
                ranked=dict(original=evaluate(archive["val_pred"],yv),expanded=evaluate(vp,yv))
                chosen=min(ranked,key=lambda n:ranked[n]["selection_score"])
                (OUT/"selection.json").write_text(json.dumps(dict(method=chosen,validation=ranked,checkpoints=selected),indent=2))
        # Partition sites and truth are consumed here only for the secondary scoring.
        truth=field["xy"][test].numpy()
        anchors=field["site"][test[0]].numpy()
        signed=signed_edge_distance(truth,anchors)
        groups=dict(whole=np.ones(len(test),bool),inside=signed>=0,outside=signed<0)
        report={}
        for name,p in (("original",baseline),("expanded",candidate)):
            report[name]={k:evaluate(p[mask],truth[mask]) for k,mask in groups.items() if mask.any()}
            report[name]["mean_signed_distance_bias_m"]=float((signed_edge_distance(p,anchors)-signed).mean())
        (OUT/f"{part}-results.json").write_text(json.dumps(dict(chosen=chosen,metrics=report),indent=2))
        np.savez_compressed(OUT/f"{part}-predictions.npz",epochs=field["t"][test],truth=truth,
                            pred=candidate if chosen=="expanded" else baseline,expanded=candidate,
                            original=baseline,signed_truth=signed)
        print(part,chosen,report["expanded"]["whole"],flush=True)


if __name__=="__main__":
    main()
