"""Train soft 1m success subject to median and upper-tail position risk."""
import json
import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F
from host_ordinal import Compare,SEEDS,inputs,refs,invert,report
from host_sim_metric import FIELD,prepared

OUT=FIELD/"host-success-tail"
STEPS=120
SUPPORT=32
BATCH=32


def soft_quantile(e,prob,width=.30):
    # Solve mean(sigmoid((q-e)/h)) = prob. Its implicit gradient is a
    # normalized logistic density, also well defined for tied samples.
    detached=e.detach()
    lo,hi=detached.min()-12*width,detached.max()+12*width
    for _ in range(20):
        mid=(hi+lo)/2
        larger=((mid-detached)/width).sigmoid().mean()>prob
        lo,hi=torch.where(larger,lo,mid),torch.where(larger,mid,hi)
    center=(lo+hi)/2
    c=((center-detached)/width).sigmoid()
    w=c*(1-c)
    return center+((e-detached)*w).sum()/w.sum().clamp_min(1e-7)


def posterior(sign,offset,sigma,support_xy,grid,temperature,weights):
    delta=grid[None,None,:,:]-support_xy[:,:,:,None]
    expected=delta.sigmoid()
    sign=sign.sigmoid()[:,:,:,None]
    agree=expected*sign+(1-expected)*(1-sign)
    err=(delta-offset[:,:,:,None])/sigma.clamp(.5,6)[:,:,:,None]
    reference=-agree.clamp(.005,1).log()+.22*torch.log1p(.5*err.square())
    cost=(reference*weights[:,:,None,None]).sum(1)
    prob=(-cost/temperature).softmax(-1)
    pred=(prob*grid).sum(-1)
    sq=(grid[None]-pred[:,:,None]).square()
    inside=(sq[:,0,:,None]+sq[:,1,None,:])<=1
    mass=(prob[:,0,:,None]*prob[:,1,None,:]*inside).sum((1,2))
    spread=(prob*sq).sum(-1)
    return pred,torch.stack((mass.clamp(.001,.999).logit(),spread.sum(-1).clamp_min(.001).log()),-1)


def learn(tag,mode,seed,x,y,stamps,tr,chrono,weights):
    torch.manual_seed(seed+132)
    rng=np.random.default_rng(seed+132)
    net=Compare(x.shape[-1])
    net.load_state_dict(torch.load(FIELD/"host-motion-experts"/f"{tag}-{seed}-all.pt",weights_only=True))
    gate=nn.Linear(2,1)
    nn.init.zeros_(gate.weight);nn.init.constant_(gate.bias,-1.)
    opt=torch.optim.AdamW(net.parameters(),lr=.00016,weight_decay=.01)
    calibration=torch.optim.AdamW(gate.parameters(),lr=.01,weight_decay=.01)
    pos=y[tr].numpy()
    cells=np.floor(pos/2)
    gap=stamps[tr,None]-stamps[tr]
    safe=np.any(cells[:,None]!=cells[None,:],axis=-1)&(cdist(pos,pos)>=.65)
    safe &= gap>=1.05e6 if chrono else abs(gap)>=1.05e6
    admissible=[np.flatnonzero(r) for r in safe]
    qw=weights*np.array([len(a)>=SUPPORT for a in admissible])
    qw/=qw.sum()
    grid=torch.stack([torch.linspace(float(pos[:,a].min())-8,float(pos[:,a].max())+8,145) for a in range(2)])
    uniform=torch.full((BATCH,SUPPORT),1/SUPPORT)
    for step in range(1,STEPS+1):
        q=rng.choice(len(tr),BATCH,p=qw)
        peers=[]
        for i in q:
            c=admissible[i]
            peers.append(rng.choice(c,SUPPORT,replace=False,p=weights[c]/weights[c].sum()))
        a,b=tr[q],tr[np.stack(peers)]
        qrf,brf=x[a],x[b]
        za=net.single(qrf+.03*torch.randn_like(qrf))
        zb=net.single(brf+.03*torch.randn_like(brf))
        sign,offset,sigma=net.compare(za[:,None].expand(-1,SUPPORT,-1),zb)
        delta=y[a,None]-y[b]
        pair=F.binary_cross_entropy_with_logits(sign,(delta/.6).sigmoid())
        pair+=.36*(sigma.log()+torch.log1p(.5*((delta-offset)/sigma)**2)).mean()
        temp=.025*(.008/.025)**(min(step,60)/60)
        pred,features=posterior(sign,offset,sigma,y[b],grid,temp,uniform)
        err=(pred-y[a]).square().sum(-1).clamp_min(1e-8).sqrt()
        if mode=="success":
            q50=soft_quantile(err,.5)
            q80=soft_quantile(err,.8)
            cvar=q80+(.25*F.softplus((err-q80)/.25)).mean()/.2
            failure=((err-1)/.30).sigmoid().mean()
            risk=.7*failure+.22*q50+.08*cvar
            loss=pair+.4*risk
        else:
            loss=pair+.4*F.smooth_l1_loss(pred,y[a],beta=1.5)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
        # Train a reliability readout on calibration episodes alone; derivatives
        # from the observed outcome must not alter the coordinates themselves.
        odds=gate(features.detach())[:,0]
        bce=F.binary_cross_entropy_with_logits(odds,(err.detach()<1).float())
        calibration.zero_grad();bce.backward();calibration.step()
    torch.save(dict(model=net.state_dict(),calibration=gate.state_dict()),OUT/f"{tag}-{mode}-{seed}.pt")
    return net.eval(),gate.eval(),grid


def predict(net,gate,grid,x,y,tr,q,w):
    p=invert(net,x,tr,q,y[tr].numpy(),w)
    features=[]
    with torch.no_grad():
        z=net.single(x)
        for i in q:
            sign,off,sd=net.compare(z[i].expand(len(tr),-1),z[tr])
            _,f=posterior(sign[None],off[None],sd[None],y[tr][None],grid,.008,
                          torch.from_numpy(w).float()[None])
            features.append(float(gate(f)[0,0].sigmoid()))
    return p,np.array(features)


def scores(pred,y):
    m=report(pred,y);m["within_one_m"]=int((np.linalg.norm(pred-y,axis=-1)<1).sum())
    return m


def run():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    results={}
    for tag,chrono in (("spatial",False),("chronology",True)):
        d=prepared(chrono)
        y,t=d["xy"],d["t"]
        tr=np.flatnonzero((d["role"]=="train")&~d["pseudo"])
        val=np.flatnonzero(d["role"]=="validation")
        te=np.flatnonzero(d["role"]=="test")
        queries=te if chrono else np.r_[val,te]
        assert abs(t[tr,None]-t[queries]).min()>=1e6
        x=inputs(d,tr);w,_,_=refs(y[tr].numpy(),t[tr])
        with np.load(FIELD/"host-motion-experts"/f"{tag}.npz") as f:
            np.testing.assert_array_equal(t[te],f["epochs"]);prior=f["pred"]
            if not chrono:
                np.testing.assert_array_equal(t[val],f["val_epochs"]);prior=np.concatenate((f["val_pred"],prior))
        updates={};probs={};raw={}
        originals=[]
        for seed in SEEDS:
            net=Compare(x.shape[-1])
            net.load_state_dict(torch.load(FIELD/"host-motion-experts"/f"{tag}-{seed}-all.pt",weights_only=True))
            originals.append(invert(net,x,tr,queries,y[tr].numpy(),w))
        start=np.mean(originals,0)
        for mode in ("ordinary","success"):
            raw[mode]=[];probs[mode]=[]
            for seed in SEEDS:
                net,gate,grid=learn(tag,mode,seed,x,y,t,tr,chrono,w)
                points,prob=predict(net,gate,grid,x,y,tr,queries,w)
                raw[mode].append(points);probs[mode].append(prob)
            raw[mode]=np.mean(raw[mode],0);probs[mode]=np.mean(probs[mode],0)
            updates[mode]=prior+.75*(raw[mode]-start)
        updates["unchanged"]=prior
        if not chrono:
            vs={k:scores(p[:len(val)],y[val].numpy()) for k,p in updates.items()}
            base=vs["unchanged"]
            eligible=[k for k,v in vs.items() if v["p95"]<=base["p95"] and v["within_one_m"]>=base["within_one_m"]]
            chosen=min(eligible,key=lambda k:(-vs[k]["within_one_m"],vs[k]["median_tail_score"]))
            (OUT/"selection.json").write_text(json.dumps(dict(selected=chosen,validation=vs,
                eligible=eligible),indent=2)+"\n")
            print("validation",chosen,{k:(v["p50"],v["p95"],v["within_one_m"]) for k,v in vs.items()},flush=True)
        testy=y[te].numpy();ss={k:scores(a[-len(te):],testy) for k,a in updates.items()}
        reliability={}
        for k,pr in probs.items():
            pr=pr[-len(te):]
            outcome=np.linalg.norm(raw[k][-len(te):]-testy,axis=-1)<1
            reliability[k]=dict(mean_probability=float(pr.mean()),actual=float(outcome.mean()),
                                brier=float(((pr-outcome)**2).mean()))
        e={}
        if not chrono:e=dict(val_epochs=t[val],val_truth=y[val].numpy(),val_pred=updates[chosen][:len(val)])
        np.savez_compressed(OUT/f"{tag}.npz",epochs=t[te],truth=testy,pred=updates[chosen][-len(te):],
                            **{f"pred_{k}":p[-len(te):] for k,p in updates.items()},
                            **{f"raw_{k}":p[-len(te):] for k,p in raw.items()},
                            **{f"success_probability_raw_{k}":p[-len(te):] for k,p in probs.items()},**e)
        results[tag]=dict(selected=chosen,metrics=ss,standalone_probability_check=reliability)
        (OUT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
        print(tag,{k:(v["p50"],v["p95"],v["within_one_m"]) for k,v in ss.items()},flush=True)


if __name__=="__main__":
    run()
