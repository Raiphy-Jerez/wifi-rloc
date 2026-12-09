"""End-to-end causal RF dynamics from isolated, contiguous training fixes."""
from collections import Counter
import json
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from host_sim_metric import FIELD, prepared
from host_mixture import frozen_features
from host_overlap_flow import load
from host_ordinal import report
from host_spectral import FRAME, load_registry

OUT=FIELD/"host-learned-dynamics"
FLOW=FIELD/"host-overlap-flow"
MOTION=FIELD/"host-motion-experts"
STEPS=(120,360)
SEEDS=(142,574)


def read_npz(path):
    with np.load(path) as data:return dict(data)


def norm(x,ids,floor):
    low,mid,high=np.nanpercentile(x[ids],[10,50,90],axis=0)
    return np.clip((np.where(np.isfinite(x),x,mid)-mid)/np.maximum((high-low)/2.56,floor),-5,5)


def fold(role,epoch):
    """Disjoint 8-second temporal blocks, independent of coordinates or held roles."""
    if role!="train":return -1
    # Blocks for cross fitting the noisy observation model exclusively.
    return int((epoch//8_000_000)%5)


def history_boundaries(chrono,epochs,roles):
    idx={t:i for i,t in enumerate(epochs)}
    covered=[];files=np.full(len(epochs),-1)
    for fid,(_,path) in enumerate(load_registry(chrono)[1]):
        with np.load(path) as f:ts=f["elapsed_us"]
        for i,t in enumerate(ts):
            if t not in idx:continue
            n=idx[t];lo=max(0,i-39);gap=np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
            if len(gap):lo+=gap[-1]+1
            covered.append((n,set(map(int,ts[lo:i+1]))));files[n]=fid
    assert (files>=0).all() and len(covered)==len(epochs)
    used={r:set() for r in set(roles)}
    for i,support in covered:used[roles[i]].update(support)
    for a in used:
        for b in used:
            if a!=b:assert used[a].isdisjoint(used[b])
    lookup=dict(covered)
    run=np.zeros(len(epochs),int)
    for i in range(1,len(epochs)):
        good=(roles[i-1]==roles[i] and epochs[i]-epochs[i-1]==1_000_000 and files[i-1]==files[i]
              and max(lookup[i-1])+FRAME==min(lookup[i]) and len(lookup[i])==40)
        run[i]=run[i-1]+int(not good)
    return run


def controls(chrono):
    data=prepared(chrono)
    view=~data["pseudo"]
    ts,roles,y,flow,vel,audit=load(chrono)
    np.testing.assert_array_equal(data["t"][view],ts)
    assert audit["shared_cross_role_frames"]==0
    tr=np.flatnonzero(roles=="train")
    # Only frozen synthetic encoders feed the learned feature projection.
    code=np.column_stack([block[view] for block in frozen_features(data)])
    z=norm(code,tr,.05)
    _,_,vh=np.linalg.svd(z[tr]-z[tr].mean(0),full_matrices=False)
    latent=(z-z[tr].mean(0))@vh[:10].T
    latent/=np.maximum(latent[tr].std(0),.25)
    flow=norm(flow,tr,.025)
    fix=np.empty_like(y);motion=np.empty_like(y);quality=np.empty((len(y),2))
    foldid=np.array([fold(r,t) for t,r in zip(ts,roles)])
    motion_spec=json.loads((FLOW/"selection.json").read_text())["velocity"]
    for fid in (-1,0,1,2,3,4):
        targets=np.flatnonzero(foldid==fid)
        if not len(targets):continue
        src=tr if fid==-1 else tr[(foldid[tr]!=fid)&(np.abs(ts[tr,None]-ts[targets]).min(1)>1_000_000)]
        assert len(src)>20
        if fid!=-1: assert np.abs(ts[src,None]-ts[targets]).min()>1_000_000
        cells=np.floor(y[src]/2);counts=Counter(map(tuple,cells))
        weight=np.sqrt([counts[tuple(c)] for c in cells])
        for col,(f,target,width,pen,out) in enumerate(((z,y,1.4,.05,fix),(flow,vel,*motion_spec,motion))):
            dist=cdist(f,f[src],"sqeuclidean")/f.shape[-1]
            kernel=np.exp(-dist/(2*width**2))
            mu=target[src].mean(0)
            alpha=solve(kernel[src]+np.diag(weight*pen),target[src]-mu,assume_a="pos")
            out[targets]=kernel[targets]@alpha+mu
            quality[targets,col]=np.partition(dist[targets],5,axis=1)[:,:5].mean(1)
    tag="chronology" if chrono else "spatial"
    ref=read_npz(MOTION/f"{tag}.npz");vref=read_npz(FLOW/f"{tag}-predictions.npz")
    for role,key in (("test",""),("validation","val_")):
        sub=roles==role
        if not np.any(sub):continue
        np.testing.assert_array_equal(ts[sub],ref[key+"epochs"])
        np.testing.assert_allclose(motion[sub],vref[key+"velocity"],rtol=0,atol=2e-6)
        fix[sub]=ref[key+"pred"]
    quality=np.log1p(quality);quality=norm(quality,tr,.05)
    runs=history_boundaries(chrono,ts,roles)
    f=np.concatenate((latent,quality),axis=1).astype('f')
    return dict(epochs=ts,role=roles,y=y,velocity=vel,features=f,obs=fix,motion=motion,runs=runs,
                train_observation_oof_rmse_m=float(np.sqrt(np.mean(np.sum((fix[tr]-y[tr])**2,axis=1)))))


class Update(nn.Module):
    def __init__(self,dim=12):
        super().__init__()
        self.core=nn.GRUCell(dim*2+6,14)
        self.readout=nn.Linear(14,4)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)

    def forward(self,obs,motion,features):
        h=obs.new_zeros((len(obs),14))
        state=obs[:,0];speed=motion[:,0]
        estimates=[state];speeds=[speed]
        for j in range(1,obs.shape[1]):
            mean_control=(motion[:,j-1]+motion[:,j])*.5
            proposal=state+mean_control
            innovation=obs[:,j]-proposal
            change=obs[:,j]-obs[:,j-1]
            values=torch.cat((features[:,j],(features[:,j]-features[:,j-1]).clamp(-4,4),
                            (innovation/3).clamp(-4,4),(change/3).clamp(-4,4),mean_control),dim=1)
            h=self.core(values,h);out=self.readout(h)
            speed=mean_control+.70*out[:,:2].tanh()
            # A single tempered update; with strong dynamic history the gain can
            # decrease. The corrected displacement is bounded to limit drift at rest.
            gain=.10+.88*(out[:,2:4]+.5).sigmoid()
            state=(1-gain)*(state+speed)+gain*obs[:,j]
            speeds.append(speed)
            estimates.append(state)
        return torch.stack(estimates,1),torch.stack(speeds,1)


def sequences(data,role):
    role_idx=np.flatnonzero(data["role"]==role);runs=data["runs"][role_idx]
    return [part for part in np.split(role_idx,np.flatnonzero(np.diff(runs)!=0)+1) if len(part)]


def tensors(data):
    return [torch.tensor(data[k],dtype=torch.float32) for k in ("obs","motion","features","y","velocity")]


def predict(net,data,role):
    g=tensors(data);parts=sequences(data,role);px=[];pv=[];depth=[]
    with torch.no_grad():
        for ix in parts:
            x,v=net(*(a[ix][None] for a in g[:3]))
            px.append(x[0].numpy());pv.append(v[0].numpy());depth.extend(range(1,len(ix)+1))
    return np.vstack(px),np.vstack(pv),np.array(depth)


def fit(data,seed,tag):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    live=Update();opt=torch.optim.AdamW(live.parameters(),lr=.0018,weight_decay=.04)
    arrays=tensors(data);parts=sequences(data,"train")
    # Uniform eligible starts; random sequence length and independent reset for every crop.
    # All windows belonging to an example are in the same contiguous training run.
    spans={length:[p[j:j+length] for p in parts for j in range(max(0,len(p)-length+1))] for length in (2,3,5,8,12)}
    spans={k:np.stack(v) for k,v in spans.items() if v}
    caches={}
    for step in range(1,max(STEPS)+1):
        length=rng.choice(list(spans))
        candidate=spans[length];ids=candidate[rng.integers(len(candidate),size=40)]
        obs,motion,codes,y,vel=[a[ids] for a in arrays]
        # Cross-fitted training position approximates a noisy RF observation.
        # Correlated noise and a constant per-crop motion bias regularize the update.
        obs=obs+.45*torch.randn_like(obs)+.5*torch.randn(len(obs),1,2)
        motion=motion+.13*torch.randn_like(motion)+.12*torch.randn(len(obs),1,2)
        pred,pv=live(obs,motion,codes+.06*torch.randn_like(codes))
        ramp=torch.linspace(.65,1.35,length-1)[None,:,None]
        error=F.smooth_l1_loss(pred[:,1:],y[:,1:],beta=1.,reduction="none")
        step_loss=F.smooth_l1_loss(pv[:,1:],y[:,1:]-y[:,:-1],beta=.35)
        drift=F.smooth_l1_loss(torch.cumsum(pv[:,1:],1),y[:,1:]-y[:,:1],beta=.8,reduction="none")
        loss=(ramp*error).mean()+.34*step_loss+.20*(ramp*drift).mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(live.parameters(),3);opt.step()
        if step in STEPS:
            torch.save(live.state_dict(),OUT/f"{tag}-{seed}-{step}.pt")
            caches[step]={role:predict(live,data,role) for role in ("validation","test") if np.any(data["role"]==role)}
    return caches


def main():
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    for tag,chrono in (("spatial",False),("chronology",True)):
        d=controls(chrono)
        h=[fit(d,s,tag) for s in SEEDS]
        if not chrono:
            sel=[]
            for step in STEPS:
                role=d["role"]=="validation";orig=d["obs"][role];truth=d["y"][role]
                p=np.mean([r[step]["validation"][0] for r in h],0)
                for f in (0.,.25,.5,1.):
                    sel.append(dict(step=step,blend=f,validation=report(orig+f*(p-orig),truth)))
            selection=min(sel,key=lambda a:a["validation"]["median_tail_score"])
            active=min((a for a in sel if a["blend"]>0),key=lambda a:a["validation"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(primary=selection,active=active,choices=sel),indent=2))
        summ={};stored={}
        for name in ("validation","test"):
            ix=d["role"]==name
            if not np.any(ix):continue
            base=d["obs"][ix];y=d["y"][ix];vel=d["velocity"][ix];vbase=d["motion"][ix];dt=d["epochs"][ix]
            def pos(c):
                p=np.mean([r[c["step"]][name][0] for r in h],0)
                return base+c["blend"]*(p-base)
            primary=pos(selection);other=pos(active)
            vals=[r[active["step"]][name] for r in h];velocity=np.mean([v[1] for v in vals],0)
            depth=vals[0][2];available=depth>1
            vx=lambda p:float(np.sqrt(np.mean(np.sum((p-vel)**2,axis=1))))
            speed=lambda p:float(np.sqrt(np.mean((np.linalg.norm(p,axis=1)-np.linalg.norm(vel,axis=1))**2)))
            sm=dict(primary=report(primary,y),active=report(other,y),baseline=report(base,y),usable_history=int(available.sum()),
                    count=len(base),cold_starts=int(sum(~available)),longest_run=int(depth.max()),
                    speed_rmse_mps=dict(flow=speed(vbase),recurrent=speed(velocity)),
                    vector_rmse_mps=dict(flow=vx(vbase),recurrent=vx(velocity)),
                    with_history=dict(primary=report(primary[available],y[available]),active=report(other[available],y[available]),
                                      base=report(base[available],y[available])))
            assert np.allclose(primary[~available],base[~available],atol=1e-6,rtol=0)
            groups={}
            reference_speed=np.linalg.norm(vel,axis=1)
            for key,q in (("under_1_mps",reference_speed<1),("at_least_1_mps",reference_speed>=1)):
                if q.any():groups[key]=dict(n=int(q.sum()),active_p50=float(np.median(np.linalg.norm(other[q]-y[q],axis=1))),
                                             base_p50=float(np.median(np.linalg.norm(base[q]-y[q],axis=1))))
            sm["position_by_reference_speed"]=groups
            summ[name]=sm
            for k,v in dict(epochs=dt,truth=y,baseline=base,pred=primary,active=other,velocity=velocity,
                            flow_velocity=vbase,history_depth=depth).items():stored[name+"_"+k]=v
        if "test" in summ:
            # Loss attribution after the checkpoint and blend are locked: rerun the identical
            # model on the same tested windows with the supplied velocity set to zero.
            zero={**d,"motion":np.zeros_like(d["motion"])}
            ys=[];vs=[]
            for seed in SEEDS:
                net=Update().eval()
                net.load_state_dict(torch.load(OUT/f"{tag}-{seed}-{active['step']}.pt",weights_only=True))
                zp,zv,_=predict(net,zero,"test");ys.append(zp);vs.append(zv)
            m=d["role"]=="test";base=d["obs"][m]
            ablated=base+active["blend"]*(np.mean(ys,axis=0)-base)
            summ["test"]["same_network_zero_rf_velocity"]=report(ablated,d["y"][m])
            stored["test_zero_flow_control"]=ablated
        train=sequences(d,"train")
        summ["training"]=dict(rows=sum(map(len,train)),runs=len(train),longest=max(map(len,train)),
                 contiguous_pairs=sum(len(p)-1 for p in train),oof_position_rmse=d["train_observation_oof_rmse_m"],
                 auxiliary_position_folds=5,cross_role_frames=0,shared_inner_query_training_frames=0)
        (OUT/(tag+"-results.json")).write_text(json.dumps(summ,indent=2))
        np.savez_compressed(OUT/(tag+"-predictions.npz"),**stored)
        print(tag,selection,active,summ["training"],{k:[v["usable_history"],v["primary"]["p50"],v["active"]["p50"],v["baseline"]["p50"]] for k,v in summ.items() if k!="training"},flush=True)


if __name__=="__main__":main()
