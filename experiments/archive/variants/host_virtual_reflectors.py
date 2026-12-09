"""Fit a shared geometric reflector model to channel-resolved, AGC-normalized RF power."""
import json
import csv
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial import cKDTree

from host_spectral import FIELD, ROOT, K, load_registry, chrono_labels
from host_sim_metric import evaluate

OUT=FIELD/"host-virtual-reflectors"
BASE=FIELD/"host-domain"
C=299792458.
SUB=np.array_split(np.arange(len(K)),6)
FREQ=1e6*(2412+5*np.arange(11)[:,None]+.3125*np.array([np.mean(K[g]) for g in SUB])[None])
# A free per-packet common phase and AGC remove one scalar per received spectrum.
FREQ=torch.tensor(FREQ,dtype=torch.float32)


def extract(chrono):
    labels,paths=load_registry(chrono)
    rows=[];used={r:set() for r in ("train","validation","test","buffer")}
    for part,path in paths:
        with np.load(path) as d:
            ts=d["elapsed_us"]; seen=d["mask"][:,:4]; channel=d["channel"]
            iq=d["raw"][:,:4,:256]; lengths=d["length"][:,:4]
            lookup=chrono_labels(ts,d["target"],part) if chrono else labels
        h=iq[...,1::2].astype(np.float32)+1j*iq[...,::2].astype(np.float32)
        l=h[...,K%64]; ht=np.where((lengths>=256)[...,None],h[...,64+K%64],l)
        db=10*np.log10(np.maximum((abs(ht)**2+abs(l)**2)/2,1))
        mag=np.stack([db[...,b].mean(-1) for b in SUB],-1)
        mag-=mag.mean(-1,keepdims=True)
        ids=np.flatnonzero([t in lookup for t in ts])
        for i in sorted(ids,key=lambda i:lookup[int(ts[i])][1]):
            t=int(ts[i]);role,pseudo,xy=lookup[t]
            lo=max(0,i-39)
            gaps=np.flatnonzero(np.diff(ts[lo:i+1])!=25000)
            if len(gaps): lo+=gaps[-1]+1
            if i-lo<15 or not seen[i-15:i+1].any(0).all(): continue
            rng=slice(lo,i+1)
            fs=set(ts[rng])
            if pseudo and any(fs & used[r] for r in ("test","validation","buffer")):
                continue
            used[role].update(fs)
            if role=="buffer":continue
            values=np.zeros((4,11,6),np.float32);weights=np.zeros((4,11),np.float32)
            for c in range(11):
                sel=channel[rng]==c+1
                keep=seen[rng][sel]
                n=keep.sum(0)
                values[:,c]=(mag[rng][sel]*keep[...,None]).sum(0)/np.maximum(n[:,None],1)
                weights[:,c]=n/(n+1)
            rows.append((t,role,pseudo,xy,values,weights))
    for a in used:
        for b in used:
            if a!=b:assert used[a].isdisjoint(used[b])
    rows.sort(key=lambda r:r[0])
    return (np.array([r[0] for r in rows]),np.array([r[1] for r in rows]),np.array([r[2] for r in rows]),
            *(torch.from_numpy(np.stack([r[i] for r in rows])).float() for i in (3,4,5)))


class Reflection(torch.nn.Module):
    def __init__(self,site,bias,seed):
        super().__init__()
        rng=np.random.default_rng(seed)
        self.register_buffer("site",site)
        self.register_buffer("bias",bias)
        self.scatter=torch.nn.Parameter(torch.tensor(rng.uniform(-5,25,(2,2)),dtype=torch.float32))
        self.strength=torch.nn.Parameter(torch.full((2,4),-1.4))
        self.phase=torch.nn.Parameter(torch.tensor(rng.uniform(-np.pi,np.pi,(2,4)),dtype=torch.float32))
        self.height=torch.nn.Parameter(torch.tensor(1.))

    def forward(self,p):
        # Reflected paths travel from anchor to the same physical scatterer then to the rover.
        d0=((p[:,None]-self.site).square().sum(-1)+.8**2).sqrt()
        to_sc=torch.sqrt(((self.site[None]-self.scatter[:,None]).square()).sum(-1)+(.6+self.height.sigmoid()*2)**2)
        from_sc=torch.sqrt(((p[:,None]-self.scatter[None]).square()).sum(-1)+(.6+self.height.sigmoid()*2)**2)
        d=to_sc[None]+from_sc[:,:,None]
        diff=(d-d0[:,None]).clamp_min(0.)
        coeff=.8*self.strength.sigmoid()[None]*(d0[:,None]/d).clamp(max=1)
        # Spatial averaging over one second destroys carrier-coherent phase at
        # 2.4 GHz. Learn an effective per-link phase, retaining only baseband
        # spectral oscillation from excess path length.
        phase=self.phase[None,:,:,None,None]-2*np.pi*(FREQ-2437e6)[None,None,None]/C*diff[...,None,None]
        re=1+(coeff[...,None,None]*torch.cos(phase)).sum(1)
        im=(coeff[...,None,None]*torch.sin(phase)).sum(1)
        power=10*torch.log10((re.square()+im.square()).clamp_min(.025))
        return power-power.mean(-1,keepdim=True)+self.bias


@torch.no_grad()
def candidates(net,grid):
    return torch.cat([net(batch) for batch in grid.split(256)])


def fit(tag):
    chrono=tag=="chrono";ts,role,pseudo,y,obs,w=extract(chrono)
    tr=np.flatnonzero(role=="train");val=np.flatnonzero(role=="validation");test=np.flatnonzero(role=="test")
    trainweight=w[tr]*torch.tensor(np.where(pseudo[tr],.25,1),dtype=torch.float32)[:,None,None]
    bias=(obs[tr]*trainweight[...,None]).sum(0)/trainweight.sum(0)[...,None].clamp_min(.01)
    bias-=bias.mean(-1,keepdim=True)
    anchors=torch.tensor(json.loads((FIELD/"layout.json").read_text())["anchors"],dtype=torch.float32)[:,:2]
    trainxy=y[tr]
    tree=cKDTree(trainxy)
    gx,gy=np.meshgrid(np.arange(-3.,24.01,.5),np.arange(-3.,22.01,.5))
    coords=np.stack([gx.ravel(),gy.ravel()],-1)
    grid=torch.tensor(coords[tree.query(coords)[0]<4.],dtype=torch.float32)
    rng=np.random.default_rng(32071)
    runs=[];models=[]; surfaces=[]
    simple=(F.smooth_l1_loss(bias.expand_as(obs[tr]),obs[tr],reduction="none",beta=.7)*trainweight[...,None]).sum()/trainweight.sum()/6
    for seed in (17,83,212):
        net=Reflection(anchors,bias,seed)
        opt=torch.optim.Adam(net.parameters(),lr=.035)
        history=[]
        for epoch in range(211):
            idx=rng.choice(len(tr),min(130,len(tr)),replace=False)
            prediction=net(trainxy[idx])
            loss=(F.smooth_l1_loss(prediction,obs[tr[idx]],reduction="none",beta=.7)*trainweight[idx,...,None]).sum()/(6*trainweight[idx].sum())
            opt.zero_grad();loss.backward();opt.step()
            if epoch in (0,70,140,210):
                with torch.no_grad():
                    score=(F.smooth_l1_loss(net(trainxy),obs[tr],reduction="none",beta=.7)*trainweight[...,None]).sum()/trainweight.sum()/6
                history.append(float(score))
        runs.append(dict(seed=seed,endpoints=net.scatter.detach().numpy().tolist(),train_loss_trace=history))
        models.append(net)
    choice=np.argmin([r["train_loss_trace"][-1] for r in runs])
    net=models[choice]
    torch.save(net.state_dict(),OUT/f"{tag}-forward-map.pt")
    surface=candidates(net,grid)
    with np.load(BASE/f"{tag}-predictions.npz") as previous:
        prior_test=previous["pred"]
        np.testing.assert_array_equal(ts[test],previous["epochs"])
        if len(val):
            prior_val=previous["val_pred"];np.testing.assert_array_equal(ts[val],previous["val_epochs"])
    def refine(indices,prior,scale,step):
        points=torch.tensor(prior,dtype=torch.float32)
        if step==0: return prior.copy()
        update=[]
        for i,point in zip(indices,points):
            near=((grid-point)**2).sum(-1)<6.**2
            if not near.any():
                update.append(point.numpy());continue
            d=surface[near]-obs[i]
            residual=(torch.sqrt(.7**2+d*d).mean(-1)*w[i]).sum(dim=(1,2))/w[i].sum()
            distance=(grid[near]-point).square().sum(-1)
            # Temper small RF-model residual differences relative to the prior.
            logits=-(residual-residual.min())/.02-distance/(2*scale**2)
            shift=(logits.softmax(0)[:,None]*(grid[near]-point)).sum(0)
            update.append((point+step*shift).numpy())
        return np.array(update)
    path=OUT/"selection.json"
    if not chrono:
        options=[]
        for scale,step in [(1.,0.)]+[(sc,st) for sc in (1.,2.,3.) for st in (.35,.8)]:
            pred=refine(val,prior_val,scale,step)
            metric=evaluate(pred,y[val].numpy())
            options.append(dict(prior_scale=scale,step=step,validation=metric))
        cfg=min(options,key=lambda row:row["validation"]["selection_score"])
        path.write_text(json.dumps(dict(selected=cfg,options=options),indent=2))
    cfg=json.loads(path.read_text())["selected"]
    pred=refine(test,prior_test,cfg["prior_scale"],cfg["step"])
    valpart={} if chrono else dict(val_epochs=ts[val],val_truth=y[val].numpy(),val_pred=refine(val,prior_val,cfg["prior_scale"],cfg["step"]))
    np.savez_compressed(OUT/f"{tag}-predictions.npz",epochs=ts[test],truth=y[test].numpy(),pred=pred,**valpart)
    result=dict(test=evaluate(pred,y[test].numpy()),baseline=evaluate(prior_test,y[test].numpy()),starts=runs,
                selected_seed=runs[choice]["seed"],constant_spectrum_training_loss=float(simple),regression_loss_unit="smooth L1 dB")
    (OUT/f"{tag}-metrics.json").write_text(json.dumps(result,indent=2))
    print(tag,cfg,result,flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    fit("spatial");fit("chrono")
