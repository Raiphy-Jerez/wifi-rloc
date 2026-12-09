"""Learn characteristic functions of local position given RF and invert their phases."""
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from host_ordinal import inputs, report
from host_sim_metric import FIELD, prepared

OUT=FIELD/"host-fourier-position"
SEEDS=(127,463)
DIRECTIONS=np.arange(6)*np.pi/6
WAVELENGTHS=np.array([40.,20.,10.,5.])


class FourierPosition(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,72),nn.LayerNorm(72),nn.SiLU(),nn.Dropout(.06),
                               nn.Linear(72,48),nn.SiLU(),nn.Linear(48,len(DIRECTIONS)*len(WAVELENGTHS)*2))
    def forward(self,x):
        z=self.net(x).reshape(len(x),len(WAVELENGTHS),len(DIRECTIONS),2)
        # The norm of the characteristic function measures directional concentration.
        norm=torch.linalg.vector_norm(z,dim=-1,keepdim=True)
        return z*(torch.tanh(norm)/norm.clamp_min(1e-5))


def encoding(pos):
    unit=torch.tensor(np.stack((np.cos(DIRECTIONS),np.sin(DIRECTIONS)),axis=-1),dtype=pos.dtype)
    angles=2*torch.pi*(pos@unit.T)[:,None,:]/torch.tensor(WAVELENGTHS,dtype=pos.dtype)[None,:,None]
    return torch.stack((angles.cos(),angles.sin()),dim=-1)


def fitted(x,xy,train,query,epoch_set,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=FourierPosition(x.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    iy=np.where(train)[0]
    _,inv,n=np.unique(np.floor(xy[iy].numpy()/2),axis=0,return_inverse=True,return_counts=True)
    weights=n[inv]**-.65; weights/=weights.sum()
    target=encoding(xy[iy])
    outputs={}
    states={}
    for step in range(1,max(epoch_set)+1):
        net.train()
        chosen=rng.choice(len(iy),size=64,p=weights)
        prediction=net(x[iy[chosen]]+.035*torch.randn_like(x[iy[chosen]]))
        loss=(prediction-target[chosen]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in epoch_set:
            net.eval()
            with torch.inference_mode(): outputs[step]=net(x[query]).numpy()
            states[step]={k:v.clone().detach() for k,v in net.state_dict().items()}
    return outputs,states


def decode(moments,site,width,n,prior):
    # Search a continuous-survey-sized grid derived only from the known anchors.
    axes=[np.arange(c.min()-12,c.max()+12,.24) for c in site.T]
    gx,gy=np.meshgrid(*axes,indexing="ij")
    grid=np.stack([gx.ravel(),gy.ravel()],axis=1)
    z=encoding(torch.as_tensor(grid,dtype=torch.float32)).numpy()
    # First moment of the sine and cosine already downweights unreliable spatial harmonics.
    w=np.array([1.,1.,.7,.45])[:n]
    score=np.einsum("bldc,gldc,l->bg",moments[:,:n],z[:,:n],w,optimize=True)
    # Prior keeps distant phase-wrapped solutions under control when RF is weak.
    dist=((prior[:,None]-grid[None])**2).sum(-1)
    peak=(score-dist/(2*width**2)).argmax(1)
    return grid[peak]


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    for part,chrono in (("spatial",False),("chrono",True)):
        d=prepared(chrono=chrono)
        train=(d["role"]=="train") & ~d["pseudo"]
        vi=np.flatnonzero(d["role"]=="validation")
        te=np.flatnonzero(d["role"]=="test")
        train_indices=np.flatnonzero(train)
        x=inputs(d,train_indices)
        with np.load(FIELD/"host-ordinal"/("chronology.npz" if chrono else "spatial.npz")) as f: base=dict(f)
        with np.load(FIELD/"host-domain"/(part+"-predictions.npz")) as f: prior=dict(f)
        np.testing.assert_array_equal(base["epochs"],d["t"][te])
        ep=(150,500) if not chrono else (recipe["step"],)
        other=te if chrono else np.r_[vi,te]
        models={}; msm={k:[] for k in ep}
        for seed in SEEDS:
            z,states=fitted(x,d["xy"],train,other,ep,seed)
            for k in ep:
                msm[k].append(z[k])
                models[seed,k]=states[k]
        moments={k:np.mean(v,axis=0) for k,v in msm.items()}
        site=d["site"][0].numpy()
        if not chrono:
            np.testing.assert_array_equal(base["val_epochs"],d["t"][vi])
            options=[]
            for step,m in moments.items():
                for n in (2,4):
                    for width in (2.,5.):
                        pp=decode(m[:len(vi)],site,width,n,prior["val_pred"])
                        for frac in (0.,.35,.7,1):
                            p=(1-frac)*base["val_pred"]+frac*pp
                            metrics=report(p,base["val_truth"])
                            options.append(dict(step=step,scales=n,width=width,frac=frac,metrics=metrics))
            recipe=min(options,key=lambda c:c["metrics"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(winner=recipe,options=options),indent=2))
        use=moments[recipe["step"]][-len(te):]
        result=decode(use,site,recipe["width"],recipe["scales"],prior["pred"])
        chosen=(1-recipe["frac"])*base["pred"]+recipe["frac"]*result
        y=base["truth"]
        audit=dict(selected=report(chosen,y),harmonic=report(result,y),within_1m=int((np.linalg.norm(y-chosen,axis=-1)<=1).sum()))
        np.savez_compressed(OUT/(part+".npz"),epochs=base["epochs"],truth=y,pred=chosen,harmonic=result)
        (OUT/(part+".json")).write_text(json.dumps(audit,indent=2))
        for seed in SEEDS:
            torch.save(models[seed,recipe["step"]],OUT/f"{part}-{seed}.pt")
        print(part,recipe,audit,flush=True)


if __name__=="__main__":
    main()
