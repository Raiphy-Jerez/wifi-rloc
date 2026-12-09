"""Train a position model with randomized individual-anchor dropout and consistency."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from host_sim_metric import prepared, SEEDS, Encoder, FIELD, OUT as SYNTH, evaluate
from host_ordinal import report

OUT=FIELD/"host-anchor-subsets"


class Subsets(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk=Encoder()
        self.missing=nn.Parameter(torch.zeros(16))
        self.gain=nn.Sequential(nn.Linear(22,16),nn.SiLU(),nn.Linear(16,1))
    def embedding(self,w,s):
        _,_,h,signal=self.trunk(w,s)
        keep=w[...,-1].any(1)
        site=(s-s.mean(1,keepdim=True))/10
        count=w[...,-1:].mean(1)
        feat=torch.cat([h,site,signal,count],-1)
        quality=.25+.75*self.gain(feat).sigmoid()
        return h,site,keep,quality
    def projected(self,h,site,available,quality,center):
        strength=available[...,None]*quality
        features=strength*h+(1-strength)*self.missing
        return self.trunk.xy(self.trunk.fuse(torch.cat([features,site],dim=-1).flatten(1)))*10+center


def fit(d,seed,epochs):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=Subsets()
    net.trunk.load_state_dict(torch.load(SYNTH/f"synthetic-seed-{seed}.pt",weights_only=True))
    # Start very close to intact propagation for received links.
    nn.init.zeros_(net.gain[-1].weight)
    nn.init.constant_(net.gain[-1].bias,3.)
    opt=torch.optim.AdamW(net.parameters(),lr=.00085,weight_decay=.005)
    ix=np.flatnonzero(d["role"]=="train")
    _,inv,counts=np.unique(np.floor(d["xy"][ix].numpy()/2),axis=0,return_inverse=True,return_counts=True)
    freq=np.where(d["pseudo"][ix],.35,1.)/np.sqrt(counts[inv])
    freq/=freq.sum()
    states={}
    for epoch in range(1,max(epochs)+1):
        for _ in range(15):
            q=ix[rng.choice(len(ix),64,p=freq)]
            w,s,xy=d["windows"][q],d["site"][q],d["xy"][q]
            h,site,seen,qual=net.embedding(w,s)
            keep=seen.clone()
            drop=torch.randint(4,(len(q),))
            keep[torch.arange(len(q)),drop]=False
            full=net.projected(h,site,seen,qual,s.mean(1))
            three=net.projected(h,site,keep,qual,s.mean(1))
            pos=((full-xy).square().sum(1)+.25).sqrt().mean()
            aux=((three-xy).square().sum(1)+.25).sqrt().mean()
            ranges=F.softplus(net.trunk.range(h).squeeze(-1))*10
            range_loss=F.smooth_l1_loss(ranges,(s-xy[:,None]).norm(dim=-1),beta=2.)
            loss=pos+.5*aux+.20*range_loss
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),7)
            opt.step()
        if epoch in epochs: states[epoch]={k:v.detach().clone() for k,v in net.state_dict().items()}
    return states


@torch.no_grad()
def infer(d,q,seed,state):
    net=Subsets();net.load_state_dict(state);net.eval()
    w,s=d["windows"][q],d["site"][q]
    h,site,seen,quality=net.embedding(w,s)
    center=s.mean(1)
    pool=[]
    for excluded in range(4):
        keep=seen.clone();keep[:,excluded]=False
        pool.append(net.projected(h,site,keep,quality,center))
    pool=torch.stack(pool,axis=1)
    full=net.projected(h,site,seen,quality,center)
    # Leave out branches with a large disagreement or a weak retained link.
    errors=((pool-full[:,None]).square().sum(-1)+.3).sqrt()
    importance=(1/(1+errors)).softmax(1)
    return [full.numpy(),(pool*importance[...,None]).sum(1).numpy()]


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    for part in ("spatial","chrono"):
        d=prepared(chrono=part=="chrono")
        v=np.flatnonzero(d["role"]=="validation")
        te=np.flatnonzero(d["role"]=="test")
        with np.load(FIELD/"host-ordinal"/("spatial.npz" if part=="spatial" else "chronology.npz")) as f: orig=dict(f)
        epochs=(10,30,75) if part=="spatial" else (recipe["epoch"],)
        models={seed:fit(d,seed,epochs) for seed in SEEDS}
        if part=="spatial":
            choices=[]
            for ep in epochs:
                direct,omit=np.mean([infer(d,v,seed,models[seed][ep]) for seed in SEEDS],axis=0)
                for remove in (0.,.5):
                    cand=direct*(1-remove)+omit*remove
                    for mix in (0.,.5,1.):
                        p=cand*mix+(1-mix)*orig["val_pred"]
                        choices.append(dict(epoch=ep,subset_mix=remove,fraction=mix,metrics=report(p,orig["val_truth"])))
            recipe=min(choices,key=lambda x:x["metrics"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=recipe,candidates=choices),indent=2))
        direct,omit=np.mean([infer(d,te,seed,models[seed][recipe["epoch"]]) for seed in SEEDS],axis=0)
        candidate=direct*(1-recipe["subset_mix"])+omit*recipe["subset_mix"]
        p=candidate*recipe["fraction"]+(1-recipe["fraction"])*orig["pred"]
        np.testing.assert_array_equal(orig["epochs"],d["t"][te])
        out=dict(trial=report(p,orig["truth"]),standalone=report(candidate,orig["truth"]))
        np.savez_compressed(OUT/(part+".npz"),epochs=orig["epochs"],pred=p,truth=orig["truth"])
        for seed in SEEDS: torch.save(models[seed][recipe["epoch"]],OUT/f"{part}-{seed}.pt")
        (OUT/(part+".json")).write_text(json.dumps(out,indent=2))
        print(part,recipe,out,flush=True)


if __name__=="__main__":
    main()
