"""Fine-tune synthetic packet encoders end to end with the original ordinal head."""

import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from host_sim_metric import FIELD,Encoder,prepared
from host_ordinal import SEEDS,Compare,refs,invert,report

OUT=FIELD/"host-ordinal-joint"


class Pipeline(nn.Module):
    def __init__(self,ds,training,partition,seed):
        super().__init__()
        self.enc=nn.ModuleList([Encoder(),Encoder()])
        for net,synthseed in zip(self.enc,(31,73)):
            net.load_state_dict(torch.load(FIELD/"host-sim-metric"/f"synthetic-seed-{synthseed}.pt",weights_only=True))
        with torch.no_grad():
            feat,_,_=self.raw(ds["windows"][training],ds["site"][training])
            q=np.percentile(feat.numpy(),[10,50,90],axis=0)
            self.register_buffer("center",torch.tensor(q[1],dtype=torch.float32))
            self.register_buffer("scale",torch.tensor(np.maximum((q[2]-q[0])/2.56,.05),dtype=torch.float32))
        self.head=Compare(feat.shape[-1])
        self.head.load_state_dict(torch.load(FIELD/"host-ordinal"/f"{partition}-{seed}-200.pt",weights_only=True))

    def raw(self,w,s):
        features=[];positions=[];ranges=[]
        for net in self.enc:
            xy,d,h,signal=net(w,s)
            features.extend([xy,h.flatten(1)])
            positions.append(xy);ranges.append(d)
        features.append(signal.flatten(1))
        return torch.cat(features,1),torch.stack(positions),torch.stack(ranges)

    def vec(self,w,sites):
        raw,p,d=self.raw(w,sites)
        return ((raw-self.center)/self.scale).clamp(-5,5),p,d


def fits(ds,part,query_ids,epochs,mode,save=False):
    tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
    y=ds["xy"];w=ds["windows"];site=ds["site"]
    cal,all_pairs,hard_pairs=refs(y[tr].numpy(),ds["t"][tr])
    preds={k:[] for k in epochs}
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed+345)
        model=Pipeline(ds,tr,part,seed)
        start={k:t.detach().clone() for k,t in model.enc.named_parameters()}
        opt=torch.optim.AdamW([dict(params=model.head.parameters(),lr=.00025),
                               dict(params=model.enc.parameters(),lr=.00007 if mode=="joint" else 0.)],weight_decay=.005)
        for step in range(1,max(epochs)+1):
            ii=rng.choice(len(tr),48,p=cal);jj=[]
            for n,i in enumerate(ii):
                pool=hard_pairs[i] if n%2 and len(hard_pairs[i]) else all_pairs[i]
                jj.append(rng.choice(pool))
            ai=tr[ii];bi=tr[jj]
            idx=np.r_[ai,bi]
            original=w[idx]
            batch=original.clone()
            batch[...,0]+=torch.randn((len(idx),1,4))*.065*original[...,-1]
            batch[...,-1]*=(torch.rand(batch[...,-1].shape)>.05)
            z,p,r=model.vec(batch,site[idx])
            key=model.head.single(z+torch.randn(z.shape)*.02)
            a,b,sigma=model.head.compare(key[:len(ai)],key[len(ai):])
            delta=y[ai]-y[bi]
            loss=F.binary_cross_entropy_with_logits(a,(delta/.6).sigmoid())+.36*(
                torch.log(sigma)+torch.log1p(.5*((delta-b)/sigma)**2)).mean()
            # A conservative XY/range supervised side task keeps the feature network anchored
            # to physical units as the comparator's gradients update its packet/anchor layers.
            targetrange=torch.linalg.vector_norm(y[idx,None]-site[idx],dim=-1)
            geo=F.smooth_l1_loss(p/10,y[idx][None].expand_as(p)/10,beta=.3)
            geo+=.35*F.smooth_l1_loss(r/10,targetrange[None].expand_as(r)/10,beta=.3)
            tether=sum((parameter-start[k]).square().mean() for k,parameter in model.enc.named_parameters())
            obj=loss+.35*geo+.01*tether
            opt.zero_grad();obj.backward();nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
            if step in epochs:
                with torch.no_grad():
                    f=torch.cat([model.vec(w[i:i+96],site[i:i+96])[0] for i in range(0,len(w),96)])
                preds[step].append(invert(model.head,f,tr,query_ids,y[tr].numpy(),cal))
                if save:torch.save(model.state_dict(),OUT/f"{part}-{mode}-{seed}-{step}.pt")
    return {k:np.mean(v,axis=0) for k,v in preds.items()}


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    result={}
    for part,chrono in (("spatial",False),("chronology",True)):
        ds=prepared(chrono=chrono);tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
        te=np.flatnonzero(ds["role"]=="test")
        val=np.flatnonzero(ds["role"]=="validation")
        assert np.abs(ds["t"][tr,None]-ds["t"][te]).min()>=1e6
        with np.load(FIELD/"host-domain"/("chrono-predictions.npz" if chrono else "spatial-predictions.npz")) as s:
            baseline=s["pred"]
            np.testing.assert_array_equal(s["epochs"],ds["t"][te])
            if not chrono:
                np.testing.assert_array_equal(s["val_epochs"],ds["t"][val]);bv=s["val_pred"]
        with np.load(FIELD/"host-ordinal"/f"{part}.npz") as s:
            np.testing.assert_array_equal(s["epochs"],ds["t"][te])
            old=s["pred"]
            if not chrono: oldval=s["val_pred"]
        if not chrono:
            cases=[dict(mode="original",step=0,validation=report(oldval,ds["xy"][val].numpy()))]
            vv={}
            for method in ("joint","frozen_head_only"):
                for step,p in fits(ds,part,val,(75,225),method).items():
                    p=.75*p+.25*bv;vv[(method,step)]=p
                    cases.append(dict(mode=method,step=step,validation=report(p,ds["xy"][val].numpy())))
            by_method={m:min((c for c in cases if c["mode"]==m),key=lambda c:c["validation"]["median_tail_score"])
                       for m in ("original","joint","frozen_head_only")}
            selected=min(cases,key=lambda c:c["validation"]["median_tail_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(primary=selected,by_method=by_method,cases=cases),indent=2)+"\n")
        truth=ds["xy"][te].numpy();out={}; result[part]={"original":report(old,truth)}
        for method in ("joint","frozen_head_only"):
            k=by_method[method]["step"]
            p=.75*fits(ds,part,te,(k,),method,True)[k]+.25*baseline
            out[method]=p;result[part][method]=report(p,truth)
        out["original"]=old
        out["pred"]=out[selected["mode"]]
        if not chrono:
            out.update(val_truth=ds["xy"][val].numpy(),val_epochs=ds["t"][val],
                       val_pred=oldval if selected["mode"]=="original" else vv[(selected["mode"],selected["step"])])
        np.savez_compressed(OUT/f"{part}.npz",epochs=ds["t"][te],truth=truth,**out)
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(selected=selected,results=result),indent=2))


if __name__=="__main__":
    main()
