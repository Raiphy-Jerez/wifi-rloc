"""Marginalize relative orientation of two RF windows in a circular learned comparison space."""

import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from host_sim_metric import FIELD,prepared
from host_ordinal import refs,inputs,invert,SEEDS,report

OUT=FIELD/"host-relative-heading"


class Compare(nn.Module):
    def __init__(self,n,ring_size):
        super().__init__()
        self.ring=ring_size;self.width=8
        self.single=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32+self.ring*self.width))
        self.branch=nn.Sequential(nn.Linear(32*3+16,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,6))
        self.temperature=nn.Parameter(torch.tensor(-1.))
    def compare(self,a,b):
        s1,s2=a[:,:32],b[:,:32]
        va=a[:,32:].reshape(len(a),self.ring,self.width)
        vb=b[:,32:].reshape(len(b),self.ring,self.width)
        va=F.normalize(va,dim=-1);vb=F.normalize(vb,dim=-1)
        # All orientation hypotheses document the same latent cyclic coordinate.
        # Rolling either shape independently merely permutes the hypotheses.
        aligned=torch.stack([vb.roll(i,dims=1) for i in range(self.ring)],dim=1)
        u=va[:,None,:,:]
        minus=(u-aligned);corr=(u*aligned).mean(2)
        delta_feature=(minus*(u*aligned)).mean(2)
        # Additional modulation couples each match's component to the antisymmetric embedding offset.
        corr_weight=torch.softmax(corr.mean(2)/(.01+.19*self.temperature.sigmoid()),dim=1)
        def side(d,local):
            base=torch.cat([d,(s1+s2)/2,d.abs()],1)
            return self.branch(torch.cat((base[:,None,:].expand(-1,self.ring,-1),corr,local),2))
        # Reverse uses the same orientation pairs in the inverse order, so the weights are symmetric.
        l=side(s1-s2,delta_feature);r=side(s2-s1,-delta_feature)
        d=.5*(l-r); p=(d[:,:,:2].sigmoid()*corr_weight[:,:,None]).sum(1).clamp(.00001,.99999)
        each_offset=10*d[:,:,2:4]
        off=(each_offset*corr_weight[:,:,None]).sum(1)
        sd=.4+4.5*((l[:,:,4:]+r[:,:,4:])*.5).sigmoid()
        pooled_sd=((sd.square()+(each_offset-off[:,None])**2)*corr_weight[:,:,None]).sum(1).sqrt()
        return torch.logit(p),off,pooled_sd


def compare_fit(ds,tr,held,n,steps):
    x=inputs(ds,tr)
    # Inputs include frozen synthetic RF features; no field labels train this upstream encoder.
    y=ds["xy"]
    w,all_pairs,hard=refs(y[tr].numpy(),ds["t"][tr])
    outputs={s:[] for s in steps}
    for seed in SEEDS:
        torch.manual_seed(seed); rng=np.random.default_rng(seed)
        net=Compare(x.shape[1],n)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.012)
        for step in range(1,max(steps)+1):
            i=rng.choice(len(tr),112,p=w)
            j=[rng.choice(hard[a] if k%2==0 and len(hard[a]) else all_pairs[a]) for k,a in enumerate(i)]
            a=tr[i];b=tr[j]
            both=torch.cat([x[a],x[b]]);z=net.single(both+.035*torch.randn_like(both))
            sign,off,sd=net.compare(z[:len(i)],z[len(i):])
            diff=y[a]-y[b]
            loss=F.binary_cross_entropy_with_logits(sign,(diff/.6).sigmoid())+.36*(torch.log(sd)+torch.log1p(.5*((diff-off)/sd)**2)).mean()
            if n>1:
                # Give each latent pattern an identifiable circular neighborhood
                # and discourage a trivial flat angular profile.
                profile=z[:,32:].reshape(len(z),n,-1)
                loss+=.013*(profile-profile.roll(1,dims=1)).square().mean()
                loss+=.025*F.relu(.23-profile.std(1,unbiased=False)).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
            if step in steps:
                outputs[step].append(invert(net,x,tr,held,y[tr].numpy(),w))
    return {s:np.mean(v,axis=0) for s,v in outputs.items()}


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    result={}
    for part in ("spatial","chronology"):
        ds=prepared(chrono=part=="chronology");tr=np.flatnonzero((ds["role"]=="train")&~ds["pseudo"])
        v=np.flatnonzero(ds["role"]=="validation");tt=np.flatnonzero(ds["role"]=="test")
        assert np.abs(ds["t"][tr,None]-ds["t"][tt]).min()>=1e6
        with np.load(FIELD/"host-ordinal"/f"{part}.npz") as f:
            np.testing.assert_array_equal(f["epochs"],ds["t"][tt]);orig=f["pred"]
            if part=="spatial":base=f["val_pred"];np.testing.assert_array_equal(ds["t"][v],f["val_epochs"])
        if part=="spatial":
            choices={};vpred={}
            for n in (1,8):
                guesses=compare_fit(ds,tr,v,n,(150,400))
                fits=[]
                for s,p in guesses.items():
                    for a in ((1.,) if n==1 else (0.,.25,.5,.75,1.)):
                        estimate=a*p+(1-a)*base;m=report(estimate,ds["xy"][v].numpy())
                        fits.append((m["median_tail_score"],s,a,m,estimate))
                key=("control" if n==1 else "heading")
                opts=[("single" if n==1 else "pure",[c for c in fits if c[2]==1.])]
                if n!=1:opts.append(("combined",fits))
                for label,rows in opts:
                    score,steps,frac,m,p=min(rows,key=lambda t:t[0])
                    choices[label]=dict(ring=n,steps=steps,weight=frac,validation=m)
                    vpred[label]=p
            (OUT/"selection.json").write_text(json.dumps(choices,indent=2))
        needed={(c["ring"],c["steps"]) for c in choices.values()}
        raw={}
        for n in set(x[0] for x in needed):
            for s,p in compare_fit(ds,tr,tt,n,sorted(s for m,s in needed if m==n)).items():raw[n,s]=p
        ys=ds["xy"][tt].numpy()
        bundle=dict(epochs=ds["t"][tt],truth=ys,reference=orig);metrics={"reference":report(orig,ys)}
        for n,c in choices.items():
            p=raw[c["ring"],c["steps"]]*c["weight"]+orig*(1-c["weight"])
            metrics[n]=report(p,ys);bundle[n]=p
        if part=="spatial":
            bundle.update(val_epochs=ds["t"][v],val_pred=vpred["combined"],val_truth=ds["xy"][v].numpy())
        np.savez_compressed(OUT/f"{part}.npz",**bundle)
        result[part]=metrics
        (OUT/"results.json").write_text(json.dumps(result,indent=2))
        print(part,metrics,flush=True)


if __name__=="__main__":
    main()
