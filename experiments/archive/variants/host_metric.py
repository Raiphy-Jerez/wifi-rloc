"""Learn shared packet encoders from disjoint training-frame sets."""

import csv
import json
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from combined_history import ROOT, evaluate, reference
from combined_history_chronology import windows
from calibrate_rssi import descriptors

OUT = ROOT / "host-metric"
SEED = 2807
T = 40


def packet_features(raw, rssi, channel, mask):
    """Retain packet order, channel and relative spectrum without raw CFO phase."""
    z = raw[...,1:256:2].astype('f') + 1j*raw[...,:256:2].astype('f')
    k = np.r_[np.arange(32),np.arange(-32,0)]
    bins = np.flatnonzero((abs(k)>1)&(abs(k)<=26))
    bins = bins[np.argsort(k[bins])]
    h = z[...,64+bins]
    logamp = np.log(np.maximum(abs(h),1))
    shape = logamp-logamp.mean(-1,keepdims=True)
    frequency = np.stack([part.mean(-1) for part in np.array_split(shape,8,axis=-1)],axis=-1)
    adjacent = np.diff(k[bins])==1
    phasor = h / np.maximum(abs(h),1.)
    grad = phasor[...,1:]*phasor[...,:-1].conj()
    turn = grad[...,1:]*grad[...,:-1].conj()
    smooth = abs(1.-turn[...,adjacent[:-1]&adjacent[1:]])
    curvature=np.stack([part.mean(-1) for part in np.array_split(smooth,4,axis=-1)],axis=-1)
    desc=descriptors(raw)
    avg = np.divide((rssi*mask).sum(-1), mask.sum(-1), out=np.full(len(mask),-65.),where=mask.sum(-1)>0)
    ch = np.repeat(channel[:,None],4,axis=1)
    meta = np.stack(((rssi+65)/10,(rssi-avg[:,None])/10,(ch-6)/5,np.cos((ch-1)*2*np.pi/11),
                     np.sin((ch-1)*2*np.pi/11),logamp.mean(-1)),axis=-1)
    return np.concatenate((meta,frequency,curvature,desc),axis=-1).astype('f')


def load(paths, requested, excluded=()):
    lookup = {int(t):i for i,t in enumerate(requested)}
    out = None
    raw_used = set()
    masks = np.zeros((len(requested),T,4),bool)
    for path in paths:
        with np.load(path) as data:
            ts, raw = data["elapsed_us"],data["raw"][:,:4]
            mask = data["mask"][:,:4]
            rssi = np.rint(data["meta"][:,:4,0]*100)
            channels = data["channel"]
        vec = np.concatenate([packet_features(raw[j:j+256],rssi[j:j+256],channels[j:j+256],mask[j:j+256]) for j in range(0,len(mask),256)])
        if out is None:
            out = np.zeros((*masks.shape,vec.shape[-1]),np.float32)
        for i,t in enumerate(ts):
            n = lookup.get(int(t))
            if n is None:
                continue
            l = i
            while l>0 and i-l+1<T and ts[l]-ts[l-1]==25000:
                l-=1
            depth=i-l+1
            out[n,-depth:] = vec[l:i+1]
            masks[n,-depth:] = mask[l:i+1]
            raw_used.update(ts[l:i+1])
    assert masks.any(1).all()
    assert raw_used.isdisjoint(excluded)
    return out, masks, raw_used


class Encoder(nn.Module):
    def __init__(self, inputs, style):
        super().__init__()
        self.style=style
        self.packet=nn.Sequential(nn.Linear(inputs,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU())
        self.att=nn.Linear(24,1)
        self.anchor=nn.Sequential(nn.Linear(24*3+2,48),nn.SiLU(),nn.Linear(48,16),nn.LayerNorm(16))
        self.range=nn.Linear(16,1)
        self.embed=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,16))
        self.xy=nn.Sequential(nn.SiLU(),nn.Linear(16,2))
        anchors = np.asarray(json.loads((ROOT / "layout.json").read_text())["anchors"])[:, :2]
        self.register_buffer("anchors", torch.tensor((anchors-10)/10, dtype=torch.float32))

    def forward(self, x, m):
        p=self.packet(x)
        keep=m[:,:,:,None]
        n=keep.sum(1).clamp_min(1)
        avg=(p*keep).sum(1)/n
        spread=(((p-avg[:,None]).square()*keep).sum(1)/n + 1e-5).sqrt()
        weights=self.att(p).masked_fill(~keep,-1e4).softmax(1)
        attended=(p*weights).sum(1)
        by_anchor=self.anchor(torch.cat((avg,spread,attended,self.anchors.expand(x.shape[0],-1,-1)),dim=-1))
        d=F.softplus(self.range(by_anchor).squeeze(-1))
        emb=self.embed(by_anchor.flatten(1))
        return self.xy(emb),d,emb


def train_fit(train_inputs, train_masks, train_xy, interpolated, other_inputs, other_masks, style, steps, checkpoints, save_path=None):
    torch.manual_seed(SEED)
    # Standardization is fitted only on training observations.
    values=train_inputs[train_masks]
    mid=np.median(values,axis=0)
    q=np.percentile(values,[15,85],axis=0)
    scale=np.maximum((q[1]-q[0])/2.07,.025)
    def scale_x(x):
        return torch.tensor(np.clip((x-mid)/scale,-6,6),dtype=torch.float32)
    x,m=scale_x(train_inputs),torch.tensor(train_masks)
    vx,vm=scale_x(other_inputs),torch.tensor(other_masks)
    xy=torch.tensor((train_xy-10)/10,dtype=torch.float32)
    cells=[tuple(c) for c in np.floor(train_xy/2)]
    counts=Counter(cells)
    w=torch.tensor(np.where(interpolated,.35,1.) / np.sqrt([counts[c] for c in cells]),dtype=torch.float32)
    w/=w.mean()
    net=Encoder(x.shape[-1],style)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.008)
    gen=torch.Generator().manual_seed(SEED+1)
    reports = {}
    for step in range(1,steps+1):
        idx=torch.randint(len(x),(32,),generator=gen)
        xx=x[idx]+.025*torch.randn(x[idx].shape,generator=gen)
        mm=m[idx] & (torch.rand(m[idx].shape,generator=gen)>.06)
        pred,ranges,embed=net(xx,mm)
        err=F.smooth_l1_loss(pred,xy[idx],beta=.25,reduction="none").sum(1)
        trg=torch.linalg.vector_norm(xy[idx,None]-net.anchors,dim=-1)
        loss=(w[idx]*err).mean()
        if style in ("range","metric"):
            loss+=.35*(F.smooth_l1_loss(ranges,trg,beta=.3,reduction="none").mean(1)*w[idx]).mean()
        if style=="metric":
            # Pairwise location differences directly supervise embedding distance.
            dist=torch.cdist(embed,embed)/4
            target=torch.cdist(xy[idx],xy[idx])
            loss+=.2*F.smooth_l1_loss(dist,target,beta=.25)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5)
        opt.step()
        if step in checkpoints:
            with torch.no_grad():
                p=torch.cat([net(vx[s:s+128],vm[s:s+128])[0] for s in range(0,len(vx),128)]).numpy()*10+10
            reports[step]=p
    if save_path is not None:
        torch.save(dict(style=style, steps=steps, packet_features=x.shape[-1], state=net.state_dict(),
                        input_center=torch.tensor(mid), input_scale=torch.tensor(scale),
                        seed=SEED), save_path)
    return reports


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    with np.load(ROOT/"dense-training/training-labels.npz") as tr:
        ts,xy,pseudo=tr["epochs"],tr["xy"],tr["interpolated"]
    with (ROOT/"spatial-split.csv").open() as stream:
        records=list(csv.DictReader(stream))
    def when(role):
        return np.array([int(r["elapsed_us"]) for r in records if r["role"]==role])
    val,test=when("validation"),when("test")
    blocked=set().union(*(set(np.arange(t-39*25000,t+1,25000)) for t in np.r_[val,test,when("buffer")]))
    rx,rm,frames=load(paths,ts,blocked)
    valx,valm,vframes=load(paths,val,frames)
    evalx,evalm,tframes=load(paths,test,frames|vframes)
    valxy=reference(val,"validation")
    with np.load(ROOT/"combined-history/predictions.npz") as ref:
        np.testing.assert_array_equal(val,ref["val_epochs"])
        np.testing.assert_array_equal(test,ref["epochs"])
        kv=ref["val_pred"]
        kt=ref["pred"]
    best=None
    chosen_single=None
    validation_prediction=None
    for style in ("direct","range","metric"):
        values=train_fit(rx,rm,xy,pseudo,valx,valm,style,700,(70,160,300,500,700),None)
        for steps, vp in values.items():
            for fraction in (0.,.25,.5,.75,1.):
                blended=vp*fraction+kv*(1-fraction)
                score=evaluate(blended,valxy)
                recipe=dict(style=style,steps=steps,neural_fraction=fraction,validation=score)
                if fraction==1. and (chosen_single is None or score["selection_score"]<chosen_single["validation"]["selection_score"]):
                    chosen_single=recipe
                if best is None or score["selection_score"]<best["validation"]["selection_score"]:
                    best=recipe
                    validation_prediction=blended.copy()
    (OUT/"selection.json").write_text(json.dumps(dict(primary=best,standalone=chosen_single),indent=2)+"\n")
    np.savez_compressed(OUT/"validation-predictions.npz",epochs=val,truth=valxy,pred=validation_prediction)
    truth=reference(test,"test")
    def apply(recipe,tx,tm,y,ps,ex,em,base,model_path=None):
        step=recipe["steps"]
        values=train_fit(tx,tm,y,ps,ex,em,recipe["style"],step,(step,),model_path)
        f=recipe["neural_fraction"]
        return values[step]*f + base*(1-f)
    pred=apply(best,rx,rm,xy,pseudo,evalx,evalm,kt,OUT/"packet-encoder.pt")
    standalone=apply(chosen_single,rx,rm,xy,pseudo,evalx,evalm,kt)
    audit=dict(train_frames=len(frames),val_frames=len(vframes),test_frames=len(tframes),cross_role_frames=0)
    result=dict(audit=audit,spatial=evaluate(pred,truth),standalone=evaluate(standalone,truth))
    splits=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    tt,ft=windows(splits["train"],True)
    te,fe=windows(splits["test"],False)
    assert ft.isdisjoint(fe)
    stamp=np.array([r[0] for r in te])
    with np.load(ROOT/"combined-history/chronology-predictions.npz") as ref:
        np.testing.assert_array_equal(stamp,ref["epochs"])
        kc=ref["pred"]
    cx,cm,cf=load(splits["train"],[r[0] for r in tt])
    ex,em,ef=load(splits["test"],stamp,cf)
    chrono=apply(best,cx,cm,np.stack([r[1] for r in tt]),np.array([r[2] for r in tt]),ex,em,kc,OUT/"chronology-packet-encoder.pt")
    ctruth=np.stack([r[1] for r in te])
    result["chronology"]=evaluate(chrono,ctruth)
    result["chronology_train_frames"]=len(cf)
    result["chronology_test_frames"]=len(ef)
    result["chronology_cross_role_frames"]=len(cf&ef)
    np.savez_compressed(OUT/"predictions.npz",epochs=test,truth=truth,pred=pred,standalone=standalone,
                        chronology_epochs=stamp,chronology_truth=ctruth,chronology=chrono)
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(selection=best,standalone=chosen_single,results=result),indent=2))


if __name__=="__main__":
    main()
