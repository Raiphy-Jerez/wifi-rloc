"""Shared within-packet complex-spectrum convolution with synthetic geometry supervision."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.distance import cdist
from scipy.linalg import solve

from host_spectral import ROOT,FIELD,FRAME,load_registry,chrono_labels
from host_sim_metric import geometry,evaluate

OUT=FIELD/"host-packet-conv"
ORD=FIELD/"host-ordinal"
K=np.r_[np.arange(-26,0),np.arange(2,27)]
SEED=1855


def spectra(raw,length,rssi,channel):
    z=raw[...,1:256:2].astype(np.float32)+1j*raw[...,:256:2].astype(np.float32)
    l=z[..., K%64]
    h=np.where((length>=256)[...,None],z[...,64+K%64],l)
    m=abs(h); ml=abs(l)
    db=20*np.log10(np.maximum(m,1));dl=20*np.log10(np.maximum(ml,1))
    mag=(db-db.mean(-1,keepdims=True))/6
    u=h/np.maximum(m,1e-4)
    # Multiplicative second difference cancels arbitrary packet phase and any
    # affine timing slope. No phase product crosses the DC gap.
    curv=np.zeros_like(h)
    valid=(np.diff(K)[:-1]==1)&(np.diff(K)[1:]==1)
    curv[...,1:-1]=np.where(valid,u[...,2:]*u[...,:-2]*u[...,1:-1].conj()**2,0)
    shift=np.where(valid,1.,0)
    curvre=curv.real.copy();curvre[...,1:-1]-=shift
    diff=(dl-db)/6
    # Taper missing bins in the impulse response, align its peak to remove
    # integer packet-detection offset, and suppress absolute carrier phase.
    band=np.zeros((*h.shape[:-1],64),dtype=np.complex64)
    band[...,K%64]=h*np.hanning(len(K))
    cir=np.abs(np.fft.ifft(band))
    peak=cir.argmax(-1)
    aligned=np.take_along_axis(cir,(peak[...,None]+np.arange(-25,26))%64,axis=-1)
    aligned=np.log1p(20*aligned/np.maximum(cir.max(-1,keepdims=True),1e-6))
    wave=np.stack([mag,diff,np.clip(curvre*5,-5,5),np.clip(curv.imag*5,-5,5),aligned],axis=-2)
    # Keep high-resolution features and a small metadata side channel.
    scalar=np.stack([(rssi+60)/10,np.broadcast_to((channel[:,None]-6)/5,rssi.shape),
                     (db.mean(-1)-25)/8,(dl.mean(-1)-25)/8],axis=-1)
    return wave.astype(np.float32),scalar.astype(np.float32)


class Filter(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(5,12,5,stride=2,padding=2),nn.SiLU(),
            nn.Conv1d(12,16,3,stride=2,padding=1),nn.SiLU(),nn.AdaptiveAvgPool1d(4),nn.Flatten())
        self.packet=nn.Sequential(nn.Linear(68,28),nn.SiLU(),nn.Linear(28,16),nn.SiLU())
        self.distance=nn.Linear(16,1)
    def forward(self,w,s):
        z=self.packet(torch.cat((self.conv(w),s),-1))
        return z,F.softplus(self.distance(z)).flatten()*10


def synthetic_packets():
    allparts={}
    split=json.loads((ROOT/"synthetic-splits.json").read_text())["splits"]
    for part in ("train","val"):
        ws=[];ss=[];ys=[]
        for path in split[part]:
            with np.load(path) as f:
                assert (f["truth_source"]=="SIMULATED").all()
                select=np.arange(2,len(f["elapsed_us"]),5)
                valid=f["mask"][select,:4]
                meta=f["meta"][select,:4]
                w,s=spectra(f["raw"][select,:4,:256],f["length"][select,:4],meta[...,0]*100,f["channel"][select])
                pt=f["target"][select,:2]
                site=geometry(f)
                d=np.linalg.norm(site[None]-pt[:,None],axis=-1)
                ws.append(w[valid]);ss.append(s[valid]);ys.append(d[valid])
        allparts[part]=tuple(torch.tensor(np.concatenate(v),dtype=torch.float32) for v in (ws,ss,ys))
    return allparts


def pretrain():
    data=synthetic_packets()
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    net=Filter();opt=torch.optim.AdamW(net.parameters(),lr=.002)
    best=None
    for ep in range(1,17):
        w,s,y=data["train"]
        for ids in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/256))):
            meta=s[ids].clone();meta[:,0]+=torch.randn(len(ids))*.35
            meta[:,2:]+=torch.randn(len(ids),2)*.14
            _,pred=net(w[ids],meta)
            loss=F.smooth_l1_loss(pred,y[ids],beta=1.5)
            opt.zero_grad();loss.backward();opt.step()
        if ep%4==0:
            with torch.no_grad():
                w,s,y=data["val"]
                val=torch.cat([net(w[i:i+256],s[i:i+256])[1] for i in range(0,len(y),256)])
                rmse=float((val-y).square().mean().sqrt())
            if best is None or rmse<best[0]:
                best=(rmse,ep,{k:v.clone() for k,v in net.state_dict().items()})
    net.load_state_dict(best[2]);torch.save(best[2],OUT/"synthetic-filters.pt")
    audit=dict(sim_train_packets=len(data["train"][2]),sim_validation_packets=len(data["val"][2]),range_validation_rmse_m=best[0],epoch=best[1])
    (OUT/"pretraining.json").write_text(json.dumps(audit,indent=2))
    return net


def collect(chrono):
    registry,paths=load_registry(chrono)
    waves=[];metas=[];rows=[];use={r:set() for r in ("train","validation","test","buffer")};offset=0
    for part,path in paths:
        with np.load(path) as f:
            ts=f["elapsed_us"];seen=f["mask"][:,:4];meta=f["meta"][:,:4];site=geometry(f)
            w,s=spectra(f["raw"][:,:4,:256],f["length"][:,:4],meta[...,0]*100,f["channel"])
            reg=chrono_labels(ts,f["target"],part) if chrono else registry
        pointer=np.full(seen.shape,-1,int)
        pointer[seen]=np.arange(seen.sum())+offset
        offset+=seen.sum();waves.append(w[seen]);metas.append(s[seen])
        for i in sorted([i for i,t in enumerate(ts) if t in reg],key=lambda i:reg[int(ts[i])][1]):
            t=int(ts[i]);role,pseudo,xy=reg[t]
            lo=max(i-39,0);gaps=np.flatnonzero(np.diff(ts[lo:i+1])!=FRAME)
            if len(gaps):lo+=gaps[-1]+1
            if i-lo<15 or not seen[i-15:i+1].any(0).all():continue
            stamps=set(ts[lo:i+1])
            if pseudo and any(stamps&use[r] for r in ("test","validation","buffer")):continue
            use[role].update(stamps)
            if role!="buffer":rows.append((t,role,pseudo,xy,site,pointer[lo:i+1]))
    for a in use:
        for b in use:
            if a!=b:assert not(use[a]&use[b])
    return sorted(rows,key=lambda v:v[0]),torch.from_numpy(np.concatenate(waves)),torch.from_numpy(np.concatenate(metas))


def field_features(extracted,initial,epochs):
    rows,w,s=extracted
    tr=[r for r in rows if r[1]=="train" and not r[2]]
    net=Filter();net.load_state_dict(initial.state_dict())
    ids=[];distance=[]
    for _,_,_,xy,site,packets in tr:
        d=np.linalg.norm(site-xy[None],axis=1)
        use=packets>=0
        ids.extend(packets[use]);distance.extend(np.broadcast_to(d,packets.shape)[use])
    ids=torch.from_numpy(np.asarray(ids));distance=torch.tensor(np.asarray(distance),dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.002)
    rng=np.random.default_rng(SEED)
    for _ in range(epochs):
        for ix in np.array_split(rng.permutation(len(ids)),int(np.ceil(len(ids)/256))):
            _,p=net(w[ids[ix]],s[ids[ix]])
            loss=F.smooth_l1_loss(p,distance[ix],beta=2.)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
    with torch.no_grad():
        z=np.concatenate([net(w[i:i+256],s[i:i+256])[0].numpy() for i in range(0,len(s),256)])
    feats=[]
    for _,_,_,_,_,p in rows:
        blocks=[]
        for a in range(4):
            ix=p[:,a][p[:,a]>=0]
            centered=s[ix,0].numpy()
            blocks.append(np.r_[z[ix].mean(0),z[ix].std(0),np.quantile(centered,[.15,.5,.85])])
        feats.append(np.concatenate(blocks))
    return np.stack(feats),net


def run(chrono,initial):
    tag="chrono" if chrono else "spatial"
    ds=collect(chrono)
    rows=ds[0];xy=np.array([r[3] for r in rows])
    roles=np.array([r[1] for r in rows]);ts=np.array([r[0] for r in rows])
    tr,va,te=[np.flatnonzero(roles==r) for r in ("train","validation","test")]
    cells=list(map(tuple,np.floor(xy[tr]/2)));cnt=Counter(cells)
    reg=np.sqrt([cnt[c] for c in cells])/np.where([rows[i][2] for i in tr],.35,1.)
    with np.load(FIELD/"host-ordinal"/("chronology.npz" if chrono else "spatial.npz")) as base:
        bp=base["pred"];np.testing.assert_array_equal(base["epochs"],ts[te])
        if not chrono:bv=base["val_pred"];np.testing.assert_array_equal(base["val_epochs"],ts[va])
    if chrono:
        cfg=json.loads((OUT/"selection.json").read_text())["chosen"]
        if cfg["fraction"]==0:
            target_config=json.loads((OUT/"selection.json").read_text())["best_packet_only"]
        else: target_config=cfg
        combos=[target_config["tune_epochs"]]
    else: combos=[0,4,12]
    choices=[];pool={}
    for ep in combos:
        feat,net=field_features(ds,initial,ep)
        lo,hi=np.percentile(feat[tr],[10,90],axis=0); center=np.median(feat[tr],axis=0)
        scale=np.maximum((hi-lo)/2.563,.065)
        z=np.clip((feat-center)/scale,-6,6)/np.sqrt(feat.shape[1])
        d2=cdist(z,z[tr],"sqeuclidean"); trend=xy[tr].mean(0)
        for radius in ([target_config["radius"]] if chrono else (.8,1.5,2.2)):
            ker=np.exp(-d2/(2*radius**2))
            for ridge in ([target_config["ridge"]] if chrono else (.01,.07)):
                coeff=solve(ker[tr]+np.diag(ridge*reg),xy[tr]-trend,assume_a="pos")
                pred=ker@coeff+trend
                key=(ep,radius,ridge)
                pool[key]=pred
                if not chrono:
                    for fraction in (0,.2,.4,.7,1.):
                        p=(1-fraction)*bv+fraction*pred[va]
                        m=evaluate(p,xy[va]);score=m["p50"]+.25*m["p95"]
                        choices.append(dict(tune_epochs=ep,radius=radius,ridge=ridge,fraction=fraction,score=score,validation=m))
                np.savez_compressed(OUT/f"{tag}-{ep}-{radius}-{ridge}-readout.npz",template=z[tr].astype(np.float32),
                                    center=center,scale=scale,trend=trend,coeff=coeff)
        torch.save(net.state_dict(),OUT/f"{tag}-{ep}-filters.pt")
    if not chrono:
        cfg=min(choices,key=lambda x:x["score"]);pure=min((x for x in choices if x["fraction"]==1),key=lambda x:x["score"])
        if cfg["fraction"]==0:cfg=dict(pure,fraction=0.,score=cfg["score"],validation=cfg["validation"])
        (OUT/"selection.json").write_text(json.dumps(dict(chosen=cfg,best_packet_only=pure),indent=2))
    key=(cfg["tune_epochs"],cfg["radius"],cfg["ridge"])
    packet=pool[key]
    pred=(1-cfg["fraction"])*bp+cfg["fraction"]*packet[te]
    info=dict(combined=evaluate(pred,xy[te]),baseline=evaluate(bp,xy[te]),packet_only=evaluate(packet[te],xy[te]),common_frames=0)
    out=dict(epochs=ts[te],truth=xy[te],pred=pred,packet=packet[te])
    if not chrono:out.update(val_epochs=ts[va],val_truth=xy[va],val_pred=(1-cfg["fraction"])*bv+cfg["fraction"]*packet[va])
    np.savez_compressed(OUT/f"{tag}-predictions.npz",**out)
    (OUT/f"{tag}-metrics.json").write_text(json.dumps(info,indent=2))
    print(tag,cfg,info,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    net=pretrain()
    run(False,net);run(True,net)
