"""Conditional RF domain calibration, using field training labels only."""
import json
import numpy as np
import torch
from scipy.stats import spearmanr

from host_sim_metric import ROOT,FIELD,SEEDS,Encoder,prepared,fit_field,train_epoch,evaluate
from host_sim_metric_extend import OUT as EXT,pack_readout
import host_sim_metric_extend

OUT=FIELD/"host-domain"
BINS=np.array([4.,8.,12.,16.,20.])
NFEAT=18


def summarize(data,field=False):
    ids=np.flatnonzero((data["role"]=="train")&(~data["pseudo"] if field else True))
    if not field:
        ids=np.random.default_rng(9135).choice(ids,min(4500,len(ids)),replace=False)
    x=data["windows"][ids].numpy()
    pos=data["xy"][ids].numpy()
    site=data["site"][ids].numpy()
    r=np.linalg.norm(pos[:,None]-site,axis=2)
    mid=site.mean(1)
    region=(pos[:,0]>=mid[:,0]).astype(int)+2*(pos[:,1]>=mid[:,1]).astype(int)
    range_bin=np.digitize(r,BINS)
    w_index,_,anchor=np.nonzero(x[...,18]>0)
    f=x[x[...,18]>0,:18]
    channels=np.rint(f[:,1]*5+5).astype(int)
    key0=anchor*11+channels
    key1=key0*6+range_bin[w_index,anchor]
    key2=key1*4+region[w_index]
    strata=[]
    for key,count in ((key0,44),(key1,264),(key2,1056)):
        sort=np.argsort(key)
        keys=key[sort]; feat=f[sort]
        lower=np.searchsorted(keys,np.arange(count))
        upper=np.searchsorted(keys,np.arange(count),side="right")
        summary=np.zeros((count,3,NFEAT))
        for i,(lo,hi) in enumerate(zip(lower,upper)):
            if hi>lo:
                summary[i]=np.quantile(feat[lo:hi],[.2,.5,.8],axis=0)
        strata.append((summary,upper-lower))
    def correlations():
        s=np.where(x[...,18:19]>0,x[...,:18],np.nan)
        q=np.nanmedian(s,axis=1)
        values={}
        for k in (0,2,3,4,5,14,15,16,17):
            values[str(k)]=[float(spearmanr(q[:,a,k],r[:,a]).statistic) for a in range(4)]
        return values
    return strata,correlations()


def corrections(sim,real):
    tables=[]
    for idx,((s,sc),(f,fc)) in enumerate(zip(sim,real)):
        flo=.12
        relative=np.clip((f[:,2]-f[:,0])/np.maximum(s[:,2]-s[:,0],flo),.5,1.85)
        delta=f[:,1]-s[:,1]
        center=s[:,1]
        if idx:
            n=len(tables[-1])
            parent=np.arange(len(f))//(len(f)//n)
            prior=tables[-1][parent]
            l=.70*fc/(fc+100)*sc/(sc+100)
            delta=l[:,None]*delta+(1-l[:,None])*prior[:,1]
            relative=l[:,None]*relative+(1-l[:,None])*prior[:,2]
            center=l[:,None]*center+(1-l[:,None])*prior[:,0]
        delta[:,1]=0
        relative[:,1]=1.
        tables.append(np.stack([center,delta,relative],axis=1))
    return tables


def adapt(data,tables,mode,seed):
    idx=np.flatnonzero(data["role"]=="train")
    rng=np.random.default_rng(seed+997)
    picked=rng.choice(idx,size=min(len(idx),1800),replace=False)
    subset={k:v[picked] for k,v in data.items()}
    x=subset["windows"].numpy().copy()
    pos=subset["xy"].numpy(); site=subset["site"].numpy()
    r=np.linalg.norm(pos[:,None]-site,axis=2)
    bins=np.digitize(r,BINS)
    mid=site.mean(1)
    region=(pos[:,0]>=mid[:,0]).astype(int)+2*(pos[:,1]>=mid[:,1]).astype(int)
    alpha=rng.uniform(.35,.95,(len(x),1,1,1))
    for i in range(0,len(x),100):
        sl=slice(i,i+100)
        segment=x[sl]
        channels=np.rint(segment[...,1]*5+5).astype(int).clip(0,10)
        idx=np.arange(4)[None,None,:]*11+channels
        if mode!="channel":
            idx=idx*6+bins[sl,None,:]
        if mode=="region":
            idx=idx*4+region[sl,None,None]
        m=tables[{"channel":0,"range":1,"region":2}[mode]][idx]
        change=m[...,1,:]+(segment[...,:18]-m[...,0,:])*(m[...,2,:]-1.)
        segment[...,:18]+=alpha[sl]*segment[...,18:19]*change
    subset["windows"]=torch.from_numpy(x)
    return subset


def prime(data,sim,seed,mode,tag,tables):
    torch.manual_seed(seed)
    net=Encoder()
    net.load_state_dict(torch.load(EXT/f"{tag}-{seed}-pretrained.pt",weights_only=True))
    augmented=adapt(sim,tables,mode,seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.002)
    ix=np.arange(len(augmented["role"]))
    rng=np.random.default_rng(934+seed)
    for _ in range(6):
        train_epoch(net,opt,augmented,ix,rng,sim=False)
    return net


def fit(method,tag,field,sim,tables):
    directory=OUT/method; directory.mkdir(exist_ok=True)
    predictions=[]; validation=[]
    test=np.flatnonzero(field["role"]=="test"); val=np.flatnonzero(field["role"]=="validation")
    for seed in SEEDS:
        net=prime(field,sim,seed,method,tag,tables)
        if tag=="chrono":
            cfg=json.loads((directory/f"spatial-{seed}-selection.json").read_text())
            epoch_set=[cfg["epoch"]]
            readout=cfg["method"]
        else:
            epoch_set=(4,12,24,48); readout=None
        ep,read,state,vp,metric,p=fit_field(net,field,epoch_set,seed,tag=="chrono",readout)
        directory.mkdir(exist_ok=True)
        (directory/f"{tag}-{seed}-selection.json").write_text(json.dumps(dict(method=read,epoch=ep,validation=metric),indent=2))
        torch.save(state,directory/f"{tag}-{seed}-model.pt")
        if read=="readout":
            host_sim_metric_extend.OUT=directory
            pack_readout(net,field,seed,tag)
        predictions.append(p);validation.append(vp)
    pred=np.mean(predictions,axis=0)
    truth=field["xy"][test].numpy()
    result=dict(epochs=field["t"][test],pred=pred,truth=truth)
    if tag=="spatial":
        vpred=np.mean(validation,axis=0)
        vt=field["xy"][val].numpy()
        result.update(val_epochs=field["t"][val],val_pred=vpred,val_truth=vt)
        metric=evaluate(vpred,vt)
        (directory/"validation.json").write_text(json.dumps(metric,indent=2))
    np.savez_compressed(directory/f"{tag}-predictions.npz",**result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    sim=prepared(sim=True)
    sd,sc=summarize(sim)
    best=None
    for tag,field in (("spatial",prepared()),("chrono",prepared(chrono=True))):
        fd,fc=summarize(field,field=True)
        tabs=corrections(sd,fd)
        audit=dict(conditional_counts=[c.tolist() for _,c in fd],range_bins_m=BINS.tolist(),
                   spearman_real_by_anchor=fc,spearman_sim_by_anchor=sc)
        np.savez_compressed(OUT/f"{tag}-transform.npz",channel=tabs[0],ranges=tabs[1],regions=tabs[2])
        (OUT/f"{tag}-diagnostics.json").write_text(json.dumps(audit,indent=2))
        if tag=="spatial":
            with np.load(EXT/"spatial-predictions.npz") as a:
                baseline=evaluate(a["val_pred"],a["val_truth"])
            options={"zero":baseline}
            for mode in ("channel","range","region"):
                out=fit(mode,tag,field,sim,tabs)
                options[mode]=evaluate(out["val_pred"],out["val_truth"])
                print(mode,options[mode],flush=True)
            best=min(options,key=lambda k:options[k]["selection_score"])
            (OUT/"selection.json").write_text(json.dumps(dict(selected=best,options=options),indent=2))
            results={}
        if best=="zero":
            with np.load(EXT/f"{tag}-predictions.npz") as data: source=dict(data)
        elif tag=="spatial":
            with np.load(OUT/best/f"{tag}-predictions.npz") as data: source=dict(data)
        else:
            source=fit(best,tag,field,sim,tabs)
        with np.load(EXT/f"{tag}-predictions.npz") as original:
            np.testing.assert_array_equal(source["epochs"],original["epochs"])
            np.testing.assert_allclose(source["truth"],original["truth"])
        np.savez_compressed(OUT/f"{tag}-predictions.npz",**source)
        results[tag]=evaluate(source["pred"],source["truth"])
        (OUT/"results.json").write_text(json.dumps(dict(selected=best,results=results),indent=2))
        print(tag,best,results[tag],flush=True)


if __name__=="__main__":
    main()
