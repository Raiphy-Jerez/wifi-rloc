"""Bundle, replay and verify the frozen 110-update ordinal model and transport adjustment."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from replay_inputs import hop_channel

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
import torch

from host_ordinal import Compare, SEEDS
from host_ordinal_replay import FRAME, frame_segments, prepare as build_library
from host_ot import compact, embed, HOP_PENALTY, NDIRECTIONS, NQUANT, REGIONS, SEED
from host_sim_metric import FIELD, Encoder, packet_features
from host_sim_metric_replay import batch as prior_output

OUT=FIELD/"host-continued-replay"
BUNDLE=OUT/"bundle"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(groups):
    frames=np.arange(min(groups),max(groups)+1)
    mask=np.zeros((len(frames),4),bool)
    signal=np.zeros_like(mask,dtype=np.float32)
    raw=np.zeros((*mask.shape,256),np.int8)
    for frame,packets in groups.items():
        for a,(_,dbm,iq) in packets.items():
            mask[frame-frames[0],a]=True
            signal[frame-frames[0],a]=dbm
            raw[frame-frames[0],a]=iq
    channel=hop_channel(frames)
    arrays=dict(meta=signal[:,:,None]/100,mask=mask,raw=raw,length=mask.astype(np.uint16)*256,channel=channel)
    vec=packet_features(arrays)[0]
    # Batch compact feature extraction to avoid large complex intermediate allocations.
    ot=np.concatenate([compact(raw[i:i+192],signal[i:i+192]) for i in range(0,len(frames),192)])
    return frames,mask,vec,ot,channel


def windows(path,order,only=None):
    for frames,mask,vec,ot,ch in frame_segments(path,decode):
        vec=vec[:,order];mask=mask[:,order];ot=ot[:,order]
        for i in range(15,len(frames)):
            epoch=int(frames[i]*FRAME+20000)
            if only is not None and epoch not in only:continue
            if not mask[i-15:i+1].any(0).all():continue
            lo=max(0,i-39)
            w=np.zeros((40,4,19),np.float32);w[-(i-lo+1):]=vec[lo:i+1]
            src=[]
            for a in range(4):
                present=mask[lo:i+1,a]
                src.append((ot[lo:i+1,a][present],ch[lo:i+1][present]))
            yield epoch,w,src


def load_npz(path):
    with np.load(path) as f:return dict(f)


def prepare(paths,bundle):
    bundle.mkdir(parents=True,exist_ok=True)
    # Rebuild the original reference library from training rows and raw RF.
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"library.npz";build_library(paths,path);lib=load_npz(path)
    old=load_npz(FIELD/"host-ordinal-replay/library.npz")
    for k in lib:np.testing.assert_array_equal(lib[k],old[k])
    epochs=lib["training_epochs"];need=set(epochs);rows={}
    for p in paths:
        for t,_,packets in windows(p,lib["order"],need):
            assert t not in rows;rows[t]=packets
    assert set(rows)==need
    joined=np.concatenate([f for t in epochs for f,_ in rows[t]])
    low,mid,high=np.quantile(joined,[.10,.5,.9],axis=0)
    scale=np.maximum((high-low)/2.56,.04)
    direction=np.random.default_rng(SEED).normal(0,1,(len(mid)+1,NDIRECTIONS))
    direction[:,0]=0;direction[0,0]=1;direction/=np.linalg.norm(direction,axis=0)
    quant=(np.arange(NQUANT)+.5)/NQUANT
    basis=np.stack([embed(rows[t],mid,scale,direction,quant) for t in epochs])
    d=cdist(basis,basis,"sqeuclidean")/basis.shape[1]
    width=np.median(d[~np.eye(len(basis),dtype=bool)])
    ot=json.loads((FIELD/"host-ot/selection.json").read_text())
    np.testing.assert_allclose(width,ot["train_bandwidth"],rtol=1e-12,atol=0)
    assert json.loads((FIELD/"host-motion-experts/selection.json").read_text())["selected"]=="all"
    assert json.loads((FIELD/"host-domain/selection.json").read_text())["selected"]=="region"
    assert json.loads((FIELD/"host-ordinal/selection.json").read_text())["selected"]["ordinal_fraction"]==.75
    states={}; source_hashes={}; prior={}
    for seed in (31,73):
        prefix=f"spatial-{seed}"
        states["synthetic_"+str(seed)]=FIELD/"host-sim-metric"/f"synthetic-seed-{seed}.pt"
        states["domain_"+str(seed)]=FIELD/"host-domain/region"/f"{prefix}-model.pt"
        mode=json.loads((FIELD/"host-domain/region"/f"{prefix}-selection.json").read_text())["method"]
        if mode=="readout":
            p=FIELD/"host-domain/region"/f"{prefix}-readout.npz";source_hashes[str(p.relative_to(FIELD))]=sha(p)
            for k,v in load_npz(p).items():prior[f"readout_{seed}_{k}"]=v
    for seed in SEEDS:
        states["baseline_"+str(seed)]=FIELD/"host-ordinal"/f"spatial-{seed}-200.pt"
        states["continued_"+str(seed)]=FIELD/"host-motion-experts"/f"spatial-{seed}-all.pt"
    source_hashes.update({str(p.relative_to(FIELD)):sha(p) for p in states.values()})
    torch.save({k:torch.load(p,map_location="cpu",weights_only=True) for k,p in states.items()},bundle/"weights.pt")
    np.savez_compressed(bundle/"references.npz",**lib,**prior,ot_center=mid,ot_scale=scale,
            ot_directions=direction,ot_quantiles=quant,ot_support=basis,ot_train_bandwidth=width)
    info=dict(version=1,coordinate_frame_id=0,ordinal_fraction=.75,ot_width=ot["selected"]["width"],
              ot_fraction=ot["selected"]["frac"],ot_regions=REGIONS,ot_hop_penalty=HOP_PENALTY,
              training_reference_count=len(epochs),sources_sha256=source_hashes,
              original_library_matched_all_arrays=True,files_sha256={k:sha(bundle/k) for k in ("weights.pt","references.npz")})
    (bundle/"manifest.json").write_text(json.dumps(info,indent=2)+"\n")
    print("bundled",len(epochs),"training references",flush=True)


class Model:
    def __init__(self,bundle):
        self.cfg=json.loads((bundle/"manifest.json").read_text())
        for k,v in self.cfg["files_sha256"].items():assert sha(bundle/k)==v
        self.lib=load_npz(bundle/"references.npz")
        weights=torch.load(bundle/"weights.pt",map_location="cpu",weights_only=True)
        self.encoder=[];self.domain=[];self.heads=[]
        for seed in (31,73):
            net=Encoder().eval();net.load_state_dict(weights[f"synthetic_{seed}"]);self.encoder.append(net)
            net=Encoder().eval();net.load_state_dict(weights[f"domain_{seed}"])
            prefix=f"readout_{seed}_"
            store={k[len(prefix):]:v for k,v in self.lib.items() if k.startswith(prefix)}
            self.domain.append((net,store or None))
        for kind in ("baseline","continued"):
            for seed in SEEDS:
                net=Compare(len(self.lib["center"])).eval();net.load_state_dict(weights[f"{kind}_{seed}"])
                with torch.no_grad():refs=net.single(torch.from_numpy(self.lib["normalized_support"]))
                self.heads.append((kind,net,refs))
        xy=self.lib["xy"];self.grid=[]
        for k in range(2):
            loc=np.arange(xy[:,k].min()-8,xy[:,k].max()+8,.05)
            delta=loc[:,None]-xy[:,k]
            self.grid.append((loc,delta,np.clip(expit(delta),1e-7,1-1e-7)))

    def transport(self,src):
        l=self.lib
        return embed(src,l["ot_center"],l["ot_scale"],l["ot_directions"],l["ot_quantiles"])

    @torch.no_grad()
    def predict(self,windows,transports):
        l=self.lib;w=torch.from_numpy(np.stack(windows));s=torch.from_numpy(np.broadcast_to(l["site"],(len(w),4,2)).copy())
        feature=[]
        for net in self.encoder:
            p,_,h,signal=net(w,s);feature.extend((p.numpy(),h.flatten(1).numpy()))
        query=np.concatenate(feature+[signal.flatten(1).numpy()],axis=-1)
        query=torch.from_numpy(np.clip((query-l["center"])/l["scale"],-5,5).astype('f'))
        base=l["cell_weight"]
        distance=cdist(transports,l["ot_support"],"sqeuclidean")/l["ot_support"].shape[1]
        adjustment=np.exp(-distance/(l["ot_train_bandwidth"]*self.cfg["ot_width"]**2))*base
        adjustment/=adjustment.sum(1,keepdims=True)
        local=self.cfg["ot_fraction"]*adjustment+(1-self.cfg["ot_fraction"])*base
        original=[];transported=[];continued=[]
        for kind,head,refs in self.heads:
            q=head.single(query);nref=len(refs);shape=(len(q),nref,-1)
            logits,off,sd=head.compare(q[:,None].expand(*shape),refs[None].expand(*shape))
            f=logits.sigmoid().numpy();bias=off.numpy();scale=sd.numpy().clip(.5,6)
            common=np.empty((len(q),2));weighted=np.empty_like(common)
            for k,(loc,delta,expected) in enumerate(self.grid):
                for i in range(len(q)):
                    cost=-np.log(np.maximum(expected*f[i,:,k]+(1-expected)*(1-f[i,:,k]),.005))
                    cost+=.22*np.log1p(.5*((delta-bias[i,:,k])/scale[i,:,k])**2)
                    common[i,k]=loc[(cost@base).argmin()]
                    if kind=="baseline":weighted[i,k]=loc[(cost@local[i]).argmin()]
            if kind=="baseline":original.append(common);transported.append(weighted)
            else:continued.append(common)
        dom=np.mean([prior_output(net,store,windows,l["site"]) for net,store in self.domain],axis=0)
        f=self.cfg["ordinal_fraction"]
        transport=f*np.mean(transported,0)+(1-f)*dom
        original=np.mean(original,0);continued=np.mean(continued,0)
        return transport+f*(continued-original),transport,continued,original


HEADER=("capture","rf_elapsed_us","available_at_elapsed_us","coordinate_frame_id","x_m","y_m","transport_x_m","transport_y_m",
        "continued_ordinal_x_m","continued_ordinal_y_m","original_ordinal_x_m","original_ordinal_y_m")


def worker_init(bundle):
    global _worker
    torch.set_num_threads(1)
    _worker=Model(bundle)


def predict_batch(model,items):
    features=[model.transport(src) for _,_,src in items]
    return model.predict([x for _,x,_ in items],features)


def worker_predict(items):
    return predict_batch(_worker,items)


def replay(paths,bundle,csvpath,epochs=None,workers=1):
    model=Model(bundle)
    csvpath.parent.mkdir(parents=True,exist_ok=True)
    temp=csvpath.with_suffix(".partial")
    # Reuse model weights in worker processes. Batches are written in capture order.
    # Only inference work is concurrent; every row still has its own trailing window.
    context=(ProcessPoolExecutor(max_workers=workers,initializer=worker_init,initargs=(bundle,))
             if workers>1 else nullcontext())
    with context as pool,temp.open("w") as stream:
        out=csv.writer(stream);out.writerow(HEADER)
        for p in paths:
            items=[];pending=deque();count=0
            def flush_pending():
                times,task=pending.popleft()
                values=task.result() if pool else task
                for i,t in enumerate(times):
                    out.writerow([p.parent.name,t,t+5000,0,*np.concatenate([v[i] for v in values])])
            def submit():
                if not items:return
                batch=items.copy();items.clear()
                task=pool.submit(worker_predict,batch) if pool else predict_batch(model,batch)
                pending.append(([t for t,_,_ in batch],task))
                if len(pending)>=max(1,workers*2):flush_pending()
            for item in windows(p,model.lib["order"],epochs):
                items.append(item);count+=1
                if len(items)==32:submit()
            submit()
            while pending:flush_pending()
            stream.flush();print(p.parent.name,count,flush=True)
    temp.replace(csvpath)

def verify(csvpath,full):
    with csvpath.open() as stream:rows=list(csv.DictReader(stream))
    lookup={int(r["rf_elapsed_us"]):r for r in rows}
    assert len(lookup)==len(rows)
    assert all(int(r["available_at_elapsed_us"])-int(r["rf_elapsed_us"])==5000 and int(r["coordinate_frame_id"])==0 for r in rows)
    motion=load_npz(FIELD/"host-motion-experts/spatial.npz");ot=load_npz(FIELD/"host-ot/spatial-predictions.npz")
    result={}
    for name,prefix in (("validation","val_"),("test","")):
        times=motion[prefix+"epochs"]
        np.testing.assert_array_equal(times,ot[prefix+"epochs"])
        for output,fields,expected in (("selected",("x_m","y_m"),motion[prefix+"pred"]),
                                        ("transport",("transport_x_m","transport_y_m"),ot[prefix+"pred"])):
            pred=np.array([[float(lookup[t][k]) for k in fields] for t in times])
            np.testing.assert_allclose(pred,expected,rtol=0,atol=.0001)
            diff=np.abs(pred-expected);result.setdefault(name,{})[output]=dict(n=len(pred),max_coordinate_difference_m=float(diff.max()))
    if full:
        with (FIELD/"host-ordinal-replay/replay.csv").open() as stream:
            previous=list(csv.DictReader(stream))
        assert [(r["capture"],r["rf_elapsed_us"]) for r in rows]==[(r["capture"],r["rf_elapsed_us"]) for r in previous]
        for axis in ("x","y"):
            diff=np.max(abs(np.array([float(r["original_ordinal_"+axis+"_m"]) for r in rows])
                            -np.array([float(r["ordinal_"+axis+"_m"]) for r in previous])))
            # The original decoder and this separately batched decoder can tie on adjacent 5 cm grid candidates.
            result["entire_previous_ordinal_max_"+axis+"_difference_m"]=float(diff)
        result["previous_replay_sha256"]=sha(FIELD/"host-ordinal-replay/replay.csv")
    result.update(predictions=len(rows),by_capture=dict(Counter(r["capture"] for r in rows)),csv_sha256=sha(csvpath))
    return result


def verify_prefixes(paths,bundle,full_csv):
    # Independently stop each capture at the end of one recorded RF frame.
    # Each shortened input has no bytes from any later frame available.
    from replay_inputs import write_prefix
    with full_csv.open() as stream:
        rows=list(csv.DictReader(stream))
    checks={}
    model=Model(bundle)
    with tempfile.TemporaryDirectory() as folder:
        for path in paths:
            name=path.parent.name
            candidates=[r for r in rows if r["capture"]==name]
            sample=candidates[len(candidates)//2]
            t=int(sample["rf_elapsed_us"]);frame=(t-20000)//FRAME
            short=Path(folder)/name/"episode.npz"
            write_prefix(path, short, frame)
            items=list(windows(short,model.lib["order"],{t}));assert len(items)==1
            expected=np.array([float(sample["x_m"]),float(sample["y_m"])])
            y=predict_batch(model,items)[0][0]
            np.testing.assert_allclose(y,expected,atol=.0001,rtol=0)
            checks[name]=dict(epoch_us=t,max_coordinate_difference_m=float(abs(y-expected).max()))
    return checks


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("action",choices=("prepare","replay","verify","reserved"))
    arg.add_argument("--bundle",type=Path,default=BUNDLE);arg.add_argument("--csv",type=Path,default=OUT/"replay.csv")
    arg.add_argument("logs",nargs="*",type=Path)
    arg.add_argument("--workers",type=int,default=1,choices=range(1,17))
    a=arg.parse_args();torch.set_num_threads(1)
    paths=a.logs or sorted((FIELD/"field-blocks").glob("*/episode.npz"))
    if a.action=="prepare":prepare(paths,a.bundle)
    elif a.action=="replay":replay(paths,a.bundle,a.csv,workers=a.workers)
    elif a.action=="reserved":
        ref=load_npz(FIELD/"host-motion-experts/spatial.npz")
        file=OUT/"reserved.csv"
        replay(paths,a.bundle,file,set(np.r_[ref["epochs"],ref["val_epochs"]]))
        result=verify(file,False)
        (OUT/"reserved-verification.json").write_text(json.dumps(result,indent=2)+"\n");print(result)
    else:
        result=verify(a.csv,True)
        result["physically_truncated_prefixes"]=verify_prefixes(paths,a.bundle,a.csv)
        (a.csv.parent/"verification.json").write_text(json.dumps(result,indent=2)+"\n");print(result)


if __name__=="__main__":main()
