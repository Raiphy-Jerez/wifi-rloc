"""Prepare a field RF reference library; replay the frozen ordinal model from screened RF episodes."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from replay_inputs import frame_packets, hop_channel
from host_ordinal import Compare, OUT as ORD, SEEDS
from host_sim_metric import FIELD, OUT as SYN, Encoder, packet_features
from host_sim_metric_replay import batch as domain_batch

OUT = FIELD / "host-ordinal-replay"
FRAME = 25_000


def site_geometry():
    site=json.loads((FIELD/"layout.json").read_text())
    xy = np.asarray(site["anchors"], dtype=np.float32)[:, :2]
    by_y=np.argsort(xy[:,1])
    order=np.r_[by_y[:2][np.argsort(xy[by_y[:2],0])],by_y[2:][np.argsort(xy[by_y[2:],0])]]
    return xy[order],order


def encode_segment(groups):
    frames=np.arange(min(groups),max(groups)+1)
    mask=np.zeros((len(frames),4),bool)
    meta=np.zeros((len(frames),4,1),'f')
    raw=np.zeros((len(frames),4,256),np.int8)
    for frame,packets in groups.items():
        i=frame-frames[0]
        for a,(_,signal,iq) in packets.items():
            mask[i,a]=True
            meta[i,a,0]=signal/100.
            if len(iq) != 256:
                raise ValueError("Ordinal replay requires two complete training fields")
            raw[i,a]=iq
    d=dict(meta=meta,mask=mask,raw=raw,length=mask.astype(np.uint16)*256,channel=hop_channel(frames))
    return frames,packet_features(d)[0],mask


def frame_segments(path, encoder=encode_segment):
    """Process a locked episode, breaking at gaps longer than sixteen frames."""
    packets = frame_packets(path)
    if not packets:
        return
    observed = np.array(sorted(packets))
    for frames in np.split(observed, np.flatnonzero(np.diff(observed) > 16) + 1):
        yield encoder({int(frame): packets[frame] for frame in frames})


def raw_windows(path,order,only=None):
    for frames,vec,mask in frame_segments(path):
        for i in range(15,len(frames)):
            epoch=int(frames[i]*FRAME+20000)
            if only is not None and epoch not in only: continue
            if not mask[i-15:i+1].any(axis=0).all():continue
            lo=max(0,i-39)
            x=np.zeros((40,4,19),'f')
            x[-(i-lo+1):]=vec[lo:i+1][:,order]
            yield epoch,x


class Models:
    def __init__(self,site):
        self.site=site
        self.encoders=[]
        self.prior=[]
        for seed in (31,73):
            net=Encoder().eval()
            net.load_state_dict(torch.load(SYN/f"synthetic-seed-{seed}.pt",weights_only=True))
            self.encoders.append(net)
            tag=json.loads((FIELD/"host-domain/selection.json").read_text())["selected"]
            folder=FIELD/"host-domain"/tag if tag!="zero" else FIELD/"host-sim-metric-extended"
            net=Encoder().eval()
            net.load_state_dict(torch.load(folder/f"spatial-{seed}-model.pt",weights_only=True))
            method=json.loads((folder/f"spatial-{seed}-selection.json").read_text())["method"]
            store=None
            if method=="readout":
                with np.load(folder/f"spatial-{seed}-readout.npz") as f:store=dict(f)
            self.prior.append((net,store))
        self.cfg=json.loads((ORD/"selection.json").read_text())["selected"]
        self.comparators=[]

    @torch.no_grad()
    def features(self,windows):
        w=torch.from_numpy(np.asarray(windows))
        site=torch.from_numpy(np.broadcast_to(self.site,(len(w),4,2)).copy())
        blocks=[]
        for net in self.encoders:
            pred,_,emb,signal=net(w,site)
            blocks.extend([pred.numpy(),emb.flatten(1).numpy()])
        return np.concatenate(blocks+[signal.flatten(1).numpy()],axis=1)

    def set_library(self,library):
        self.lib=library
        for seed in SEEDS:
            net=Compare(len(library["center"])).eval()
            net.load_state_dict(torch.load(ORD/f"spatial-{seed}-{self.cfg['step']}.pt",weights_only=True))
            with torch.no_grad():
                refs=net.single(torch.from_numpy(library["normalized_support"]))
            self.comparators.append((net,refs))
        self.grids=[]
        for k in range(2):
            coords=library["xy"][:,k]
            loc=np.arange(coords.min()-8,coords.max()+8,.05)
            delta=loc[:,None]-coords
            expected=np.clip(expit(delta),1e-7,1-1e-7)
            self.grids.append((loc,delta,expected))

    @torch.no_grad()
    def predict(self,windows):
        inputs=self.features(windows)
        query=np.clip((inputs-self.lib["center"])/self.lib["scale"],-5,5).astype('f')
        trw=self.lib["cell_weight"]
        ordinal=[]
        for net,refs in self.comparators:
            z=net.single(torch.from_numpy(query))
            shape=(len(z),len(refs),-1)
            logits,off,sigma=net.compare(z[:,None,:].expand(*shape),refs[None,:,:].expand(*shape))
            flags=logits.sigmoid().numpy(); off=off.numpy(); sigma=sigma.numpy()
            xy=[]
            for k,(loc,delta,expected) in enumerate(self.grids):
                # Block all queries into small batches to cap memory on the host.
                axis=[]
                for l in range(0,len(z),8):
                    f=flags[l:l+8,:,k,None]
                    ll=expected.T[None]*f+(1.-expected.T[None])*(1.-f)
                    signed=-np.log(np.maximum(ll,.005))
                    error=(delta.T[None]-off[l:l+8,:,k,None])/sigma[l:l+8,:,k,None].clip(.5,6)
                    loss=signed+.22*np.log1p(.5*error**2)
                    cost=np.einsum("brg,r->bg",loss,trw)
                    axis.extend(loc[cost.argmin(axis=1)])
                xy.append(axis)
            ordinal.append(np.stack(xy,axis=1))
        p=np.mean(ordinal,axis=0)
        f=self.cfg["ordinal_fraction"]
        prior=np.mean([domain_batch(net,read,windows,self.site) for net,read in self.prior],axis=0)
        return f*p+(1-f)*prior,p


def prepare(paths,library_path):
    with (FIELD/"spatial-split.csv").open() as stream:
        rows={int(r["elapsed_us"]):[float(r["x_m"]),float(r["y_m"])] for r in csv.DictReader(stream) if r["role"]=="train"}
    site,order=site_geometry(); models=Models(site)
    inputs={}
    for p in paths:
        for t,x in raw_windows(p,order,only=rows):
            assert t not in inputs
            inputs[t]=x
    assert set(inputs)==set(rows)
    keys=sorted(inputs)
    # CSV stores the original float32 target in shortest round-tripping decimal format.
    coords=np.array([rows[t] for t in keys],dtype=np.float32)
    feats=np.concatenate([models.features([inputs[j] for j in keys[i:i+96]]) for i in range(0,len(keys),96)])
    q=np.percentile(feats,[10,50,90],axis=0)
    scale=np.maximum((q[2]-q[0])/2.56,.05)
    weights=np.floor(coords/2).astype(int)
    count=Counter(map(tuple,weights))
    w=np.array([1/count[tuple(c)] for c in weights]);w/=w.sum()
    library_path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(library_path,center=q[1],scale=scale,xy=coords,site=site,order=order,cell_weight=w,
                        normalized_support=np.clip((feats-q[1])/scale,-5,5).astype("f"),
                        training_epochs=keys)


def replay(paths,lib_path,output):
    with np.load(lib_path) as f:lib=dict(f)
    models=Models(lib["site"]);models.set_library(lib)
    writer=csv.writer(output)
    writer.writerow(["capture","rf_elapsed_us","available_at_elapsed_us","coordinate_frame_id","x_m","y_m","ordinal_x_m","ordinal_y_m"])
    for path in paths:
        batch=[];ts=[]
        def flush():
            if not batch:return
            pred,ordinal=models.predict(batch)
            for t,p,o in zip(ts,pred,ordinal):
                writer.writerow((path.parent.name,t,t+5000,0,*p,*o))
            batch.clear();ts.clear()
        for t,x in raw_windows(path,lib["order"]):
            batch.append(x);ts.append(t)
            if len(ts)==64:flush()
        flush()


def verify(path):
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    data={int(r["rf_elapsed_us"]):[float(r["x_m"]),float(r["y_m"])] for r in rows}
    assert len(data)==len(rows)
    result={}
    with np.load(ORD/"spatial.npz") as expected:
        for name,epochs,key in [("validation","val_epochs","val_pred"),("test","epochs","pred")]:
            test=np.stack([data[int(t)] for t in expected[epochs]])
            diff=np.abs(test-expected[key])
            result[name]=dict(n=len(test),max_coordinate_difference_m=float(diff.max()))
            np.testing.assert_allclose(test,expected[key],atol=.0001,rtol=0)
        standalone={int(r["rf_elapsed_us"]):[float(r["ordinal_x_m"]),float(r["ordinal_y_m"])] for r in rows}
        out=np.stack([standalone[int(t)] for t in expected["epochs"]])
        np.testing.assert_allclose(out,expected["standalone"],atol=.0001,rtol=0)
        result["standalone_max_coordinate_difference_m"]=float(np.abs(out-expected["standalone"]).max())
    frame_counts={}
    paths=sorted((FIELD/"field-blocks").glob("*/episode.npz"))
    for raw_path in paths:
        capture=raw_path.parent.name
        stored=raw_path
        segments=list(frame_segments(raw_path))
        times=np.concatenate([frames*FRAME+20000 for frames,_,_ in segments])
        rebuilt=np.concatenate([rf for _,rf,_ in segments])
        with np.load(stored) as episode:
            cmp,seen=packet_features(episode)
            np.testing.assert_array_equal(times,episode["elapsed_us"])
            np.testing.assert_array_equal(cmp,rebuilt)
            np.testing.assert_array_equal(seen,np.concatenate([m for _,_,m in segments]))
        frame_counts[capture]=len(times)
    result["raw_vs_converted_feature_rows_identical"]=frame_counts
    result["replay_sha256"]=sha256(path.read_bytes()).hexdigest()
    result["predictions"]=len(data)
    result["by_capture"]=dict(Counter(row["capture"] for row in rows))
    result["availability_offset_after_rf_elapsed_us"]=5000
    (OUT/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","replay","verify"])
    parser.add_argument("logs",type=Path,nargs="*")
    parser.add_argument("--library",type=Path,default=OUT/"library.npz")
    parser.add_argument("--csv",type=Path,default=OUT/"replay.csv")
    a=parser.parse_args()
    torch.set_num_threads(2)
    paths=a.logs or sorted((FIELD/"field-blocks").glob("*/episode.npz"))
    if a.action=="prepare":prepare(paths,a.library)
    if a.action=="replay":
        with a.csv.open("w") as stream:replay(paths,a.library,stream)
    if a.action=="verify":verify(a.csv)


if __name__=="__main__":main()
