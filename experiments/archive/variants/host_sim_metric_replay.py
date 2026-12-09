"""Replay the two-seed field model on causal RF episodes without using RTK for inference."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from collections import Counter

from host_sim_metric import Encoder,FIELD,OUT,SEEDS,prepared,packet_features,geometry,infer


def build_readout():
    data=prepared()
    ix=np.flatnonzero(data["role"]=="train")
    y=data["xy"][ix].numpy()
    cells=list(map(tuple,np.floor(y/2)))
    count=Counter(cells)
    reg=np.sqrt([count[c] for c in cells])/np.where(data["pseudo"][ix],.35,1.)
    for seed in SEEDS:
        cfg=json.loads((OUT/f"synthetic-{seed}-selection.json").read_text())
        if cfg["method"]!="readout":
            continue
        net=Encoder()
        net.load_state_dict(torch.load(OUT/f"synthetic-{seed}.pt",weights_only=True))
        _,emb,signal=infer(net,data,ix)
        params={}
        blocks=[]
        for k,x,weight in (("embedding",emb,.6),("signal",signal,.4)):
            lo,hi=np.quantile(x,[.1,.9],axis=0)
            scale=np.maximum((hi-lo)/2.563,.07)
            center=np.median(x,axis=0)
            blocks.append(np.clip((x-center)/scale,-5,5)*np.sqrt(weight/x.shape[-1]))
            params[k+"_scale"]=scale
            params[k+"_center"]=center
        template=np.concatenate(blocks,axis=1)
        kernel=np.exp(-cdist(template,template,"sqeuclidean")/(2*1.4**2))
        trend=y.mean(0)
        coef=solve(kernel+np.diag(.02*reg),y-trend,assume_a="pos")
        np.savez_compressed(OUT/f"synthetic-{seed}-readout.npz",
                            template=template,coef=coef,trend=trend,**params)


def batch(net,readout,windows,site):
    with torch.no_grad():
        w=torch.from_numpy(np.stack(windows))
        xy,_,h,sig=net(w,torch.from_numpy(np.broadcast_to(site,(len(w),4,2)).copy()))
    if readout is None:
        return xy.numpy()
    parts=[]
    for k,x,weight in (("embedding",h.flatten(1).numpy(),.6),("signal",sig.flatten(1).numpy(),.4)):
        z=(x-readout[k+"_center"])/readout[k+"_scale"]
        parts.append(np.clip(z,-5,5)*np.sqrt(weight/x.shape[-1]))
    template=np.concatenate(parts,axis=1)
    kernel=np.exp(-cdist(template,readout["template"],"sqeuclidean")/(2*1.4**2))
    return kernel@readout["coef"]+readout["trend"]


def replay(extended=False, domain=False):
    directory = FIELD/"host-sim-metric-extended" if extended else OUT
    destination = directory
    if domain:
        destination = FIELD/"host-domain"
        winner = json.loads((destination/"selection.json").read_text())["selected"]
        directory = FIELD/"host-sim-metric-extended" if winner=="zero" else destination/winner
        extended = True
    nets=[]
    for seed in SEEDS:
        prefix = f"spatial-{seed}" if extended else f"synthetic-{seed}"
        cfg=json.loads((directory/f"{prefix}-selection.json").read_text())
        net=Encoder()
        name = f"{prefix}-model.pt" if extended else f"{prefix}.pt"
        net.load_state_dict(torch.load(directory/name,weights_only=True))
        readout=None
        if cfg["method"]=="readout":
            with np.load(directory/f"{prefix}-readout.npz") as f:
                readout=dict(f)
        nets.append((net,readout))
    files=json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]
    epochs_written={}
    with (destination/"replay.csv").open("w") as stream:
        writer=csv.writer(stream)
        writer.writerow(("elapsed_us","coordinate_frame_id","x_m","y_m"))
        for path in files:
            with np.load(path) as f:
                ts=f["elapsed_us"]
                vec,seen=packet_features(f)
                anchors=geometry(f)
            yorder=anchors[:,1].argsort()
            order=np.r_[yorder[:2][np.argsort(anchors[yorder[:2],0])],
                        yorder[2:][np.argsort(anchors[yorder[2:],0])]]
            site=anchors[order].astype(np.float32)
            for start in range(15,len(ts),96):
                windows,times=[],[]
                for i in range(start,min(start+96,len(ts))):
                    lo=max(i-39,0)
                    gaps=np.flatnonzero(np.diff(ts[lo:i+1])!=25000)
                    if len(gaps):
                        lo+=gaps[-1]+1
                    if i-lo<15 or not seen[i-15:i+1].any(0).all():
                        continue
                    w=np.zeros((40,4,vec.shape[-1]),np.float32)
                    w[-(i-lo+1):]=vec[lo:i+1][:,order]
                    windows.append(w)
                    times.append(ts[i])
                if windows:
                    xy=np.mean([batch(net,readout,windows,site) for net,readout in nets],axis=0)
                    for t,p in zip(times,xy):
                        writer.writerow((t,0,*p))
                        epochs_written[int(t)]=p
    check={}
    reference = "spatial-predictions.npz" if extended else "synthetic-spatial-predictions.npz"
    with np.load(destination/reference) as expected:
        for t,p in (("epochs","pred"),("val_epochs","val_pred")):
            pred=np.array([epochs_written[int(stamp)] for stamp in expected[t]])
            diff=float(np.max(abs(pred-expected[p])))
            np.testing.assert_allclose(pred,expected[p],rtol=0,atol=2e-4)
            check[p]=dict(rows=len(pred),max_coordinate_difference_m=diff)
    check["replay_rows"]=len(epochs_written)
    (destination/"replay-check.json").write_text(json.dumps(check,indent=2))
    print(check,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true",help="pack the learned readout from training windows only")
    p.add_argument("--extended",action="store_true",help="use the enlarged simulation corpus checkpoints")
    p.add_argument("--domain",action="store_true",help="use the validation-selected conditional domain model")
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.prepare:
        build_readout()
    replay(args.extended,args.domain)
