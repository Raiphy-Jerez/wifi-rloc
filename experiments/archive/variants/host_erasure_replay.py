"""Causal host replay of conditional link erasures atop the frozen 110-update RF position."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from itertools import zip_longest
from pathlib import Path
import shutil
import tempfile
from replay_inputs import hop_channel

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
import torch

from replay_inputs import write_prefix
from host_continued_replay import BUNDLE as BASE_BUNDLE, OUT as BASE, Model, predict_batch, windows, sha, load_npz
from host_ordinal_replay import FRAME,frame_segments
from host_sim_metric import FIELD

OUT=FIELD/"host-erasure-replay"
BUNDLE=OUT/"bundle"
SELECT=FIELD/"host-link-erasures"
BANDS=((1,4),(5,7),(8,11))
HEADER=("capture","rf_elapsed_us","available_at_elapsed_us","coordinate_frame_id","x_m","y_m","prior_x_m","prior_y_m",
        "history_frames","opportunities","received","missed")


def raw_power(groups):
    frames=np.arange(min(groups),max(groups)+1)
    power=np.full((len(frames),4),np.nan,np.float32)
    for frame,records in groups.items():
        for anchor,(_,dbm,_) in records.items():
            power[frame-frames[0],anchor]=(dbm+60)/10
    return frames,power


def counts(power,ch):
    seen=np.isfinite(power)
    eligible=(seen.sum(1,keepdims=True)-seen)>0
    total=[];hits=[];level=[]
    for a in range(4):
        center=np.median(power[seen[:,a],a])
        for low,high in BANDS:
            ok=eligible[:,a]&(ch>=low)&(ch<=high);hit=seen[:,a]&ok
            n=int(ok.sum());k=int(hit.sum())
            total.append(n);hits.append(k)
            level.append((float(np.sum(power[hit,a],dtype=np.float32))+2*float(center))/(k+2))
    return np.array(total),np.array(hits),np.array(level)


def power_windows(path,order,only=None):
    for frames,db in frame_segments(path,raw_power):
        db=db[:,order];mask=np.isfinite(db);ch=hop_channel(frames)
        for i in range(15,len(frames)):
            t=int(frames[i]*FRAME+20000)
            if only is not None and t not in only:continue
            if not mask[i-15:i+1].any(0).all():continue
            start=max(i-39,0)
            yield t,int(frames[start]*FRAME+20000),*counts(db[start:i+1],ch[start:i+1])


def prepare(paths,bundle):
    from host_link_erasures import train_support
    source_manifest=json.loads((BASE_BUNDLE/"manifest.json").read_text())
    lib=load_npz(BASE_BUNDLE/"references.npz")
    training=lib["training_epochs"];epochs=set(training)
    # Split assignment is used for this audit only. Held labels/coordinates are never read.
    with (FIELD/"spatial-split.csv").open() as f:role={int(row["elapsed_us"]):row["role"] for row in csv.DictReader(f)}
    assert epochs=={t for t,r in role.items() if r=="train"}
    observed={};banks=defaultdict(set);warm=Counter()
    for p in paths:
        for t,start,n,k,level in power_windows(p,lib["order"],role):
            assert t not in observed;observed[t]=(n,k,level)
            banks[role[t]].update(range(start,t+1,FRAME))
            warm[int((t-start)//FRAME+1)]+=1
    assert set(observed)==set(role)
    for a in banks:
        for b in banks:
            if a!=b:assert banks[a].isdisjoint(banks[b])
    rows=[observed[t] for t in training]
    n,k,level=map(np.stack,zip(*rows))
    tr=np.arange(len(rows));xy,w,base,coef=train_support(dict(xy=torch.tensor(lib["xy"])),tr,n,k,level)
    saved=load_npz(SELECT/"spatial.npz")
    np.testing.assert_array_equal(training,saved["train_epochs"])
    np.testing.assert_allclose(coef,saved["coef"],rtol=0,atol=3e-5)
    expected=json.loads((SELECT/"spatial.json").read_text())
    assert n.sum()==expected["eligible_training_slots"] and (n-k).sum()==expected["missed_training_slots"]
    picked=json.loads((SELECT/"selection.json").read_text())["selected"]
    axes=[np.arange(v.min()-9,v.max()+9,.35) for v in xy.T]
    grid=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,2)
    kern=np.exp(-cdist(grid,xy,"sqeuclidean")/(2*picked["width"]**2))*w
    totals=kern@n
    shift=np.clip(logit((kern@k+6)/(totals+12))-logit((kern@(base*n)+6)/(totals+12)),-2.5,2.5)
    bundle.mkdir(parents=True,exist_ok=True)
    for name,hashcode in source_manifest["files_sha256"].items():
        assert sha(BASE_BUNDLE/name)==hashcode
    shutil.copytree(BASE_BUNDLE,bundle/"prior",dirs_exist_ok=True)
    np.savez_compressed(bundle/"erasure.npz",grid=grid,log_odds_shift=shift,power_coeff=coef,anchor_order=lib["order"],
                        counts=n,hits=k,levels=level,training_epochs=training,reference_xy=xy,reference_w=w)
    meta=dict(version=1,gain=picked["gain"],width_m=picked["width"],prior_coordinate_sd_m=2.,
              frame_id=0,frame_us=FRAME,bands=BANDS,prior_bundle_sha256=sha(bundle/"prior/manifest.json"),
              calibration_sha256=sha(bundle/"erasure.npz"),verified_cached_prior_sha256=sha(BASE/"replay.csv"),
              raw_sha256_by_capture={p.parent.name:sha(p) for p in paths},
              calibration_audit=dict(count=len(rows),opportunities=int(n.sum()),missed=int((n-k).sum()),
                       protected_roles=list(banks),role_specific_raw_frame_counts={r:len(s) for r,s in banks.items()},
                       cross_role_shared_frames=0,all_registered_epoch_depth=dict(warm),coefficient_max_difference=float(abs(coef-saved["coef"]).max())))
    (bundle/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta["calibration_audit"],flush=True)


class Correction:
    def __init__(self,bundle):
        self.info=json.loads((bundle/"manifest.json").read_text())
        assert sha(bundle/"erasure.npz")==self.info["calibration_sha256"]
        assert sha(bundle/"prior/manifest.json")==self.info["prior_bundle_sha256"]
        self.data=load_npz(bundle/"erasure.npz")
        self.order=self.data["anchor_order"]

    def predict(self,prior,n,k,level):
        level=np.clip(level,-3.,3.)
        f=np.stack((np.ones_like(level),level,level**2),-1)
        b=np.clip(expit((f*self.data["power_coeff"]).sum(-1)),.005,.995)
        shift=self.data["log_odds_shift"];grid=self.data["grid"]
        p=expit(logit(b)[None]+shift)
        obs=(np.log(p)@k+np.log1p(-p)@(n-k))*50/max(1,n.sum())
        penalty=np.sum((grid-prior)**2,axis=1)/(2*self.info["prior_coordinate_sd_m"]**2)
        score=self.info["gain"]*obs-penalty
        weight=np.exp(score-score.max());return (weight@grid)/weight.sum()


def write_replay(paths,bundle,csvpath,cached=None,only=None):
    rule=Correction(bundle);cache={}
    if cached:
        assert sha(cached)==rule.info["verified_cached_prior_sha256"],"use the verified prior replay or omit --cached-prior"
        with cached.open() as stream:
            for row in csv.DictReader(stream):
                key=(row["capture"],int(row["rf_elapsed_us"]))
                assert key not in cache and int(row["coordinate_frame_id"])==rule.info["frame_id"]
                cache[key]=np.array([float(row["x_m"]),float(row["y_m"])])
    else:model=Model(bundle/"prior")
    csvpath.parent.mkdir(parents=True,exist_ok=True)
    temp=csvpath.with_suffix(".partial")
    with temp.open("w") as stream:
        writer=csv.writer(stream);writer.writerow(HEADER)
        for path in paths:
            name=path.parent.name
            if cached:assert sha(path)==rule.info["raw_sha256_by_capture"].get(name)
            stream_rf=power_windows(path,rule.order,only)
            def emit(row,prior):
                t,start,n,k,level=row
                xy=rule.predict(prior,n,k,level)
                writer.writerow((name,t,t+5000,rule.info["frame_id"],*xy,*prior,1+(t-start)//FRAME,n.sum(),k.sum(),(n-k).sum()))
            nr=0
            if cached:
                for row in stream_rf:
                    emit(row,cache[(name,row[0])]);nr+=1
            else:
                batch=[];packets=[]
                def flush():
                    if not batch:return
                    estimates=predict_batch(model,packets)[0]
                    for row,prior in zip(batch,estimates):emit(row,prior)
                    batch.clear();packets.clear()
                for row,packet in zip_longest(stream_rf,windows(path,rule.order,only)):
                    assert row is not None and packet is not None and row[0]==packet[0]
                    batch.append(row);packets.append(packet);nr+=1
                    if len(batch)==32:flush()
                flush()
            stream.flush();print(name,nr,flush=True)
    temp.replace(csvpath)


def verify(csvpath,bundle,paths):
    from host_link_erasures import prepare as ref_features,train_support,predict as ref_predict
    from host_sim_metric import prepared
    with csvpath.open() as stream:rows=list(csv.DictReader(stream))
    lookup={int(r["rf_elapsed_us"]):r for r in rows}
    assert len(lookup)==len(rows)
    d=prepared();role=d["role"];tr=np.flatnonzero((role=="train")&~d["pseudo"]);va=np.flatnonzero(role=="validation")
    n,k,power=ref_features(d);xy,w,base,coef=train_support(d,tr,n,k,power)
    original=load_npz(FIELD/"host-motion-experts/spatial.npz");published=load_npz(SELECT/"spatial.npz")
    selection=json.loads((SELECT/"selection.json").read_text())["selected"]
    # The original archive saves only test coordinates. Replicate its validation evaluation
    # using its unmodified held-out path plus original benchmark packet tensors.
    val=ref_predict(xy,w,base,tr,va,n,k,original["val_pred"],selection["width"])[selection["gain"]]
    results={}
    for tag,epochs,ref in (("test",published["epochs"],published["pred"]),("validation",d["t"][va],val)):
        got=np.array([[float(lookup[t][c]) for c in ("x_m","y_m")] for t in epochs])
        np.testing.assert_allclose(got,ref,atol=2e-5,rtol=0)
        results[tag]=dict(n=len(epochs),max_coordinate_difference_m=float(abs(got-ref).max()))
    bundles=Correction(bundle);cache=bundles.data;order=cache["anchor_order"]
    all_ref={t:i for i,t in enumerate(d["t"]) if not d["pseudo"][i]}
    checked=0;bandsdiff=0.
    for p in paths:
        for t,start,num,hit,lev in power_windows(p,order,all_ref):
            i=all_ref[t];np.testing.assert_array_equal(num,n[i]);np.testing.assert_array_equal(hit,k[i])
            np.testing.assert_allclose(lev,power[i],atol=2e-6,rtol=0)
            bandsdiff=max(bandsdiff,float(max(abs(lev-power[i]))));checked+=1
    assert checked==len(all_ref)
    # Missing packets at startup, a receiver-wide outage, and lone/peer receptions.
    v=np.full((40,4),np.nan,np.float32);v[-16:]=1.;v[-16:-8]=np.nan
    v[-8:-4,1:]=np.nan
    ch=np.arange(40)%11+1
    full=counts(v,ch);short=counts(v[-16:],ch[-16:])
    for a,b in zip(full,short):np.testing.assert_array_equal(a,b)
    # Four full frames x four links, four singleton frames x three eligible OTHER links.
    assert full[0].sum()==28 and full[1].sum()==16
    for row in rows:
        assert int(row["available_at_elapsed_us"])==(int(row["rf_elapsed_us"])//FRAME+1)*FRAME
        assert int(row["opportunities"])==int(row["received"])+int(row["missed"])
    results.update(window_comparison=dict(all_measured_training_validation_test=checked,
                    max_power_difference=bandsdiff,counts_and_hits_exact=True),
                   leading_empty_and_receiver_outage_fixture=dict(opportunities=28,received=16),
                   predictions=len(rows),by_capture=dict(Counter(r["capture"] for r in rows)),
                   warmup_histories_16_to_39=sum(int(r["history_frames"])<40 for r in rows),
                   csv_sha256=sha(csvpath))
    return results


def prefix_checks(csvpath,bundle,paths):
    with csvpath.open() as stream:rows=list(csv.DictReader(stream))
    tests={}
    with tempfile.TemporaryDirectory() as root:
        for p in paths:
            name=p.parent.name;data=[r for r in rows if r["capture"]==name]
            test=data[len(data)//2];t=int(test["rf_elapsed_us"]);frame=(t-20000)//FRAME
            short=Path(root)/name/"episode.npz"
            write_prefix(p, short, frame)
            file=Path(root)/(name+".csv");write_replay([short],bundle,file,only={t})
            with file.open() as f:row=next(csv.DictReader(f))
            for c in ("history_frames","missed","opportunities","received"):assert row[c]==test[c]
            a=np.array([float(row[c]) for c in ("x_m","y_m")]);b=np.array([float(test[c]) for c in ("x_m","y_m")])
            np.testing.assert_allclose(a,b,atol=2e-5,rtol=0)
            tests[name]=dict(epoch=t,max_coordinate_difference_m=float(abs(a-b).max()))
    return tests


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("action",choices=("prepare","replay","reserved","verify"))
    arg.add_argument("logs",nargs="*",type=Path)
    arg.add_argument("--bundle",type=Path,default=BUNDLE)
    arg.add_argument("--csv",type=Path,default=OUT/"replay.csv")
    arg.add_argument("--cached-prior",type=Path)
    a=arg.parse_args();torch.set_num_threads(1)
    paths=a.logs or sorted((FIELD/"field-blocks").glob("*/episode.npz"))
    if a.action=="prepare":prepare(paths,a.bundle)
    elif a.action=="replay":write_replay(paths,a.bundle,a.csv,a.cached_prior)
    elif a.action=="reserved":
        ref=load_npz(FIELD/"host-motion-experts/spatial.npz");times=set(np.r_[ref["epochs"],ref["val_epochs"]])
        write_replay(paths,a.bundle,OUT/"reserved.csv",only=times)
        measured=verify(OUT/"reserved.csv",a.bundle,paths)
        (OUT/"reserved-verification.json").write_text(json.dumps(measured,indent=2)+"\n");print(measured)
    else:
        measured=verify(a.csv,a.bundle,paths)
        # Full replay must retain every output, even warmup estimates, in the same order.
        with (BASE/"replay.csv").open() as f,a.csv.open() as g:
            for prior,new in zip_longest(csv.DictReader(f),csv.DictReader(g)):
                assert prior is not None and new is not None
                for key in ("capture","rf_elapsed_us","available_at_elapsed_us","coordinate_frame_id"):assert prior[key]==new[key]
        measured["physically_truncated_inputs"]=prefix_checks(a.csv,a.bundle,paths)
        (a.csv.parent/"verification.json").write_text(json.dumps(measured,indent=2)+"\n");print(measured)


if __name__=="__main__":main()
