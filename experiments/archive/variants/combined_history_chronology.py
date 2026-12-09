"""Refit a frozen one-second fingerprint on chronological training captures."""
from collections import Counter
import json
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from combined_history import ROOT, OUT, FRAME, DEPTH, descriptors, features, transform, evaluate


def windows(paths, augment):
    out,frames_used=[],set()
    for path in paths:
        with np.load(path) as d:
            ts=d["elapsed_us"]
            target=d["target"]
            valid=d["mask"][:,:4]
            signal=np.rint(d["meta"][:,:4,0]*100)
            raw=d["raw"][:,:4]
            channels=d["channel"]
        shape=np.concatenate([descriptors(raw[i:i+256]) for i in range(0,len(raw),256)])
        measured=np.flatnonzero(np.isfinite(target).all(1))
        lookup={i:(target[i,:2],False) for i in measured}
        if augment:
            for i,j in zip(measured,measured[1:]):
                dt=(ts[j]-ts[i])/1e6
                if dt>1.05 or dt<=0:
                    continue
                velocity=(target[j,:2]-target[i,:2])/dt
                if max(np.linalg.norm(a) for a in (velocity,target[i,2:],target[j,2:]))>3.0:
                    continue
                if np.linalg.norm(velocity-(target[i,2:]+target[j,2:])*.5)>.8:
                    continue
                # Fixed epochs occur 5 ms after their nominal RF epoch.
                for n in np.flatnonzero((ts>=ts[i]+155000)&(ts<ts[j]-95000))[::8]:
                    lookup[n]=(target[i,:2]+(ts[n]-ts[i]-5000)/1e6*velocity,True)
        for i,(xy,interp) in sorted(lookup.items()):
            start=i
            while start>0 and i-start+1<DEPTH and ts[start]-ts[start-1]==FRAME:
                start-=1
            if i-start+1<16 or not valid[i-15:i+1].any(0).all():
                continue
            w=slice(start,i+1)
            f=features(signal[w],valid[w],channels[w],shape[w])
            if f is not None:
                frames_used.update(ts[w])
                out.append((ts[i],xy,interp,f))
    return out,frames_used


def main():
    recipe=json.loads((OUT/"selection.json").read_text())["selection"]
    splits=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    train,train_frames=windows(splits["train"],True)
    test,test_frames=windows(splits["test"],False)
    assert train_frames.isdisjoint(test_frames)
    xy=np.array([r[1] for r in train])
    interp=np.array([r[2] for r in train])
    cells=[tuple(c) for c in np.floor(xy/2)]
    count=Counter(cells)
    reg=np.sqrt([count[c] for c in cells])/np.where(interp,.35,1.)
    scaled=[]
    scalers={}
    for name,weight in recipe["mix"].items():
        vec=np.array([r[3][name] for r in train+test])
        sample=vec[:len(train)]
        q=np.percentile(sample,[10,90],axis=0)
        center=np.median(sample,axis=0)
        scale=np.maximum((q[1]-q[0])/2.56,.025 if name=="shape" else 1.)
        if name=="signal":
            center,scale=0.,5.
        scalers[name+"_center"]=center
        scalers[name+"_scale"]=scale
        scaled.append(transform(vec,center,scale,name)*np.sqrt(weight))
    features_all=np.concatenate(scaled,axis=1)
    distances=cdist(features_all,features_all[:len(train)],"sqeuclidean")
    kernel=np.exp(-distances/(2*recipe["width"]**2))
    trend=xy.mean(axis=0)
    weight=solve(kernel[:len(train)]+np.diag(recipe["ridge"]*reg),xy-trend,assume_a="pos")
    np.savez_compressed(OUT/"chronology-model.npz",blocks=list(recipe["mix"]),
                        block_weights=list(recipe["mix"].values()),width=recipe["width"],trend=trend,
                        template=features_all[:len(train)],weights=weight,**scalers)
    pred=kernel[len(train):]@weight+trend
    truth=np.array([r[1] for r in test])
    ts=np.array([r[0] for r in test])
    with np.load(ROOT.parent/"field-comparison-predictions.npz") as ref:
        np.testing.assert_array_equal(ref["elapsed_us"],ts)
        np.testing.assert_allclose(ref["truth"],truth)
    stats=dict(test=evaluate(pred,truth),measured_train=int((~interp).sum()),extra_train=int(interp.sum()),
               note="Same outing and previously scored time partition. Recipe selected on overlapping spatial archive.",
               raw_frame_overlap=0)
    np.savez_compressed(OUT/"chronology-predictions.npz",epochs=ts,truth=truth,pred=pred)
    (OUT/"chronology-results.json").write_text(json.dumps(stats,indent=2))
    print(stats)

if __name__=="__main__":
    main()
