"""Test a walking-course proxy for body shadow on matched train-only survey revisits."""
import json
import numpy as np
import torch
from scipy.linalg import solve
from collections import Counter
from host_ordinal import Compare,SEEDS,invert,refs,report
from host_mixture import frozen_features
from host_overlap_flow import load
from host_local_velocity import coarse_positions
from scipy.spatial.distance import cdist

from host_handling_transport import observations, OUT
from host_sim_metric import prepared, FIELD


def run(chrono,selected=None):
    d=prepared(chrono);u=~d["pseudo"];d={k:v[u] for k,v in d.items()}
    w=d["windows"].numpy();xy=d["xy"].numpy();an=d["site"][0].numpy()
    a,b,corner,aux,_,_=observations(d)
    v=aux[a,1:]
    course=np.arctan2(v[:,1],v[:,0]);features=[];targets=[];groups=[]
    dist=cdist(xy,an)
    for g,(i,j) in enumerate(zip(a,b)):
        for k in np.flatnonzero(np.minimum(dist[i],dist[j])>=4.):
            q=[]
            for n in (i,j):
                q.append(np.median(w[n,w[n,:,k,-1]>0,k,0])*10+20*np.log10(max(1,dist[n,k])))
            beam=an[k]-xy[i];angle=np.arctan2(beam[1],beam[0])-course[g]
            features.append([np.cos(angle),np.sin(angle),np.cos(2*angle),np.sin(2*angle)])
            targets.append(q[0]-q[1]);groups.append(corner[g])
    x=np.stack(features);y=np.array(targets);groups=np.array(groups)
    base=np.zeros(len(y));pred=base.copy();results={}
    for g in np.unique(groups):
        tr=groups!=g;te=~tr
        median=np.median(y[tr]);beta=np.linalg.solve(x[tr].T@x[tr]+12*np.eye(4),x[tr].T@(y[tr]-median))
        base[te]=median;pred[te]=median+x[te]@beta
        results[int(g)]=dict(train_harmonic_db=beta.tolist(),far_link_contrasts=sum(te).item(),
                baseline_rmse_db=float(np.mean((y[te]-base[te])**2)**.5),course_rmse_db=float(np.mean((y[te]-pred[te])**2)**.5))
    result=dict(corners=results,far_link_contrasts=int(len(y)),visits=len(a),
        pooled_baseline_rmse_db=float(np.mean((y-base)**2)**.5),pooled_course_rmse_db=float(np.mean((y-pred)**2)**.5))
    tag="chronology" if chrono else "spatial"
    (OUT/f"{tag}-course-control.json").write_text(json.dumps(result,indent=2)+"\n")
    center=np.median(y);beta=np.linalg.solve(x.T@x+12*np.eye(4),x.T@(y-center))
    tr,val,te=[np.flatnonzero(d["role"]==n) for n in ("train","validation","test")]
    t=d["t"];held=np.r_[val,te]
    pos=coarse_positions(d,t,d["role"])
    with np.load(FIELD/"host-motion-experts"/f"{tag}.npz") as prior:
        np.testing.assert_array_equal(prior["epochs"],t[te])
        base=prior["pred"]
        if len(val):base=np.r_[prior["val_pred"],base]
    pos[held]=base
    stamps,roles,_,z,vel,audit=load(chrono)
    np.testing.assert_array_equal(t,stamps)
    files=json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]
    cap=np.full(len(t),-1)
    for f,path in enumerate(files):
        with np.load(path) as data:
            tt=data["elapsed_us"];cap[(t>=tt.min())&(t<=tt.max())]=f
    width,reg=json.loads((FIELD/"host-overlap-flow/selection.json").read_text())["velocity"]
    estimated=np.zeros((len(t),2))
    for f in np.unique(cap[tr]):
        cal=tr[cap[tr]!=f];q=tr[cap[tr]==f]
        limits=np.nanquantile(z[cal],[.1,.5,.9],axis=0)
        zz=np.clip((np.where(np.isfinite(z),z,limits[1])-limits[1])/np.maximum((limits[2]-limits[0])/2.56,.025),-5,5)
        kg=np.exp(-cdist(zz,zz[cal],"sqeuclidean")/(2*width**2*zz.shape[1]))
        ct=Counter(map(tuple,np.floor(xy[cal]/2)))
        diag=np.sqrt([ct[tuple(cell)] for cell in np.floor(xy[cal]/2)])
        co=solve(kg[cal]+reg*np.diag(diag),vel[cal]-vel[cal].mean(0),assume_a="pos")
        estimated[q]=kg[q]@co+vel[cal].mean(0)
    with np.load(FIELD/"host-overlap-flow"/f"{tag}-predictions.npz") as vp:
        np.testing.assert_array_equal(vp['epochs'],t[te]);estimated[te]=vp['velocity']
        if len(val):estimated[val]=vp['val_velocity']
    # Remove course harmonics only, tapering toward zero for uncertain or slow motion.
    direction=np.arctan2(estimated[:,1],estimated[:,0])
    diff=an[None]-pos[:,None]
    angles=np.arctan2(diff[...,1],diff[...,0])-direction[:,None]
    basis=np.stack((np.cos(angles),np.sin(angles),np.cos(2*angles),np.sin(2*angles)),axis=-1)
    strength=np.linalg.norm(estimated,axis=1).clip(0,1)
    correction=(basis@beta)*strength[:,None]
    new=w.copy();new[...,0]-=correction[:,None,:]*w[...,-1]/10
    raw=frozen_features(d);quant=[np.percentile(v[tr],[10,50,90],axis=0) for v in raw]
    wt,_,_=refs(xy[tr],t[tr])
    def decode(parts):
        xx=torch.from_numpy(np.concatenate([np.clip((v-q[1])/np.maximum((q[2]-q[0])/2.56,.05),-5,5) for v,q in zip(parts,quant)],-1).astype("f"))
        pp=[]
        for seed in SEEDS:
            net=Compare(xx.shape[1])
            net.load_state_dict(torch.load(FIELD/"host-motion-experts"/f"{tag}-{seed}-all.pt",weights_only=True))
            pp.append(invert(net,xx,tr,held,xy[tr],wt))
        return np.mean(pp,axis=0)
    delta=.75*(decode(frozen_features(dict(d,windows=torch.tensor(new))))-decode(raw))
    opts={f:base+f*delta for f in (0.,.5,1.)}
    if not chrono:
        vals={f:report(p[:len(val)],xy[val]) for f,p in opts.items()}
        selected=min(vals,key=lambda f:vals[f]['median_tail_score'])
        (OUT/'course-selection.json').write_text(json.dumps(dict(weight=selected,validation=vals),indent=2))
    sc={f:report(p[len(val):],xy[te]) for f,p in opts.items()}
    (OUT/f'{tag}-course-metrics.json').write_text(json.dumps(dict(held=sc,selected=selected,train_coefficients=beta.tolist()),indent=2))
    np.savez_compressed(OUT/f'{tag}-course-predictions.npz',epochs=t[te],pred=opts[selected][len(val):],full=opts[1.][len(val):],truth=xy[te],
        val_epochs=t[val],val_pred=opts[selected][:len(val)],val_truth=xy[val],rf_velocity=estimated[te])
    print(tag,result['pooled_baseline_rmse_db'],result['pooled_course_rmse_db'],selected,{f:s['p50'] for f,s in sc.items()},flush=True)
    return selected

if __name__=="__main__":
    torch.set_num_threads(2);choice=run(False);run(True,choice)
