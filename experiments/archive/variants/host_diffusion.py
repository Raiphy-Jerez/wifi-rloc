"""Inductive RF diffusion maps with a train-only temporal-edge graph."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
from scipy.linalg import solve

from host_dense_epochs import assemble
from host_mixture import frozen_features
from host_sim_metric import FIELD,evaluate
from host_ordinal import report

OUT=FIELD/"host-diffusion"


def signatures(d,train):
    pieces=[]
    raw=d["windows"].numpy()
    # Frequency-specific robust RSSI and CSI feature coherence at eleven hops.
    signal=raw[...,0]; hop=np.rint(5*raw[...,1]+6).astype(int); ok=raw[...,18]>0
    strength=(signal*ok).sum(1)/np.maximum(ok.sum(1),1)
    coh=raw[...,16]
    avg_coh=(coh*ok).sum(1)/np.maximum(ok.sum(1),1)
    channel=[]
    for h in range(1,12):
        keep=ok&(hop==h); n=keep.sum(1)
        channel.append(((signal-strength[:,None])*keep).sum(1)/(2+n))
        channel.append(((coh-avg_coh[:,None])*keep).sum(1)/(2+n))
    groups=frozen_features(d)+[np.stack(channel,-1).reshape(len(ok),-1)]
    for x,w in zip(groups,(.12,.28,.12,.28,.12,.18)):
        lo,hi=np.quantile(x[train],[.1,.9],axis=0)
        z=(x-np.median(x[train],axis=0))/np.maximum((hi-lo)/2.563,.05)
        pieces.append(np.clip(z,-6,6)*np.sqrt(w/z.shape[1]))
    return np.concatenate(pieces,axis=1)


def neighbors(x,y,k,identical=False):
    inds=[];ds=[]
    for i in range(0,len(x),192):
        d=cdist(x[i:i+192],y,'sqeuclidean')
        if identical:
            d[np.arange(len(d)),i+np.arange(len(d))]=np.inf
        ix=np.argpartition(d,kth=k-1,axis=1)[:,:k]
        val=np.take_along_axis(d,ix,axis=1);order=np.argsort(val,axis=1)
        inds.extend(np.take_along_axis(ix,order,axis=1));ds.extend(np.take_along_axis(val,order,axis=1))
    return np.array(inds),np.array(ds)


def graph(inds,d2,time,capt,tw):
    n,k=inds.shape; scale=np.maximum(np.sqrt(d2[:,-1]),.03)
    weights=np.exp(-d2 / np.maximum(scale[:,None]*scale[inds],1e-4))
    a=csr_matrix((weights.ravel(),(np.repeat(np.arange(n),k),inds.ravel())),shape=(n,n))
    a=a.maximum(a.T)
    ix=np.flatnonzero((capt[:-1]==capt[1:])&(np.diff(time)>0)&(np.diff(time)<=150000))
    if tw>0:
        temporal=csr_matrix((np.full(len(ix),tw),(ix,ix+1)),shape=a.shape)
        a=a+temporal+temporal.T
    degree=np.array(a.sum(1)).ravel()
    scale_deg=diags(1/np.sqrt(degree))
    sym=scale_deg@a@scale_deg
    vals,vects=eigsh(sym,k=49,which="LA",v0=np.linspace(1,2,n),tol=1e-6)
    order=np.argsort(vals)[::-1]
    vals=vals[order][1:]
    basis=vects[:,order][:,1:]/np.sqrt(degree[:,None])
    return vals,basis,scale,dict(nodes=n,connected_components=connected_components(a,directed=False)[0],
                           temporal_edges=len(ix) if tw else 0,directed_neighbor_choices=n*k,
                           smallest_retained_eigenvalue=float(vals[-1]))


def project(knn,d2,basis,vals,scale):
    # Each query is handled independently using only RF similarity. It contributes
    # no temporal edges, degree changes, or eigensystem updates to the training graph.
    qscale=np.maximum(np.sqrt(d2[:,-1]),.03)
    w=np.exp(-d2/np.maximum(qscale[:,None]*scale[knn],1e-4))
    w/=w.sum(1,keepdims=True)
    return np.einsum("nk,nkp->np",w,basis[knn])/np.maximum(vals,1e-5)


def readout(basis,at_query,xy,measured,dim,ridge):
    z=basis[:,:dim]
    center=z[measured].mean(0);scale=np.maximum(z[measured].std(0),1e-9)
    z=(z-center)/scale
    q=(at_query[:,:dim]-center)/scale
    cells=list(map(tuple,np.floor(xy[measured]/2)));cnt=Counter(cells)
    importance=np.array([1/np.sqrt(cnt[c]) for c in cells]);importance/=importance.sum()
    target=xy[measured]
    xc=importance@z[measured];yc=importance@target
    design=z[measured]-xc
    coeff=solve((design.T*importance)@design+ridge*np.eye(dim),(design.T*importance)@(target-yc),assume_a="pos")
    return (q-xc)@coeff+yc


def run(chrono,selection=None):
    tag="chrono" if chrono else "spatial"
    d,interval,subpos,herm,audit=assemble(chrono)
    roles=d["role"]; times=d["t"]; store=d["xy"].numpy()
    graph_rows=np.flatnonzero((roles=="train")&((interval<0)|(subpos%2==0)))
    assert len(np.unique(times[graph_rows]))==len(graph_rows)
    training_measured=~d["pseudo"][graph_rows]
    xy=store[graph_rows]
    assert abs(times[graph_rows,None]-times[roles=="test"]).min()>=1e6
    if not chrono:assert abs(times[graph_rows,None]-times[roles=="validation"]).min()>=1e6
    paths=json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]
    captures=np.full(len(times),-1)
    for j,p in enumerate(paths):
        with np.load(p) as orig:
            st=orig["elapsed_us"];captures[(times>=st.min())&(times<=st.max())]=j
    assert np.all(captures>=0)
    z=signatures(d,graph_rows)
    te=np.flatnonzero(roles=="test");va=np.flatnonzero(roles=="validation")
    test_archive=FIELD/"host-ordinal"/("chronology.npz" if chrono else "spatial.npz")
    with np.load(test_archive) as ref:
        np.testing.assert_array_equal(ref["epochs"],times[te]);baseline=ref["pred"]
        if not chrono:
            np.testing.assert_array_equal(ref["val_epochs"],times[va]);vbase=ref["val_pred"]
    idx,d2=neighbors(z[graph_rows],z[graph_rows],36,True)
    query_ids=np.r_[va,te]; qi,qd=neighbors(z[query_ids],z[graph_rows],36)
    candidates=[]
    def points(k,tw):
        vals,basis,scale,qa=graph(idx[:,:k],d2[:,:k],times[graph_rows],captures[graph_rows],tw)
        q=project(qi[:,:k],qd[:,:k],basis,vals,scale)
        return basis,q,qa
    if not chrono:
        for k in (12,36):
            for tw in (0.,1.,5.):
                basis,q,_=points(k,tw)
                for dim in (12,32,48):
                    for ridge in (.02,.15):
                        p=readout(basis,q[:len(va)],xy,training_measured,dim,ridge)
                        for alpha in (0,.2,.5,1):
                            metrics=report((1-alpha)*vbase+alpha*p,store[va])
                            candidates.append(dict(neighbors=k,temporal=tw,dim=dim,ridge=ridge,
                                fraction=alpha,validation=metrics))
        best=min(candidates,key=lambda c:c["validation"]["median_tail_score"])
        pure=min((c for c in candidates if c["fraction"]==1),key=lambda c:c["validation"]["median_tail_score"])
        if best["fraction"]==0:best=dict(pure,fraction=0,validation=best["validation"])
        selection=dict(selected=best,standalone=pure)
        (OUT/"selection.json").write_text(json.dumps(selection,indent=2))
    cfg=selection["selected"]; pure=selection["standalone"]
    def final(c):
        b,q,qa=points(c["neighbors"],c["temporal"])
        return readout(b,q,xy,training_measured,c["dim"],c["ridge"]),qa
    p,qa=final(cfg);stand,_=final(pure)
    pred=(1-cfg["fraction"])*baseline+cfg["fraction"]*p[len(va):]
    output=dict(epochs=times[te],truth=store[te],pred=pred,standalone=stand[len(va):])
    if not chrono:output.update(val_epochs=times[va],val_truth=store[va],val_pred=(1-cfg["fraction"])*vbase+cfg["fraction"]*p[:len(va)])
    np.savez_compressed(OUT/f"{tag}-predictions.npz",**output)
    result=dict(combined=report(pred,store[te]),baseline=report(baseline,store[te]),
                standalone=report(stand[len(va):],store[te]),graph=dict(qa,measured_nodes=int(training_measured.sum()),
                training_refs=int(training_measured.sum()),shared_evaluation_RF_frames=0,
                minimum_raw_train_to_test_window_endpoint_spacing_us=int(abs(times[graph_rows,None]-times[te]).min())))
    (OUT/f"{tag}-metrics.json").write_text(json.dumps(result,indent=2))
    print(tag,cfg,result,flush=True)
    return selection


if __name__=="__main__":
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    sel=run(False);run(True,sel)
