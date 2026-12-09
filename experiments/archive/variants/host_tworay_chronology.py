"""Refit the frozen power-fringe recipe on the earlier time blocks."""
import json
import numpy as np
from scipy.spatial.distance import cdist
from host_tworay import OUT,ROOT,BASE,spectra,survey_mask,likelihood,transform,weights,solve_model,evaluate
from combined_history_chronology import windows

def main():
    config=json.loads((OUT/"selection.json").read_text())["families"]
    split=json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    train,used=windows(split["train"],True)
    test,held=windows(split["test"],False)
    assert used.isdisjoint(held)
    rows=train+test
    ts=np.array([r[0] for r in rows])
    assert np.all(np.diff(ts)>0)
    idx=np.arange(len(train))
    measured=(np.arange(len(rows)) < len(train)) & ~np.array([r[2] for r in rows])
    survey=survey_mask(ts,measured)
    y=np.full((len(ts),2),np.nan)
    y[idx]=np.stack([r[1] for r in train])
    xy=y[idx]
    anchors=np.array(json.loads((ROOT/"layout.json").read_text())["anchors"])[:,:2]
    dyn,diag=likelihood(spectra(split["train"]+split["test"],set(ts)),y,survey,anchors)
    d={}
    for key in list(BASE)+list(dyn):
        z=np.array([r[3][key] for r in rows]) if key in BASE else dyn[key]
        q=np.percentile(z[idx],[10,90],axis=0)
        center=np.median(z[idx],axis=0)
        scale=np.maximum((q[1]-q[0])/2.56,{"shape":.025,"range":.1,"fit":.1}.get(key,1))
        if key=="signal":center,scale=0.,5.
        v=transform(z,center,scale,key)
        d[key]=cdist(v,v[idx],"sqeuclidean")
    reg=weights(xy,train)
    truth=np.stack([r[1] for r in test])
    result={"epochs":ts[len(train):],"truth":truth}
    metrics={}
    for name,cfg in config.items():
        summed=sum(d[k]*w for k,w in cfg["mix"].items())
        result[name]=solve_model(summed,xy,reg,cfg["width"],cfg["ridge"],idx)[len(train):]
        metrics[name]=evaluate(result[name],truth)
    (OUT/"chronology-results.json").write_text(json.dumps(dict(metrics=metrics,survey_calibration=diag),indent=2))
    np.savez_compressed(OUT/"chronology-predictions.npz",**result)
    for name,m in metrics.items():print(name,[round(m[k],3) for k in ("p50","position_rmse","p95","p99","max")])

if __name__=="__main__":
    main()
