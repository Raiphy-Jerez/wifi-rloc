"""Compare precision and calibration of validation-weighted independent RF predictions."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

from combined_history import ROOT, evaluate

OUT = ROOT / "host-consensus"
# One representative from each of five training/inference strategies.
FAMILIES = {
    "synthetic": ("host-sim-metric/synthetic-spatial-predictions.npz","host-sim-metric/synthetic-chrono-predictions.npz"),
    "real_masked": ("host-pretrain/pretrained-spatial.npz","host-pretrain/pretrained-chronology.npz"),
    "probability": ("host-posterior/predictions.npz","host-posterior/predictions.npz"),
    "learned_kernel": ("host-tangent/spatial-predictions.npz","host-tangent/chronology-predictions.npz"),
    "spectrum": ("host-spectral/predictions.npz","host-spectral/chronology-predictions.npz"),
}


def arrays(phase):
    pred=[]
    for name,(f0,f1) in FAMILIES.items():
        path = ROOT/(f1 if phase=="chronology" else f0)
        prefix = "chronology_" if phase=="chronology" and name=="probability" else ""
        pkey = "chronology" if prefix else "pred"
        if phase=="validation":
            if name=="real_masked":
                path=ROOT/"host-pretrain/pretrained-validation.npz"
            else:
                prefix="val_"
                pkey="val_pred"
        with np.load(path) as d:
            ep, y, p=d[prefix+"epochs"],d[prefix+"truth"],d[pkey]
        if pred:
            np.testing.assert_array_equal(ep,epochs)
            np.testing.assert_allclose(y,truth,atol=1e-5)
        epochs,truth=ep,y
        pred.append(p)
    return np.stack(pred,axis=1),epochs,truth


def fit(x,y,lam):
    n=x.shape[1]
    def objective(w):
        diff=np.einsum("ijk,j->ik",x,w)-y
        return np.mean(np.sqrt(.25+(diff**2).sum(-1)))+lam*np.sum((w-1/n)**2)
    res=minimize(objective,np.full(n,1/n),method="SLSQP",constraints=[dict(type="eq",fun=lambda w:w.sum()-1)],
                 bounds=[(0.,1.)]*n,options=dict(ftol=1e-11))
    assert res.success
    return res.x


def main():
    OUT.mkdir(exist_ok=True)
    val, _, truth=arrays("validation")
    unique,groups=np.unique(np.floor(truth/2).astype(int),axis=0,return_inverse=True)
    trials=[]
    for lam in (.2,1.,5.):
        held=np.zeros_like(truth)
        for g in range(len(unique)):
            m=groups==g
            held[m]=np.einsum("ijk,j->ik",val[m],fit(val[~m],truth[~m],lam))
        met=evaluate(held,truth)
        trials.append((met["selection_score"],lam,met))
    _,lam,cv=min(trials,key=lambda v:v[0])
    weights=fit(val,truth,lam)
    selection=dict(lam=lam,weights=dict(zip(FAMILIES,weights)),validation_leave_one_cell_out=cv)
    (OUT/"selection.json").write_text(json.dumps(selection,indent=2))
    report={}
    for phase in ("spatial","chronology"):
        x,ep,y=arrays(phase)
        pred=np.einsum("ijk,j->ik",x,weights)
        report[phase]=evaluate(pred,y)
        report[phase]["within_1m"]=int((np.linalg.norm(pred-y,axis=1)<=1.).sum())
        np.savez_compressed(OUT/(phase+".npz"),epochs=ep,truth=y,pred=pred)
    (OUT/"results.json").write_text(json.dumps(report,indent=2))
    print(selection,report)


if __name__=="__main__":
    main()
