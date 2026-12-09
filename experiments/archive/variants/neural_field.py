"""Train a compact radial-basis network on guarded 1 s RF summaries."""

import ctypes
import json
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
import torch

from combined_history import ROOT, load_sources, reference, transform, evaluate

OUT = ROOT / "neural-field"
SEED = 999


class RBF(torch.nn.Module):
    """Gaussian units with trainable centers, widths and XY readout."""
    def __init__(self, c, width, feature, y, weight):
        super().__init__()
        response = np.exp(-cdist(feature,c,"sqeuclidean") / (2*width**2))
        trend = np.average(y,axis=0,weights=weight)
        gram = (response.T*weight) @ response
        ridge = .015
        weights = solve(gram + np.eye(len(c))*ridge,(response.T*weight) @ (y-trend),assume_a="pos")
        self.centers = torch.nn.Parameter(torch.tensor(c,dtype=torch.float32))
        self.logwidth = torch.nn.Parameter(torch.full((len(c),),float(np.log(width))))
        self.output = torch.nn.Parameter(torch.tensor(weights,dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.tensor(trend,dtype=torch.float32))

    def forward(self, x):
        # PyTorch fast pairwise squared distances for batches.
        sq = torch.cdist(x,self.centers).square()
        response = torch.exp(-.5*sq*torch.exp(-2*self.logwidth))
        return self.bias + response @ self.output


def choose_centers(x,n,weights):
    rng = np.random.default_rng(SEED)
    chosen = [rng.choice(len(x),p=weights/weights.sum())]
    nearest = np.full(len(x), np.inf)
    while len(chosen)<n:
        dist2 = ((x-x[chosen[-1]])**2).sum(1)
        nearest = np.minimum(nearest,dist2)
        prob = nearest * weights
        chosen.append(rng.choice(len(x),p=prob/prob.sum()))
    return x[chosen]


def format_model(model):
    return {k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}


def export_c(model, names, vectors, reference_xy):
    """Verify exported weights and normalization from raw precomputed summaries."""
    header = OUT/"field_rbf.h"
    groups = list(zip(names,model["block_weights"]))
    center = np.concatenate([np.broadcast_to(model[f"{k}_center"],model[f"{k}_n"]) for k,_ in groups])
    scale = np.concatenate([np.broadcast_to(model[f"{k}_scale"],model[f"{k}_n"]) for k,_ in groups])
    gain = np.concatenate([np.full(model[f"{k}_n"], np.sqrt(w/model[f"{k}_n"])) for k,w in groups])
    clips = np.concatenate([np.full(model[f"{k}_n"],k!="signal") for k,w in groups])
    def decl(name,value):
        val = np.asarray(value,dtype=np.float32).ravel()
        literals = [f"{v:.9e}f" for v in val]
        lines = [",".join(literals[i:i+8]) for i in range(0,len(val),8)]
        return "static const float "+name+"[] = {\n"+",\n".join(lines)+"\n};\n"
    parts = ["#pragma once\n#include <math.h>\n"]
    for name,value in dict(field_center=center,field_scale=scale,field_gain=gain,field_clip=clips,
                           rbf_center=model["centers"],rbf_width_inverse=.5*np.exp(-2*model["logwidth"]),
                           rbf_readout=model["output"],rbf_bias=model["bias"]).items():
        parts.append(decl(name,value))
    dims = len(center)
    units = len(model["logwidth"])
    parts.append(f"""
static inline void field_rbf_predict(const float input[{dims}], float xy[2]) {{
    float values[{dims}];
    for (int i=0;i<{dims};i++) {{
        float scaled = (input[i]-field_center[i])/field_scale[i];
        if (field_clip[i]) scaled=fminf(6.0f,fmaxf(-6.0f,scaled));
        values[i] = scaled*field_gain[i];
    }}
    xy[0]=rbf_bias[0];
    xy[1]=rbf_bias[1];
    for (int j=0;j<{units};j++) {{
        float squared=0.0f;
        for (int i=0;i<{dims};i++) {{
            float d=values[i]-rbf_center[j*{dims}+i];
            squared+=d*d;
        }}
        float a=expf(-squared*rbf_width_inverse[j]);
        xy[0]+=a*rbf_readout[j*2];
        xy[1]+=a*rbf_readout[j*2+1];
    }}
}}
""")
    header.write_text("".join(parts))
    library = OUT/"test_inference.so"
    subprocess.run(["cc","-O2","-std=c11","-Wall","-Werror","-shared","-fPIC","-x","c","-","-lm","-I",str(OUT),"-o",str(library)], input='#include "field_rbf.h"\nvoid predict(const float *x,float *y) { field_rbf_predict(x,y); }',text=True,check=True)
    func = ctypes.CDLL(str(library)).predict
    ptr=np.ctypeslib.ndpointer(dtype=np.float32,ndim=1,flags="C_CONTIGUOUS")
    func.argtypes=[ptr,ptr]
    func.restype=None
    predicted=np.empty_like(reference_xy)
    for i,x in enumerate(vectors):
        func(np.ascontiguousarray(x,dtype=np.float32),predicted[i])
    difference=np.max(abs(predicted-reference_xy))
    np.testing.assert_allclose(predicted,reference_xy,rtol=0,atol=.0004)
    return dict(units=units,input_dims=dims,source=str(header),vectors=len(predicted),
                max_coordinate_difference_m=float(difference),stored_floats=4*dims+units*(dims+3)+2,
                header_sha256=sha256(header.read_bytes()).hexdigest())


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rows, labels, audit = load_sources()
    epochs=np.array([r[0] for r in rows])
    roles=np.array([r[1] for r in rows])
    train, val, test = [np.flatnonzero(roles == role) for role in ("train","validation","test")]
    xy = np.stack([labels[t] for t in epochs[train]])
    valxy = reference(epochs[val],"validation")
    cells = [tuple(c) for c in np.floor(xy/2)]
    counts = Counter(cells)
    weights = np.where([rows[i][2] for i in train],.35,1.) / np.sqrt([counts[c] for c in cells])
    weights /= weights.mean()
    config = json.loads((ROOT/"combined-history/selection.json").read_text())["selection"]
    # Reuse the validation-selected blocks and their weights.
    names=list(config["mix"])
    mix=config["mix"]
    blocks, params, unscaled = [], {}, []
    for k in names:
        v = np.asarray([r[3][k] for r in rows],float)
        q = np.percentile(v[train],[10,90],axis=0)
        center, scale = np.median(v[train],axis=0), np.maximum((q[1]-q[0])/2.56,.025 if k=="shape" else 1.)
        if k=="signal":
            center,scale=0.,5.
        params.update({k+"_center":center,k+"_scale":scale,k+"_n":v.shape[1]})
        blocks.append(transform(v,center,scale,k)*np.sqrt(mix[k]))
        unscaled.append(v)
    z = np.concatenate(blocks,axis=1)
    tensors = torch.tensor(z,dtype=torch.float32)
    target = torch.tensor(xy,dtype=torch.float32)
    importance = torch.tensor(weights,dtype=torch.float32)
    best=None
    for n in (48,128,256):
        centers=choose_centers(z[train],n,weights)
        for width in (1.0,1.7):
            net=RBF(centers,width,z[train],xy,weights)
            opt=torch.optim.AdamW([
                {"params":[net.centers,net.logwidth],"lr":.0008},
                {"params":[net.output,net.bias],"lr":.004},
            ],weight_decay=.001)
            init=net.centers.detach().clone()
            for step in range(121):
                opt.zero_grad()
                yhat=net(tensors[train])
                err=torch.nn.functional.huber_loss(yhat,target,reduction="none",delta=3.).sum(1)
                loss=(err*importance).mean()+.5*(net.centers-init).square().mean()
                loss.backward()
                opt.step()
                if step in (0,9,29,59,119):
                    with torch.no_grad():
                        p=net(tensors[val]).numpy()
                    metric=evaluate(p,valxy)
                    if best is None or metric["selection_score"]<best[0]:
                        best=(metric["selection_score"],dict(n=n,start_width=width,steps=step+1,validation=metric),
                              format_model(net), p.copy())
    _, selected, state, vpred = best
    (OUT/"selection.json").write_text(json.dumps(dict(audit=audit,selected=selected,seed=SEED,mix=mix),indent=2))
    model = dict(**params,**state,blocks=names,block_weights=list(mix.values()))
    np.savez_compressed(OUT/"model.npz",**model)
    net=RBF(state["centers"],1.,z[train],xy,weights)
    net.load_state_dict({k:torch.tensor(v) for k,v in state.items()})
    with torch.no_grad():
        pred=net(tensors[test]).numpy()
    truth=reference(epochs[test],"test")
    stats=evaluate(pred,truth)
    np.savez_compressed(OUT/"predictions.npz",epochs=epochs[test],pred=pred,truth=truth,val_epochs=epochs[val],val_pred=vpred,val_truth=valxy)
    raw = np.concatenate(unscaled,axis=1)
    verify=export_c(model,names,np.vstack([raw[val],raw[test]]),np.vstack([vpred,pred]).astype(np.float32))
    report=dict(test=stats,selected=selected,export=verify,training_rows=len(train),training_extra=int(sum(rows[i][2] for i in train)))
    (OUT/"results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
