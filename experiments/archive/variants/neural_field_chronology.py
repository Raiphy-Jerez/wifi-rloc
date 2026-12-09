"""Refit the selected compact network on the field chronological training partition."""

from collections import Counter
import json

import numpy as np
import torch

from combined_history import ROOT, evaluate, transform
from combined_history_chronology import windows
from neural_field import OUT, SEED, RBF, choose_centers, format_model


def main():
    selected = json.loads((OUT/"selection.json").read_text())
    cfg, mix = selected["selected"], selected["mix"]
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    paths = json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    train, train_frames = windows(paths["train"], True)
    test, test_frames = windows(paths["test"], False)
    assert train_frames.isdisjoint(test_frames)
    xy = np.stack([r[1] for r in train])
    cells = [tuple(c) for c in np.floor(xy/2)]
    counts = Counter(cells)
    extra = [r[2] for r in train]
    weights = np.where(extra,.35,1.) / np.sqrt([counts[c] for c in cells])
    weights /= weights.mean()
    blocks, params = [], {}
    for name, weight in mix.items():
        raw = np.asarray([r[3][name] for r in train+test])
        q = np.percentile(raw[:len(train)], [10,90],axis=0)
        center = np.median(raw[:len(train)],axis=0)
        scale = np.maximum((q[1]-q[0])/2.56,.025 if name=="shape" else 1.)
        if name == "signal":
            center, scale = 0.,5.
        blocks.append(transform(raw,center,scale,name)*np.sqrt(weight))
        params.update({name+"_center":center,name+"_scale":scale,name+"_n":raw.shape[1]})
    z = np.concatenate(blocks,axis=1)
    xt = torch.tensor(z[:len(train)],dtype=torch.float32)
    yt = torch.tensor(xy,dtype=torch.float32)
    wt = torch.tensor(weights,dtype=torch.float32)
    centers = choose_centers(z[:len(train)], cfg["n"], weights)
    net=RBF(centers,cfg["start_width"],z[:len(train)],xy,weights)
    opt=torch.optim.AdamW([{"params":[net.centers,net.logwidth],"lr":.0008},
                           {"params":[net.output,net.bias],"lr":.004}],weight_decay=.001)
    init=net.centers.detach().clone()
    for _ in range(cfg["steps"]):
        opt.zero_grad()
        err=torch.nn.functional.huber_loss(net(xt),yt,reduction="none",delta=3.).sum(1)
        loss=(err*wt).mean()+.5*(net.centers-init).square().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred=net(torch.tensor(z[len(train):],dtype=torch.float32)).numpy()
    epochs=np.array([r[0] for r in test])
    truth=np.stack([r[1] for r in test])
    with np.load(ROOT.parent/"field-comparison-predictions.npz") as ref:
        np.testing.assert_array_equal(epochs,ref["elapsed_us"])
        np.testing.assert_allclose(truth,ref["truth"])
    np.savez_compressed(OUT/"chronology-model.npz",**params,**format_model(net),blocks=list(mix),block_weights=list(mix.values()))
    np.savez_compressed(OUT/"chronology-predictions.npz",epochs=epochs,truth=truth,pred=pred)
    result = dict(test=evaluate(pred,truth),measured_training=len(train)-sum(extra),added_training=sum(extra),
                  shared_rf_frames=0,note="Earlier scored time-block partition. Configuration came from spatial validation within same outing.")
    (OUT/"chronology-results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
