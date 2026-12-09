"""Run the frozen packet encoder in leave-one-capture-out evaluation."""

import json
from pathlib import Path

import numpy as np
import torch

from combined_history import ROOT, evaluate
from combined_history_chronology import windows
from host_metric import OUT, load, train_fit


def main():
    torch.set_num_threads(2)
    chosen=json.loads((OUT/"selection.json").read_text())["primary"]
    frac=chosen["neural_fraction"]
    paths=json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]
    sets=[windows([path],True) for path in paths]
    measured=[windows([path],False) for path in paths]
    data=[load([path],[r[0] for r in rows]) for path,(rows,_) in zip(paths,sets)]
    packets=[x for x,_,_ in data]
    masks=[m for _,m,_ in data]
    with np.load(ROOT/"combined-history/whole-capture-predictions.npz") as s:
        baseline={t:xy for t,xy in zip(s["epochs"],s["pred"])}
    reports,fold,truth,est,epochs={},{},[],[],[]
    for i,path in enumerate(paths):
        rows=sets[i][0]
        targets=measured[i][0]
        by_time={r[0]:j for j,r in enumerate(rows)}
        idx=np.array([by_time[r[0]] for r in targets])
        other=[j for j in range(len(paths)) if j!=i]
        train_rows=[r for j in other for r in sets[j][0]]
        ex_frames=measured[i][1]
        assert all(sets[j][1].isdisjoint(ex_frames) for j in other)
        tx=np.concatenate([packets[j] for j in other])
        tm=np.concatenate([masks[j] for j in other])
        step=chosen["steps"]
        pred=train_fit(tx,tm,np.stack([r[1] for r in train_rows]),np.array([r[2] for r in train_rows]),
                       packets[i][idx],masks[i][idx],chosen["style"],step,(step,))[step]
        times=np.array([r[0] for r in targets])
        base=np.stack([baseline[t] for t in times])
        xy=np.stack([r[1] for r in targets])
        blend=frac*pred+(1-frac)*base
        key=Path(path).parent.name
        reports[key] = dict(count=len(xy),model=evaluate(blend,xy),baseline=evaluate(base,xy))
        truth.append(xy); est.append(blend); epochs.append(times)
        print(key,len(xy),reports[key]["model"]["p50"],flush=True)
    pred=np.concatenate(est); xy=np.concatenate(truth); times=np.concatenate(epochs)
    result=dict(total=evaluate(pred,xy),folds=reports,overlap=0,
                note="Each file is withheld for the fold. All files are from the same outing; recipe selected on this archive.")
    (OUT/"whole-capture.json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(OUT/"whole-capture.npz",epochs=times,pred=pred,truth=xy)
    print(json.dumps(result["total"],indent=2),flush=True)


if __name__=="__main__":
    main()
