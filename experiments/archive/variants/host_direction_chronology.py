"""Score the frozen directional likelihood on the chronological field holdout."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from combined_history_chronology import windows
from host_direction import BASE, ROOT, OUT, training_velocity, build_surface, grid_mean, frequency_scaling, evaluate


def main():
    cfg = json.loads((OUT/"selection.json").read_text())["configuration"]
    split = json.loads((ROOT.parent/"field-splits.json").read_text())["splits"]
    train, training_frames = windows(split["train"], True)
    test, testing_frames = windows(split["test"], False)
    assert training_frames.isdisjoint(testing_frames)
    xy = np.stack([r[1] for r in train])
    ts = np.array([r[0] for r in train])
    supplemental = np.array([r[2] for r in train])
    # The chronology window builder permits RTK interpolation from the very first
    # fix in a training capture even if that fix lacks a full RF history.
    measured = {}
    for filename in split["train"]:
        with np.load(filename) as d:
            i = np.flatnonzero(np.isfinite(d["target"]).all(1))
            measured.update(zip(d["elapsed_us"][i],d["target"][i,2:]))
    stamp = np.array(sorted(measured))
    velocity = []
    for t in ts:
        if t in measured:
            velocity.append(measured[t])
        else:
            j = np.searchsorted(stamp,t)
            left,right = stamp[j-1:j+1]
            assert right-left<=1_050_000
            w=(t-left-5000)/(right-left)
            velocity.append((1-w)*measured[left]+w*measured[right])
    v = np.stack(velocity)
    speed=np.linalg.norm(v,axis=1)[:,None]
    motion=v/np.maximum(speed,.45)*np.clip((speed-.10)/.35,0,1)
    all_z, _=frequency_scaling(train,test)
    cells=list(map(tuple,np.floor(xy/2)))
    count=Counter(cells)
    penalty=np.sqrt([count[c] for c in cells])/np.where(supplemental,.35,1.)
    axes=[np.arange(a.min()-1,a.max()+1,.5) for a in xy.T]
    grid=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
    grid=grid[cdist(grid,xy).min(axis=1)<=3.]
    model=build_surface(xy,motion,all_z[:len(train)],grid,penalty,
                        [cfg["width_m"],cfg["course_weight"],cfg["ridge"]])
    tt=np.array([r[0] for r in test])
    with np.load(BASE/"chronology-predictions.npz") as d:
        np.testing.assert_array_equal(tt,d["epochs"])
        prior=d["pred"]
    pred=grid_mean(all_z[len(train):],grid,model,cfg["rf_noise"],prior,cfg["base_prior_sigma_m"])
    truth=np.stack([r[1] for r in test])
    stats=evaluate(pred,truth)
    np.savez_compressed(OUT/"chronology-predictions.npz",epochs=tt,truth=truth,pred=pred)
    (OUT/"chronology-results.json").write_text(json.dumps(dict(
        configuration=cfg,test=stats,measured_training=len(train)-int(supplemental.sum()),
        interpolated_training=int(supplemental.sum()),raw_frame_overlap=0),indent=2))
    print(stats)


if __name__=="__main__":
    main()
