"""Inventory fresh RF frames before the chronological cutoff and guard protected frame intervals."""

import csv
import json
from pathlib import Path
import numpy as np
from combined_history_chronology import windows
from host_spectral import FIELD, FRAME, ROOT

OUT = FIELD / "host-unlabeled"
GUARD = 2_000_000


def periods(times):
    t=np.asarray(sorted(times), dtype=np.int64)
    return [[int(a[0]),int(a[-1]),len(a)] for a in np.split(t,np.flatnonzero(np.diff(t)!=FRAME)+1) if len(a)]


def expanded(source, guard=GUARD):
    return set().union(*(set(range(a-guard, b+guard+1, FRAME)) for a,b,_ in periods(source)))


def window_union(files, times, history=40):
    requested=set(times); used=set()
    for f in files:
        with np.load(f) as d:
            t=d["elapsed_us"]
        for i in np.flatnonzero(np.isin(t,list(requested))):
            lo=max(0,i-history+1)
            gaps=np.flatnonzero(np.diff(t[lo:i+1])!=FRAME)
            if len(gaps):lo+=int(gaps[-1])+1
            used.update(t[lo:i+1])
    return used


def main():
    OUT.mkdir(exist_ok=True)
    files=json.loads((FIELD/"field-splits.json").read_text())["splits"]["all"]
    chrono=json.loads((ROOT/"field-splits.json").read_text())["splits"]
    with (FIELD/"spatial-split.csv").open() as f:
        roles={int(r["elapsed_us"]):r["role"] for r in csv.DictReader(f)}
    by_role={r:window_union(files,[t for t,role in roles.items() if role==r]) for r in set(roles.values())}
    with np.load(FIELD/"dense-training/training-labels.npz") as f:
        assert window_union(files,f["epochs"])==by_role["train"]
    _,chrono_used=windows(chrono["train"],True)
    chrono_train=set()
    chrono_held=set()
    for part,paths in chrono.items():
        for path in paths:
            with np.load(path) as d:
                (chrono_train if part=="train" else chrono_held).update(d["elapsed_us"])
    cutoff=max(chrono_train)
    all_frames=set()
    for path in files:
        with np.load(path) as d:
            all_frames.update(d["elapsed_us"])
    held=by_role["test"]|by_role["validation"]|by_role["buffer"]
    independent=chrono_train-expanded(chrono_held)-expanded(held)-chrono_used-by_role["train"]
    sp_time=all_frames-expanded(held)-by_role["train"]
    chrono_time=chrono_train-expanded(chrono_held)-chrono_used
    # Geographic fold can certify intervals using assigned training fixes on
    # both sides within the accepted interpolation horizon. This test uses
    # existing training roles and times only, and no coordinates or new fixes.
    ttrain=np.array(sorted(t for t,r in roles.items() if r=="train"))
    certified=set()
    for a,b in zip(ttrain,ttrain[1:]):
        if b-a<=1_050_000:
            certified.update(range(a,b+1,FRAME))
    certified &= independent
    # Earlier 4/8-second trials had different fitted supports. Conservatively
    # exclude even eight-second contexts for *all* assigned epochs in either
    # split as well as all recovered position-only one-second histories.
    chrono_labels = []
    for path in chrono["train"]:
        with np.load(path) as d:
            chrono_labels.extend(d["elapsed_us"][np.isfinite(d["target"]).all(1)])
    spatial_long = window_union(files, roles, history=320)
    chrono_long = window_union(chrono["train"], chrono_labels, history=320)
    recovered = json.loads((FIELD/"host-extra-labels"/"results.json").read_text())["recovered"]
    recovered_used = window_union(files, [r["rf_elapsed_us"] for r in recovered])
    strict = independent - expanded(spatial_long) - expanded(chrono_long) - recovered_used
    audit=dict(frame_counts=dict(all=len(all_frames),spatial_existing_labels_by_role={k:len(v) for k,v in by_role.items()},
        chronological_train_span_frames=len(chrono_train),chrono_training_union=len(chrono_used),
        spatial_new_temporally_guarded=len(sp_time),chrono_new_temporally_guarded=len(chrono_time),
        new_temporally_legal_in_both=len(independent),strict_novel_including_eight_second_and_recovered=len(strict),geographically_certified_by_training_brackets=len(certified)),
        chrono_last_allowed=int(cutoff),guard_us=GUARD,
        simultaneous_temporal_spans=periods(independent),strict_temporal_spans=periods(strict),spatial_geographically_certified_spans=periods(certified),
        chronological_guarded_spans=periods(chrono_time),spatial_temporal_only_spans=periods(sp_time))
    np.savez_compressed(OUT/"frame-inventory.npz",new_both_temporal=np.array(sorted(independent)),new_both_strict=np.array(sorted(strict)),new_spatial_certified=np.array(sorted(certified)),chronological_existing=np.array(sorted(chrono_used)))
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
