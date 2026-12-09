"""Assess whether logged Wi-Fi RX and software TX times distinguish geometric ranges."""
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


ROOT = Path.cwd()
FIELD = ROOT / "spatial"
OUT = FIELD / "host-clock-limits"
C_M_PER_US = 299.792458
PAIRS = list(itertools.combinations(range(4), 2))


def stats(values):
    v = np.array(values)
    median = np.median(v)
    return dict(n=len(v),std=float(np.std(v)),mad=float(np.median(abs(v-median))),
                min=float(v.min()),p05=float(np.percentile(v,5)),median=float(median),
                p95=float(np.percentile(v,95)),p99=float(np.percentile(v,99)),max=float(v.max()))


def metrics(expected, pred):
    error=np.asarray(expected)-pred
    return dict(mae_m=float(np.mean(abs(error))),rmse_m=float(np.sqrt(np.mean(error**2))))


def extract(training,anchors):
    rows = []
    cb_delays = []
    for path in sorted((FIELD / "field-blocks").glob("*/clock-lags.csv")):
        windows = {}
        with path.open() as stream:
            for r in csv.DictReader(stream):
                frame = int(r["frame_index"])
                t = frame*25000+20000
                epoch = ((t+5000+999999)//1000000)*1000000-5000
                if epoch not in training or t>epoch or t<=epoch-1000000:
                    continue
                delta = float(r["callback_delay_us"])
                lag = float(r["receive_minus_send_us"]) - float(r["clock_rate"])*delta
                if not 0 <= delta < 100000:
                    raise ValueError("Invalid callback delay")
                key = (epoch, frame, int(r["channel"]))
                packets = windows.setdefault(key, {})
                anchor = int(r["anchor_id"])
                assert anchor not in packets
                packets[anchor] = lag
                cb_delays.append(delta)
        for (epoch,frame,channel),packets in windows.items():
            xy=training[epoch]
            ranges=np.linalg.norm(xy-anchors,axis=1)
            rows.append((path.parent.name,epoch,channel,[packets.get(a,np.nan) for a in range(4)],ranges))
    return rows,cb_delays


def reduce_windows(rows,fold,pair_mode):
    ids=np.array([s[0] for s in rows])
    epochs=np.array([s[1] for s in rows])
    channel=np.array([s[2] for s in rows])
    lags=np.array([s[3] for s in rows])
    ranges=np.array([s[4] for s in rows])
    if pair_mode:
        lags=np.column_stack([lags[:,a]-lags[:,b] for a,b in PAIRS])
        ranges=np.column_stack([ranges[:,a]-ranges[:,b] for a,b in PAIRS])
    # Training-only offsets and an optional lower envelope reduce scheduler latency.
    # Condition center is the anchor (or pair) on its current Wi-Fi channel.
    centered=np.empty_like(lags)
    for ch in range(1,12):
        take=channel==ch
        offset=np.nanmedian(lags[take & (ids!=fold)],axis=0)
        centered[take]=lags[take]-offset
    # Within a labeled second, summarize the same available captures in train and evaluation.
    # Quartiles/extrema are predictive candidates to see if the fastest packets survive.
    stamps,index=np.unique(epochs,return_index=True)
    summaries=[]
    for epoch in stamps:
        take=epochs==epoch
        observed=centered[take]
        summaries.append(np.nanquantile(observed,[.05,.5,.95],axis=0).T)
    return ids[index],np.stack(summaries),ranges[index],centered[ids==fold],lags[ids==fold],ranges[ids==fold]


def grouped_fit(rows,pair_mode):
    folds=sorted(set(r[0] for r in rows))
    residuals,physical_residuals=[],[]
    predictions={kind:[] for kind in ("training_mean","timing","physical")}
    seen=[]
    fold_report=[]
    elapsed_gain=[]
    for fold in folds:
        group, obs, distances, residual, raw, sub_ranges = reduce_windows(rows,fold,pair_mode)
        keep=group!=fold
        residuals.extend(residual[np.isfinite(residual)])
        # Absolute calibration is arbitrary, compare physical prediction after independent
        # training mean distance and anchor/channel offset. Evaluate reduced timing per second.
        obs=np.nan_to_num(obs,nan=0.)
        results={k:np.zeros_like(distances[~keep]) for k in predictions}
        for a in range(distances.shape[1]):
            x=obs[:,a]; y=distances[:,a]
            lo,hi=np.percentile(x[keep],[5,95],axis=0)
            x=np.clip(x,lo,hi)
            center=np.median(x[keep],axis=0)
            scale=np.maximum(np.std(x[keep],axis=0),1.)
            z=(x-center)/scale
            xm=z[keep].mean(0); ym=y[keep].mean()
            w=np.linalg.solve((z[keep]-xm).T@(z[keep]-xm)+10*np.eye(z.shape[1]), (z[keep]-xm).T@(y[keep]-ym))
            results["timing"][:,a]=ym+(z[~keep]-xm)@w
            results["training_mean"][:,a]=ym
            results["physical"][:,a]=ym+(obs[~keep,a,1]-obs[keep,a,1].mean())*C_M_PER_US
        seen.extend(distances[~keep].ravel())
        for k,v in results.items():predictions[k].extend(v.ravel())
        fold_report.append(dict(capture=fold,epochs=int(sum(~keep)),reference=metrics(distances[~keep],results["training_mean"]),
                                timing=metrics(distances[~keep],results["timing"])))
        physical_residuals.extend((residual-sub_ranges/C_M_PER_US)[np.isfinite(residual)])
        elapsed_gain.append((obs[~keep,:,1],distances[~keep]-distances[keep].mean(0)))
    # Robust variation of residuals after the training anchor/channel offset and subtracting
    # theoretical geometric time. True path delays are approximated from site horizontal range.
    p=np.concatenate([v.ravel() for v,_ in elapsed_gain])
    d=np.concatenate([v.ravel() for _,v in elapsed_gain])
    return dict(crossfit_residual_us=stats(residuals),range_removed_residual_us=stats(physical_residuals),
                aggregation_median_residual_us=stats(p),geometric_range_perturbation_us=stats(d/C_M_PER_US),
                crossfit_rank_correlation=float(spearmanr(p,d).statistic),folds=fold_report,
                range_metrics={k:metrics(seen,v) for k,v in predictions.items()})


def main():
    with (FIELD/"spatial-split.csv").open() as f:
        train={int(r["elapsed_us"]):np.array([float(r["x_m"]),float(r["y_m"])])
               for r in csv.DictReader(f) if r["role"]=="train"}
    anchors=np.array(json.loads((FIELD/"layout.json").read_text())["anchors"])[:,:2]
    rows,delays=extract(train,anchors)
    report=dict(training_epochs=len({r[1] for r in rows}),frames=len(rows),callback_minus_hw_rx_us=stats(delays),
                absolute=grouped_fit(rows,False),pairwise=grouped_fit(rows,True),
                microseconds_per_meter=1/C_M_PER_US,
                notes="No hardware TX stamp. Horizontal fixed-reference ranges, at label epochs of preceding 1 s RF windows, approximate true ranges. Offsets per anchor or same-frame pair and channel estimated only from other captures. Source captures share an outing. No time/session input in the regressor.")
    OUT.mkdir(exist_ok=True)
    (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
