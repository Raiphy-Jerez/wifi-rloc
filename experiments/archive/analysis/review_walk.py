"""Inspect actual field RF, training reference points, and same-channel CSI packets."""

from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

ROOT = (Path.cwd() / "analysis")
SITE = Path.cwd() / "spatial"
COLORS = ("#266db5", "#19844f", "#b83343", "#bd870a")
NAMES = ("Blue", "Green", "Red", "Yellow")


def main():
    with (SITE / "spatial-split.csv").open() as f:
        rows = {int(r["elapsed_us"]): r for r in csv.DictReader(f)}
    ep = sorted((SITE / "field-blocks").glob("*/episode.npz"))[-1]
    with np.load(ep) as a:
        ts = a["elapsed_us"]
        mask = a["mask"][:, :4]
        dbm = np.where(mask, np.rint(a["meta"][:, :4, 0] * 100), np.nan)
        raw = a["raw"][:, :4, :256]
        ch = a["channel"]
        fixed = a["target"][:, :2]
    reference = np.flatnonzero(np.isfinite(fixed).all(1))
    train = np.array([i for i in reference if rows[int(ts[i])]["role"] == "train" and i>=39])
    rss = np.array([np.nanmedian(dbm[i-39:i+1],axis=0) for i in train])
    # Choose the training pair closest in four absolute RSSIs, with actual positions
    # >= 8m apart and at least 10s apart. Require complete same-channel spectra.
    k = np.r_[np.arange(32),np.arange(-32,0)]
    ix = np.flatnonzero((abs(k)<=26)&(k!=0)&(k!=1))
    ix = ix[np.argsort(k[ix])]
    rf_dist = cdist(rss,rss)/2.
    separated = cdist(fixed[train],fixed[train])>=8
    lagged = np.abs(ts[train,None]-ts[train])>=10e6
    has6 = np.array([mask[i-39:i+1][ch[i-39:i+1]==6].any(axis=0).all() for i in train])
    area = np.triu(separated & lagged & has6[:,None] & has6,1)
    a,b = np.unravel_index(np.argmin(np.where(area,rf_dist,np.inf)),area.shape)
    indices = train[[a,b]]
    elapsed = (ts-ts[0])/1e6
    geometry = np.array(json.loads((SITE/"layout.json").read_text())["anchors"])
    fig, axes = plt.subplots(2,2,figsize=(13.2,8.0),layout="constrained")
    route,signal,packet,levels = axes.ravel()
    route.plot(*fixed[reference].T,color="#647383",lw=1)
    for num,idx in enumerate(indices,1):
        route.scatter(*fixed[idx],s=85,color=("#143d58","#b55116")[num-1],zorder=5)
        route.annotate(f"P{num}",fixed[idx],xytext=(7,6),textcoords="offset points")
    for i,row in enumerate(geometry):
        route.scatter(*row[:2],s=60,marker="^",color=COLORS[i],label=NAMES[i])
    route.set(title="RTK track during the longest capture",aspect="equal",xlabel="Site X (m)",ylabel="Site Y (m)")
    route.legend(fontsize=8,loc="lower center",ncol=4)
    route.set_ylim(-5.8,22.0)
    first = np.arange(39,len(ts),20)
    for anchor,color in enumerate(COLORS):
        medians=[np.nanmedian(dbm[i-39:i+1,anchor]) if mask[i-39:i+1,anchor].any() else np.nan for i in first]
        signal.plot(elapsed[first],medians,color=color,lw=1.1)
    for n,idx in enumerate(indices,1):
        signal.axvline(elapsed[idx],lw=1,color="#222",ls="--")
        signal.text(elapsed[idx],-19,f"P{n}")
    signal.set(title="Four received signal levels, 1 s medians",xlabel="Time from first locked frame (s)",ylabel="RSSI (dBm)")
    for r, idx in enumerate(indices):
        win=np.arange(idx-39,idx+1)
        seen = win[(ch[win]==6) & mask[win,0]]
        for num,frame in enumerate(seen):
            iq=raw[frame,0,128:].astype(float)
            h=(iq[1::2]+1j*iq[::2])[ix]
            mag=20*np.log10(np.maximum(abs(h),.5))
            packet.plot(k[ix],mag-mag.mean(),color=("#143d58","#b55116")[r],lw=1.2,alpha=.76,
                        label=f"P{r+1} ({len(seen)} packets)" if num==0 else None)
    packet.legend()
    packet.set(title="Individual blue-anchor packets on channel 6",xlabel="HT-LTF subcarrier index",ylabel="Magnitude relative to packet mean (dB)")
    for r,data in enumerate(rss[[a,b]]):
        levels.scatter(np.arange(4)+.038*(2*r-1),data,color=("#143d58","#b55116")[r],label=f"P{r+1}",s=44,marker=("o","x")[r])
    levels.set_xticks(np.arange(4),NAMES)
    levels.set(title="Four-anchor fingerprints at P1 and P2",ylabel="Median RSSI (dBm)",ylim=(-85,-25),xlim=(-.45,3.45))
    levels.legend()
    for ax in axes.ravel():
        ax.grid(alpha=.2)
    fig.savefig(ROOT/"walk-and-packets.png",dpi=140)
    out=dict(pair_selection="Among same-capture training windows separated by at least 8 m and 10 s with channel 6 present for every anchor, closest four-component median RSSI in dB RMS.",times=ts[indices].tolist(),xy=fixed[indices].tolist(),rssi=rss[[a,b]].tolist(),
             seconds=elapsed[indices].tolist(),distance_m=float(np.linalg.norm(fixed[indices[0]]-fixed[indices[1]])),rssi_rms_db=float(rf_dist[a,b]))
    (ROOT/"walk-and-packets.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))


if __name__=="__main__":
    main()
