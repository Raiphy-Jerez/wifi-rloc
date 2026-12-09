"""Replay the saved phase/RSSI model using only screened RF episodes."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from replay_inputs import frame_packets, hop_channel
from phase_delay import OUT, packet_delays, summarize


def apply(model, signals, channels, delays):
    values, _ = summarize(signals,channels,delays,model["delay_offsets"])
    distances = np.zeros(len(model["weights"]))
    for name,w in zip(model["level_names"],model["coefficients"]):
        x=(values[name]-model[f"center_{name}"])/model[f"scale_{name}"]
        if name not in ("level","upper"):
            x=np.clip(x,-8,8)
        distances += w*((x/np.sqrt(len(x)) - model[f"template_{name}"])**2).sum(1)
    return np.exp(-distances/(2*model["width"]**2)) @ model["weights"]+model["trend"]


def replay(path, model, wanted=None):
    packets=frame_packets(path)
    observed=sorted(packets)
    if not observed:
        return
    for piece in np.split(observed,np.flatnonzero(np.diff(observed)>16)+1):
        frames=np.arange(piece[0],piece[-1]+1)
        signals=np.full((len(frames),4),np.nan)
        raw=np.zeros((len(frames),4,256),np.int8)
        for i,f in enumerate(frames):
            for a,(_,dbm,qi) in packets.get(f,{}).items():
                signals[i,a]=dbm
                raw[i,a]=qi
        delay=np.concatenate([packet_delays(raw[i:i+256]) for i in range(0,len(frames),256)])
        for i in range(15,len(frames)):
            time=int(frames[i])*25000 + 20000
            if wanted is not None and time not in wanted:
                continue
            span=slice(max(0,i-39),i+1)
            if np.isfinite(signals[span]).any(axis=0).all():
                yield time,apply(model,signals[span],hop_channel(frames[span]),delay[span])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs",nargs="+",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    with np.load(OUT/"model.npz") as packed:
        model=dict(packed)
    if args.verify:
        with np.load(OUT/"predictions.npz") as p:
            reference=dict(zip(np.r_[p["epochs"],p["val_epochs"]], np.vstack((p["combined"],p["val_combined"]))))
        result={t:xy for path in args.logs for t,xy in replay(path,model,reference)}
        assert reference.keys()==result.keys()
        delta=max(np.abs(reference[t]-xy).max() for t,xy in result.items())
        assert delta < 1e-4
        print(len(result),"windows reproduced. Max coordinate difference",delta,"m.")
    else:
        writer=csv.writer(sys.stdout)
        writer.writerow(("elapsed_us","available_at_elapsed_us","coordinate_frame_id","x_m","y_m"))
        for path in args.logs:
            writer.writerows((t,t+5000,0,*xy) for t,xy in replay(path,model))


if __name__=="__main__":
    main()
