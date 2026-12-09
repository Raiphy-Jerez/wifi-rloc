"""Apply the calibrated one-second RSSI/CSI fingerprint to raw passive recordings."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from replay_inputs import frame_packets, hop_channel
from combined_history import DEPTH, FRAME, OUT, descriptors, features, infer


def estimate(path, model, predictor=infer):
    packets = frame_packets(path)
    observed = sorted(packets)
    if not observed:
        return
    for segment in np.split(observed, np.flatnonzero(np.diff(observed)>16)+1):
        frames=np.arange(segment[0], segment[-1]+1)
        rssi=np.zeros((len(frames),4))
        seen=np.zeros(rssi.shape, dtype=bool)
        raw=np.zeros((len(frames),4,256),dtype=np.int8)
        for i,f in enumerate(frames):
            for a,(_,dbm,iq) in packets.get(f,{}).items():
                seen[i,a]=True
                rssi[i,a]=dbm
                n=min(len(iq),256)
                raw[i,a,:n]=iq[:n]
        shape=np.concatenate([descriptors(raw[i:i+256]) for i in range(0,len(raw),256)])
        channel=hop_channel(frames)
        for first in range(15,len(frames),256):
            values,epochs=[],[]
            for i in range(first,min(first+256,len(frames))):
                s=slice(max(0,i-DEPTH+1),i+1)
                if seen[s].any(axis=0).all():
                    values.append(features(rssi[s],seen[s],channel[s],shape[s]))
                    epochs.append(int(frames[i]*FRAME+20000))
            if values:
                yield from zip(epochs,predictor(model, values))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs",type=Path,nargs="+")
    parser.add_argument("--model",type=Path,default=OUT/"model.npz")
    args=parser.parse_args()
    with np.load(args.model) as data:
        model=dict(data)
    writer=csv.writer(sys.stdout)
    writer.writerow(("elapsed_us","available_at_elapsed_us","coordinate_frame_id","x_m","y_m"))
    for path in args.logs:
        writer.writerows((t,t+5000,0,*xy) for t,xy in estimate(path,model))


if __name__=="__main__":
    main()
