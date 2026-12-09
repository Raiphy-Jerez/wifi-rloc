"""Replay the dense fingerprint from original passive RF records."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

from replay_inputs import frame_packets, hop_channel
from dense_train import FRAME_US, FRAMES, OUT, descriptors, rf_window


def replay(path, model):
    packets_by_frame = frame_packets(path)
    if not packets_by_frame:
        return
    observed = sorted(packets_by_frame)
    frames = np.array([frame for a,b in zip(observed, observed[1:]) for frame in range(a, b if b-a <= FRAMES else a+1)] + [observed[-1]])
    signal = np.zeros((len(frames),4))
    seen = np.zeros(signal.shape,dtype=bool)
    raw = np.zeros((len(frames),4,256),dtype=np.int8)
    for i,frame in enumerate(frames):
        for anchor,(_,rssi,qi) in packets_by_frame.get(frame, {}).items():
            signal[i,anchor] = rssi
            seen[i,anchor] = True
            count = min(len(qi),256)
            raw[i,anchor,:count] = qi[:count]
    shape = np.concatenate([descriptors(raw[i:i+256]) for i in range(0,len(raw),256)])
    channels = hop_channel(frames)
    for start in range(FRAMES-1,len(frames),256):
        batch, epochs = [],[]
        for i in range(start,min(start+256,len(frames))):
            j = i-FRAMES+1
            if frames[i]-frames[j] != FRAMES-1:
                continue
            values = rf_window(slice(j,i+1),signal,seen,shape,channels)
            if values is None:
                continue
            blocks = []
            for name,weight in zip(model["block_names"],model["block_weights"]):
                z = (values[name] - model[f"{name}_center"]) / model[f"{name}_scale"]
                if name != "signal":
                    z = np.clip(z,-6,6)
                blocks.append(z*np.sqrt(weight/len(z)))
            batch.append(np.concatenate(blocks))
            epochs.append(int(frames[i])*FRAME_US + 20_000)
        if batch:
            d2 = cdist(batch,model["train_features"],"sqeuclidean")
            locations = model["trend"] + np.exp(-d2/(2*model["radius"]**2)) @ model["coefficients"]
            yield from zip(epochs,locations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path,nargs="+")
    parser.add_argument("--model",type=Path,default=OUT/"model.npz")
    args = parser.parse_args()
    with np.load(args.model) as packed:
        model = dict(packed)
    writer = csv.writer(sys.stdout)
    writer.writerow(("elapsed_us","coordinate_frame_id","x_m","y_m"))
    for path in args.capture:
        writer.writerows((t,0,*p) for t,p in replay(path,model))


if __name__ == "__main__":
    main()
