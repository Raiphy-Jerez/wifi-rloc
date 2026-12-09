"""Replay original field RF bytes through a generated compact C neural localizer."""

import argparse
import csv
import ctypes
from pathlib import Path
import sys

import numpy as np

from combined_history_replay import estimate
from neural_field import OUT


def compiled(model, rows):
    func, names = model
    values=np.ascontiguousarray([np.concatenate([r[k] for k in names]) for r in rows],dtype=np.float32)
    coords=np.empty((len(rows),2),dtype=np.float32)
    for value,xy in zip(values,coords):
        func(value,xy)
    return coords


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs",type=Path,nargs="+")
    p.add_argument("--model-dir",type=Path,default=OUT)
    args=p.parse_args()
    with np.load(args.model_dir/"model.npz") as m:
        names=m["blocks"].tolist()
    lib=ctypes.CDLL(str((args.model_dir/"test_inference.so").resolve()))
    func=lib.predict
    ptr=np.ctypeslib.ndpointer(dtype=np.float32,ndim=1,flags="C_CONTIGUOUS")
    func.argtypes=[ptr,ptr]
    func.restype=None
    writer=csv.writer(sys.stdout)
    writer.writerow(("elapsed_us","available_at_elapsed_us","coordinate_frame_id","x_m","y_m"))
    for path in args.logs:
        writer.writerows((ts,ts+5_000,0,*xy) for ts,xy in estimate(path,(func,names),predictor=compiled))


if __name__=="__main__":
    main()
