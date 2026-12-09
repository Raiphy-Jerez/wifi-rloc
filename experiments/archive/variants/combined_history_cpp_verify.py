"""Validate the independent C++ raw-to-position path against held-out NumPy predictions."""
import ctypes
import json
from pathlib import Path
import argparse
import numpy as np
from combined_history import descriptors, features

ROOT = Path.cwd() / "spatial"
OUT = ROOT / "combined-history"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("library", type=Path, help="Local library implementing the replay ABI")
lib = ctypes.CDLL(str(parser.parse_args().library.resolve()))
lib.replay.argtypes=[ctypes.c_ulonglong,ctypes.c_uint]+[ctypes.c_void_p]*6
lib.replay.restype=ctypes.c_int
with np.load(OUT/"predictions.npz") as p:
    refs=dict(zip(p["epochs"],p["pred"]))
profiles=[]
errors=[]
feature_errors=[]
for path in json.loads((ROOT/"field-splits.json").read_text())["splits"]["all"]:
    with np.load(path) as f:
        ts=f["elapsed_us"]
        raw=f["raw"][:,:4,:256]
        rssi=np.rint(f["meta"][:,:4,0]*100).astype(np.int8)
        mask=f["mask"][:,:4]
        channel=f['channel']
    for i,t in enumerate(ts):
        if t not in refs:
            continue
        s=slice(i-39,i+1)
        assert np.all(np.diff(ts[s])==25000)
        args=[np.ascontiguousarray(a[s]) for a in (mask,rssi,raw)]
        got=np.empty(2,np.float32)
        timings=np.empty(2,np.float64)
        cfeatures=np.empty(50,np.float32)
        sz=lib.replay(ts[s][0]//25000,40,*(a.ctypes.data for a in (*args,got,timings,cfeatures)))
        assert sz
        ref_features=features(rssi[s],mask[s],channel[s],descriptors(raw[s]))
        ordered=np.concatenate([ref_features[b] for b in ('signal','fading','shape')])
        feature_errors.append(float(np.max(np.abs(ordered-cfeatures))))
        errors.append(float(np.max(np.abs(got-refs[t]))))
        profiles.append(timings)
assert max(feature_errors)<1e-4,max(feature_errors)
assert len(errors)==len(refs)==38
assert max(errors)<.001,max(errors)
size_report=dict(count=len(errors),maximum_raw_feature_difference=max(feature_errors),maximum_coordinate_difference_m=max(errors),history_object_bytes_host=sz,
                 host_descriptor_median_us_per_packet=float(np.median(profiles,axis=0)[0]),
                 host_predict_median_us=float(np.median(profiles,axis=0)[1]),
                 host_predict_p95_us=float(np.percentile(profiles,95,axis=0)[1]),host_predict_max_us=float(np.max(profiles,axis=0)[1]))
(OUT/"cpp-verification.json").write_text(json.dumps(size_report,indent=2))
print(size_report)
