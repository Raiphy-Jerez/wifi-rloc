"""Cross-check raw field CSI -> production C++ features -> compact neural model."""
import ctypes
import json
from pathlib import Path
import argparse

import numpy as np

HERE = Path.cwd()
OUT = HERE / "spatial/neural-field"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="Local library implementing the replay_raw ABI")
    so = str(parser.parse_args().library.resolve())
    lib = ctypes.CDLL(so)
    lib.replay_raw.argtypes=[ctypes.c_void_p,ctypes.c_uint]+[ctypes.c_void_p]*5
    lib.replay_raw.restype=ctypes.c_bool
    def run(frame,mask,rssi,iq):
        items=[np.ascontiguousarray(v) for v in (frame.astype(np.uint64),mask,rssi,iq)]
        xy=np.empty(2,np.float32)
        profile=np.empty(3,np.float64)
        ok=lib.replay_raw(items[0].ctypes.data,len(frame),*(a.ctypes.data for a in (*items[1:],xy,profile)))
        return ok,xy,profile

    with np.load(OUT/"predictions.npz") as ref:
        reference={}
        for name,stamp,pred in (("validation","val_epochs","val_pred"),("test","epochs","pred")):
            reference.update({int(t):(name,p) for t,p in zip(ref[stamp],ref[pred])})
    err={"validation":[],"test":[]}
    seen=set()
    profiles=[]
    fixture=None
    for path in json.loads((HERE/"spatial/field-splits.json").read_text())["splits"]["all"]:
        with np.load(path) as d:
            ts=d["elapsed_us"]
            raw=d["raw"][:,:4,:256]
            dbm=np.rint(d["meta"][:,:4,0]*100).astype(np.int8)
            mask=d["mask"][:,:4]
        for end,t in enumerate(ts):
            if t not in reference:
                continue
            assert t not in seen
            seen.add(t)
            w=slice(end-39,end+1)
            frame=ts[w]//25000
            assert len(frame)==40 and (np.diff(frame)==1).all()
            fixture=frame,mask[w].copy(),dbm[w].copy(),raw[w].copy()
            ok,xy,profile=run(*fixture)
            assert ok
            role,y=reference[t]
            err[role].append(float(np.abs(xy-y).max()))
            profiles.append(profile)
    assert seen==set(reference)
    frame,mask,rssi,raw=fixture
    guards={}
    guards["fifteen_frame_warmup"]=not run(frame[:15],mask[:15],rssi[:15],raw[:15])[0]
    missing=mask.copy()
    missing[:,1]=False
    guards["missing_green_anchor"]=not run(frame,missing,rssi,raw)[0]
    shifted=frame.copy()
    shifted[-1]+=18
    guards["clock_gap_resets_history"]=not run(shifted,mask,rssi,raw)[0]
    stale=frame.copy()
    stale[-1]=frame[0]-1
    guards["clock_rollback_resets_history"]=not run(stale,mask,rssi,raw)[0]
    assert all(guards.values())
    assert all(max(e)<.001 for e in err.values()),err
    profiles=np.array(profiles)
    result={
        "rows":{r:len(v) for r,v in err.items()},
        "maximum_coordinate_difference_m":{r:max(v) for r,v in err.items()},
        "guard_tests_passed":guards,

        "median_us_per_packet_feature":np.median(profiles[:,0]),
        "median_us_window_extraction":np.median(profiles[:,1]),
        "median_us_compact_model":np.median(profiles[:,2]),
        "median_us_window_and_model":np.median(profiles[:,1:].sum(1)),
        "p95_us_window_and_model":np.percentile(profiles[:,1:].sum(1),95),
    }
    (OUT/"cpp-raw-verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
