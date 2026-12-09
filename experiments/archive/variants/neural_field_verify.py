"""Verify full RF replay against the spatial model's frozen PyTorch results."""

import csv
import json

import numpy as np

from neural_field import OUT

with (OUT/"replay.csv").open() as f:
    entries=list(csv.DictReader(f))
coords={}
for row in entries:
    t=int(row["elapsed_us"])
    assert int(row["coordinate_frame_id"]) == 0
    assert int(row["available_at_elapsed_us"]) == t+5000
    assert t not in coords
    coords[t]=[float(row["x_m"]),float(row["y_m"])]
audit=dict(replay_estimates=len(coords))
with np.load(OUT/"predictions.npz") as saved:
    for name,prefix in (("test",""),("validation","val_")):
        got=np.stack([coords[t] for t in saved[prefix+"epochs"]])
        expected=saved[prefix+"pred"]
        maximum=float(np.abs(got-expected).max())
        np.testing.assert_allclose(got,expected,atol=.0004,rtol=0)
        audit[name]=dict(count=len(got),max_coordinate_difference_m=maximum)
(OUT/"replay-verification.json").write_text(json.dumps(audit,indent=2)+"\n")
print(json.dumps(audit,indent=2))
