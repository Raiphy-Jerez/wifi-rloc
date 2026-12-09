"""Compare saved full-recording replay to the frozen fingerprint evaluation."""
import csv
import json
from pathlib import Path
import numpy as np

out = Path.cwd() / "spatial/combined-history"
with (out/"replay.csv").open() as stream:
    entries=list(csv.DictReader(stream))
coords={int(r["elapsed_us"]): [float(r["x_m"]),float(r["y_m"])] for r in entries}
assert len(coords)==len(entries)
with np.load(out/"predictions.npz") as saved:
    replay=np.array([coords[t] for t in saved["epochs"]])
    np.testing.assert_allclose(replay,saved["pred"],rtol=0,atol=2e-10)
    audit=dict(replay_estimates=len(coords),test_epochs=len(replay),
               maximum_coordinate_difference_m=float(np.max(abs(replay-saved["pred"]))))
(out/"replay-verification.json").write_text(json.dumps(audit,indent=2))
print(audit)
