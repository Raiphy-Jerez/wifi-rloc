"""Verify that the raw-radio ensemble replay reproduces the frozen split estimates."""
import csv
import json
from pathlib import Path

import numpy as np

folder = (Path.cwd() / "csi_research_fusion")
with (folder / "replay.csv").open() as stream:
    rows = list(csv.DictReader(stream))
assert all(int(row["coordinate_frame_id"]) == 0 for row in rows)
predictions = {int(r["elapsed_us"]): [float(r["x_m"]),float(r["y_m"])] for r in rows}
assert len(rows) == len(predictions)
report = dict(replay_epochs=len(rows))
with np.load(folder/"predictions.npz") as archive:
    for role, stampkey, predkey in (("validation","val_epochs","val_pred"),("test","epochs","pred")):
        expected = archive[predkey]
        observed = np.stack([predictions[t] for t in archive[stampkey]])
        max_diff = float(np.max(np.abs(expected-observed)))
        np.testing.assert_allclose(observed, expected, rtol=0, atol=.0001)
        report[role] = dict(epochs=len(expected), max_coordinate_difference_m=max_diff)
(folder/"replay-verification.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report, indent=2))
