"""Fine-tune the simulation checkpoint on training locations only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Subset

from training.checkpoint import load_checkpoint
from training.dataset import Windows
from training.model import Localizer
from training.pretrain import run, seed_all
from training.validate import validate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("pretrained-finetuned", "real-only", "synthetic-only"),
                    nargs="?", default="pretrained-finetuned")
args = parser.parse_args()

root = Path.cwd()
output = root / "spatial"
with (output / "spatial-split.csv").open() as stream:
    roles = {int(row["elapsed_us"]): row["role"] for row in csv.DictReader(stream)}
sources = json.loads((output / "field-splits.json").read_text())["splits"]["all"]
seed_all(7, 4)
data = Windows(sources, anchors=4, rf_only=True)
indices = {key:[] for key in ("train","validation","test")}
for n,(e,t) in enumerate(data.index):
    label = roles.get(int(data.episodes[e]["elapsed_us"][t]))
    if label in indices:
        indices[label].append(n)
assert [len(indices[k]) for k in indices] == [278,29,38]
train, val = [Subset(data, indices[key]) for key in ("train","validation")]
checkpoint = root / "synthetic" / "best.pt"
out = output / args.mode
if args.mode == "synthetic-only":
    m, _ = load_checkpoint(checkpoint)
else:
    finetune = args.mode == "pretrained-finetuned"
    m = load_checkpoint(checkpoint)[0] if finetune else Localizer(rf_only=True)
    run(m, train, val, epochs=24, lr=.0003, out=out, seed=7, freeze_epochs=2 if finetune else 0,
        batch_size=16, provenance=dict(resume=str(checkpoint) if finetune else None,
                                       split=str(output / "spatial-split.csv"),
                                       scope="same field outing with reserved location bins"))
    m, _ = load_checkpoint(out / "best.pt")
# The validator uses episode indices for timestamps and diagnostics.
data.index = [data.index[i] for i in indices["test"]]
report = validate(m, data, out / "spatial-test")
with np.load(out / "spatial-test/predictions.npz") as found, np.load(output/"predictions.npz") as expected:
    np.testing.assert_array_equal(found["elapsed_us"], expected["epochs"])
    np.testing.assert_allclose(found["truth"][:,:2], expected["truth"])
report["note"] = "Same field outing, 14 location bins reserved and buffered; provisional RTK FIXED."
(out / "spatial-test/metrics.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
