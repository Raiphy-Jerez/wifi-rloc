"""Fine-tune on field training blocks and compare on untouched later epochs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from radio_metrics import LEFT, RIGHT, PAIRS, position_metrics
from training.checkpoint import load_checkpoint
from training.dataset import Windows, load_splits
from training.finetune import validate_truth
from training.model import Localizer
from training.pretrain import run, seed_all
from training.validate import validate

root = Path.cwd()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--epochs", type=int, default=42)
parser.add_argument("--lr", type=float, default=0.0003)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--threads", type=int, default=4)
args = parser.parse_args()

synthetic = root / "synthetic" / "best.pt"
split_path = root / "field-splits.json"
splits = load_splits(split_path)
relative_splits = {key: sorted(paths) for key, paths in splits.items()}
for paths in relative_splits.values():
    validate_truth(paths, allow_unqualified_fixed=True)

seed_all(args.seed, args.threads)
train = Windows(relative_splits["train"], anchors=4, rf_only=True)
val = Windows(relative_splits["val"], anchors=4, rf_only=True)
model, state = load_checkpoint(synthetic)
assert model.rf_only and not state["config"].get("resume")
for paths in state["config"]["splits"].values():
    for path in paths:
        with np.load(path) as d:
            assert (d["truth_source"] == "SIMULATED").all()

for name in ("pretrained_finetuned", "real_only"):
    seed_all(args.seed, args.threads)
    m = Localizer(rf_only=True)
    if name == "pretrained_finetuned":
        m.load_state_dict(model.state_dict())
    run(
        m, train, val, args.epochs, args.lr, root / name, args.seed,
        freeze_epochs=2 if name == "pretrained_finetuned" else 0,
        batch_size=16,
        provenance=dict(
            **vars(args), anchors=4, splits=relative_splits, split_file=str(split_path),
            resume=str(synthetic) if name == "pretrained_finetuned" else None,
        ),
    )

# Open the field test only after both validation-based checkpoint selections.
test = Windows(relative_splits["test"], anchors=4, rf_only=True)
site = json.loads((root / "layout.json").read_text())
anchors = np.asarray(site["anchors"])[:, :2]
results = {}
predictions = {}
for name, checkpoint in [
    ("synthetic_only", synthetic),
    ("pretrained_finetuned", root / "pretrained_finetuned" / "best.pt"),
    ("real_only", root / "real_only" / "best.pt"),
]:
    m, state = load_checkpoint(checkpoint)
    ident = root / name / "field-test"
    result = validate(m, test, ident)
    result.update(
        checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
        selected_epoch=state["history"][-1]["epoch"], test_scope="same session, later walk block",
    )
    (ident / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    results[name] = result
    with np.load(ident / "predictions.npz") as saved:
        predictions[name] = saved["pred"][:, :2]
        truth = saved["truth"][:, :2]
        epochs = saved["elapsed_us"]

grid_e, grid_n = np.meshgrid(
    np.arange(anchors[:, 0].min() - 3, anchors[:, 0].max() + 3.01, .25),
    np.arange(anchors[:, 1].min() - 3, anchors[:, 1].max() + 3.01, .25),
)
grid = np.stack((grid_e.ravel(), grid_n.ravel()), axis=-1)
distances = np.sqrt(((grid[:, None, :] - anchors[None, :, :]) ** 2).sum(-1) + 2.5**2)
log_distance = np.log10(distances)
exponent = json.loads((root / "synthetic-calibration.json").read_text())["path_loss_exponent"]
expected = -10 * float(exponent) * (log_distance[:, LEFT] - log_distance[:, RIGHT])
rssi = []
for e, t in test.index:
    state = test.episodes[e]
    mask = state["mask"][t - 15 : t + 1]
    signal = state["meta"][t - 15 : t + 1, :, 0] * 100
    pairs = mask[:, LEFT] & mask[:, RIGHT]
    use = pairs.any(0)
    if np.unique(np.asarray(PAIRS)[use]).size < 3:
        rssi.append([np.nan, np.nan])
        continue
    diff = signal[:, LEFT] - signal[:, RIGHT]
    obs = [np.median(diff[pairs[:, j],j]) for j in np.flatnonzero(use)]
    cost = np.sqrt(1 + ((expected[:, use] - obs) / 4)**2).sum(1)
    rssi.append(grid[np.argmin(cost)])
predictions["rssi_path_loss"] = np.array(rssi)
predictions["anchor_centroid"] = np.broadcast_to(anchors.mean(0), truth.shape)
for name in ("rssi_path_loss", "anchor_centroid"):
    pred = predictions[name]
    available = np.isfinite(pred).all(1)
    results[name] = position_metrics(pred[available], truth[available])

for name in results:
    results[name]["coverage"] = results[name]["count"] / len(test)
    print(name, {key: results[name][key] for key in ("count","p50","position_rmse","p95","p99","max")})
(root / "field-comparison.json").write_text(json.dumps(results, indent=2) + "\n")
np.savez_compressed(root / "field-comparison-predictions.npz", truth=truth, elapsed_us=epochs,
                    anchors=anchors, **predictions)

names = {
    "synthetic_only":"Synthetic only", "pretrained_finetuned":"Synthetic → field fine-tune",
    "real_only":"Field only, from scratch", "rssi_path_loss":"RSSI path loss", "anchor_centroid":"Anchor centroid",
}
colors = {
    "synthetic_only":"#a56324", "pretrained_finetuned":"#275eb8", "real_only":"#277b65",
    "rssi_path_loss":"#a54162", "anchor_centroid":"#6c7380",
}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
for name, pred in predictions.items():
    err = np.sort(np.linalg.norm(pred - truth, axis=1))
    axes[1].step(err, np.arange(1,len(err)+1)/len(err), where="post",
                 color=colors[name], label=names[name])
    if name in ("synthetic_only", "pretrained_finetuned", "real_only"):
        axes[0].plot(*pred.T, color=colors[name], alpha=.78, lw=1.2, label=names[name])
axes[0].plot(*truth.T, color="#1d252e", lw=2, alpha=.8, label="RTK FIXED")
axes[0].scatter(*anchors.T, marker="^", s=30, c=["#2874d0","#168450","#c73b36","#bb870d"])
axes[0].set(xlabel="Site X (m)", ylabel="Site Y (m)", title="Later walk block")
axes[0].set_aspect("equal")
axes[1].set(xlabel="2-D error (m)", ylabel="Fraction of labels", title="Same held-back epochs", ylim=(0,1.03))
for ax in axes:
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
fig.savefig(root / "field-test-comparison.png", dpi=160)
