from pathlib import Path
import argparse, json
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .checkpoint import load_checkpoint
from .dataset import Windows, load_splits


def metrics(pred, truth):
    delta = pred[:, :2] - truth[:, :2]
    err = np.linalg.norm(delta, axis=1)
    dv = pred[:, 2:4] - truth[:, 2:4]
    sigma = pred[:, 4:6]
    return dict(
        count=len(err),
        position_rmse=float(np.sqrt(np.mean(err**2))),
        mean=float(err.mean()),
        **{f"p{q}": float(np.percentile(err, q)) for q in [50, 90, 95, 99]},
        max=float(err.max()),
        x_mae=float(abs(delta[:, 0]).mean()),
        y_mae=float(abs(delta[:, 1]).mean()),
        x_bias=float(delta[:, 0].mean()),
        y_bias=float(delta[:, 1].mean()),
        velocity_rmse=float(np.sqrt(np.mean(np.sum(dv**2, axis=1)))),
        velocity_mae=float(np.linalg.norm(dv, axis=1).mean()),
        coverage_1sigma=(abs(delta) <= sigma).mean(0).tolist(),
        coverage_2sigma=(abs(delta) <= 2 * sigma).mean(0).tolist(),
        normalized_squared_error=float(np.mean((delta / sigma) ** 2)),
    )


def validate(model, dataset, out):
    if not getattr(model, "rf_only", False) and any(
        bool(episode.get("rf_only", False)) for episode in dataset.episodes
    ):
        raise ValueError("multimodal checkpoint requires archived sensor inputs")
    if not len(dataset):
        raise ValueError("empty validation dataset")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    pred = []
    truth = []
    weights = []
    channels = []
    counts = []
    yaws = []
    with torch.no_grad():
        for rf, meta, mask, sensor, y in DataLoader(dataset, batch_size=8):
            if getattr(model, "version", 2) == 1:
                rf, meta, sensor = rf[..., :14], meta[..., :37], sensor[..., :33]
            p, w, r = model(rf, meta, mask, sensor)
            pred.append(p.numpy())
            truth.append(y.numpy())
            weights.append(w.numpy())
            counts.extend(mask.any(-1).sum(-1).tolist())
            if not getattr(model, "rf_only", False):
                yaws.extend((sensor[:, -1, 18].numpy() * 180).tolist())
    pred = np.concatenate(pred)
    truth = np.concatenate(truth)
    weights = np.concatenate(weights)
    channels = [int(dataset.episodes[e]["channel"][t]) for e, t in dataset.index]
    report = metrics(pred, truth)
    report["rf_only"] = getattr(model, "rf_only", False)
    provisional = sum(
        not np.isfinite(dataset.episodes[e]["truth_accuracy"][t]).all()
        for e, t in dataset.index if "truth_accuracy" in dataset.episodes[e]
    )
    report["provisional_truth_samples"] = provisional
    report["scope"] = (
        "synthetic"
        if all(np.all(e["truth_source"] == "SIMULATED") for e in dataset.episodes)
        else "real"
    )
    report["note"] = (
        "Held-out groups; synthetic performance is not real-world accuracy."
    )
    if provisional:
        report["note"] = "Includes errors against RTK FIXED positions without independent accuracy estimates."
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    session_ids = np.array(
        [str(dataset.episodes[e]["session"].item()) for e, t in dataset.index]
    )
    epochs = np.array([dataset.episodes[e]["utc_us"][t] for e, t in dataset.index])
    np.savez_compressed(
        out / "predictions.npz",
        pred=pred,
        truth=truth,
        attention=weights,
        session=session_ids,
        utc_us=epochs,
    )
    err = np.linalg.norm(pred[:, :2] - truth[:, :2], axis=1)

    def plot(name, x, y, xlabel, ylabel, kind="plot"):
        fig, ax = plt.subplots(figsize=(6, 4))
        getattr(ax, kind)(x, y)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots()
    for j, session in enumerate(dict.fromkeys(session_ids)):
        select = session_ids == session
        ax.plot(
            truth[select, 0],
            truth[select, 1],
            color="black",
            alpha=0.25,
            label="truth" if j == 0 else None,
        )
        ax.plot(
            pred[select, 0],
            pred[select, 1],
            alpha=0.3,
            label="prediction" if j == 0 else None,
        )
    ax.axis("equal")
    ax.legend()
    fig.savefig(out / "xy.png")
    plt.close(fig)
    plot(
        "error_cdf",
        np.sort(err),
        np.arange(1, len(err) + 1) / len(err),
        "2-D error (m)",
        "CDF",
    )
    timeline = np.zeros(len(err))
    offset = 0.0
    for session in dict.fromkeys(session_ids):
        select = session_ids == session
        relative = (epochs[select] - epochs[select][0]) * 1e-6
        timeline[select] = offset + relative
        offset += relative[-1] + 0.5
    plot(
        "error_time",
        timeline,
        err,
        "Concatenated session time (s), 0.5 s gaps",
        "2-D error (m)",
    )
    for name, x in [
        ("speed", np.linalg.norm(truth[:, 2:4], axis=1)),
        ("channel", channels),
        ("anchor_count", counts),
    ]:
        plot("error_" + name, x, err, name, "2-D error (m)", "scatter")
    if yaws:
        plot("error_yaw", yaws, err, "yaw", "2-D error (m)", "scatter")
    plot("attention", np.arange(len(weights)), weights, "window", "anchor attention")
    plot(
        "sigma_error",
        np.linalg.norm(pred[:, 4:6], axis=1),
        err,
        "Predicted sigma norm (m)",
        "2-D error (m)",
        "scatter",
    )
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--out", default="artifacts/validation")
    p.add_argument("--partition", choices=["train", "val", "test"], default="test")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--anchors", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(2)
    s = load_splits(a.splits)
    m, ck = load_checkpoint(a.checkpoint)
    print(
        json.dumps(
            validate(
                m, Windows(s[a.partition], stride=a.stride, anchors=a.anchors,
                           rf_only=getattr(m, "rf_only", False)), a.out
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
