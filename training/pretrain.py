from pathlib import Path
import argparse, json, random, hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from .model import Localizer, loss_fn
from .dataset import Windows, load_splits


def seed_all(seed, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def run(
    model,
    train,
    val,
    epochs,
    lr,
    out,
    seed=42,
    freeze_epochs=0,
    provenance=None,
    samples_per_epoch=None,
    batch_size=8,
):
    source_state = {
        "sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for base in ["training", "simulator", "common", "config"]
            for p in Path(base).rglob("*")
            if p.is_file() and not p.name.startswith("local_")
            and "__pycache__" not in str(p)
            and p.suffix in (".py", ".cpp", ".h", ".json", ".yaml")
        },
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    best = float("inf")
    if not len(train) or not len(val):
        raise ValueError("no usable train/validation windows")
    loaders = [
        DataLoader(
            d,
            batch_size=batch_size,
            shuffle=i == 0 and samples_per_epoch is None,
            sampler=RandomSampler(d, replacement=True, num_samples=samples_per_epoch)
            if i == 0 and samples_per_epoch
            else None,
            num_workers=0,
        )
        for i, d in enumerate([train, val])
    ]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, max(1, epochs), eta_min=lr * 0.05
    )
    for epoch in range(epochs):
        for p in list(model.freq1.parameters()) + list(model.freq2.parameters()):
            p.requires_grad = epoch >= freeze_epochs
        totals = []
        val_errors = []
        for mode, loader in enumerate(loaders):
            model.train(mode == 0)
            total = 0.0
            n = 0
            with torch.set_grad_enabled(mode == 0):
                for rf, meta, mask, sensor, target in loader:
                    paired = rf.ndim == 6
                    if paired:
                        rf = rf.flatten(0, 1)
                        meta = meta.flatten(0, 1)
                        mask = mask.flatten(0, 1)
                        sensor = sensor.flatten(0, 1)
                        target = target.flatten(0, 1)
                    if mode == 0:
                        # A radio/anchor outage persists across both adjacent training windows.
                        if paired:
                            outage = (
                                (
                                    torch.rand(len(target) // 2, 1, mask.shape[1], 1)
                                    > 0.08
                                )
                                .expand(-1, 2, -1, 16)
                                .reshape_as(mask)
                            )
                        else:
                            outage = (
                                torch.rand(len(target), mask.shape[1], 1) > 0.08
                            ).expand_as(mask)
                        mask = mask * outage
                    if mode == 0 and not model.rf_only:
                        augmentation_groups = (
                            len(target) // 2 if paired else len(target)
                        )
                        present = torch.rand(augmentation_groups, 1, 1) > 0.1
                        if paired:
                            present = (
                                present[:, None].expand(-1, 2, -1, -1).flatten(0, 1)
                            )
                        sensor = sensor.clone()
                        sensor[..., 33:] *= present
                    pred, w, aux = model(rf, meta, mask, sensor)
                    loss = loss_fn(pred, target, aux, meta, mask)
                    if paired:
                        pp = pred.reshape(-1, 2, 6)
                        kinematics = (pp[:, 1, :2] - pp[:, 0, :2]) - 0.5 * (
                            pp[:, 1, 2:4] + pp[:, 0, 2:4]
                        ) * 0.025
                        loss = loss + 0.05 * torch.nn.functional.smooth_l1_loss(
                            kinematics / 0.1, torch.zeros_like(kinematics)
                        )
                    if paired and not model.rf_only:
                        ss = sensor.reshape(-1, 2, 16, sensor.shape[-1])
                        dv = pp[:, 1, 2:4] - pp[:, 0, 2:4] - ss[:, 1, -1, 33:35]
                        ok = (ss[:, 1, -1, 39] > 0.9).float()
                        loss = loss + 0.02 * (
                            torch.nn.functional.smooth_l1_loss(
                                dv / 0.2, torch.zeros_like(dv), reduction="none"
                            ).mean(-1)
                            * ok
                        ).sum() / ok.sum().clamp_min(1)
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite loss")
                    if mode == 0:
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                        opt.step()
                    if mode == 1:
                        val_errors.extend(
                            torch.linalg.vector_norm(
                                pred[:, :2] - target[:, :2], dim=-1
                            )
                            .detach()
                            .tolist()
                        )
                    total += float(loss.detach()) * len(target)
                    n += len(target)
            totals.append(total / n)
        scheduler.step()
        row = dict(
            epoch=epoch + 1,
            train_loss=totals[0],
            val_loss=totals[1],
            lr=opt.param_groups[0]["lr"],
        )
        row["val_rmse"] = float(np.sqrt(np.mean(np.square(val_errors))))
        row["val_p95"] = float(np.percentile(val_errors, 95))
        row["selection_score"] = row["val_rmse"] + 0.25 * row["val_p95"]
        history.append(row)
        print(json.dumps(row), flush=True)
        state = {
            "state_dict": model.state_dict(),
            "model_version": 2,
            "rf_only": model.rf_only,
            "seed": seed,
            "normalization": {
                "mean": model.feature_mean.tolist(),
                "scale": model.feature_scale.tolist(),
            },
            "history": history,
            "config": provenance or {},
            "resume_sha256": hashlib.sha256(
                Path(provenance["resume"]).read_bytes()
            ).hexdigest()
            if provenance and provenance.get("resume")
            else None,
            "source_state": source_state,
            "torch_version": str(torch.__version__),
            "optimizer": opt.state_dict(),
        }
        torch.save(state, out / "last.pt")
        if row["selection_score"] < best:
            best = row["selection_score"]
            torch.save(state, out / "best.pt")
    (out / "metrics.json").write_text(json.dumps(history, indent=2))
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", required=True)
    p.add_argument("--out", default="artifacts/pretrained")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--anchors", type=int, default=8)
    p.add_argument("--samples-per-epoch", type=int)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--temporal-pairs", action="store_true")
    p.add_argument("--rf-only", action=argparse.BooleanOptionalAction, default=True,
                   help="use passive RF inputs (use --no-rf-only for archived multimodal data)")
    p.add_argument("--resume")
    p.add_argument("--difficulty", nargs="+")
    a = p.parse_args()
    seed_all(a.seed, a.threads)
    s = load_splits(a.splits)
    if a.difficulty:

        def selected(paths):
            result = []
            for path in paths:
                with np.load(path) as d:
                    if str(d["difficulty"].item()) in a.difficulty:
                        result.append(path)
            return result

        s = {k: selected(v) for k, v in s.items()}
    train = Windows(s["train"], a.stride, anchors=a.anchors, paired=a.temporal_pairs,
                    rf_only=a.rf_only)
    val = Windows(s["val"], max(8, a.stride), anchors=a.anchors, rf_only=a.rf_only)
    model = Localizer(rf_only=a.rf_only)
    if a.resume:
        checkpoint = torch.load(a.resume, map_location="cpu", weights_only=False)
        if bool(checkpoint.get("rf_only", False)) != a.rf_only:
            p.error("resume input mode differs from the checkpoint; select the matching RF mode")
        model.load_state_dict(checkpoint["state_dict"])
    run(
        model,
        train,
        val,
        a.epochs,
        a.lr,
        a.out,
        a.seed,
        samples_per_epoch=a.samples_per_epoch,
        batch_size=a.batch_size,
        provenance={
            **vars(a),
            "splits": s,
            "simulator_defaults": Path("config/simulation_defaults.yaml").read_text(),
            "site": json.loads(Path("config/site_config.json").read_text()),
        },
    )


if __name__ == "__main__":
    main()
