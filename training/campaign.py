"""Larger staged pretraining; test partitions are never used for model selection."""

from pathlib import Path
import argparse, json, subprocess, sys
from .dataset import split_sessions, check_split

ROOT = Path("artifacts/v2")


def split():
    combined = {k: [] for k in ["train", "val", "test"]}
    for j, stage in enumerate(["clean", "ground", "moderate", "full"]):
        parts = split_sessions(
            sorted((ROOT / "data" / stage).glob("*.npz")), seed=410 + j
        )
        check_split(parts)
        (ROOT / f"{stage}_splits.json").write_text(
            json.dumps({"group": "session", "splits": parts}, indent=2)
        )
        for k, v in parts.items():
            combined[k].extend(v)
    check_split(combined)
    (ROOT / "splits.json").write_text(
        json.dumps({"group": "session", "splits": combined}, indent=2)
    )
    print({k: len(v) for k, v in combined.items()}, flush=True)


def train():
    stages = [
        ("clean", 10, 0.001, 384),
        ("ground", 10, 0.0008, 384),
        ("moderate", 20, 0.0006, 768),
        ("full", 60, 0.0004, 1024),
    ]
    previous = None
    for name, epochs, lr, samples in stages:
        cmd = [
            sys.executable,
            "-m",
            "training.pretrain",
            "--splits",
            str(ROOT / f"{name}_splits.json"),
            "--out",
            str(ROOT / "train" / name),
            "--epochs",
            str(epochs),
            "--lr",
            str(lr),
            "--samples-per-epoch",
            str(samples),
            "--batch-size",
            "16",
            "--anchors",
            "4",
            "--threads",
            "4",
            "--stride",
            "4",
            "--seed",
            "101",
            "--temporal-pairs",
            "--rf-only",
        ]
        if previous:
            cmd += ["--resume", str(previous)]
        subprocess.run(cmd, check=True)
        previous = ROOT / "train" / name / "best.pt"
    print("Finished curriculum; final checkpoint " + str(previous), flush=True)


def evaluate(baseline=None, legacy_splits=None):
    from .checkpoint import load_checkpoint
    from .dataset import Windows, load_splits
    from .validate import validate
    import torch

    torch.set_num_threads(4)
    reports = {}
    checkpoints = {"v2": str(ROOT / "train/full/best.pt")}
    if baseline:
        checkpoints["v1"] = baseline
    suites = [("full_v2", ROOT / "full_splits.json", 4)]
    if legacy_splits:
        suites.append(("legacy_v1", Path(legacy_splits), 1))
    for suite, splits, stride in suites:
        paths = load_splits(splits)["test"]
        reports[suite] = {}
        for label, path in checkpoints.items():
            model, ck = load_checkpoint(path)
            dataset = Windows(paths, stride=stride, anchors=4, rf_only=getattr(model, "rf_only", False))
            reports[suite][label] = validate(
                model, dataset, ROOT / "comparison" / suite / label
            )
            print(
                json.dumps({"suite": suite, "model": label, **reports[suite][label]}),
                flush=True,
            )
    (ROOT / "comparison.json").write_text(json.dumps(reports, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["split", "train", "evaluate"])
    p.add_argument("--baseline", help="optional comparison checkpoint")
    p.add_argument("--legacy-splits", help="optional second held-out suite")
    a = p.parse_args()
    if a.action == "evaluate":
        evaluate(a.baseline, a.legacy_splits)
    else:
        {"split": split, "train": train}[a.action]()


if __name__ == "__main__":
    main()
