"""Matched synthetic+real versus real-only comparison on identical splits."""

from pathlib import Path
import argparse, json
import torch
from .dataset import Windows, load_splits
from .model import Localizer
from .pretrain import run, seed_all
from .validate import validate


def validate_truth(paths, max_accuracy=0.1, allow_unqualified_fixed=False):
    for path in paths:
        import numpy as np

        with np.load(path) as d:
            if np.any(d["truth_source"] == "SIMULATED"):
                raise ValueError("real-data comparison requires real truth")
            good = np.isfinite(d["target"]).all(-1)
            sources = d["truth_source"][good]
            accuracy = d["truth_accuracy"][good]
            provisional = allow_unqualified_fixed & (sources == "RTK_FIXED") & np.isnan(accuracy).all(-1)
            if (
                not np.isin(
                    sources, ["RTK_FIXED", "RTK_FLOAT", "SURVEYED", "MOCAP"]
                ).all()
                or not (provisional | ((accuracy >= 0) & (accuracy <= max_accuracy)).all(-1)).all()
            ):
                raise ValueError(
                    "real labels require explicitly qualified precision truth"
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", required=True)
    p.add_argument("--pretrained", required=True)
    p.add_argument("--out", default="artifacts/finetuned")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-accuracy", type=float, default=0.1)
    p.add_argument("--rf-only", action=argparse.BooleanOptionalAction, default=True,
                   help="use passive RF inputs (use --no-rf-only for archived multimodal data)")
    p.add_argument("--allow-unqualified-fixed", action="store_true")
    a = p.parse_args()
    if a.allow_unqualified_fixed and not a.rf_only:
        p.error("--allow-unqualified-fixed requires --rf-only")
    s = load_splits(a.splits)
    for paths in s.values():
        validate_truth(paths, a.max_accuracy, a.allow_unqualified_fixed)
    train = Windows(s["train"], paired=not a.rf_only, rf_only=a.rf_only)
    val = Windows(s["val"], rf_only=a.rf_only)
    reports = {}
    for label in ["pretrained_finetuned", "real_only"]:
        seed_all(a.seed)
        m = Localizer(rf_only=a.rf_only)
        if label == "pretrained_finetuned":
            m.load_state_dict(
                torch.load(a.pretrained, map_location="cpu", weights_only=False)[
                    "state_dict"
                ]
            )
        out = Path(a.out) / label
        run(
            m,
            train,
            val,
            a.epochs,
            a.lr,
            out,
            a.seed,
            freeze_epochs=min(2, a.epochs // 4)
            if label == "pretrained_finetuned"
            else 0,
            provenance=vars(a),
        )
        m.load_state_dict(
            torch.load(out / "best.pt", map_location="cpu", weights_only=False)[
                "state_dict"
            ]
        )
        reports[label] = validate(m, Windows(s["test"], rf_only=a.rf_only), out / "heldout")
    Path(a.out, "comparison.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
