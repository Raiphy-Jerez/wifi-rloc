#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2
out=${1:-artifacts/smoke}
python -m simulator.generate --out "$out/data" --episodes 6 --frames 48 --seed 44
python -m training.dataset "$out/data" --out "$out/splits.json"
python -m training.pretrain --splits "$out/splits.json" --out "$out/train" --rf-only --epochs 2 --stride 8
python -m training.validate --splits "$out/splits.json" --checkpoint "$out/train/best.pt" --out "$out/validation"
python -m training.export --checkpoint "$out/train/best.pt" --out "$out/generated_model.h" --report "$out/export.json"
