#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/generate_curriculum.sh
python -m training.campaign train
python -m training.campaign evaluate
python -m training.export --checkpoint artifacts/v2/train/full/best.pt --out artifacts/v2/generated_model.h --report artifacts/v2/export.json
