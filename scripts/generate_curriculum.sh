#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m simulator.generate --out artifacts/v2/data/clean --episodes 32 --frames 400 --seed 10000 --difficulty clean --workers 4
python -m simulator.generate --out artifacts/v2/data/ground --episodes 32 --frames 400 --seed 20000 --difficulty ground --workers 4
python -m simulator.generate --out artifacts/v2/data/moderate --episodes 96 --frames 400 --seed 30000 --difficulty moderate --workers 4
python -m simulator.generate --out artifacts/v2/data/full --episodes 384 --frames 400 --seed 40000 --difficulty full --workers 4
python -m training.campaign split
