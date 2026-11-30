#!/bin/bash
# ============================================================
# End-to-end smoke test on the real GPU in ~15-25 min: trains a 10-step adapter
# on 64 examples and decodes 24 test items under all ten strategies, then runs
# the analysis. Writes to outputs/journal_smoke/ (never mixes with real runs).
#
# Usage:   bash scripts/02_smoke_test.sh
# Env:     BACKBONE=mistral7b  DATASET=sr_en  TEMPLATE=post
# ============================================================
set -euo pipefail

_this="${BASH_SOURCE[0]}"
[[ ${_this} != /* ]] && _this="${PWD}/${_this}"
cd "$(dirname "${_this}")/.."
source scripts/env.sh
mkdir -p scripts/logs/journal

BACKBONE="${BACKBONE:-mistral7b}"; DATASET="${DATASET:-sr_en}"; TEMPLATE="${TEMPLATE:-post}"
ROOT=outputs/journal_smoke
LOG="scripts/logs/journal/smoke_${BACKBONE}_${DATASET}_${TEMPLATE}_$(date +%Y%m%d_%H%M%S).log"
{
  python -m dmj.train  --backbone "${BACKBONE}" --dataset "${DATASET}" --template "${TEMPLATE}" --seed 42 \
      --adapters_root ${ROOT}/adapters --results_root ${ROOT}/decoding --limit_train 64 --max_steps 10
  python -m dmj.decode --backbone "${BACKBONE}" --dataset "${DATASET}" --template "${TEMPLATE}" --seed 42 \
      --adapters_root ${ROOT}/adapters --results_root ${ROOT}/decoding --limit_test 24
  python -m dmj.analyze --results_root ${ROOT}/decoding --out_dir ${ROOT}/analysis --n_boot 200
} 2>&1 | tee "${LOG}"
echo "=== smoke test OK: ${ROOT}/analysis/REPORT.md ==="
