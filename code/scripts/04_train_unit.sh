#!/bin/bash
# ============================================================
# Train one adapter (one matrix unit). Skips if already trained.
# Usage:   BACKBONE=llama31_8b DATASET=sr_en TEMPLATE=post SEED=42 bash scripts/04_train_unit.sh
# ============================================================
set -euo pipefail

_this="${BASH_SOURCE[0]}"
[[ ${_this} != /* ]] && _this="${PWD}/${_this}"
cd "$(dirname "${_this}")/.."
source scripts/env.sh
mkdir -p scripts/logs/journal

: "${BACKBONE:?mistral7b|llama31_8b|qwen25_7b|qwen25_14b}" "${DATASET:?sr_en|pubhealth|esnli|sr_en_imb}" "${SEED:?seed}"
TEMPLATE="${TEMPLATE:-post}"
python -m dmj.train --backbone "${BACKBONE}" --dataset "${DATASET}" --template "${TEMPLATE}" --seed "${SEED}" \
  2>&1 | tee "scripts/logs/journal/train_${BACKBONE}__${DATASET}__${TEMPLATE}_s${SEED}_$(date +%Y%m%d_%H%M%S).log"
