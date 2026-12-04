#!/bin/bash
# ============================================================
# Decode one trained adapter under all (or selected) strategies.
# Usage:   BACKBONE=mistral7b DATASET=sr_en TEMPLATE=post SEED=42 bash scripts/05_decode_unit.sh
# Env:     STRATEGIES="greedy constrained_prior"   LIMIT=<n> (smoke)   SKIP_BERTSCORE=1
# ============================================================
set -euo pipefail

_this="${BASH_SOURCE[0]}"
[[ ${_this} != /* ]] && _this="${PWD}/${_this}"
cd "$(dirname "${_this}")/.."
source scripts/env.sh
mkdir -p scripts/logs/journal

: "${BACKBONE:?backbone}" "${DATASET:?dataset}" "${SEED:?seed}"
TEMPLATE="${TEMPLATE:-post}"
args=()
[[ -n "${STRATEGIES:-}" ]]     && args+=(--strategies ${STRATEGIES})
[[ -n "${LIMIT:-}" ]]          && args+=(--limit_test "${LIMIT}")
[[ -n "${SKIP_BERTSCORE:-}" ]] && args+=(--skip_bertscore)
python -m dmj.decode --backbone "${BACKBONE}" --dataset "${DATASET}" --template "${TEMPLATE}" --seed "${SEED}" \
  "${args[@]}" 2>&1 | tee "scripts/logs/journal/decode_${BACKBONE}__${DATASET}__${TEMPLATE}_s${SEED}_$(date +%Y%m%d_%H%M%S).log"
