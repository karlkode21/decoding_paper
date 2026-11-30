#!/bin/bash
# ============================================================
# Materialise the frozen dataset splits to data/journal/<name>/{train,test}.jsonl
# (+ meta.json with label counts and sha256). Deterministic (seed-0 stratified
# subsampling); every backbone and seed reads these exact files.
#
# Usage:   bash scripts/01_prepare_data.sh
# Env:     DATASETS="sr_en pubhealth esnli sr_en_imb"   FORCE=1 to rebuild
#          DMJ_SR_LOCAL=/path/to/leduckhai_Sentiment-Reasoning  (offline parquet copy)
# ============================================================
set -euo pipefail

_this="${BASH_SOURCE[0]}"
[[ ${_this} != /* ]] && _this="${PWD}/${_this}"
cd "$(dirname "${_this}")/.."
source scripts/env.sh
mkdir -p scripts/logs/journal

args=()
[[ -n "${DATASETS:-}" ]] && args+=(--datasets ${DATASETS})
[[ -n "${FORCE:-}" ]] && args+=(--force)
python -m dmj.data "${args[@]}" 2>&1 | tee "scripts/logs/journal/prepare_data_$(date +%Y%m%d_%H%M%S).log"
