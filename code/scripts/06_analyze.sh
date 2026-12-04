#!/bin/bash
# ============================================================
# Analyse whatever has finished: per-condition strict H1/H2/H3 verdicts,
# pooled random-effects across the backbone x dataset grid, entropy/imbalance
# moderators, template ablation, practitioner table, figures, REPORT.md.
# Safe to run while the matrix is still going.
#
# Usage:   bash scripts/06_analyze.sh
# Env:     RESULTS_ROOT=outputs/journal/decoding   OUT_DIR=outputs/journal/analysis
#          LEGACY_ROOT=outputs/decoding_bench/sft_rationale   (pilot parity check)
# ============================================================
set -euo pipefail

_this="${BASH_SOURCE[0]}"
[[ ${_this} != /* ]] && _this="${PWD}/${_this}"
cd "$(dirname "${_this}")/.."
source scripts/env.sh
mkdir -p scripts/logs/journal

RESULTS_ROOT="${RESULTS_ROOT:-outputs/journal/decoding}"
OUT_DIR="${OUT_DIR:-outputs/journal/analysis}"
args=(--results_root "${RESULTS_ROOT}" --out_dir "${OUT_DIR}")
if [[ -n "${LEGACY_ROOT:-}" ]]; then args+=(--legacy_root "${LEGACY_ROOT}");
elif [[ -d outputs/decoding_bench/sft_rationale ]]; then args+=(--legacy_root outputs/decoding_bench/sft_rationale); fi
python -m dmj.analyze "${args[@]}" 2>&1 | tee "scripts/logs/journal/analyze_$(date +%Y%m%d_%H%M%S).log"
