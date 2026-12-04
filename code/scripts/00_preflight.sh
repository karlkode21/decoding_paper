#!/bin/bash
# ============================================================
# Server preflight for the journal matrix (run once, before phase 1).
# Checks GPU (expects Quadro RTX 8000 / sm_75), packages, HF access to every
# backbone (Llama-3.1 is gated: accept the licence + set HF_TOKEN), downloads
# and freezes the datasets, caches the NLI/BERTScore models, and runs an fp16
# health check per backbone -> outputs/journal/preflight.json (dtype verdict).
#
# Usage:   bash scripts/00_preflight.sh
# Env:     PHASES="1 2 3 4"  (backbones to check; default all phases)
#          SKIP_MODELS=1     (skip the ~15 GB/backbone fp16 check)
# ============================================================
set -euo pipefail

_this="${BASH_SOURCE[0]}"
[[ ${_this} != /* ]] && _this="${PWD}/${_this}"
cd "$(dirname "${_this}")/.."
source scripts/env.sh
mkdir -p scripts/logs/journal

args=()
[[ -n "${PHASES:-}" ]] && args+=(--phases ${PHASES})
[[ -n "${SKIP_MODELS:-}" ]] && args+=(--skip_models)
LOG="scripts/logs/journal/preflight_$(date +%Y%m%d_%H%M%S).log"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv 2>&1 | tee "${LOG}"
python -m dmj.preflight "${args[@]}" 2>&1 | tee -a "${LOG}"
