#!/bin/bash
# ============================================================
# Run the journal experiment matrix sequentially on the local GPU.
# For each unit (backbone x dataset x template x seed), in phase order:
# train the LoRA adapter if missing, then decode all ten strategies whose
# results.json is missing. Fully resumable - just re-run after a crash.
# Long-running: launch inside tmux/screen or with nohup.
#
# Usage:
#   PLAN=1 bash scripts/03_run_matrix.sh          # show matrix + GPU-hour estimate
#   bash scripts/03_run_matrix.sh                 # all P0 phases (1-4)
#   PHASES="5" bash scripts/03_run_matrix.sh      # P1 factorial completion
#   PHASES="6" bash scripts/03_run_matrix.sh      # P2 optional stress tests
#
# Env:     PHASES  BACKBONES  DATASETS  TEMPLATES  SEEDS   (space-separated filters)
#          PLAN=1  DRY_RUN=1  TRAIN_ONLY=1  DECODE_ONLY=1  STOP_ON_ERROR=1
#          DMJ_ROWS_PER_BATCH=<n>  override decode batch rows (OOM backoff is automatic)
# ============================================================
set -euo pipefail

_this="${BASH_SOURCE[0]}"
[[ ${_this} != /* ]] && _this="${PWD}/${_this}"
cd "$(dirname "${_this}")/.."
source scripts/env.sh
mkdir -p scripts/logs/journal

args=()
[[ -n "${PHASES:-}" ]]    && args+=(--phases ${PHASES})
[[ -n "${BACKBONES:-}" ]] && args+=(--backbones ${BACKBONES})
[[ -n "${DATASETS:-}" ]]  && args+=(--datasets ${DATASETS})
[[ -n "${TEMPLATES:-}" ]] && args+=(--templates ${TEMPLATES})
[[ -n "${SEEDS:-}" ]]     && args+=(--seeds ${SEEDS})
[[ -n "${PLAN:-}" ]]          && args+=(--plan)
[[ -n "${DRY_RUN:-}" ]]       && args+=(--dry_run)
[[ -n "${TRAIN_ONLY:-}" ]]    && args+=(--train_only)
[[ -n "${DECODE_ONLY:-}" ]]   && args+=(--decode_only)
[[ -n "${STOP_ON_ERROR:-}" ]] && args+=(--stop_on_error)

LOG="scripts/logs/journal/matrix_$(date +%Y%m%d_%H%M%S).log"
echo "=== Journal matrix  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)  log: ${LOG} ==="
python -m dmj.run_matrix "${args[@]}" 2>&1 | tee "${LOG}"
