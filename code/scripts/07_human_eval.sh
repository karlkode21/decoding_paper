#!/bin/bash
# ============================================================
# 200-item dual-annotator human faithfulness check (bounds the NLI proxy).
#   STEP=sample bash scripts/07_human_eval.sh   # after phases 1-4 finish
#     -> outputs/journal/human_eval/annotator_{A,B}.csv (blinded), key.csv, INSTRUCTIONS.txt
#   (two annotators fill supports_label / grounded independently)
#   STEP=score  bash scripts/07_human_eval.sh   # Cohen's kappa, proxy precision/recall
# ============================================================
set -euo pipefail

_this="${BASH_SOURCE[0]}"
[[ ${_this} != /* ]] && _this="${PWD}/${_this}"
cd "$(dirname "${_this}")/.."
source scripts/env.sh
mkdir -p scripts/logs/journal

STEP="${STEP:?Set STEP=sample|score}"
python -m dmj.human_eval "${STEP}" 2>&1 | tee "scripts/logs/journal/human_eval_${STEP}_$(date +%Y%m%d_%H%M%S).log"
