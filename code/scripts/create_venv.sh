#!/usr/bin/env bash
# Create ../.venv/ccsr (default) using Python >= 3.10. Run from repo root or anywhere.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$("${ROOT}/scripts/pick_python.sh")"
VENV_DIR="${CCSR_VENV_DIR:-${ROOT}/../.venv/ccsr}"
echo "Using: $(${PY} --version 2>&1)"
echo "Creating venv: ${VENV_DIR}"
"${PY}" -m venv "${VENV_DIR}"
# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
if [[ -f "${ROOT}/pyproject.toml" ]]; then
  pip install -e "${ROOT}[dev]"
fi
# Journal harness deps (scripts/dmj). CUDA wheels: torch from the default index
# ships CUDA 12 builds that support Turing (sm_75).
pip install -r "${ROOT}/scripts/requirements-journal.txt"
echo "Done. Activate with: source ${VENV_DIR}/bin/activate"
