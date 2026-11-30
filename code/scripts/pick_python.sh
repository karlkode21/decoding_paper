#!/usr/bin/env bash
# Print path to a Python >= 3.10 for CCSR (stdout). Errors to stderr and exit 1 if none.
set -euo pipefail
if [[ -n "${CCSR_PYTHON:-}" ]]; then
  if [[ ! -x "${CCSR_PYTHON}" ]]; then
    echo "CCSR_PYTHON is set but not executable: ${CCSR_PYTHON}" >&2
    exit 1
  fi
  "${CCSR_PYTHON}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null || {
    echo "CCSR_PYTHON must be >= 3.10: ${CCSR_PYTHON}" >&2
    exit 1
  }
  echo "${CCSR_PYTHON}"
  exit 0
fi
for cand in /opt/anaconda/bin/python3 /usr/bin/python3.13 /usr/bin/python3.12 /usr/bin/python3.11 /usr/bin/python3.10; do
  if [[ -x "${cand}" ]] && "${cand}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "${cand}"
    exit 0
  fi
done
echo "ccsr: no Python >= 3.10 found. Install python3.11+ (e.g. dnf install python3.11), use Anaconda, or set CCSR_PYTHON to a 3.10+ interpreter." >&2
exit 1
