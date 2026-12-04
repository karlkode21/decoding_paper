#!/bin/bash
# ============================================================
# Shared environment for all local CCSR runs.
# Target: single-node single-GPU NVIDIA Quadro RTX 8000 (Turing sm_75, 48 GB).
#   Turing has no bf16 and no FlashAttention-2: the journal harness (scripts/dmj)
#   runs fp16 + PyTorch SDPA, with an fp32 fallback chosen by 00_preflight.sh.
# Source from each launcher:  source scripts/env.sh
# ============================================================

# -- Project root (parent dir of this script) --
export CCSR_ROOT="${CCSR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# -- Conda / virtualenv activation --
# Edit ONE of these to match your local setup, or pre-activate before running.
if [[ -z "${CCSR_NO_VENV:-}" ]]; then
  if [[ -f "${CCSR_ROOT}/../.venv/ccsr/bin/activate" ]]; then
    source "${CCSR_ROOT}/../.venv/ccsr/bin/activate"
  elif [[ -f "${CCSR_ROOT}/.venv/bin/activate" ]]; then
    source "${CCSR_ROOT}/.venv/bin/activate"
  fi
  # conda activate ccsr
fi

# -- Require Python >= 3.10 when a venv/conda env is active (matches pyproject) --
if [[ -n "${VIRTUAL_ENV:-}" || -n "${CONDA_DEFAULT_ENV:-}" ]]; then
  if command -v python >/dev/null 2>&1 \
    && ! python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "ccsr: active Python is $(python -V 2>&1); this project needs >= 3.10." >&2
    echo "  Recreate the venv: bash ${CCSR_ROOT}/scripts/create_venv.sh" >&2
    echo "  Or set CCSR_PYTHON to a 3.10+ binary and run that script again." >&2
    return 1 2>/dev/null || exit 1
  fi
fi

# -- GPU pinning (single 48 GB device by default) --
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# -- Journal harness (scripts/dmj) is importable as `dmj` --
export PYTHONPATH="${CCSR_ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
# Tokenizer threads fight the dataloader workers otherwise.
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

# -- HuggingFace token (needed for gated models; Mistral-7B-Instruct is usually open) --
if [[ -z "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  for _hf_tok in "${CCSR_ROOT}/.hf_cache/token" "${HOME}/.cache/huggingface/token"; do
    if [[ -f "${_hf_tok}" ]]; then
      export HF_TOKEN="$(tr -d '[:space:]' <"${_hf_tok}")"
      break
    fi
  done
fi
if [[ -z "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  HF_TOKEN="$(
    (
      unset HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE XDG_CACHE_HOME
      export HOME="${HOME}"
      cd "${CCSR_ROOT}" || exit 1
      python -c "from huggingface_hub import get_token
from huggingface_hub.utils._auth import get_stored_tokens
t = get_token()
if not t:
    st = get_stored_tokens()
    if st:
        t = next(iter(st.values()))
print(t or '', end='')"
    ) 2>/dev/null || true
  )"
  [[ -n "${HF_TOKEN}" ]] && export HF_TOKEN
fi
if [[ -n "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
elif [[ -n "${HUGGING_FACE_HUB_TOKEN:-}" && -z "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN="$HUGGING_FACE_HUB_TOKEN"
fi

# -- HuggingFace cache (avoids re-downloading models) --
export HF_HOME="${HF_HOME:-$CCSR_ROOT/.hf_cache}"
export TRANSFORMERS_CACHE="$HF_HOME"

# -- Allocator + Triton cache tuning --
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER:-ccsr}/triton_cache}"
mkdir -p "${TRITON_CACHE_DIR}"

cd "$CCSR_ROOT"
mkdir -p scripts/logs
