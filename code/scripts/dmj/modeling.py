"""Model/tokenizer loading tuned for a Turing GPU (Quadro RTX 8000, sm_75).

Turing has fp16 tensor cores but no bf16 and no FlashAttention-2, so models
load in fp16 with PyTorch SDPA attention. ``fp16_health_check`` catches the
backbones whose activations overflow in fp16 (logits inf/NaN or degenerate
output); those fall back to fp32 via ``preflight.json``.
"""

from __future__ import annotations

import math
import os

import torch
import transformers
from packaging import version

_DTYPES = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}
_NEW_DTYPE_KWARG = version.parse(transformers.__version__) >= version.parse("4.56.0")


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("DMJ_ALLOW_MPS") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer(name_or_path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_base(hf_id: str, dtype: str = "float16"):
    from transformers import AutoModelForCausalLM

    kw = {"dtype" if _NEW_DTYPE_KWARG else "torch_dtype": _DTYPES[dtype]}
    try:
        model = AutoModelForCausalLM.from_pretrained(hf_id, attn_implementation="sdpa", **kw)
    except (ValueError, ImportError):
        model = AutoModelForCausalLM.from_pretrained(hf_id, **kw)
    return model


def load_for_inference(hf_id: str, adapter_path: str | None, dtype: str = "float16", merge: bool = True):
    tok = load_tokenizer(adapter_path or hf_id)
    model = load_base(hf_id, dtype)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        if merge:
            model = model.merge_and_unload()
    model.to(device()).eval()
    return model, tok


def eos_ids(model, tok) -> list[int]:
    ids: set[int] = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, int):
        ids.add(gc_eos)
    elif gc_eos:
        ids.update(int(i) for i in gc_eos)
    return sorted(ids)


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def fp16_health_check(hf_id: str, prompts: list[str], dtype: str = "float16", max_new_tokens: int = 24) -> dict:
    """Forward + short greedy decode; flags inf/NaN logits or degenerate output."""
    model, tok = load_for_inference(hf_id, None, dtype)
    dev = next(model.parameters()).device
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    logits = model(**enc).logits.float()
    finite = bool(torch.isfinite(logits).all().item())
    max_abs = float(logits[torch.isfinite(logits)].abs().max().item()) if finite else math.inf
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    # Degenerate = one character repeated (the classic fp16-overflow "!!!!!!" failure).
    degenerate = [len(set(t.strip())) <= 1 for t in texts]
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"dtype": dtype, "finite_logits": finite, "max_abs_logit": max_abs,
            "degenerate_fraction": sum(degenerate) / max(len(texts), 1),
            "healthy": finite and sum(degenerate) == 0, "samples": texts[:2]}
