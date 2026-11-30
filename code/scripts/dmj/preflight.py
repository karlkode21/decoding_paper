"""Server preflight: GPU, packages, HF access, datasets, per-backbone fp16 health.

Writes ``<results_root>/../preflight.json``; its ``dtype_verdict`` feeds every
backbone whose matrix dtype is ``auto`` (fp16 if healthy, else fp32).

    PYTHONPATH=scripts python -m dmj.preflight                 # everything
    PYTHONPATH=scripts python -m dmj.preflight --skip_models   # no 15 GB downloads
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

import torch

from dmj.config import DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, enumerate_units, load_matrix

PKGS = ["torch", "transformers", "peft", "datasets", "huggingface_hub", "accelerate", "sklearn", "scipy",
        "rouge_score", "bert_score", "matplotlib", "pandas", "yaml", "sentencepiece"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--phases", nargs="+", type=int, default=None, help="backbones to check (default: all phases)")
    ap.add_argument("--skip_models", action="store_true")
    ap.add_argument("--skip_data", action="store_true")
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    rep: dict = {"ok": True, "problems": []}

    def problem(msg):
        rep["ok"] = False
        rep["problems"].append(msg)
        print(f"[preflight] PROBLEM: {msg}")

    # ---- GPU
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        free, total = torch.cuda.mem_get_info(0)
        rep["gpu"] = {"name": torch.cuda.get_device_name(0), "capability": f"sm_{cap[0]}{cap[1]}",
                      "total_gib": total / 2**30, "free_gib": free / 2**30,
                      "native_bf16": cap >= (8, 0), "flash_attn2_capable": cap >= (8, 0)}
        print(f"[preflight] GPU {rep['gpu']}")
        if cap < (8, 0):
            print("[preflight] Turing/Volta GPU: fp16 + SDPA (no bf16, no FlashAttention-2) - expected")
        if free / 2**30 < 40:
            problem(f"only {free/2**30:.1f} GiB free on GPU 0 - another job is running?")
    else:
        problem("CUDA not available")

    # ---- packages
    rep["versions"] = {}
    for p in PKGS:
        try:
            m = importlib.import_module(p)
            rep["versions"][p] = getattr(m, "__version__", "?")
        except ImportError:
            problem(f"missing python package: {p} (pip install -r scripts/requirements-journal.txt)")
    print(f"[preflight] versions {rep['versions']}")

    # ---- HF access per backbone
    units = enumerate_units(matrix, args.phases)
    backbones = sorted({u.backbone for u in units})
    try:
        from huggingface_hub import model_info
        for b in backbones:
            hf_id = matrix["backbones"][b]["hf_id"]
            try:
                model_info(hf_id, files_metadata=False)
                __import__("huggingface_hub").hf_hub_download(hf_id, "config.json")
                print(f"[preflight] HF access ok: {hf_id}")
            except Exception as e:  # gated repo without accepted licence, no token, offline ...
                problem(f"cannot access {hf_id}: {type(e).__name__}: {str(e)[:160]}")
    except ImportError:
        pass

    # ---- datasets
    if not args.skip_data:
        from dmj.data import prepare
        rep["datasets"] = {}
        for d in sorted({u.dataset for u in units}):
            try:
                meta = prepare(d, matrix, args.data_root)
                rep["datasets"][d] = {s: v["n"] for s, v in meta["splits"].items()}
                print(f"[preflight] dataset {d}: {rep['datasets'][d]} "
                      f"train labels {meta['splits']['train']['label_counts']}")
            except Exception as e:
                problem(f"dataset {d}: {type(e).__name__}: {e}")
        for name in (matrix["evaluation"]["nli_model"], matrix["evaluation"]["bertscore_model"]):
            try:
                from huggingface_hub import snapshot_download
                snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model", "*.txt", "*.spm"])
                print(f"[preflight] cached {name}")
            except Exception as e:
                problem(f"cannot cache {name}: {e}")

    # ---- fp16 health per backbone
    rep["dtype_verdict"] = {}
    if not args.skip_models and torch.cuda.is_available():
        from dmj.data import format_prompt, get_spec
        from dmj.modeling import fp16_health_check
        spec = get_spec("sr_en")
        prompts = [format_prompt(spec, "post", t) for t in (
            "I have been feeling much better since the new medication.",
            "The doctor said the scan results will be ready next week.",
            "My chest pain is getting worse and nobody is listening.",
            "Is it due to shortness of breath, or is there something else going on?")]
        for b in backbones:
            hf_id = matrix["backbones"][b]["hf_id"]
            try:
                r = fp16_health_check(hf_id, prompts, "float16")
                print(f"[preflight] fp16 health {b}: {r}")
                verdict = "float16" if r["healthy"] else "float32"
                if verdict == "float32":
                    print(f"[preflight] {b}: fp16 unhealthy -> fp32 fallback (about 4-8x slower on Turing)")
                rep["dtype_verdict"][b] = verdict
                rep.setdefault("fp16_health", {})[b] = r
            except Exception as e:
                problem(f"fp16 check {b}: {type(e).__name__}: {str(e)[:200]}")
            torch.cuda.empty_cache()

    out = Path(args.results_root).parent / "preflight.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev_v = prev.get("dtype_verdict", {})
    prev_v.update(rep["dtype_verdict"])
    rep["dtype_verdict"] = prev_v
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(f"[preflight] wrote {out}  ok={rep['ok']}")
    for p in rep["problems"]:
        print(f"  - {p}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
