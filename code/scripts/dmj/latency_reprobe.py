"""Batch-1 latency re-probe with warm-up and interleaved cell order.

The original probe in ``decode.py`` timed the cells one after another, greedy first and
straight after model load, on 32 items. An internal check found that the label-slot cells came
out *below* greedy, which is impossible for a procedure that scores the label slot and
then decodes a rationale. This script re-times every cell on the same adapter with

  * ``--warmup`` untimed items for every cell before any timing starts,
  * round-robin order (for each item, every cell in a per-item shuffled order), and
  * ``--n_items`` items (default 64), reporting p50 / p95 / mean per cell.

Each cell is timed as it would be deployed (same as the original probe): greedy and
beam are one ``generate``; SC-N is one ``generate`` with N return sequences; the
label-slot cells (post-thinking) are label scoring + a greedy continuation from the
chosen label; under pre-thinking they are a greedy decode + label scoring.

Usage (repo root, inside the venv):
    python -m dmj.latency_reprobe --backbone mistral7b --dataset sr_en --template post --seed 42
Writes <results_root>/<condition>/_raw/seed_<s>/latency_reprobe.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from dmj.config import (DEFAULT_ADAPTERS_ROOT, DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, Unit, load_matrix,
                        resolve_dtype)
from dmj.data import (PRE_MARKER, format_prompt, get_spec, label_continuation_prefix, load_split, log_prior,
                      parse_output)
from dmj.decode import ALL_STRATEGIES, BEAMS, LP_STRATEGIES, SC_N, _gen_config, generate, score_labels
from dmj.modeling import eos_ids, load_for_inference
from dmj.train import encode_prompt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--template", default="post", choices=["post", "pre"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n_items", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--strategies", nargs="+", default=None, choices=ALL_STRATEGIES)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--adapters_root", default=DEFAULT_ADAPTERS_ROOT)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--dtype", default=None, choices=["float16", "float32"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    matrix = load_matrix(args.matrix)
    dec = matrix["decoding"]
    unit = Unit(args.backbone, args.dataset, args.template, args.seed)
    spec = get_spec(unit.dataset)
    tmpl = unit.template
    strategies = args.strategies or dec["strategies"]
    train = load_split(unit.dataset, "train", args.data_root, matrix)
    test = load_split(unit.dataset, "test", args.data_root, matrix)
    prior = log_prior(spec, train)
    prior_safe = {l: max(v, math.log(1e-6)) for l, v in prior.items()}
    hf_id = matrix["backbones"][unit.backbone]["hf_id"]
    dtype = args.dtype or resolve_dtype(matrix, unit.backbone, args.results_root)
    if not torch.cuda.is_available():
        dtype = "float32"
    model, tok = load_for_inference(hf_id, unit.adapter_dir(args.adapters_root), dtype)
    model.generation_config.pad_token_id = tok.pad_token_id
    eos = eos_ids(model, tok)
    eos_set = set(eos)
    max_new = dec["max_new_tokens"]
    items = list(range(min(args.n_items + args.warmup, len(test))))
    prompts = {i: encode_prompt(tok, format_prompt(spec, tmpl, test[i]["input"]),
                                matrix["training"]["max_prompt_tokens"]) for i in items}
    lab_ids = {l: tok(spec.display[l], add_special_tokens=False)["input_ids"] for l in spec.labels}
    g_greedy = _gen_config(tok, eos, max_new, "greedy", dec)
    g_sample = _gen_config(tok, eos, max_new, "sample", dec)
    g_cont = _gen_config(tok, eos, max(1, max_new - max(map(len, lab_ids.values()))), "greedy", dec)

    def label_ctx(k: int, greedy_text: str | None) -> list[list[int]]:
        rat = None
        if tmpl == "pre" and greedy_text is not None:
            _, rat = parse_output(spec, tmpl, greedy_text)
            if PRE_MARKER.strip() not in greedy_text:
                rat = greedy_text.strip()
        pre = label_continuation_prefix(tmpl, rat)
        return [tok(pre + spec.display[l], add_special_tokens=False)["input_ids"] for l in spec.labels]

    def run_once(st: str, k: int) -> None:
        if st in BEAMS:
            generate(model, tok, [prompts[k]], _gen_config(tok, eos, max_new, "beam", dec, BEAMS[st]), 1, eos_set)
        elif st in SC_N:
            generate(model, tok, [prompts[k]], g_sample, SC_N[st], eos_set)
        elif st == "greedy":
            generate(model, tok, [prompts[k]], g_greedy, 1, eos_set)
        elif tmpl == "pre":                                   # label-slot cells under pre-thinking
            out = generate(model, tok, [prompts[k]], g_greedy, 1, eos_set)[0][0]
            score_labels(model, tok, prompts[k], label_ctx(k, tok.decode(out, skip_special_tokens=True)))
        else:                                                 # label-slot cells under post-thinking
            seq, _ = score_labels(model, tok, prompts[k], label_ctx(k, None))
            s = dict(zip(spec.labels, seq))
            if st == "constrained":
                lab = max(spec.labels, key=lambda l: s[l])
            else:
                lab = max(spec.labels, key=lambda l: s[l] - dec["prior_beta"] * prior_safe[l])
            generate(model, tok, [prompts[k] + lab_ids[lab]], g_cont, 1, eos_set)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    rng = random.Random(args.seed)
    times: dict[str, list[float]] = {st: [] for st in strategies}
    with torch.no_grad():
        for k in items[: args.warmup]:                       # untimed warm-up, every cell
            for st in strategies:
                run_once(st, k)
        for k in items[args.warmup:]:
            order = strategies[:]
            rng.shuffle(order)
            for st in order:
                sync(); t0 = time.perf_counter(); run_once(st, k); sync()
                times[st].append(time.perf_counter() - t0)

    report = {"unit": unit.__dict__, "dtype": dtype, "n_items": len(items) - args.warmup, "warmup": args.warmup,
              "order": "round-robin, per-item shuffle", "cells": {}}
    print(f"\n{'cell':18s} {'p50 s':>8s} {'p95 s':>8s} {'mean s':>8s}   rel. to greedy (p50)")
    g50 = float(np.percentile(times["greedy"], 50)) if "greedy" in times else float("nan")
    for st in strategies:
        a = np.array(times[st])
        p50, p95, mean = map(float, (np.percentile(a, 50), np.percentile(a, 95), a.mean()))
        report["cells"][st] = {"p50": p50, "p95": p95, "mean": mean, "times": times[st]}
        print(f"{st:18s} {p50:8.3f} {p95:8.3f} {mean:8.3f}   {p50 / g50:5.2f}x")
    out = args.out or os.path.join(unit.raw_dir(args.results_root), "latency_reprobe.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
