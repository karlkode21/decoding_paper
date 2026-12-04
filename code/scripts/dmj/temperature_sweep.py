"""Sensitivity of nucleus sampling and self-consistency to temperature and top-p under the
label-first template (post hoc; GPU).

Under the label-first template the label is the first decoded segment, so the distribution of a
sample's LABEL does not depend on anything generated after it. We therefore sample only the label
tokens (``max_new_tokens`` = longest label + 4), which gives exactly the label distribution of
full nucleus sampling at a small fraction of the cost. NLI label support is not computed (it
needs full rationales); this script answers the accuracy side of Proposition 2: how fast SC-N
approaches greedy, and whether it ever overtakes it, at other sampling settings.

For each unit and setting (T, top-p) it draws 20 nested samples per test item (pure nucleus,
top-k = 0, as in the study) and reports: D4 accuracy (first sample), SC-N accuracy for
N in {5, 10, 20} with the study's vote (ties to the label seen first), SC-N minus greedy
accuracy, agreement of the SC-20 vote with the greedy label, how often greedy's label is the
plurality / receives no vote, mean normalized vote entropy, and the invalid-label rate.

Setting (0.7, 0.9) repeats the study's setting with fresh draws; its D4 and SC-N accuracies should
match the cached ``nucleus`` / ``sc_n*`` cells within sampling noise, which validates the
label-only shortcut.

Samples are cached per unit and setting in ``_raw/seed_*/tsweep_T{T}_p{p}.jsonl`` (resumable).

    PYTHONPATH=scripts python -m dmj.temperature_sweep \
        --conditions mistral7b__sr_en__post llama31_8b__sr_en__post qwen25_7b__sr_en__post \
                     mistral7b__pubhealth__post llama31_8b__pubhealth__post qwen25_7b__pubhealth__post \
                     mistral7b__esnli__post llama31_8b__esnli__post qwen25_7b__esnli__post \
        --seeds 42 --out outputs/journal/analysis/temperature_sweep.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
import zlib
from collections import Counter

import numpy as np
import torch

from dmj.config import (DEFAULT_ADAPTERS_ROOT, DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, Unit, load_matrix,
                        parse_condition, resolve_dtype)
from dmj.data import _match_label, format_prompt, get_spec, load_split
from dmj.decode import Stage, _gen_config, _oom, generate
from dmj.train import encode_prompt

DEFAULT_SETTINGS = ["0.3:0.9", "0.5:0.9", "0.7:0.9", "1.0:0.9", "1.3:0.9", "0.7:0.8", "0.7:0.95", "0.7:1.0"]
NS = (1, 5, 10, 20)


def _vote(labels):
    c = Counter(l for l in labels if l is not None)
    return c.most_common(1)[0][0] if c else None      # ties -> first seen (decode._vote)


def _entropy(labels, n_labels):
    c = Counter(l for l in labels if l is not None)
    tot = sum(c.values())
    if not tot:
        return 1.0
    return -sum((v / tot) * math.log(v / tot) for v in c.values()) / math.log(n_labels)


def run_unit(unit: Unit, matrix: dict, settings: list[tuple[float, float]], args) -> dict:
    from dmj.modeling import eos_ids, load_for_inference

    spec, dec = get_spec(unit.dataset), matrix["decoding"]
    labels = list(spec.labels)
    test = load_split(unit.dataset, "test", args.data_root, matrix)
    gp = unit.result_path("greedy", args.results_root)
    g = json.load(open(gp))
    greedy_lab = [p["label"] for p in g["predictions"]]
    gold = [p["gold"] for p in g["predictions"]]
    assert len(gold) == len(test), f"{unit.label()}: {len(gold)} cached predictions vs {len(test)} test items"
    cached = {}
    for st in ("greedy", "nucleus", "sc_n5", "sc_n10", "sc_n20"):
        p = unit.result_path(st, args.results_root)
        if os.path.exists(p):
            cached[st] = json.load(open(p))["classification"]["accuracy"]
    raw = unit.raw_dir(args.results_root)
    n_max = dec["sc_max_n"]
    keys = list(range(len(test)))
    model = tok = None
    out = {"cached_accuracy": cached, "settings": {}}
    for T, p in settings:
        stage = Stage(raw, f"tsweep_T{T:g}_p{p:g}")
        todo = [k for k in keys if not stage.done(k)]
        if todo:
            if model is None:
                hf_id = matrix["backbones"][unit.backbone]["hf_id"]
                dtype = args.dtype or resolve_dtype(matrix, unit.backbone, args.results_root)
                model, tok = load_for_inference(hf_id, unit.adapter_dir(args.adapters_root), dtype)
                model.generation_config.pad_token_id = tok.pad_token_id
                eos = eos_ids(model, tok)
                lab_len = max(len(tok(spec.display[l], add_special_tokens=False)["input_ids"]) for l in labels)
                prompts = {k: encode_prompt(tok, format_prompt(spec, "post", test[k]["input"]),
                                            matrix["training"]["max_prompt_tokens"]) for k in keys}
            gcfg = _gen_config(tok, eos, lab_len + 4, "sample", {**dec, "temperature": T, "top_p": p, "top_k": 0})
            budget = int(os.environ.get("DMJ_ROWS_PER_BATCH", matrix["backbones"][unit.backbone]["gen_rows_per_batch"]))
            bs = max(1, budget // n_max)
            todo.sort(key=lambda k: -len(prompts[k]))
            pos, t0 = 0, time.time()
            while pos < len(todo):
                chunk = todo[pos: pos + bs]
                try:
                    torch.manual_seed(unit.seed * 1_000_003 + zlib.crc32(f"{T}:{p}:{chunk[0]}".encode()))
                    outs = generate(model, tok, [prompts[k] for k in chunk], gcfg, n_max, set(eos))
                except RuntimeError as e:
                    if not _oom(e) or bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                recs = [{"k": k, "labels": [_match_label(spec, tok.decode(r, skip_special_tokens=True).strip())[0]
                                            for r in rows]} for k, rows in zip(chunk, outs)]
                stage.add(recs)
                pos += len(chunk)
            print(f"  {unit.label()} T={T:g} p={p:g}: sampled {len(todo)} items in {(time.time()-t0)/60:.1f} min",
                  flush=True)
        L = [stage[k]["labels"] for k in keys]
        res = {}
        for N in NS:
            votes = [_vote(l[:N]) for l in L]
            res[f"acc_N{N}"] = float(np.mean([v == y for v, y in zip(votes, gold)]))
        g_acc = float(np.mean([a == y for a, y in zip(greedy_lab, gold)]))
        res["acc_greedy"] = g_acc
        for N in NS:
            res[f"sc_minus_greedy_pp_N{N}"] = 100 * (res[f"acc_N{N}"] - g_acc)
        v20 = [_vote(l) for l in L]
        res["agree_sc20_greedy"] = float(np.mean([v == gl for v, gl in zip(v20, greedy_lab)]))
        cnt = [Counter(x for x in l if x is not None) for l in L]
        res["greedy_is_plurality"] = float(np.mean([gl is not None and c.get(gl, 0) == max(c.values(), default=0) > 0
                                                    for c, gl in zip(cnt, greedy_lab)]))
        res["greedy_zero_votes"] = int(sum(gl is not None and c.get(gl, 0) == 0 for c, gl in zip(cnt, greedy_lab)))
        res["vote_entropy"] = float(np.mean([_entropy(l, len(labels)) for l in L]))
        res["invalid_rate"] = float(np.mean([x is None for l in L for x in l]))
        out["settings"][f"T{T:g}_p{p:g}"] = res
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--conditions", nargs="+", required=True, help="label-first (post) condition names")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="default: every seed of the condition")
    ap.add_argument("--settings", nargs="*", default=DEFAULT_SETTINGS, help="T:top_p pairs")
    ap.add_argument("--adapters_root", default=DEFAULT_ADAPTERS_ROOT)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--dtype", default=None, choices=["float16", "float32"])
    ap.add_argument("--out", default="outputs/journal/analysis/temperature_sweep.json")
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    settings = [tuple(float(x) for x in s.split(":")) for s in args.settings]
    report = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for cond in args.conditions:
        backbone, dataset, tmpl = parse_condition(cond)
        if tmpl != "post":
            print(f"skip {cond}: label-only sampling is exact only under the label-first template")
            continue
        seeds = args.seeds or sorted(int(s[5:]) for s in os.listdir(os.path.join(args.results_root, cond, "greedy")))
        for seed in seeds:
            key = f"{cond}/seed_{seed}"
            prev = report.get(key, {}).get("settings", {})
            if all(f"T{T:g}_p{p:g}" in prev for T, p in settings):
                continue
            r = run_unit(Unit(backbone, dataset, tmpl, seed), matrix, settings, args)
            report[key] = r
            for name, s in r["settings"].items():
                print(f"{key} {name:10s} D4 {100*s['acc_N1']:.2f}  SC-20 {100*s['acc_N20']:.2f}  "
                      f"greedy {100*s['acc_greedy']:.2f}  SC20-greedy {s['sc_minus_greedy_pp_N20']:+.2f} pp  "
                      f"agree {s['agree_sc20_greedy']:.3f}  zero-votes {s['greedy_zero_votes']}", flush=True)
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            json.dump(report, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
