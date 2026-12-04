"""Robustness of NLI label support to the label verbalization and to the choice of judge
(post hoc robustness checks).

Re-scores cached rationales (no decoding) with
  * the study judge (DeBERTa-v3-base-mnli-fever-anli) under the original verbalizations (V1,
    which must reproduce the cached ``faithful`` flags) and two alternative phrasings (V2, V3);
  * two other judges under V1: DeBERTa-v3-large-mnli-fever-anli-ling-wanli (larger, more
    training data) and roberta-large-mnli (different architecture and training data).
Support is "argmax NLI class == entailment", exactly as in the study.

Part 1 (model outputs): seed 42 of the nine label-first grid conditions, cells D1, D3, D4, D5c and D8;
reports support per cell and the headline within-condition contrasts (D5c-D4, D8-D1, D3-D1).
Part 2 (human study round 2): PPV / NPV per task on the 240 model items and the false-support
rate on the 60 label swaps, against the strict human consensus on Q1.

    PYTHONPATH=scripts python -m dmj.judge_robustness --root <per_example root> \
        --human_dir human_eval_v2 --out outputs/journal/analysis/judge_robustness.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import gc

import numpy as np
import torch

from .data import get_spec
from .metrics import NLIJudge

ALT = {
    "sr_en": {
        "V2": {"negative": "The speaker's attitude is negative.",
               "neutral": "The speaker's attitude is neutral.",
               "positive": "The speaker's attitude is positive."},
        "V3": {"negative": "The speaker is unhappy about something.",
               "neutral": "The speaker is neither happy nor unhappy.",
               "positive": "The speaker is happy about something."},
    },
    "pubhealth": {
        "V2": {"true": "The health claim is accurate.",
               "false": "The health claim is inaccurate.",
               "mixture": "The health claim is partially accurate.",
               "unproven": "There is not enough evidence to support or refute the health claim."},
        "V3": {"true": "The statement is correct.",
               "false": "The statement is wrong.",
               "mixture": "The statement mixes true and false information.",
               "unproven": "The statement has not been verified."},
    },
    "esnli": {
        "V2": {"entailment": "The second sentence is true given the first.",
               "neutral": "The second sentence might or might not be true given the first.",
               "contradiction": "The second sentence is false given the first."},
        "V3": {"entailment": "One statement implies the other.",
               "neutral": "The two statements are unrelated in truth.",
               "contradiction": "The two statements cannot both be true."},
    },
}
ALT["sr_en_imb"] = ALT["sr_en"]

JUDGES = {
    "base": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    "large": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    "roberta": "FacebookAI/roberta-large-mnli",
}
CELLS = {"D1": "greedy", "D3": "beam8", "D4": "nucleus", "D5c": "sc_n20", "D8": "constrained_prior"}
CONTRASTS = [("D5c", "D4"), ("D8", "D1"), ("D3", "D1")]


def hyps(task, variant):
    return get_spec("sr_en" if task == "sr_en_imb" else task).nli_hypotheses if variant == "V1" else ALT[task][variant]


def configs():
    yield "base", "V1"
    yield "base", "V2"
    yield "base", "V3"
    yield "large", "V1"
    yield "roberta", "V1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--human_dir", default="human_eval_v2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="outputs/journal/analysis/judge_robustness.json")
    a = ap.parse_args()

    conds = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.root, "*__post"))
                   if not ("14b" in p or "_imb" in p))          # the 3x3 label-first grid
    data = {}
    for c in conds:
        task = c.split("__")[1]
        data[c] = {"task": task}
        for k, s in CELLS.items():
            with open(os.path.join(a.root, c, s, f"seed_{a.seed}", "results.json")) as f:
                data[c][k] = json.load(f)["predictions"]

    key = list(csv.DictReader(open(os.path.join(a.human_dir, "key.csv"))))
    ann = {}
    for who in ("A", "B"):
        for r in csv.DictReader(open(os.path.join(a.human_dir, f"annotator_{who}.csv"))):
            ann.setdefault(r["item_id"], {})[who] = int(r["supports_label"])
    for r in key:
        r["human"] = int(ann[r["item_id"]]["A"] == 1 and ann[r["item_id"]]["B"] == 1)
        r["lab"] = r["label"].lower()

    out = {"judges": JUDGES, "alt_verbalizations": ALT, "seed": a.seed, "models": {}, "human": {}}
    if os.path.exists(a.out):                       # resume: keep configurations already scored
        prev = json.load(open(a.out))
        out["models"].update(prev.get("models", {}))
        out["human"].update(prev.get("human", {}))
    by_judge = defaultdict(list)
    for j, v in configs():
        by_judge[j].append(v)
    for j, variants in by_judge.items():
        variants = [v for v in variants if f"{j}/{v}" not in out["models"]]
        if not variants:
            continue
        judge = NLIJudge(JUDGES[j], device=a.device, batch_size=64 if j == "base" else 16)
        for v in variants:
            tag = f"{j}/{v}"
            res = {}
            for c, d in data.items():
                h = hyps(d["task"], v)
                sup = {}
                for k in CELLS:
                    preds = d[k]
                    flags, _ = judge.faithful([p["rationale"] or "" for p in preds], [p["label"] for p in preds], h)
                    sup[k] = np.array(flags, float)
                    if tag == "base/V1":
                        cached = np.array([bool(p["faithful"]) for p in preds], float)
                        res.setdefault("_repro_mismatch", {})[k] = float(np.mean(cached != sup[k]))
                res[c] = {"support": {k: float(x.mean()) for k, x in sup.items()},
                          "contrasts_pp": {f"{x}-{y}": float((sup[x].mean() - sup[y].mean()) * 100) for x, y in CONTRASTS}}
            out["models"][tag] = res
            # human items
            hum = {}
            for task in ("sr_en", "esnli", "pubhealth"):
                rows = [r for r in key if r["task"] == task]
                h = hyps(task, v)
                flags, _ = judge.faithful([r["rationale"] for r in rows], [r["lab"] for r in rows], h)
                mod = [(f, r["human"]) for f, r in zip(flags, rows) if r["kind"] == "model"]
                swp = [(f, r["human"]) for f, r in zip(flags, rows) if r["kind"] != "model"]
                pos = [hu for f, hu in mod if f]
                neg = [hu for f, hu in mod if not f]
                hum[task] = {"n_judge_yes": len(pos), "ppv": float(np.mean(pos)) if pos else None,
                             "n_judge_no": len(neg), "npv": float(1 - np.mean(neg)) if neg else None,
                             "swap_false_support": float(np.mean([f for f, _ in swp])) if swp else None,
                             "agree_with_study_judge": float(np.mean([f == (r["nli_faithful"] == "1") for f, r in zip(flags, rows)]))}
            out["human"][tag] = hum
            print(tag, json.dumps(hum), flush=True)
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump(out, open(a.out, "w"), indent=1)    # save after every configuration
            judge.cache.clear()
        del judge
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
