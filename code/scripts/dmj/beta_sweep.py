"""Validation-selected prior-correction strength beta for D8 (post hoc).

The pre-specified D8 uses beta = 1 (Section 4: score s(y) - beta * log p_train(y)). Here, for
every post-thinking unit, we

  1. score every label at the label slot on the unit's VALIDATION split (the fixed 5% split
     that train.py held out with random.Random(0); never the test set) - GPU, one forward
     pass per item;
  2. sweep beta over a grid and pick, per unit, the beta that maximises validation macro-F1
     (primary) and, as a second rule, validation balanced accuracy subject to losing at most
     1 pp of validation accuracy relative to beta = 0;
  3. apply the selected beta to the cached TEST label scores (``_raw/label_scores.jsonl``) and
     report test accuracy, macro-F1, MinF1 and their change vs greedy (D1) and vs beta = 1;
  4. for NLI label support at the selected beta, reuse greedy's rationale where its label is
     unchanged, reuse cached forced continuations (``_raw/forced.jsonl``) where available, and
     greedily decode the missing forced-label continuations (GPU), then score with the judge.

The full test curve over the beta grid (label metrics only) is also written, so the paper can
show how accuracy and minority F1 move with beta.

    PYTHONPATH=scripts python -m dmj.beta_sweep --conditions mistral7b__pubhealth__post ... \
        --out outputs/journal/analysis/beta_sweep.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random

import numpy as np
import torch

from dmj.config import DEFAULT_ADAPTERS_ROOT, DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, Unit, load_matrix, \
    parse_condition, resolve_dtype, training_config
from dmj.data import format_prompt, get_spec, load_split, log_prior, majority_label, parse_output
from dmj.decode import Stage, _gen_config, generate, score_labels
from dmj.metrics import NLIJudge, classification_metrics
from dmj.train import encode_prompt

GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5]


def _val_rows(train_rows: list[dict], frac: float) -> list[dict]:
    order = list(range(len(train_rows)))
    random.Random(0).shuffle(order)                     # identical to train.py
    n_val = max(1, int(round(frac * len(train_rows))))
    return [train_rows[i] for i in order[:n_val]]


def _decide(scores: list[dict], labels: list[str], prior: dict, beta: float) -> list[str]:
    return [max(labels, key=lambda l: s[l] - beta * prior[l]) for s in scores]


def _label_metrics(pred, gold, labels, minority):
    c = classification_metrics(pred, gold, labels, minority)
    rec = []
    for l in labels:
        rows = [p == g for p, g in zip(pred, gold) if g == l]
        rec.append(np.mean(rows) if rows else np.nan)
    return {"accuracy": c["accuracy"], "macro_f1": c["macro_f1"], "minority_f1_sum": c["minority_f1_sum"],
            "balanced_accuracy": float(np.nanmean(rec))}


def _select(curve: dict[float, dict]) -> dict[str, float]:
    b_f1 = max(curve, key=lambda b: (curve[b]["macro_f1"], -b))
    base = curve[0.0]["accuracy"]
    ok = [b for b in curve if curve[b]["accuracy"] >= base - 0.01]
    b_ba = max(ok, key=lambda b: (curve[b]["balanced_accuracy"], -b))
    return {"macro_f1": b_f1, "balanced_acc_1pp": b_ba}


def run_unit(unit: Unit, matrix: dict, args, nli: NLIJudge) -> dict:
    from dmj.modeling import eos_ids, load_for_inference

    spec, dec = get_spec(unit.dataset), matrix["decoding"]
    labels = list(spec.labels)
    train = load_split(unit.dataset, "train", args.data_root, matrix)
    test = load_split(unit.dataset, "test", args.data_root, matrix)
    val = _val_rows(train, training_config(matrix, unit.backbone)["val_fraction"])
    prior = {l: max(v, math.log(1e-6)) for l, v in log_prior(spec, train).items()}
    maj = majority_label(log_prior(spec, train))
    minority = [l for l in labels if l != maj]
    raw_dir = unit.raw_dir(args.results_root)
    val_scores = Stage(raw_dir, "beta_sweep_val_scores")
    test_scores = Stage(raw_dir, "label_scores")
    greedy = Stage(raw_dir, "greedy")
    forced = Stage(raw_dir, "forced")
    keys = list(range(len(test)))

    hf_id = matrix["backbones"][unit.backbone]["hf_id"]
    dtype = args.dtype or resolve_dtype(matrix, unit.backbone, args.results_root)
    model = tok = None

    def ensure_model():
        nonlocal model, tok
        if model is None:
            model, tok = load_for_inference(hf_id, unit.adapter_dir(args.adapters_root), dtype)
            model.generation_config.pad_token_id = tok.pad_token_id
        return model, tok

    # 1. validation label scores (post-thinking: the slot is the first decoded position)
    todo = [i for i in range(len(val)) if not val_scores.done(i)]
    if todo:
        m, t = ensure_model()
        lab_ids = {l: t(spec.display[l], add_special_tokens=False)["input_ids"] for l in labels}
        recs = []
        for i in todo:
            ctx = encode_prompt(t, format_prompt(spec, "post", val[i]["input"]),
                                matrix["training"]["max_prompt_tokens"])
            with torch.no_grad():
                seq, _ = score_labels(m, t, ctx, [lab_ids[l] for l in labels])
            recs.append({"k": i, "seq": dict(zip(labels, seq))})
            if len(recs) == 64:
                val_scores.add(recs); recs = []
        if recs:
            val_scores.add(recs)
    vs = [val_scores[i]["seq"] for i in range(len(val))]
    vg = [r["label"] for r in val]
    val_curve = {b: _label_metrics(_decide(vs, labels, prior, b), vg, labels, minority) for b in GRID}
    chosen = _select(val_curve)

    # 2. test curve (label metrics only, cached scores)
    ts = [test_scores[k]["seq"] for k in keys]
    tg = [r["label"] for r in test]
    test_curve = {b: _label_metrics(_decide(ts, labels, prior, b), tg, labels, minority) for b in GRID}

    # 3. NLI label support at each selected beta (and beta = 1 as a check against D8)
    support = {}
    for rule, b in list(chosen.items()) + [("beta_1", 1.0)]:
        labs = _decide(ts, labels, prior, b)
        rats = []
        missing = {}
        for k, lab in zip(keys, labs):
            g_lab, g_rat = parse_output(spec, "post", greedy[k]["text"])
            if g_lab == lab:
                rats.append(g_rat)
            elif forced.done(f"{k}:{lab}"):
                rats.append(parse_output(spec, "post", forced[f"{k}:{lab}"]["text"])[1])
            else:
                rats.append(None); missing[k] = lab
        if missing:
            m, t = ensure_model()
            lab_ids = {l: t(spec.display[l], add_special_tokens=False)["input_ids"] for l in labels}
            eos = eos_ids(m, t)
            gcfg = _gen_config(t, eos, max(1, dec["max_new_tokens"] - max(map(len, lab_ids.values()))),
                               "greedy", dec)
            items = list(missing.items())
            for s in range(0, len(items), 32):
                chunk = items[s: s + 32]
                prompts = [encode_prompt(t, format_prompt(spec, "post", test[k]["input"]),
                                         matrix["training"]["max_prompt_tokens"]) + lab_ids[l] for k, l in chunk]
                outs = generate(m, t, prompts, gcfg, 1, set(eos))
                new = []
                for (k, l), rows in zip(chunk, outs):
                    text = t.decode(lab_ids[l] + rows[0], skip_special_tokens=True)
                    new.append({"k": f"{k}:{l}", "text": text, "n_out": len(lab_ids[l]) + len(rows[0])})
                    rats[k] = parse_output(spec, "post", text)[1]
                forced.add(new)
        flags, _ = nli.faithful([r or "" for r in rats], labs, spec.nli_hypotheses)
        support[rule] = {"beta": b, "support": float(np.mean(flags)), **test_curve.get(b, _label_metrics(
            labs, tg, labels, minority))}

    # greedy (D1) reference from the cached results
    with open(unit.result_path("greedy", args.results_root)) as f:
        g = json.load(f)
    d1 = {"accuracy": g["classification"]["accuracy"], "macro_f1": g["classification"]["macro_f1"],
          "minority_f1_sum": g["classification"]["minority_f1_sum"], "support": g["faithfulness"]}
    if model is not None:
        del model
        torch.cuda.empty_cache()
    return {"n_val": len(val), "val_curve": {str(b): v for b, v in val_curve.items()},
            "test_curve": {str(b): v for b, v in test_curve.items()}, "selected": support, "greedy": d1}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--conditions", nargs="+", required=True, help="post-thinking condition names")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--adapters_root", default=DEFAULT_ADAPTERS_ROOT)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--dtype", default=None, choices=["float16", "float32"])
    ap.add_argument("--out", default="outputs/journal/analysis/beta_sweep.json")
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    nli = NLIJudge(matrix["evaluation"]["nli_model"])
    report = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for cond in args.conditions:
        backbone, dataset, tmpl = parse_condition(cond)
        if tmpl != "post":
            print(f"skip {cond}: the sweep is defined for post-thinking only")
            continue
        seed_dirs = sorted(os.listdir(os.path.join(args.results_root, cond, "greedy")))
        seeds = args.seeds or [int(s.replace("seed_", "")) for s in seed_dirs]
        for seed in seeds:
            key = f"{cond}/seed_{seed}"
            if key in report:
                continue
            r = run_unit(Unit(backbone, dataset, tmpl, seed), matrix, args, nli)
            report[key] = r
            sel = r["selected"]["macro_f1"]
            print(f"{key}: beta*={sel['beta']} acc={sel['accuracy']:.4f} mF1={sel['macro_f1']:.4f} "
                  f"minF1={sel['minority_f1_sum']:.4f} supp={sel['support']:.4f} | D1 acc={r['greedy']['accuracy']:.4f}")
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(report, f, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
