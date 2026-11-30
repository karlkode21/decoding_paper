"""Second, balanced human study of the NLI label-support proxy (post hoc).

The first study (dmj.human_eval; 200 items, seed 42 only) found 92.5% of items supportive,
so kappa is mechanically near zero and it cannot tell a good proxy from a bad one. This
sampler draws a TASK-BALANCED set from ALL seeds and cells, with known negatives:

  per task (sr_en, pubhealth, esnli), default 100 items:
    40 NLI-positive model outputs
    40 NLI-negative model outputs
    20 HARD NEGATIVES: a model rationale shown with a DIFFERENT label than the one it was
       generated with (label swap), chosen so the swap label is not the gold label either.
       These are known 'does not support' items unless the rationale genuinely argues for
       both labels; they make specificity estimable and act as attention checks. The NLI
       judge is also run on (rationale, swapped label), so the proxy's false-support rate
       on swaps is measured on exactly the items humans see.

  plus a small PRACTICE sheet (default 15 items, disjoint from the main set, with an answer
  key) for calibrating annotators before they start.

Model outputs are stratified over condition x cell x seed (round-robin), post- and
pre-thinking conditions alike; sheets are blinded and shuffled per annotator.

    PYTHONPATH=scripts python -m dmj.human_eval_v2 sample --out_dir outputs/journal/human_eval_v2
    # ... two annotators fill annotator_A.csv / annotator_B.csv ...
    PYTHONPATH=scripts python -m dmj.human_eval_v2 score  --out_dir outputs/journal/human_eval_v2

Scoring (Q1 = supports_label; strict consensus = both annotators say 1), per task and overall:
  * inter-annotator kappa and raw agreement on Q1 (and Q2);
  * on model items: precision (PPV) = P(consensus yes | NLI yes) and NPV = P(consensus no |
    NLI no), both unbiased under the 40/40 design; recall, specificity and the human support
    rate re-weighted to the task's true NLI-positive share (pool_stats.json); kappa on the
    balanced sample (stated as such);
  * on label-swap items: human rejection rate (per annotator and consensus) and the NLI
    judge's false-support rate on the same swaps.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
from collections import defaultdict

from dmj.config import DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, load_matrix, parse_condition
from dmj.data import get_spec, load_split
from dmj.human_eval import QUESTION, _kappa, _wilson

SHEET_COLS = ["item_id", "input", "label", "rationale", "supports_label", "grounded", "note"]


# ----------------------------------------------------------------------------- sampling
def _pools(args, matrix, used):
    pools = defaultdict(lambda: defaultdict(lambda: {True: [], False: []}))   # task -> stratum -> flag
    tests = {}
    for path in sorted(glob.glob(os.path.join(args.results_root, "*", "*", "seed_*", "results.json"))):
        parts = path.split(os.sep)
        cond, strat, sd = parts[-4], parts[-3], parts[-2]
        if "__" not in cond:
            continue
        _, ds, _ = parse_condition(cond)
        task = "sr_en" if ds.startswith("sr_en") else ds
        with open(path) as f:
            r = json.load(f)
        if ds not in tests:
            tests[ds] = {t["id"]: t for t in load_split(ds, "test", args.data_root, matrix)}
        spec = get_spec(ds)
        for p in r["predictions"]:
            if p["label"] is None or not p["rationale"] or (cond, p["id"]) in used:
                continue
            pools[task][(cond, strat, sd)][bool(p["faithful"])].append({
                "task": task, "condition": cond, "strategy": strat, "seed": sd, "id": p["id"],
                "input": tests[ds][p["id"]]["input"], "gen_label": p["label"], "gold": p["gold"],
                "label": spec.display[p["label"]], "rationale": p["rationale"],
                "nli_faithful": int(p["faithful"]), "kind": "model", "pool_size": None, "_ds": ds})
    return pools


def _draw(task_pools, strata, flag, want, rng, taken):
    got, i = [], 0
    while len(got) < want and i < 50 * max(want, 1):
        st = strata[i % len(strata)]; i += 1
        pool = task_pools[st][flag]
        if not pool:
            continue
        it = rng.choice(pool)
        key = (it["condition"], it["id"])
        if key in taken:
            continue
        taken.add(key); it = dict(it); it["pool_size"] = len(pool); got.append(it)
    return got


def _swaps(task_pools, strata, want, rng, taken, nli):
    donors = [x for st in strata for x in task_pools[st][True] if (x["condition"], x["id"]) not in taken]
    rng.shuffle(donors)
    hard = []
    for d in donors:
        spec = get_spec(d["_ds"])
        alts = [l for l in spec.labels if l not in (d["gen_label"], d["gold"])]
        if not alts:
            continue
        sw = rng.choice(alts)
        h = dict(d)
        h.update(label=spec.display[sw], kind="label_swap", gen_label=sw, pool_size="")
        if nli is not None:
            flags, _ = nli.faithful([d["rationale"]], [sw], spec.nli_hypotheses)
            h["nli_faithful"] = int(flags[0])
        else:
            h["nli_faithful"] = ""
        taken.add((d["condition"], d["id"]))
        hard.append(h)
        if len(hard) == want:
            break
    return hard


def _write_sheet(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SHEET_COLS)
        for it in rows:
            w.writerow([it["item_id"], it["input"], it["label"], it["rationale"], "", "", ""])


def sample(args) -> int:
    matrix = load_matrix(args.matrix)
    rng = random.Random(args.seed)
    used = set()
    if os.path.exists(args.exclude_ids_from):
        with open(args.exclude_ids_from) as f:
            used = {(r["condition"], r["id"]) for r in csv.DictReader(f)}
    print(f"[human_eval_v2] excluding {len(used)} items of the first study")
    nli = None
    if not args.no_nli:
        from dmj.metrics import NLIJudge
        nli = NLIJudge(matrix["evaluation"]["nli_model"])
    pools = _pools(args, matrix, used)
    n_pos = n_neg = int(0.4 * args.per_task)
    n_hard = args.per_task - n_pos - n_neg
    items, practice, stats = [], [], {}
    for task in sorted(pools):
        strata = sorted(pools[task])
        rng.shuffle(strata)
        n_t = sum(len(pools[task][s][True]) for s in strata)
        n_f = sum(len(pools[task][s][False]) for s in strata)
        stats[task] = {"nli_positive": n_t, "nli_negative": n_f, "nli_positive_share": n_t / max(n_t + n_f, 1),
                       "strata": len(strata)}
        taken = set()
        got = _draw(pools[task], strata, True, n_pos, rng, taken) + _draw(pools[task], strata, False, n_neg, rng, taken)
        got += _swaps(pools[task], strata, n_hard, rng, taken, nli)
        items += got
        # practice items: disjoint from the main set (taken is shared), roughly 2 pos / 2 neg / 1 swap per task
        k = max(1, args.n_practice // 3)
        practice += (_draw(pools[task], strata, True, round(0.4 * k), rng, taken)
                     + _draw(pools[task], strata, False, round(0.4 * k), rng, taken)
                     + _swaps(pools[task], strata, k - 2 * round(0.4 * k), rng, taken, nli))
    rng.shuffle(items)
    rng.shuffle(practice)
    for i, it in enumerate(items):
        it["item_id"] = f"V{i:04d}"
        it.pop("_ds", None)
    for i, it in enumerate(practice):
        it["item_id"] = f"P{i:03d}"
        it.pop("_ds", None)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "key.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader(); w.writerows(items)
    with open(os.path.join(args.out_dir, "pool_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    for who in ("A", "B"):
        order = items[:]
        random.Random(f"{args.seed}-{who}").shuffle(order)
        _write_sheet(os.path.join(args.out_dir, f"annotator_{who}.csv"), order)
    _write_sheet(os.path.join(args.out_dir, "practice.csv"), practice)
    with open(os.path.join(args.out_dir, "practice_key.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "task", "kind", "label", "gold_label_of_input", "expected_supports_label", "comment"])
        for it in practice:
            exp = "0" if it["kind"] == "label_swap" else ""
            com = ("label was swapped: rationale was written for a different label"
                   if it["kind"] == "label_swap" else "model output: discuss; no fixed answer")
            ds = {"sr_en": "sr_en", "pubhealth": "pubhealth", "esnli": "esnli"}.get(it["task"], it["task"])
            gold = get_spec(ds).display.get(it["gold"], it["gold"])
            w.writerow([it["item_id"], it["task"], it["kind"], it["label"], gold, exp, com])
    with open(os.path.join(args.out_dir, "INSTRUCTIONS.txt"), "w") as f:
        f.write("Annotate independently; do not discuss items until both sheets are complete.\n"
                f"{QUESTION}\nSome shown labels were deliberately changed; judge only whether the rationale "
                "supports the label as shown.\nLeave 'note' for anything ambiguous. Do not open key.csv.\n"
                "Full guide: ANNOTATOR_GUIDE_v2.md.\n")
    by = defaultdict(int)
    for it in items:
        by[(it["task"], it["kind"], str(it["nli_faithful"]))] += 1
    print(f"[human_eval_v2] {len(items)} items, {len(practice)} practice items -> {args.out_dir}")
    for k in sorted(by):
        print("  ", k, by[k])
    print("  pool NLI-positive share:", {t: round(s["nli_positive_share"], 3) for t, s in stats.items()})
    return 0


# ----------------------------------------------------------------------------- scoring
def _read(p):
    with open(p, newline="") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def _bin(x):
    x = (x or "").strip()
    return int(x) if x in ("0", "1") else None


def _rate(k, n):
    return {"k": k, "n": n, "rate": (k / n) if n else float("nan"), "wilson95": _wilson(k, n)}


def _block(rows, share):
    """rows: list of dicts with keys kind, nli, a, b, a2, b2."""
    out = {"n": len(rows)}
    a = [r["a"] for r in rows]; b = [r["b"] for r in rows]
    out["kappa_A_B_q1"] = _kappa(a, b)
    out["raw_agreement_A_B_q1"] = sum(x == y for x, y in zip(a, b)) / max(len(rows), 1)
    q2 = [(r["a2"], r["b2"]) for r in rows if r["a2"] is not None and r["b2"] is not None]
    out["kappa_A_B_q2"] = _kappa([x for x, _ in q2], [y for _, y in q2]) if q2 else float("nan")
    m = [r for r in rows if r["kind"] == "model"]
    cons = [r["a"] & r["b"] for r in m]
    nli = [r["nli"] for r in m]
    tp = sum(1 for c, x in zip(cons, nli) if c and x)
    tn = sum(1 for c, x in zip(cons, nli) if not c and not x)
    npos, nneg = sum(nli), len(nli) - sum(nli)
    ppv, npv = _rate(tp, npos), _rate(tn, nneg)
    mod = {"n": len(m), "precision_ppv": ppv, "npv": npv,
           "kappa_consensus_vs_nli_balanced_sample": _kappa(cons, nli) if m else float("nan"),
           "kappa_A_vs_nli_balanced_sample": _kappa([r["a"] for r in m], nli) if m else float("nan"),
           "kappa_B_vs_nli_balanced_sample": _kappa([r["b"] for r in m], nli) if m else float("nan"),
           "human_support_rate_in_sample": (sum(cons) / len(cons)) if cons else float("nan")}
    if share is not None and npos and nneg:
        p, P, N = share, ppv["rate"], npv["rate"]
        hum = p * P + (1 - p) * (1 - N)                      # population P(human yes)
        mod["reweighted_to_pool_share"] = {
            "nli_positive_share": p,
            "human_support_rate": hum,
            "recall": (p * P / hum) if hum > 0 else float("nan"),
            "specificity": ((1 - p) * N / (1 - hum)) if hum < 1 else float("nan"),
        }
    out["model_items"] = mod
    s = [r for r in rows if r["kind"] == "label_swap"]
    if s:
        sw = {"n": len(s),
              "rejected_by_A": _rate(sum(1 - r["a"] for r in s), len(s)),
              "rejected_by_B": _rate(sum(1 - r["b"] for r in s), len(s)),
              "rejected_by_consensus": _rate(sum(1 - (r["a"] & r["b"]) for r in s), len(s))}
        sn = [r["nli"] for r in s if r["nli"] is not None]
        if sn:
            sw["nli_false_support"] = _rate(sum(sn), len(sn))
        out["label_swap_items"] = sw
    return out


def score(args) -> int:
    d = args.out_dir
    key = _read(os.path.join(d, "key.csv"))
    A = _read(os.path.join(d, "annotator_A.csv"))
    B = _read(os.path.join(d, "annotator_B.csv"))
    shares = {}
    sp = os.path.join(d, "pool_stats.json")
    if os.path.exists(sp):
        with open(sp) as f:
            shares = {t: s["nli_positive_share"] for t, s in json.load(f).items()}
    rows, missing = [], []
    for i, k in key.items():
        a, b = _bin(A.get(i, {}).get("supports_label")), _bin(B.get(i, {}).get("supports_label"))
        if a is None or b is None:
            missing.append(i); continue
        rows.append({"id": i, "task": k["task"], "kind": k["kind"], "nli": _bin(k["nli_faithful"]),
                     "a": a, "b": b, "a2": _bin(A[i].get("grounded")), "b2": _bin(B[i].get("grounded"))})
    out = {"n_key": len(key), "n_scored": len(rows), "n_missing": len(missing),
           "overall": _block(rows, None), "per_task": {}}
    for t in sorted({r["task"] for r in rows}):
        out["per_task"][t] = _block([r for r in rows if r["task"] == t], shares.get(t))
    # attention check: an annotator who accepts many label swaps needs a follow-up conversation
    for who in ("A", "B"):
        s = [r for r in rows if r["kind"] == "label_swap"]
        if s:
            acc = sum(r[who.lower()] for r in s) / len(s)
            out[f"attention_flag_{who}"] = acc > 0.25
    with open(os.path.join(d, "human_eval_v2_scores.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(d, "disagreements.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "task", "kind", "condition", "strategy", "label", "rationale", "A", "B", "nli",
                    "note_A", "note_B"])
        for r in rows:
            if r["a"] != r["b"] or (r["kind"] == "model" and (r["a"] & r["b"]) != r["nli"]) \
                    or (r["kind"] == "label_swap" and (r["a"] or r["b"])):
                k = key[r["id"]]
                w.writerow([r["id"], r["task"], r["kind"], k["condition"], k["strategy"], k["label"], k["rationale"],
                            r["a"], r["b"], k["nli_faithful"], A[r["id"]].get("note", ""), B[r["id"]].get("note", "")])
    if missing:
        print(f"[human_eval_v2] WARNING: {len(missing)} items lack a 0/1 answer from both annotators, e.g. {missing[:5]}")
    print(json.dumps(out, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=["sample", "score"], default="sample")
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out_dir", default="outputs/journal/human_eval_v2")
    ap.add_argument("--per_task", type=int, default=100)
    ap.add_argument("--n_practice", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--no_nli", action="store_true", help="skip NLI scoring of label-swap items")
    ap.add_argument("--exclude_ids_from", default="outputs/journal/human_eval/key.csv",
                    help="items of the first study are not reused")
    args = ap.parse_args()
    return sample(args) if args.cmd == "sample" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
