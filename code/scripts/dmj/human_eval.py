"""200-item dual-annotator faithfulness check that bounds the NLI proxy.

sample: draws items from finished results (seed 42 by default), stratified over
        condition x strategy and balanced 50/50 on the NLI verdict so the proxy's
        precision and recall are both estimable. Writes two independently
        shuffled, blinded annotator sheets plus a private key.
score:  Cohen's kappa between annotators and between human consensus and the NLI
        proxy, proxy precision/recall, per-strategy human faithfulness (Wilson CI,
        re-weighted for the NLI-balanced sampling), and the disagreement cases.

    PYTHONPATH=scripts python -m dmj.human_eval sample
    PYTHONPATH=scripts python -m dmj.human_eval score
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

QUESTION = ("Q1 supports_label: does the rationale, on its own, give a reason for the shown label? "
            "(1 = yes, 0 = no). Q2 grounded: is the rationale consistent with the input text? (1/0)")


def sample(args, matrix) -> None:
    he = matrix["human_eval"]
    phases = set(args.phases or he["phases"])
    conds = {(c["backbone"], c["dataset"], c["template"]) for p in matrix["phases"] if p["id"] in phases
             for c in p["cells"]}
    rng = random.Random(he["sampling_seed"])
    pools = defaultdict(lambda: {True: [], False: []})
    for path in glob.glob(os.path.join(args.results_root, "*", "*", f"seed_{he['seed']}", "results.json")):
        cond, strat = path.split(os.sep)[-4], path.split(os.sep)[-3]
        if "__" not in cond or parse_condition(cond) not in conds:
            continue
        with open(path) as f:
            r = json.load(f)
        test = {t["id"]: t for t in load_split(r["dataset"], "test", args.data_root, matrix)}
        for p in r["predictions"]:
            if p["label"] is None or not p["rationale"]:
                continue
            pools[(cond, strat)][bool(p["faithful"])].append({
                "condition": cond, "strategy": strat, "id": p["id"], "input": test[p["id"]]["input"],
                "label": get_spec(r["dataset"]).display[p["label"]], "rationale": p["rationale"],
                "nli_faithful": int(p["faithful"]), "pool_size": None})
    strata = sorted(pools)
    if not strata:
        raise SystemExit(f"no results for seed {he['seed']} under {args.results_root}")
    n = he["n_items"]
    per, items, seen = max(1, n // len(strata)), [], set()
    for st in strata:
        for flag in (True, False):
            pool = pools[st][flag]
            for it in rng.sample(pool, min(len(pool), math.ceil(per / 2))):
                key = (it["condition"], it["id"], it["rationale"], it["label"])
                if key not in seen:
                    seen.add(key)
                    it["pool_size"] = len(pool)
                    items.append(it)
    rng.shuffle(items)
    items = items[:n]
    for i, it in enumerate(items):
        it["item_id"] = f"H{i:04d}"
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "key.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
    for who in ("A", "B"):
        order = items[:]
        random.Random(f"{he['sampling_seed']}-{who}").shuffle(order)
        with open(os.path.join(args.out_dir, f"annotator_{who}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "input", "label", "rationale", "supports_label", "grounded", "note"])
            for it in order:
                w.writerow([it["item_id"], it["input"], it["label"], it["rationale"], "", "", ""])
    with open(os.path.join(args.out_dir, "INSTRUCTIONS.txt"), "w") as f:
        f.write("Annotate independently; do not discuss items until both sheets are complete.\n"
                f"{QUESTION}\nLeave 'note' for anything ambiguous. Do not open key.csv.\n")
    print(f"[human_eval] {len(items)} items from {len(strata)} strata -> {args.out_dir}")


def _kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def _wilson(k: float, n: float, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def score(args, _matrix) -> None:
    def read(p):
        with open(p) as f:
            return {r["item_id"]: r for r in csv.DictReader(f)}
    key = read(os.path.join(args.out_dir, "key.csv"))
    A = read(os.path.join(args.out_dir, "annotator_A.csv"))
    B = read(os.path.join(args.out_dir, "annotator_B.csv"))
    ids = [i for i in key if A.get(i, {}).get("supports_label", "").strip() in ("0", "1")
           and B.get(i, {}).get("supports_label", "").strip() in ("0", "1")]
    a = [int(A[i]["supports_label"]) for i in ids]
    b = [int(B[i]["supports_label"]) for i in ids]
    nli = [int(key[i]["nli_faithful"]) for i in ids]
    cons = [int(x and y) for x, y in zip(a, b)]          # strict consensus: both say supported
    agree = [i for i, x, y in zip(ids, a, b) if x == y]
    tp = sum(1 for c, m in zip(cons, nli) if c and m)
    out = {
        "n_annotated": len(ids), "kappa_A_B": _kappa(a, b), "raw_agreement_A_B": len(agree) / max(len(ids), 1),
        "kappa_consensus_vs_nli": _kappa(cons, nli), "kappa_A_vs_nli": _kappa(a, nli), "kappa_B_vs_nli": _kappa(b, nli),
        "nli_precision": tp / max(sum(nli), 1), "nli_recall": tp / max(sum(cons), 1),
    }
    # Per-strategy human faithfulness, re-weighted to undo the 50/50 NLI-balanced sampling.
    by = defaultdict(lambda: {True: [], False: []})
    for i, c in zip(ids, cons):
        k = key[i]
        by[(k["condition"], k["strategy"])][k["nli_faithful"] == "1"].append((c, int(k["pool_size"])))
    per = {}
    for (cond, strat), d in sorted(by.items()):
        n_t = d[True][0][1] if d[True] else 0
        n_f = d[False][0][1] if d[False] else 0
        rate = lambda xs: sum(x for x, _ in xs) / len(xs) if xs else 0.0
        w = n_t / max(n_t + n_f, 1)
        est = w * rate(d[True]) + (1 - w) * rate(d[False])
        n = len(d[True]) + len(d[False])
        per[f"{cond}/{strat}"] = {"n": n, "human_faithfulness_reweighted": est, "wilson_ci_unweighted":
                                  _wilson(sum(x for x, _ in d[True] + d[False]), n)}
    out["per_condition_strategy"] = per
    with open(os.path.join(args.out_dir, "human_eval_scores.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.out_dir, "disagreements.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "condition", "strategy", "label", "rationale", "A", "B", "nli", "note_A", "note_B"])
        for i, x, y, m in zip(ids, a, b, nli):
            if x != y or (x and y) != m:
                k = key[i]
                w.writerow([i, k["condition"], k["strategy"], k["label"], k["rationale"], x, y, m,
                            A[i].get("note", ""), B[i].get("note", "")])
    print(json.dumps({k: v for k, v in out.items() if k != "per_condition_strategy"}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sample", "score"])
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out_dir", default="outputs/journal/human_eval")
    ap.add_argument("--phases", nargs="+", type=int, default=None)
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    (sample if args.cmd == "sample" else score)(args, matrix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
