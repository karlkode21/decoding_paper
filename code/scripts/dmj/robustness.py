"""Robustness checks on the cached per-example outputs (post hoc robustness checks).

CPU only. Reads ``<root>/<condition>/<strategy>/seed_<s>/results.json`` (the server results root
or the per-example export in the supplement) and ``tidy.csv``. Writes one JSON with four parts:

  sc_greedy  : per condition, how often the SC-20 vote equals the greedy label, how often the
               greedy label is the plurality of the 20 nested sample labels, and how often the
               greedy label received no vote at all (an empirical check of the argmax-retention
               assumption behind Proposition 2; under the label-first template a zero-vote
               greedy label could only come from sampling noise or a sequence-level vs.
               first-token mode divergence, since nucleus truncation always keeps the top token).
  per_class  : per condition and displayed label, NLI label support and keyword consistency of
               the rationales shown with that label under greedy (D1) and the label-slot cells
               (D6, D8), plus support of the items D8 moves to a non-majority label (fairness of
               the tail-class rationales).
  calib      : calibration-in-the-large of the greedy label marginal: predicted label shares
               under D1 and D8 against the training prior and the test label shares.
  h3_margin  : a stricter co-optimization diagnostic for H3: the smallest epsilon (pp) such that
               one cell is within epsilon of both the accuracy and the support maximum.

    PYTHONPATH=scripts python -m dmj.robustness --root <per_example or decoding root> \
        --tidy outputs/analysis/tidy.csv --out outputs/journal/analysis/robustness.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

STRATS = ["greedy", "beam4", "beam8", "nucleus", "sc_n5", "sc_n10", "sc_n20",
          "prior_subtract", "constrained", "constrained_prior"]


def load(root, cond, strat, seed):
    p = os.path.join(root, cond, strat, f"seed_{seed}", "results.json")
    with open(p) as f:
        return json.load(f)


def seeds_of(root, cond):
    return sorted(int(os.path.basename(p)[5:]) for p in glob.glob(os.path.join(root, cond, "greedy", "seed_*")))


def t_ci(x):
    x = np.asarray(x, float)
    from scipy import stats
    m = float(x.mean())
    if len(x) < 2:
        return m, [m, m]
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, [m - h, m + h]


def sc_greedy(root, cond):
    out = []
    for s in seeds_of(root, cond):
        g = {p["id"]: p["label"] for p in load(root, cond, "greedy", s)["predictions"]}
        sc = load(root, cond, "sc_n20", s)["predictions"]
        agree = plural = zero = n = 0
        for p in sc:
            gl = g.get(p["id"])
            v = p.get("votes") or {}
            n += 1
            agree += p["label"] == gl
            mx = max(v.values()) if v else 0
            plural += gl is not None and v.get(gl, 0) == mx and mx > 0
            zero += gl is not None and v.get(gl, 0) == 0
        out.append({"seed": s, "n": n, "agree": agree / n, "greedy_is_plurality": plural / n,
                    "greedy_zero_votes": zero / n, "greedy_zero_votes_count": zero})
    agg = {k: float(np.mean([o[k] for o in out])) for k in ("agree", "greedy_is_plurality", "greedy_zero_votes")}
    agg["greedy_zero_votes_total"] = int(sum(o["greedy_zero_votes_count"] for o in out))
    agg["items_total"] = int(sum(o["n"] for o in out))
    return {"per_seed": out, "mean": agg}


def per_class(root, cond):
    res = {}
    acc = defaultdict(lambda: defaultdict(list))
    moved = defaultdict(list)
    moved_base = defaultdict(list)
    maj = None
    for s in seeds_of(root, cond):
        d1 = load(root, cond, "greedy", s)
        lp = d1["log_prior"]
        maj = max(lp, key=lp.get)
        g = {p["id"]: p for p in d1["predictions"]}
        for strat in ("greedy", "prior_subtract", "constrained_prior"):
            preds = load(root, cond, strat, s)["predictions"] if strat != "greedy" else d1["predictions"]
            by = defaultdict(list)
            kc = defaultdict(list)
            for p in preds:
                if p["label"] is None:
                    continue
                by[p["label"]].append(bool(p["faithful"]))
                kc[p["label"]].append(p.get("kc") if p.get("kc") is not None else np.nan)
            for y in lp:
                acc[(strat, y)]["supp"].append(float(np.mean(by[y])) if by[y] else np.nan)
                acc[(strat, y)]["kc"].append(float(np.nanmean(kc[y])) if kc[y] else np.nan)
                acc[(strat, y)]["share"].append(len(by[y]) / len(preds))
            if strat == "constrained_prior":
                # items D8 moves from the majority label to a non-majority label
                mv = [p for p in preds if p["label"] not in (None, maj) and g[p["id"]]["label"] == maj]
                moved[s].append(float(np.mean([p["faithful"] for p in mv])) if mv else np.nan)
                moved[s].append(len(mv) / len(preds))
                # greedy's own non-majority predictions, for comparison
                base = [p for p in d1["predictions"] if p["label"] not in (None, maj)]
                moved_base[s].append(float(np.mean([p["faithful"] for p in base])) if base else np.nan)
    for (strat, y), d in acc.items():
        res.setdefault(strat, {})[y] = {k: float(np.nanmean(v)) if not all(np.isnan(v)) else None for k, v in d.items()}
    res["d8_moved_to_nonmajority"] = {
        "support": float(np.nanmean([v[0] for v in moved.values()])),
        "share_of_items": float(np.mean([v[1] for v in moved.values()])),
        "greedy_nonmajority_support": float(np.nanmean([v[0] for v in moved_base.values()])),
    }
    res["majority_label"] = maj
    return res


def calib(root, cond):
    sh = defaultdict(lambda: defaultdict(list))
    d = None
    for s in seeds_of(root, cond):
        for strat in ("greedy", "constrained_prior"):
            d = load(root, cond, strat, s)
            n = d["n_test"]
            pc = d["prediction_counts"]
            for y in d["log_prior"]:
                sh[strat][y].append(pc.get(y, 0) / n)
        gold = Counter(p["gold"] for p in d["predictions"])
    labs = list(d["log_prior"])
    n = sum(gold.values())
    return {"labels": labs,
            "train_prior": [float(np.exp(d["log_prior"][y])) for y in labs],
            "test_share": [gold[y] / n for y in labs],
            "greedy_share": [float(np.mean(sh["greedy"][y])) for y in labs],
            "d8_share": [float(np.mean(sh["constrained_prior"][y])) for y in labs]}


def h3_margin(tidy):
    rows = list(csv.DictReader(open(tidy)))
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["condition"]][r["strategy"]].append((float(r["accuracy"]), float(r["faithfulness"])))
    out = {}
    for cond, cells in by.items():
        m = {k: (np.mean([a for a, _ in v]) * 100, np.mean([f for _, f in v]) * 100) for k, v in cells.items()}
        amax = max(a for a, _ in m.values())
        fmax = max(f for _, f in m.values())
        eps = {k: max(amax - a, fmax - f) for k, (a, f) in m.items()}
        best = min(eps, key=eps.get)
        out[cond] = {"epsilon_pp": float(eps[best]), "cell": best,
                     "acc_gap_pp": float(amax - m[best][0]), "supp_gap_pp": float(fmax - m[best][1])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tidy", default="outputs/analysis/tidy.csv")
    ap.add_argument("--out", default="outputs/journal/analysis/robustness.json")
    a = ap.parse_args()
    conds = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.root, "*__*")))
    res = {"sc_greedy": {}, "per_class": {}, "calib": {}, "h3_margin": h3_margin(a.tidy)}
    for c in conds:
        res["sc_greedy"][c] = sc_greedy(a.root, c)
        res["per_class"][c] = per_class(a.root, c)
        res["calib"][c] = calib(a.root, c)
        print(c, res["sc_greedy"][c]["mean"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
