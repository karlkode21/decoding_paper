"""Adaptive self-consistency simulated on the cached nested samples (post hoc; CPU, seconds).

The study's SC cells are nested: SC-5 votes over the first 5 of the 20 samples, SC-10 over the
first 10, SC-20 over all 20, and each displays the first winning-label sample. An adaptive rule that
inspects the vote only at the checkpoints n in {5, 10, 20} and stops at the first checkpoint where
its criterion holds therefore reproduces exactly the label, the displayed rationale and the NLI
verdict of the cached SC-n cell at which it stops: no new sampling is needed.

Stopping criterion (Beta rule of Aggarwal et al., 2023, "adaptive consistency"): with v1 >= v2 the
two largest vote counts among the first n samples, stop when
    P(p1 > p2) = 1 - I_{0.5}(v1 + 1, v2 + 1) >= C,
i.e. when a Beta(v1 + 1, v2 + 1) posterior puts at least C of its mass on the leader winning.
C in {0.95, 0.99}. A rule that never stops early is SC-20. Note that n = 1 can never stop
(P = 0.75), so the first checkpoint is 5; checkpointed stopping uses more samples than the
sample-by-sample version would, so its savings are a lower bound.

Reported per condition: mean samples drawn (out of 20), accuracy and NLI label support of the
adaptive rule, and their paired per-seed differences from SC-20 and from greedy (pp, 95% t CI).

    PYTHONPATH=scripts python -m dmj.adaptive_sc --root <per_example or decoding root> \
        --out outputs/journal/analysis_robustness/adaptive_sc.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy import stats as sst

CHECKPOINTS = (5, 10, 20)
LEVELS = (0.95, 0.99)


def _load(root, cond, strat, seed):
    with open(os.path.join(root, cond, strat, f"seed_{seed}", "results.json")) as f:
        return {p["id"]: p for p in json.load(f)["predictions"]}


def _p_leader(votes: dict) -> float:
    c = sorted(votes.values(), reverse=True) + [0, 0]
    return float(1.0 - sst.beta.cdf(0.5, c[0] + 1, c[1] + 1))


def _tci(x):
    x = np.asarray(x, float)
    m = float(x.mean())
    if len(x) < 2:
        return [m, m]
    h = float(sst.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return [m - h, m + h]


def unit(root, cond, seed, level):
    g = _load(root, cond, "greedy", seed)
    sc = {n: _load(root, cond, f"sc_n{n}", seed) for n in CHECKPOINTS}
    used, acc, sup, acc20, sup20, accg, supg = [], [], [], [], [], [], []
    for k, p20 in sc[20].items():
        stop = 20
        for n in CHECKPOINTS[:-1]:
            if _p_leader(sc[n][k].get("votes") or {}) >= level:
                stop = n
                break
        p = sc[stop][k]
        used.append(stop)
        acc.append(p["correct"]); sup.append(bool(p["faithful"]))
        acc20.append(p20["correct"]); sup20.append(bool(p20["faithful"]))
        accg.append(g[k]["correct"]); supg.append(bool(g[k]["faithful"]))
    m = lambda v: float(np.mean(v))
    return {"samples": m(used), "share_stop5": m([u == 5 for u in used]), "acc": m(acc), "supp": m(sup),
            "acc_sc20": m(acc20), "supp_sc20": m(sup20), "acc_greedy": m(accg), "supp_greedy": m(supg)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="outputs/journal/analysis_robustness/adaptive_sc.json")
    a = ap.parse_args()
    res = {"checkpoints": list(CHECKPOINTS), "levels": list(LEVELS), "conditions": {}}
    for cond in sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.root, "*__*"))):
        seeds = sorted(int(os.path.basename(p)[5:]) for p in glob.glob(os.path.join(a.root, cond, "sc_n20", "seed_*")))
        out = {}
        for lv in LEVELS:
            per = [unit(a.root, cond, s, lv) for s in seeds]
            agg = {k: float(np.mean([u[k] for u in per])) for k in per[0]}
            for ref in ("sc20", "greedy"):
                for met in ("acc", "supp"):
                    d = [100 * (u[met] - u[f"{met}_{ref}"]) for u in per]
                    agg[f"{met}_minus_{ref}_pp"] = float(np.mean(d))
                    agg[f"{met}_minus_{ref}_ci95"] = _tci(d)
            out[f"{lv:g}"] = {"mean": agg, "per_seed": dict(zip(map(str, seeds), per))}
            print(f"{cond:30s} C={lv:g} seeds={len(seeds):2d} samples {agg['samples']:5.2f}  "
                  f"acc-SC20 {agg['acc_minus_sc20_pp']:+.2f}  supp-SC20 {agg['supp_minus_sc20_pp']:+.2f}  "
                  f"acc-greedy {agg['acc_minus_greedy_pp']:+.2f}", flush=True)
        res["conditions"][cond] = out
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
