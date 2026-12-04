"""Test-set (item) bootstrap for every headline contrast, plus label-standardised support.

Post hoc analysis. CPU only: reads the per-example
``predictions`` stored in every ``<results_root>/<cond>/<strategy>/seed_<s>/results.json``.

1. Item bootstrap. For each condition the seed-level intervals in the paper condition on
   one fixed test set. Here we resample TEST ITEMS with replacement (the same item draw
   for every seed and every cell, so contrasts stay paired) and report percentile 95%
   intervals for
       dAcc  = acc(D5c) - acc(D4)                 (H1 accuracy clause, pp)
       dSupp = supp(D5c) - supp(D4)               (H1 support clause, pp)
       ratio = mean_s MinF1(D8) / mean_s MinF1(D1)  (H2 statistic, as the strict rule)
       sc_vs_greedy = acc(D5c) - acc(D1)          (Proposition 2 contrast, pp)
   under two schemes:  "items"        : seeds fixed, items resampled  (test-set noise only)
                       "items_seeds"  : seeds AND items resampled      (both sources)
   and re-apply the interval reading of the verdicts (confirmed / below / inconclusive).

2. Label-standardised support (R2 W2: the NLI score depends on the predicted label).
   For a cell c and label y let phi_c(y) = P(Phi = 1 | cell c predicted y). The
   standardised support of c is  sum_y w(y) phi_c(y)  with FIXED weights w = the predicted-label
   mix of the reference cell (D1 greedy, or D4 for the H1 contrast). A contrast in standardised
   support therefore removes the part of a support change that comes only from moving
   predictions between labels (cf. Proposition 1). Reported for D5c-vs-D4, D8-vs-D1 and
   D3-vs-D1, with a paired seed-level t interval.

    PYTHONPATH=scripts python -m dmj.item_bootstrap \
        --results_root outputs/journal/decoding --out outputs/journal/analysis/item_bootstrap.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .config import DEFAULT_RESULTS_ROOT, parse_condition
from .data import get_spec

CELLS = ["greedy", "beam8", "nucleus", "sc_n20", "constrained_prior"]


def _load(cond_dir: str, strategy: str) -> dict[str, dict]:
    out = {}
    sdir = os.path.join(cond_dir, strategy)
    if not os.path.isdir(sdir):
        return out
    for sd in sorted(os.listdir(sdir)):
        p = os.path.join(sdir, sd, "results.json")
        if os.path.exists(p):
            with open(p) as f:
                r = json.load(f)
            out[sd] = r
    return out


def _arrays(res: dict, labels: list[str], ids: list[str]):
    """gold idx, pred idx (len(labels) = invalid), correct, faithful aligned to ``ids``."""
    lab_ix = {l: i for i, l in enumerate(labels)}
    by_id = {p["id"]: p for p in res["predictions"]}
    gold = np.array([lab_ix[by_id[i]["gold"]] for i in ids])
    pred = np.array([lab_ix.get(by_id[i]["label"], len(labels)) for i in ids])
    faith = np.array([bool(by_id[i]["faithful"]) for i in ids], dtype=float)
    return gold, pred, faith


def _minf1(gold: np.ndarray, pred: np.ndarray, n_lab: int, minority: list[int], w: np.ndarray | None = None):
    """Sum of per-class F1 over minority classes; ``w`` = bootstrap multiplicities."""
    w = np.ones_like(gold, dtype=float) if w is None else w
    tot = 0.0
    for c in minority:
        tp = np.sum(w * ((pred == c) & (gold == c)))
        fp = np.sum(w * ((pred == c) & (gold != c)))
        fn = np.sum(w * ((pred != c) & (gold == c)))
        tot += 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return tot


def _verdict_h1(acc_ci, supp_ci, thr=1.5):
    if acc_ci[0] >= thr and supp_ci[1] < 0:
        return "confirmed"
    if acc_ci[1] < thr:
        return "below"
    return "inconclusive"


def _verdict_h2(r_ci, thr=1.25):
    if r_ci[0] >= thr:
        return "confirmed"
    if r_ci[1] < thr:
        return "below"
    return "inconclusive"


def _std_support(pred: np.ndarray, faith: np.ndarray, weights: np.ndarray, n_lab: int, fallback: np.ndarray):
    phi = np.array([faith[pred == y].mean() if np.any(pred == y) else fallback[y] for y in range(n_lab)])
    return float(np.dot(weights, phi))


def condition_report(cond_dir: str, cond: str, B: int, rng: np.random.Generator) -> dict | None:
    _, dataset, _ = parse_condition(cond)
    spec = get_spec(dataset)
    labels = list(spec.labels)
    res = {c: _load(cond_dir, c) for c in CELLS}
    seeds = sorted(set.intersection(*[set(v) for v in res.values()])) if all(res.values()) else []
    if not seeds:
        return None
    first = res["greedy"][seeds[0]]
    ids = [p["id"] for p in first["predictions"]]
    maj = max(first["log_prior"], key=first["log_prior"].get)
    minority = [i for i, l in enumerate(labels) if l != maj]
    n_lab, n_items, S = len(labels), len(ids), len(seeds)

    G = None
    arr = {}
    for c in CELLS:
        gs, ps, fs = zip(*[_arrays(res[c][s], labels, ids) for s in seeds])
        arr[c] = (np.stack(ps), np.stack(fs))          # [S, n]
        G = np.stack(gs)[0]
    corr = {c: (arr[c][0] == G[None, :]).astype(float) for c in CELLS}
    supp = {c: arr[c][1] for c in CELLS}

    def stats(item_w: np.ndarray, seed_ix: np.ndarray) -> np.ndarray:
        wsum = item_w.sum()
        acc = {c: (corr[c][seed_ix] @ item_w) / wsum for c in CELLS}       # [S']
        sp = {c: (supp[c][seed_ix] @ item_w) / wsum for c in CELLS}
        m8 = np.mean([_minf1(G, arr["constrained_prior"][0][s], n_lab, minority, item_w) for s in seed_ix])
        m1 = np.mean([_minf1(G, arr["greedy"][0][s], n_lab, minority, item_w) for s in seed_ix])
        return np.array([100 * np.mean(acc["sc_n20"] - acc["nucleus"]),
                         100 * np.mean(sp["sc_n20"] - sp["nucleus"]),
                         m8 / m1 if m1 > 0 else np.nan,
                         100 * np.mean(acc["sc_n20"] - acc["greedy"])])

    all_seeds = np.arange(S)
    point = stats(np.ones(n_items), all_seeds)
    draws = {"items": [], "items_seeds": []}
    for _ in range(B):
        w = np.bincount(rng.integers(0, n_items, n_items), minlength=n_items).astype(float)
        draws["items"].append(stats(w, all_seeds))
        draws["items_seeds"].append(stats(w, rng.integers(0, S, S)))
    names = ["dAcc_sc20_minus_nucleus_pp", "dSupp_sc20_minus_nucleus_pp", "minf1_ratio_d8_over_d1",
             "dAcc_sc20_minus_greedy_pp"]
    out = {"n_seeds": S, "n_items": n_items, "point": dict(zip(names, point.tolist()))}
    for scheme, d in draws.items():
        d = np.array(d)
        lo, hi = np.nanpercentile(d, 2.5, axis=0), np.nanpercentile(d, 97.5, axis=0)
        cis = {n: [float(a), float(b)] for n, a, b in zip(names, lo, hi)}
        out[scheme] = {"ci95": cis,
                       "H1": _verdict_h1(cis[names[0]], cis[names[1]]),
                       "H2": _verdict_h2(cis[names[2]])}

    # ---- label-standardised support contrasts (seed level, paired t interval)
    from scipy import stats as sst

    pooled_phi = {c: np.array([supp[c][arr[c][0] == y].mean() if np.any(arr[c][0] == y) else 0.0
                               for y in range(n_lab)]) for c in CELLS}
    std = {}
    for cell, ref in (("sc_n20", "nucleus"), ("constrained_prior", "greedy"), ("beam8", "greedy")):
        raw_d, std_d = [], []
        for s in range(S):
            pr, fr = arr[ref][0][s], supp[ref][s]
            pc, fc = arr[cell][0][s], supp[cell][s]
            w = np.array([np.mean(pr == y) for y in range(n_lab)])
            w = w / w.sum() if w.sum() > 0 else np.full(n_lab, 1 / n_lab)
            raw_d.append(100 * (fc.mean() - fr.mean()))
            std_d.append(100 * (_std_support(pc, fc, w, n_lab, pooled_phi[cell])
                                - _std_support(pr, fr, w, n_lab, pooled_phi[ref])))

        def tci(x):
            x = np.asarray(x)
            if len(x) < 2:
                return [float("nan")] * 2
            h = sst.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            return [float(x.mean() - h), float(x.mean() + h)]
        std[f"{cell}_vs_{ref}"] = {"raw_pp": float(np.mean(raw_d)), "raw_ci95": tci(raw_d),
                                   "standardised_pp": float(np.mean(std_d)), "standardised_ci95": tci(std_d),
                                   "phi_by_label_cell": dict(zip(labels, pooled_phi[cell].round(4).tolist())),
                                   "phi_by_label_ref": dict(zip(labels, pooled_phi[ref].round(4).tolist()))}
    out["label_standardised_support"] = std
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--out", default="outputs/journal/analysis/item_bootstrap.json")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--conditions", nargs="*", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    report = {}
    for cond in sorted(os.listdir(args.results_root)):
        if "__" not in cond or (args.conditions and cond not in args.conditions):
            continue
        r = condition_report(os.path.join(args.results_root, cond), cond, args.B, rng)
        if r is None:
            continue
        report[cond] = r
        p, it, its = r["point"], r["items"], r["items_seeds"]
        print(f"{cond:32s} dAcc {p['dAcc_sc20_minus_nucleus_pp']:+.2f} items{it['ci95']['dAcc_sc20_minus_nucleus_pp']}"
              f" both{its['ci95']['dAcc_sc20_minus_nucleus_pp']}  H1 {it['H1']}/{its['H1']}  "
              f"ratio {p['minf1_ratio_d8_over_d1']:.3f} H2 {it['H2']}/{its['H2']}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"B": args.B, "seed": args.seed, "conditions": report}, f, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
