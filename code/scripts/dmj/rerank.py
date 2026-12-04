"""Reranking comparators on the cached nested samples (post hoc).

CPU only. Needs ``_raw/seed_*/samples.jsonl`` and the per-sample own-label NLI flags that
``dmj.support_crossfit`` caches in ``_raw/seed_*/sample_own_support.json`` (run it first).

Cells (all select ONE of the first N nested samples, so they cost exactly SC-N FLOPs plus a
negligible CPU selection step):
  MBR-N : minimum-Bayes-risk selection; the sample maximising the mean utility against the
          other N-1 samples, utility = unigram F1 between full outputs (label + rationale)
          (Kumar & Byrne 2004; Suzgun et al. 2023). The displayed pair is jointly sampled.
  JWV-N : judge-weighted vote; votes weighted by each sample's own-label NLI verdict
          (a RASC-style rationale-quality-weighted vote). It USES THE EVALUATION JUDGE to
          select, so its support numbers are optimistic by construction; reported as an
          upper-bound-style reference only.
Reported per condition (mean over seeds) with paired per-seed t intervals against greedy (D1)
and against SC-N (majority vote, first-match rationale), for accuracy and NLI label support.

    PYTHONPATH=scripts python -m dmj.rerank --results_root outputs/journal/decoding \
        --out outputs/journal/analysis/rerank.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

import numpy as np

from .config import DEFAULT_RESULTS_ROOT, parse_condition
from .data import get_spec, parse_output

_TOK = re.compile(r"\w+")


def _uf1(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    ov = sum((a & b).values())
    if ov == 0:
        return 0.0
    p, r = ov / sum(b.values()), ov / sum(a.values())
    return 2 * p * r / (p + r)


def _mbr(texts: list[str]) -> int:
    bags = [Counter(_TOK.findall(t.lower())) for t in texts]
    n = len(bags)
    if n == 1:
        return 0
    u = [sum(_uf1(bags[i], bags[j]) for j in range(n) if j != i) for i in range(n)]
    return int(np.argmax(u))


def _jwv(samples: list) -> int | None:
    w = Counter()
    for lab, fl in samples:
        if lab is not None:
            w[lab] += 1 + (fl or 0)                 # every vote counts once, a supported one twice
    if not w:
        return None
    best = w.most_common(1)[0][0]
    # keep the first supported sample with the winning label, else the first with that label
    for i, (lab, fl) in enumerate(samples):
        if lab == best and fl:
            return i
    return next(i for i, (lab, _) in enumerate(samples) if lab == best)


def unit_eval(raw_dir: str, spec, tmpl: str, gold: list[str], Ns=(5, 20)) -> dict | None:
    fl_path = os.path.join(raw_dir, "sample_own_support.json")
    if not os.path.exists(fl_path):
        return None
    with open(fl_path) as f:
        flags = json.load(f)                         # k -> [[label, flag], ...]
    texts = {}
    with open(os.path.join(raw_dir, "samples.jsonl")) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            texts[str(r["k"])] = [s["text"] for s in r["samples"]]
    out = {}
    for N in Ns:
        for name in ("mbr", "jwv"):
            acc, sup = [], []
            for k, g in enumerate(gold):
                sm = flags[str(k)][:N]
                i = _mbr(texts[str(k)][:N]) if name == "mbr" else _jwv(sm)
                if i is None:
                    acc.append(0); sup.append(0); continue
                lab, fl = sm[i]
                acc.append(int(lab == g)); sup.append(int(fl or 0))
            out[f"{name}{N}"] = {"accuracy": float(np.mean(acc)), "support": float(np.mean(sup))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--out", default="outputs/journal/analysis/rerank.json")
    ap.add_argument("--conditions", nargs="*", default=None)
    args = ap.parse_args()
    from scipy import stats as sst

    def tci(x):
        x = np.asarray(x, float)
        h = sst.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        return [float(x.mean() - h), float(x.mean() + h)]

    report = {}
    for cond in sorted(os.listdir(args.results_root)):
        if "__" not in cond or (args.conditions and cond not in args.conditions):
            continue
        _, dataset, tmpl = parse_condition(cond)
        spec = get_spec(dataset)
        raw_root = os.path.join(args.results_root, cond, "_raw")
        if not os.path.isdir(raw_root):
            continue
        per_seed = {}
        for sd in sorted(os.listdir(raw_root)):
            ref = {}
            for st in ("greedy", "sc_n5", "sc_n20"):
                p = os.path.join(args.results_root, cond, st, sd, "results.json")
                if os.path.exists(p):
                    with open(p) as f:
                        r = json.load(f)
                    ref[st] = {"accuracy": r["classification"]["accuracy"], "support": r["faithfulness"],
                               "gold": [x["gold"] for x in r["predictions"]]}
            if "greedy" not in ref:
                continue
            u = unit_eval(os.path.join(raw_root, sd), spec, tmpl, ref["greedy"]["gold"])
            if u is None:
                continue
            for st in ("greedy", "sc_n5", "sc_n20"):
                if st in ref:
                    u[st] = {k: ref[st][k] for k in ("accuracy", "support")}
            per_seed[sd] = u
        if not per_seed:
            continue
        cells = sorted(set.intersection(*[set(v) for v in per_seed.values()]))
        rep = {"n_seeds": len(per_seed), "mean": {}, "vs_greedy": {}, "vs_sc": {}}
        for c in cells:
            rep["mean"][c] = {m: float(np.mean([per_seed[s][c][m] for s in per_seed])) for m in ("accuracy", "support")}
        for c in [c for c in cells if c[:3] in ("mbr", "jwv")]:
            N = c[3:]
            for base, tag in (("greedy", "vs_greedy"), (f"sc_n{N}", "vs_sc")):
                if base in cells:
                    rep[tag][c] = {m: {"diff_pp": float(100 * np.mean([per_seed[s][c][m] - per_seed[s][base][m]
                                                                         for s in per_seed])),
                                       "ci95_pp": [100 * v for v in tci([per_seed[s][c][m] - per_seed[s][base][m]
                                                                         for s in per_seed])]}
                                   for m in ("accuracy", "support")}
        report[cond] = {**rep, "per_seed": per_seed}
        g = rep["vs_greedy"].get("mbr20", {})
        if g:
            print(f"{cond:32s} MBR-20 vs greedy: acc {g['accuracy']['diff_pp']:+.2f} supp {g['support']['diff_pp']:+.2f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
