"""Alternative kept-rationale rules for self-consistency (post hoc).

CPU only; no model and no new NLI calls. Needs, per unit, ``_raw/seed_*/samples.jsonl`` (the 20
nested samples) and ``_raw/seed_*/sample_own_support.json`` (each sample's parsed label and its
own-label NLI verdict, cached by ``dmj.support_crossfit``; run that first if it is missing).

The vote is exactly the study's: majority over the first N sample labels, ties to the label seen
first. Only the choice of WHICH winning-label sample supplies the displayed rationale changes, so
accuracy is identical for every rule and only NLI label support moves:

  first   : first sample with the winning label (the study's D5 rule; must reproduce the cached
            SC-N support exactly, which is checked)
  last    : last sample with the winning label            } label-only rules: by Proposition 1
  random  : a uniformly random winning-label sample       } their expected support equals first's
  mbr     : the winning-label sample whose text has the highest mean unigram-F1 agreement with the
            other winning-label samples (minimum-Bayes-risk within the label; content-based,
            does not use the judge)
  shortest: the winning-label sample with the shortest rationale (content-based)
  longest : the winning-label sample with the longest rationale (content-based)
  oracle  : a judge-supported winning-label sample if one exists (CIRCULAR: selects with the
            evaluation judge; an upper bound on what any selector among these samples can reach)

Reported per condition: mean support per rule (N = 5, 10, 20) and paired per-seed differences
from ``first`` with 95% t intervals.

    PYTHONPATH=scripts python -m dmj.kept_rationale --results_root outputs/journal/decoding \
        --out outputs/journal/analysis/kept_rationale.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter

import numpy as np

from .config import DEFAULT_RESULTS_ROOT, parse_condition
from .data import get_spec, parse_output

RULES = ["first", "last", "random", "mbr", "shortest", "longest", "oracle"]
NS = (5, 10, 20)
_TOK = re.compile(r"\w+")


def _uf1(a: Counter, b: Counter) -> float:
    ov = sum((a & b).values())
    if not ov:
        return 0.0
    p, r = ov / sum(b.values()), ov / sum(a.values())
    return 2 * p * r / (p + r)


def _vote(labels):
    c = Counter(l for l in labels if l is not None)
    return c.most_common(1)[0][0] if c else None      # ties -> first seen (decode._vote)


def _pick(rule, idx, texts, rats, flags, rng):
    if rule == "first":
        return idx[0]
    if rule == "last":
        return idx[-1]
    if rule == "random":
        return rng.choice(idx)
    if rule == "oracle":
        return next((i for i in idx if flags[i]), idx[0])
    if rule in ("shortest", "longest"):
        ln = [len(_TOK.findall(rats[i])) for i in idx]
        j = int(np.argmin(ln)) if rule == "shortest" else int(np.argmax(ln))
        return idx[j]
    if rule == "mbr":
        if len(idx) == 1:
            return idx[0]
        bags = [Counter(_TOK.findall(texts[i].lower())) for i in idx]
        u = [sum(_uf1(bags[a], bags[b]) for b in range(len(idx)) if b != a) for a in range(len(idx))]
        return idx[int(np.argmax(u))]
    raise ValueError(rule)


def unit_eval(raw_dir, spec, tmpl, seed):
    fp = os.path.join(raw_dir, "sample_own_support.json")
    sp = os.path.join(raw_dir, "samples.jsonl")
    if not (os.path.exists(fp) and os.path.exists(sp)):
        return None
    flags_all = json.load(open(fp))
    texts_all = {}
    with open(sp) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            texts_all[str(r["k"])] = [s["text"] for s in r["samples"]]
    rng = random.Random(seed)
    out = {N: {r: [] for r in RULES} for N in NS}
    for k in sorted(flags_all, key=int):
        pairs, texts = flags_all[k], texts_all[k]
        labs = [p[0] for p in pairs]
        fl = [bool(p[1]) for p in pairs]
        rats = [parse_output(spec, tmpl, t)[1] for t in texts]
        for N in NS:
            win = _vote(labs[:N])
            if win is None:
                for r in RULES:
                    out[N][r].append(0)
                continue
            idx = [i for i in range(N) if labs[i] == win]
            for r in RULES:
                out[N][r].append(int(fl[_pick(r, idx, texts, rats, fl, rng)]))
    return {N: {r: float(np.mean(v)) for r, v in d.items()} for N, d in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--out", default="outputs/journal/analysis/kept_rationale.json")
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
        per, check = {}, []
        for sd in sorted(os.listdir(raw_root)):
            u = unit_eval(os.path.join(raw_root, sd), spec, tmpl, int(sd.replace("seed_", "")))
            if u is None:
                continue
            per[sd] = u
            for N in NS:                        # 'first' must equal the cached SC-N support
                p = os.path.join(args.results_root, cond, f"sc_n{N}", sd, "results.json")
                if os.path.exists(p):
                    check.append(abs(json.load(open(p))["faithfulness"] - u[N]["first"]))
        if not per:
            print(f"{cond}: no sample_own_support.json - run dmj.support_crossfit first")
            continue
        rep = {"n_seeds": len(per), "first_matches_cached_max_abs_diff": float(max(check)) if check else None,
               "mean": {}, "vs_first_pp": {}}
        for N in NS:
            rep["mean"][str(N)] = {r: float(np.mean([per[s][N][r] for s in per])) for r in RULES}
            rep["vs_first_pp"][str(N)] = {
                r: {"diff_pp": float(100 * np.mean([per[s][N][r] - per[s][N]["first"] for s in per])),
                    "ci95_pp": [100 * v for v in tci([per[s][N][r] - per[s][N]["first"] for s in per])]}
                for r in RULES if r != "first"}
        report[cond] = {**rep, "per_seed": {s: {str(N): v for N, v in d.items()} for s, d in per.items()}}
        d = rep["vs_first_pp"]["20"]
        print(f"{cond:32s} N=20 first={rep['mean']['20']['first']:.3f}  "
              + "  ".join(f"{r} {d[r]['diff_pp']:+.2f}" for r in RULES if r != "first")
              + f"  | check {rep['first_matches_cached_max_abs_diff']}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
