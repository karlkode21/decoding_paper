"""Per-label own-support rates from the cached nested samples (Proposition 1 test).

For every unit (condition x seed) this reads ``_raw/seed_<s>/samples.jsonl`` (the 20
nucleus samples per test input), parses each sample's (label, rationale), scores every
sample's rationale against the verbalisation of ITS OWN label with the NLI judge, and
reports, per unit and per condition:

  p_y        : share of samples whose label is y                         (vote mass)
  phi_y      : P(Phi(r, y) = 1 | sampled label = y)                        (own-support)
  f1_pred    : sum_y p_y phi_y                                             (identity, N=1)
  fN_pred    : sum_y q_N(y) phi_y for N in sc_curve_n, with q_N from the empirical votes
  f1_obs,f20_obs: observed D4 / D5c faithfulness from results.json
  delta_pred : fN_pred[20] - f1_pred, to compare with delta_obs = f20_obs - f1_obs

Usage (from the repo root, inside the venv):
    python -m dmj.sample_support --results_root outputs/journal/decoding \
        --out outputs/journal/analysis/sample_support.json
Only the NLI judge is loaded (no backbone), so this runs in minutes per unit on the GPU.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

from .config import DEFAULT_RESULTS_ROOT, load_matrix, parse_condition
from .data import get_spec, parse_output
from .metrics import NLIJudge


def _vote(labels):
    c = Counter(l for l in labels if l is not None)
    return c.most_common(1)[0][0] if c else None


def unit_support(nli: NLIJudge, spec, tmpl: str, raw_dir: str, ns: list[int]) -> dict:
    path = os.path.join(raw_dir, "samples.jsonl")
    recs = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[str(r["k"])] = r
    # Parse every sample once.
    per_k = {}
    for k, r in recs.items():
        per_k[k] = [parse_output(spec, tmpl, s["text"]) for s in r["samples"]]
    # NLI: each sample's rationale vs its own label verbalisation.
    rats, labs, idx = [], [], []
    for k, lst in per_k.items():
        for i, (lab, rat) in enumerate(lst):
            if lab in spec.nli_hypotheses:
                rats.append(rat or ""); labs.append(lab); idx.append((k, i))
    flags, _ = nli.faithful(rats, labs, spec.nli_hypotheses)
    own = defaultdict(list)                      # label -> list of own-support flags
    for (k, i), lab, fl in zip(idx, labs, flags):
        own[lab].append(int(fl))
    phi = {y: float(np.mean(v)) for y, v in own.items()}
    # Vote mass p_y (N=1 label distribution across all samples) and q_N per N.
    all_labels = [lab for lst in per_k.values() for lab, _ in lst]
    tot = sum(1 for l in all_labels if l is not None)
    p = {y: sum(1 for l in all_labels if l == y) / tot for y in spec.labels}
    out = {"phi_y": phi, "p_y": p, "f1_pred": sum(p[y] * phi.get(y, 0.0) for y in spec.labels), "fN_pred": {}}
    for N in ns:
        votes = [_vote([lab for lab, _ in lst[:N]]) for lst in per_k.values()]
        vt = sum(1 for v in votes if v is not None)
        q = {y: sum(1 for v in votes if v == y) / vt for y in spec.labels}
        out["fN_pred"][str(N)] = sum(q[y] * phi.get(y, 0.0) for y in spec.labels)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--out", default="outputs/journal/analysis/sample_support.json")
    ap.add_argument("--conditions", nargs="*", default=None, help="subset of condition names")
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    ns = matrix["decoding"]["sc_curve_n"]
    nli = NLIJudge(matrix["evaluation"]["nli_model"])
    report = {}
    for cond in sorted(os.listdir(args.results_root)):
        if args.conditions and cond not in args.conditions:
            continue
        raw_root = os.path.join(args.results_root, cond, "_raw")
        if not os.path.isdir(raw_root):
            continue
        backbone, dataset, tmpl = parse_condition(cond)
        spec = get_spec(dataset)
        units = {}
        for sd in sorted(os.listdir(raw_root)):
            raw_dir = os.path.join(raw_root, sd)
            if not os.path.exists(os.path.join(raw_dir, "samples.jsonl")):
                continue
            seed = sd.replace("seed_", "")
            u = unit_support(nli, spec, tmpl, raw_dir, ns)
            for st, key in (("nucleus", "f1_obs"), ("sc_n20", "f20_obs")):
                rp = os.path.join(args.results_root, cond, st, sd, "results.json")
                if os.path.exists(rp):
                    with open(rp) as f:
                        u[key] = json.load(f).get("faithfulness")
            if "f1_obs" in u and "f20_obs" in u:
                u["delta_obs_pp"] = 100 * (u["f20_obs"] - u["f1_obs"])
            u["delta_pred_pp"] = 100 * (u["fN_pred"]["20"] - u["f1_pred"])
            units[seed] = u
            print(f"[{cond} seed {seed}] phi_y={ {k: round(v, 3) for k, v in u['phi_y'].items()} } "
                  f"delta_pred={u['delta_pred_pp']:+.2f} pp delta_obs={u.get('delta_obs_pp', float('nan')):+.2f} pp")
        if units:
            dp = [u["delta_pred_pp"] for u in units.values()]
            do = [u["delta_obs_pp"] for u in units.values() if "delta_obs_pp" in u]
            report[cond] = {"units": units, "mean_delta_pred_pp": float(np.mean(dp)),
                            "mean_delta_obs_pp": float(np.mean(do)) if do else None,
                            "phi_y_mean": {y: float(np.mean([u["phi_y"].get(y, np.nan) for u in units.values()]))
                                           for y in spec.labels}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
