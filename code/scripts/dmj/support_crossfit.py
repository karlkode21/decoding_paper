"""Out-of-sample (cross-fitted) test of Proposition 1.

Post hoc analysis. ``sample_support.py`` estimates the own-label support
rates phi_y from the SAME items whose observed support change (D5c - D4) it then predicts,
so its agreement is partly guaranteed. Here the test items of every unit are split at random
into K folds (fixed seed). For each held-out fold:

  * phi_y is estimated ONLY from the other folds' samples (NLI on each sample vs its own label);
  * p_y and q_20 are computed from the held-out fold's sample LABELS only (no NLI scores);
  * predicted change  = sum_y (q_20(y) - p_y) phi_y^(other folds);
  * observed change   = mean over held-out items of [Phi(D5c) - Phi(D4)] from results.json.

No NLI score of a held-out item enters its own prediction. Fold-level predictions and
observations are averaged over folds and then over seeds, as in Table 12.

GPU (NLI judge only, DeBERTa-v3-base) or CPU; minutes per unit. Per-sample NLI flags are
cached to ``<raw_dir>/sample_own_support.json`` so re-runs are instant.

    PYTHONPATH=scripts python -m dmj.support_crossfit --results_root outputs/journal/decoding \
        --out outputs/journal/analysis/support_crossfit.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .config import DEFAULT_RESULTS_ROOT, load_matrix, parse_condition
from .data import get_spec, parse_output
from .metrics import NLIJudge
from .sample_support import _vote


def _sample_flags(nli: NLIJudge, spec, tmpl: str, raw_dir: str) -> dict[str, list]:
    cache = os.path.join(raw_dir, "sample_own_support.json")
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    recs = {}
    with open(os.path.join(raw_dir, "samples.jsonl")) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[str(r["k"])] = [parse_output(spec, tmpl, s["text"]) for s in r["samples"]]
    rats, labs, idx = [], [], []
    for k, lst in recs.items():
        for i, (lab, rat) in enumerate(lst):
            if lab in spec.nli_hypotheses:
                rats.append(rat or ""); labs.append(lab); idx.append((k, i))
    flags, _ = nli.faithful(rats, labs, spec.nli_hypotheses)
    out = {k: [[lab, None] for lab, _ in lst] for k, lst in recs.items()}
    for (k, i), fl in zip(idx, flags):
        out[k][i][1] = int(fl)
    with open(cache, "w") as f:
        json.dump(out, f)
    return out


def unit_crossfit(per_k: dict[str, list], obs1: dict[int, int], obs20: dict[int, int], labels: list[str],
                  K: int, rng: np.random.Generator) -> dict:
    keys = sorted(per_k, key=int)
    folds = np.array_split(rng.permutation(len(keys)), K)
    preds, obss = [], []
    for f in folds:
        hold = {keys[i] for i in f}
        num = {y: 0 for y in labels}; den = {y: 0 for y in labels}
        for k in keys:
            if k in hold:
                continue
            for lab, fl in per_k[k]:
                if lab in num and fl is not None:
                    num[lab] += fl; den[lab] += 1
        phi = {y: num[y] / den[y] if den[y] else 0.0 for y in labels}
        lab1 = [lab for k in hold for lab, _ in per_k[k]]
        tot = sum(1 for l in lab1 if l is not None)
        p = {y: sum(1 for l in lab1 if l == y) / tot for y in labels}
        votes = [_vote([lab for lab, _ in per_k[k][:20]]) for k in hold]
        vt = sum(1 for v in votes if v is not None)
        q = {y: sum(1 for v in votes if v == y) / vt for y in labels}
        preds.append(100 * sum((q[y] - p[y]) * phi[y] for y in labels))
        obss.append(100 * np.mean([obs20[int(k)] - obs1[int(k)] for k in hold]))
    return {"pred_pp": float(np.mean(preds)), "obs_pp": float(np.mean(obss)),
            "fold_pred_pp": preds, "fold_obs_pp": [float(x) for x in obss]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--out", default="outputs/journal/analysis/support_crossfit.json")
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--conditions", nargs="*", default=None)
    args = ap.parse_args()
    from scipy import stats as sst

    matrix = load_matrix(args.matrix)
    nli = NLIJudge(matrix["evaluation"]["nli_model"])
    rng = np.random.default_rng(args.seed)
    report = {}
    for cond in sorted(os.listdir(args.results_root)):
        if "__" not in cond or (args.conditions and cond not in args.conditions):
            continue
        raw_root = os.path.join(args.results_root, cond, "_raw")
        if not os.path.isdir(raw_root):
            continue
        _, dataset, tmpl = parse_condition(cond)
        spec = get_spec(dataset)
        units = {}
        for sd in sorted(os.listdir(raw_root)):
            raw_dir = os.path.join(raw_root, sd)
            r1 = os.path.join(args.results_root, cond, "nucleus", sd, "results.json")
            r20 = os.path.join(args.results_root, cond, "sc_n20", sd, "results.json")
            if not (os.path.exists(os.path.join(raw_dir, "samples.jsonl")) and os.path.exists(r1)
                    and os.path.exists(r20)):
                continue
            per_k = _sample_flags(nli, spec, tmpl, raw_dir)
            with open(r1) as f:
                o1 = [int(p["faithful"]) for p in json.load(f)["predictions"]]
            with open(r20) as f:
                o20 = [int(p["faithful"]) for p in json.load(f)["predictions"]]
            # predictions are written in key order 0..n-1 (decode.py assemble loop)
            units[sd] = unit_crossfit(per_k, dict(enumerate(o1)), dict(enumerate(o20)), list(spec.labels),
                                      args.K, rng)
        if not units:
            continue
        pr = np.array([u["pred_pp"] for u in units.values()])
        ob = np.array([u["obs_pp"] for u in units.values()])
        d = ob - pr
        h = sst.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        report[cond] = {"units": units, "mean_pred_pp": float(pr.mean()), "mean_obs_pp": float(ob.mean()),
                        "obs_minus_pred_pp": float(d.mean()), "obs_minus_pred_ci95": [float(d.mean() - h),
                                                                                       float(d.mean() + h)]}
        print(f"{cond:32s} pred {pr.mean():+.2f} obs {ob.mean():+.2f} diff {d.mean():+.2f} "
              f"[{d.mean() - h:+.2f}, {d.mean() + h:+.2f}]")
    if len(report) > 2:
        P = np.array([v["mean_pred_pp"] for v in report.values()])
        O = np.array([v["mean_obs_pp"] for v in report.values()])
        summ = {"pearson_r_all": float(np.corrcoef(P, O)[0, 1]), "mae_pp_all": float(np.mean(np.abs(O - P)))}
        for tag, sel in (("prespecified", [c for c in report if not (c.endswith("__pre") and
                                                                      c != "mistral7b__sr_en__pre")]),
                         ("posthoc_pre", [c for c in report if c.endswith("__pre") and c != "mistral7b__sr_en__pre"])):
            if len(sel) > 2:
                P = np.array([report[c]["mean_pred_pp"] for c in sel]); O = np.array([report[c]["mean_obs_pp"] for c in sel])
                summ[f"pearson_r_{tag}"] = float(np.corrcoef(P, O)[0, 1])
                summ[f"mae_pp_{tag}"] = float(np.mean(np.abs(O - P)))
                summ[f"n_ci_covers_zero_{tag}"] = int(sum(report[c]["obs_minus_pred_ci95"][0] <= 0 <=
                                                          report[c]["obs_minus_pred_ci95"][1] for c in sel))
        report["_summary"] = summ
        print(json.dumps(summ, indent=1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
