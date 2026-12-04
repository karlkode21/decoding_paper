"""Calibration of the label-slot distribution before and after prior subtraction (post hoc).

CPU only; no model is loaded. For every unit it reads the cached sequence log-probabilities of
each label at the label slot (``_raw/seed_*/label_scores.jsonl``, the scores D6-D8 decide on) and
the gold labels (from the unit's greedy ``results.json``), and evaluates the label distribution

    q_beta(y | x)  proportional to  exp( s(y | x) - beta * log p_train(y) ),

restricted to the label set, for beta in {0, 0.25, 0.5, 0.75, 1} and, where ``beta_sweep.json``
is given, the validation-selected beta* of each unit. beta = 0 is the model's own (constrained)
label distribution; beta = 1 is the D6/D8 decision rule.

Metrics per unit and beta: accuracy, top-label ECE (15 equal-width bins), classwise ECE, multiclass
Brier score, NLL, the mean predicted probability of each label and the share of items predicted
as each label (against the training prior and the test label shares).

If the validation label scores cached by ``dmj.beta_sweep`` exist
(``_raw/seed_*/beta_sweep_val_scores.jsonl``, post-thinking units only) and ``--data_root`` holds
the frozen splits, a single temperature T* is also fitted on the validation split (NLL, grid
search) and the test metrics are reported after temperature scaling alone (argmax unchanged) and
after temperature scaling followed by beta = 1 / beta*. This separates miscalibration that a
temperature fixes (over- or under-confidence) from a shifted label marginal that only a prior
correction fixes.

Sanity check: the argmax of q_0 must reproduce the cached D7 (constrained) labels; the agreement
rate is reported per unit and should be 1.0.

    PYTHONPATH=scripts python -m dmj.calibration --results_root outputs/journal/decoding \
        --beta_sweep outputs/journal/analysis/beta_sweep.json \
        --out outputs/journal/analysis/calibration.json
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from .config import DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, load_matrix, parse_condition, training_config
from .data import get_spec, load_split

BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]
T_GRID = [round(x, 2) for x in np.arange(0.25, 4.01, 0.05)]


def _read_scores(path: str) -> dict[int, dict]:
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:            # torn last line after a crash
                continue
            out[int(r["k"])] = r["seq"]
    return out


def _probs(S: np.ndarray, logprior: np.ndarray, beta: float, T: float = 1.0) -> np.ndarray:
    z = S / T - beta * logprior
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _metrics(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    n, K = P.shape
    conf, pred = P.max(1), P.argmax(1)
    corr = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b else (conf >= 0) & (conf <= edges[1])
        if m.any():
            ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
    Y = np.eye(K)[y]
    cw = []
    for c in range(K):
        pc, yc = P[:, c], Y[:, c]
        e = 0.0
        for b in range(n_bins):
            m = (pc > edges[b]) & (pc <= edges[b + 1]) if b else (pc >= 0) & (pc <= edges[1])
            if m.any():
                e += m.mean() * abs(yc[m].mean() - pc[m].mean())
        cw.append(e)
    return {"accuracy": float(corr.mean()), "ece": float(ece), "classwise_ece": float(np.mean(cw)),
            "brier": float(((P - Y) ** 2).sum(1).mean()),
            "nll": float(-np.log(np.clip(P[np.arange(n), y], 1e-12, None)).mean()),
            "mean_prob": [float(v) for v in P.mean(0)],
            "pred_share": [float(v) for v in np.bincount(pred, minlength=K) / n]}


def _fit_T(S: np.ndarray, y: np.ndarray) -> float:
    best, bestT = math.inf, 1.0
    for T in T_GRID:
        P = _probs(S, np.zeros(S.shape[1]), 0.0, T)
        nll = -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean()
        if nll < best:
            best, bestT = nll, T
    return float(bestT)


def run_unit(cond: str, seed_dir: str, args, matrix, beta_star: dict) -> dict | None:
    backbone, dataset, tmpl = parse_condition(cond)
    spec = get_spec(dataset)
    labels = list(spec.labels)
    raw = os.path.join(args.results_root, cond, "_raw", seed_dir)
    scores = _read_scores(os.path.join(raw, "label_scores.jsonl"))
    gp = os.path.join(args.results_root, cond, "greedy", seed_dir, "results.json")
    cp = os.path.join(args.results_root, cond, "constrained", seed_dir, "results.json")
    if not scores or not os.path.exists(gp):
        return None
    g = json.load(open(gp))
    gold = [p["gold"] for p in g["predictions"]]
    if len(scores) != len(gold):
        print(f"  {cond}/{seed_dir}: {len(scores)} label scores for {len(gold)} items - skipped")
        return None
    S = np.array([[scores[k][l] for l in labels] for k in range(len(gold))], float)
    y = np.array([labels.index(t) for t in gold])
    lp = np.array([max(g["log_prior"][l], math.log(1e-6)) for l in labels])   # = decode.py prior_safe
    out = {"labels": labels, "train_prior": [float(math.exp(g["log_prior"][l])) for l in labels],
           "test_share": [float(np.mean(y == i)) for i in range(len(labels))], "n": len(gold), "beta": {}}
    if os.path.exists(cp):
        d7 = [p["label"] for p in json.load(open(cp))["predictions"]]
        out["d7_reproduced"] = float(np.mean([labels[i] == l for i, l in zip(S.argmax(1), d7)]))
    betas = list(BETAS)
    bs = beta_star.get(f"{cond}/{seed_dir}")
    if bs is not None:
        out["beta_star"] = bs
        betas.append(bs)
    for b in betas:
        out["beta"][f"{b:g}"] = _metrics(_probs(S, lp, b), y)
    # temperature scaling fitted on the validation split (post-thinking units with cached val scores)
    vs = _read_scores(os.path.join(raw, "beta_sweep_val_scores.jsonl"))
    if vs and tmpl == "post" and args.data_root and os.path.isdir(args.data_root):
        from .beta_sweep import _val_rows
        train = load_split(dataset, "train", args.data_root, matrix)
        val = _val_rows(train, training_config(matrix, backbone)["val_fraction"])
        if len(vs) == len(val):
            Sv = np.array([[vs[k][l] for l in labels] for k in range(len(val))], float)
            yv = np.array([labels.index(r["label"]) for r in val])
            T = _fit_T(Sv, yv)
            out["temperature"] = T
            out["temp_scaled"] = _metrics(_probs(S, lp, 0.0, T), y)
            out["temp_then_beta1"] = _metrics(_probs(S, lp, 1.0, T), y)
            if bs is not None:
                out["temp_then_beta_star"] = _metrics(_probs(S, lp, bs, T), y)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--beta_sweep", default="outputs/journal/analysis/beta_sweep.json")
    ap.add_argument("--templates", nargs="+", default=["post", "pre"])
    ap.add_argument("--out", default="outputs/journal/analysis/calibration.json")
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    beta_star = {}
    if args.beta_sweep and os.path.exists(args.beta_sweep):
        for k, v in json.load(open(args.beta_sweep)).items():
            try:
                beta_star[k] = float(v["selected"]["macro_f1"]["beta"])
            except (KeyError, TypeError):
                pass
    from scipy import stats as sst
    report = {}
    for cond in sorted(os.listdir(args.results_root)):
        if "__" not in cond or parse_condition(cond)[2] not in args.templates:
            continue
        raw_root = os.path.join(args.results_root, cond, "_raw")
        if not os.path.isdir(raw_root):
            continue
        per = {}
        for sd in sorted(os.listdir(raw_root)):
            r = run_unit(cond, sd, args, matrix, beta_star)
            if r is not None:
                per[sd] = r
        if not per:
            continue
        keys = sorted(set.intersection(*[set(v["beta"]) for v in per.values()]), key=float)
        mean = {b: {m: float(np.mean([per[s]["beta"][b][m] for s in per]))
                    for m in ("accuracy", "ece", "classwise_ece", "brier", "nll")} for b in keys}
        for b in keys:
            for m in ("mean_prob", "pred_share"):
                mean[b][m] = [float(v) for v in np.mean([per[s]["beta"][b][m] for s in per], 0)]
        diff = {}
        for m in ("ece", "classwise_ece", "brier", "nll"):
            x = np.array([per[s]["beta"]["1"][m] - per[s]["beta"]["0"][m] for s in per])
            h = sst.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
            diff[m] = {"beta1_minus_beta0": float(x.mean()), "ci95": [float(x.mean() - h), float(x.mean() + h)]}
        rep = {"n_seeds": len(per), "labels": next(iter(per.values()))["labels"],
               "train_prior": next(iter(per.values()))["train_prior"],
               "test_share": next(iter(per.values()))["test_share"], "mean": mean, "paired": diff,
               "d7_reproduced_min": min(v.get("d7_reproduced", 1.0) for v in per.values())}
        ts = [v for v in per.values() if "temp_scaled" in v]
        if ts:
            rep["temperature_median"] = float(np.median([v["temperature"] for v in ts]))
            for key in ("temp_scaled", "temp_then_beta1", "temp_then_beta_star"):
                vv = [v[key] for v in ts if key in v]
                if vv:
                    rep[key] = {m: float(np.mean([x[m] for x in vv])) for m in ("accuracy", "ece", "classwise_ece", "brier", "nll")}
        report[cond] = {**rep, "per_seed": per}
        b0, b1 = mean["0"], mean["1"]
        print(f"{cond:32s} n={len(per):2d}  ECE {b0['ece']:.3f}->{b1['ece']:.3f}  "
              f"Brier {b0['brier']:.3f}->{b1['brier']:.3f}  NLL {b0['nll']:.3f}->{b1['nll']:.3f}  "
              f"D7 reproduced >= {rep['d7_reproduced_min']:.4f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
