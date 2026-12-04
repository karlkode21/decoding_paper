"""Journal analysis: pre-registered verdicts per condition, pooled effects, moderators.

Reads ``<results_root>/<condition>/<strategy>/seed_<s>/results.json`` and writes
to ``--out_dir`` (default outputs/journal/analysis):

  tidy.csv                    one row per condition x strategy x seed
  summary.csv                 per condition x strategy: mean, cross-seed SD, BCa CI
                              (per-seed BCa endpoints averaged, pilot protocol), t CI
  VERDICTS.json               strict H1/H2/H3 per condition (thresholds unchanged),
                              Welch + Bonferroni (primary), paired t (secondary), MDE
  pooled_effects.json         random-effects pooling over the backbone x dataset grid
  moderators.json             H1 effect vs label entropy, H2 effect vs label imbalance
  template_ablation.json      post vs pre on the original adapter config
  practitioner_table.{md,csv,tex}
  figures/                    per-condition Pareto, FLOPs, N-sweep; forest plot
  REPORT.md                   human-readable digest
  legacy_comparison.json      only with --legacy_root (pilot parity check)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

from dmj import stats as S
from dmj.config import DEFAULT_RESULTS_ROOT, load_matrix, parse_condition

STRAT_ORDER = ["greedy", "beam4", "beam8", "nucleus", "sc_n5", "sc_n10", "sc_n20",
               "prior_subtract", "constrained", "constrained_prior"]
CELL = {"greedy": "D1", "beam4": "D2", "beam8": "D3", "nucleus": "D4", "sc_n5": "D5a", "sc_n10": "D5b",
        "sc_n20": "D5c", "prior_subtract": "D6", "constrained": "D7", "constrained_prior": "D8"}
GRID_BACKBONES = {"mistral7b", "llama31_8b", "qwen25_7b"}
GRID_DATASETS = {"sr_en", "pubhealth", "esnli"}
METRICS = ["accuracy", "macro_f1", "minority_f1_sum", "faithfulness", "keyword_consistency",
           "bertscore_f1", "rougeL", "flops_per_sample", "latency_p50", "invalid_rate"]


def load_results(results_root: str) -> tuple[list[dict], dict]:
    rows, per_ex = [], {}
    for path in sorted(glob.glob(os.path.join(results_root, "*", "*", "seed_*", "results.json"))):
        cond, strat = path.split(os.sep)[-4], path.split(os.sep)[-3]
        if cond.startswith("_") or "__" not in cond:
            continue
        with open(path) as f:
            r = json.load(f)
        seed = int(r["seed"])
        c, comp = r["classification"], r["compute"]
        rows.append({
            "condition": cond, "strategy": strat, "seed": seed,
            "backbone": r.get("backbone"), "dataset": r.get("dataset"), "template": r.get("template"),
            "accuracy": c["accuracy"], "macro_f1": c["macro_f1"], "minority_f1_sum": c["minority_f1_sum"],
            "invalid_rate": c.get("invalid_rate", 0.0), "faithfulness": r.get("faithfulness"),
            "faithfulness_pair": r.get("faithfulness_pair"), "keyword_consistency": r.get("keyword_consistency"),
            "keyword_consistency_tfidf": r.get("keyword_consistency_tfidf"),
            "bertscore_f1": r["rationale"].get("bertscore_f1"), "rougeL": r["rationale"].get("rougeL"),
            "flops_per_sample": comp["flops_per_sample"], "flops_per_sample_legacy": comp.get("flops_per_sample_legacy"),
            "latency_p50": comp.get("latency_p50"), "latency_p95": comp.get("latency_p95"),
            "avg_output_tokens": comp.get("avg_output_tokens"),
            **{f"f1_{k[3:]}": v for k, v in c.items() if k.startswith("f1_")},
            **{k: v for k, v in c.items() if k.startswith("p_pred_")},
            "_sc_curve": r.get("sc_curve"), "_log_prior": r.get("log_prior"),
        })
        preds = r["predictions"]
        per_ex[(cond, strat, seed)] = {"correct": np.array([p["correct"] for p in preds], float),
                                       "faithful": np.array([p["faithful"] for p in preds], float)}
    return rows, per_ex


def unit_summaries(results_root: str) -> dict:
    out = defaultdict(list)
    for p in glob.glob(os.path.join(results_root, "*", "_raw", "seed_*", "unit_summary.json")):
        with open(p) as f:
            out[p.split(os.sep)[-4]].append(json.load(f))
    return out


def _vals(rows, cond, strat, metric):
    rs = sorted((r for r in rows if r["condition"] == cond and r["strategy"] == strat and r.get(metric) is not None),
                key=lambda r: r["seed"])
    return [r["seed"] for r in rs], [float(r[metric]) for r in rs]


def _matched(rows, cond, a, b, metric):
    sa, va = _vals(rows, cond, a, metric)
    sb, vb = _vals(rows, cond, b, metric)
    common = sorted(set(sa) & set(sb))
    da, db = dict(zip(sa, va)), dict(zip(sb, vb))
    return [da[s] for s in common], [db[s] for s in common]


def summarize(rows, per_ex, n_boot):
    out = []
    for cond in sorted({r["condition"] for r in rows}):
        for strat in STRAT_ORDER:
            seeds, _ = _vals(rows, cond, strat, "accuracy")
            if not seeds:
                continue
            rec = {"condition": cond, "strategy": strat, "cell": CELL[strat], "n_seeds": len(seeds)}
            for m in METRICS + ["faithfulness_pair"]:
                _, v = _vals(rows, cond, strat, m)
                if v:
                    rec[f"{m}_mean"] = float(np.mean(v))
                    rec[f"{m}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            for m, key in (("accuracy", "correct"), ("faithfulness", "faithful")):
                cis = [S.bca_ci(per_ex[(cond, strat, s)][key], n_boot, seed=s) for s in seeds]
                rec[f"{m}_bca_lo"] = float(np.mean([c[0] for c in cis]))
                rec[f"{m}_bca_hi"] = float(np.mean([c[1] for c in cis]))
                _, v = _vals(rows, cond, strat, m)
                rec[f"{m}_tci_lo"], rec[f"{m}_tci_hi"] = S.t_ci(v)
            out.append(rec)
    return out


def verdicts(rows, summary, hyp) -> dict:
    alpha = hyp["alpha"]
    res = {}
    for cond in sorted({r["condition"] for r in rows}):
        sm = {s["strategy"]: s for s in summary if s["condition"] == cond}
        v: dict = {"n_seeds": {k: x["n_seeds"] for k, x in sm.items()}}
        if {"nucleus", "sc_n20"} <= sm.keys():
            d_acc = sm["sc_n20"]["accuracy_mean"] - sm["nucleus"]["accuracy_mean"]
            d_f = sm["sc_n20"]["faithfulness_mean"] - sm["nucleus"]["faithfulness_mean"]
            tests = {}
            for b in ("sc_n20", "sc_n5"):
                if b in sm:
                    for m in ("accuracy", "faithfulness"):
                        a_, b_ = _matched(rows, cond, "nucleus", b, m)
                        w = S.welch(a_, b_)
                        tests[f"nucleus_vs_{b}_{m}"] = {**w, "p_bonferroni": S.bonferroni(w["p"], 4),
                                                       "paired": S.paired(b_, a_)}
            sd = np.std(np.subtract(*_matched(rows, cond, "sc_n20", "nucleus", "accuracy")), ddof=1) \
                if sm["nucleus"]["n_seeds"] > 2 else float("nan")
            pooled_sd = math.sqrt((sm["sc_n20"]["accuracy_sd"] ** 2 + sm["nucleus"]["accuracy_sd"] ** 2) / 2)
            n = min(sm["sc_n20"]["n_seeds"], sm["nucleus"]["n_seeds"])
            v["H1"] = {
                "acc_gain_pp": 100 * d_acc, "faith_change_pp": 100 * d_f,
                "confirmed": bool(100 * d_acc >= hyp["h1_min_acc_gain_pp"] and (d_f < 0 or not hyp["h1_requires_faith_drop"])),
                "direction_ok": bool(d_acc > 0 and d_f < 0),
                "tests": tests,
                "mde_welch_bonf_pp": 100 * S.mde(pooled_sd, n, alpha / 4, hyp["power"]),
                "mde_paired_bonf_pp": 100 * S.mde(sd / math.sqrt(2), n, alpha / 4, hyp["power"]) if np.isfinite(sd) else None,
                "seeds_needed_welch_for_1p5pp": S.seeds_needed(0.015, pooled_sd, alpha / 4, hyp["power"]),
            }
        if {"greedy", "constrained_prior"} <= sm.keys():
            ratio = sm["constrained_prior"]["minority_f1_sum_mean"] / max(sm["greedy"]["minority_f1_sum_mean"], 1e-9)
            tests = {}
            for m in ("accuracy", "faithfulness", "minority_f1_sum", "macro_f1"):
                a_, b_ = _matched(rows, cond, "greedy", "constrained_prior", m)
                w = S.welch(a_, b_)
                tests[f"greedy_vs_constrained_prior_{m}"] = {**w, "p_bonferroni": S.bonferroni(w["p"], 2),
                                                            "paired": S.paired(b_, a_)}
            v["H2"] = {"minority_f1_ratio": ratio, "confirmed": bool(ratio >= hyp["h2_min_ratio"]),
                       "direction_ok": bool(ratio > 1.0), "tests": tests,
                       "macro_f1_gain_pp": 100 * (sm["constrained_prior"]["macro_f1_mean"] - sm["greedy"]["macro_f1_mean"])}
        pts = {s: (x["accuracy_mean"], x["faithfulness_mean"]) for s, x in sm.items()}
        if len(pts) >= 3:
            front = S.pareto_front(pts)
            a_max = max(pts, key=lambda s: pts[s][0])
            f_max = max(pts, key=lambda s: pts[s][1])
            v["H3"] = {"front": front, "argmax_accuracy": a_max, "argmax_faithfulness": f_max,
                       "confirmed": bool(len(front) >= hyp["h3_min_front_points"] and a_max != f_max)}
        res[cond] = v
    return res


def pooled(rows, conds) -> dict:
    """Random-effects pooling of per-condition paired effects (seed = unit of replication)."""
    effects = {
        "h1_acc_gain_pp": ("sc_n20", "nucleus", "accuracy", lambda a, b: 100 * (a - b)),
        "h1_faith_change_pp": ("sc_n20", "nucleus", "faithfulness", lambda a, b: 100 * (a - b)),
        "h2_log_minority_f1_ratio": ("constrained_prior", "greedy", "minority_f1_sum",
                                     lambda a, b: math.log(max(a, 1e-9) / max(b, 1e-9))),
        "d8_macro_f1_gain_pp": ("constrained_prior", "greedy", "macro_f1", lambda a, b: 100 * (a - b)),
        "d8_acc_gain_pp": ("constrained_prior", "greedy", "accuracy", lambda a, b: 100 * (a - b)),
        "d8_vs_sc20_acc_pp": ("constrained_prior", "sc_n20", "accuracy", lambda a, b: 100 * (a - b)),
    }
    out = {}
    for name, (a, b, m, fn) in effects.items():
        per = []
        for cond in conds:
            va, vb = _matched(rows, cond, a, b, m)
            d = [fn(x, y) for x, y in zip(va, vb)]
            if len(d) >= 2:
                per.append({"condition": cond, "effect": float(np.mean(d)),
                            "se": float(np.std(d, ddof=1) / math.sqrt(len(d))), "n": len(d)})
        re = S.random_effects([p["effect"] for p in per], [p["se"] for p in per])
        if name == "h2_log_minority_f1_ratio" and "pooled" in re:
            re["pooled_ratio"] = math.exp(re["pooled"])
            re["ci_ratio"] = [math.exp(x) for x in re["ci"]]
        out[name] = {"per_condition": per, "random_effects": re,
                     "exploratory_reml_hk": reml_hk_entry(name, per)}
    return out


def reml_hk_entry(name, per) -> dict:
    """Exploratory REML + Hartung-Knapp pooling (added after the DL estimator proved degenerate)."""
    ex = S.random_effects_reml_hk([p["effect"] for p in per], [p["se"] for p in per])
    if name == "h2_log_minority_f1_ratio" and "pooled" in ex:
        ex["pooled_ratio"] = math.exp(ex["pooled"])
        ex["ci_hk_ratio"] = [math.exp(x) for x in ex["ci_hk"]]
    return ex


def moderators(pool, us, rows) -> dict:
    ent, imb = {}, {}
    for cond, lst in us.items():
        e = [u["label_vote_entropy"] for u in lst if "label_vote_entropy" in u]
        if e:
            ent[cond] = float(np.mean(e))
        lp = lst[0].get("log_prior")
        if lp:
            p = np.exp(np.array(list(lp.values())))
            p = p / p.sum()
            imb[cond] = float(1 - (-(p * np.log(p + 1e-12)).sum() / math.log(len(p))))
    h1 = {p["condition"]: p["effect"] for p in pool["h1_acc_gain_pp"]["per_condition"]}
    h1f = {p["condition"]: p["effect"] for p in pool["h1_faith_change_pp"]["per_condition"]}
    h2 = {p["condition"]: p["effect"] for p in pool["h2_log_minority_f1_ratio"]["per_condition"]}
    c1 = sorted(set(h1) & set(ent))
    c2 = sorted(set(h2) & set(imb))
    return {
        "prediction": "H1 effects grow with N=1 label entropy; H2 effects grow with training-label imbalance",
        "h1_acc_vs_entropy": {**S.spearman([ent[c] for c in c1], [h1[c] for c in c1]),
                              "points": {c: [ent[c], h1[c]] for c in c1}},
        "h1_faith_drop_vs_entropy": {**S.spearman([ent[c] for c in c1], [-h1f.get(c, np.nan) for c in c1]),
                                     "points": {c: [ent[c], -h1f.get(c, np.nan)] for c in c1}},
        "h2_vs_imbalance": {**S.spearman([imb[c] for c in c2], [h2[c] for c in c2]),
                            "points": {c: [imb[c], h2[c]] for c in c2}},
        "entropy": ent, "imbalance": imb,
    }


def template_ablation(rows) -> dict:
    out = {}
    for cond in sorted({r["condition"] for r in rows}):
        b, d, t = parse_condition(cond)
        if t != "pre":
            continue
        post = f"{b}__{d}__post"
        res = {}
        for strat in STRAT_ORDER:
            for m in ("accuracy", "faithfulness", "macro_f1"):
                _, vpre = _vals(rows, cond, strat, m)
                _, vpost = _vals(rows, post, strat, m)
                if vpre and vpost:
                    w = S.welch(vpost, vpre)
                    res.setdefault(strat, {})[m] = {"post": float(np.mean(vpost)), "pre": float(np.mean(vpre)),
                                                    "pre_minus_post_pp": 100 * (np.mean(vpre) - np.mean(vpost)), **w}
        out[cond] = res
    return out


def practitioner(summary) -> list[dict]:
    rows = []
    for cond in sorted({s["condition"] for s in summary}):
        sm = {s["strategy"]: s for s in summary if s["condition"] == cond}
        if "greedy" not in sm:
            continue
        g_fl = sm["greedy"]["flops_per_sample_mean"]
        for metric in ("accuracy", "macro_f1", "minority_f1_sum", "faithfulness"):
            best = max(sm, key=lambda s: sm[s][f"{metric}_mean"])
            bv = sm[best][f"{metric}_mean"]
            near = [s for s in sm if sm[s][f"{metric}_mean"] >= bv - 0.005]
            cheap = min(near, key=lambda s: sm[s]["flops_per_sample_mean"])
            rows.append({"condition": cond, "optimize": metric, "best": f"{CELL[best]} {best}", "best_value": bv,
                         "best_rel_flops": sm[best]["flops_per_sample_mean"] / g_fl,
                         "cheapest_within_0.5pp": f"{CELL[cheap]} {cheap}",
                         "cheapest_value": sm[cheap][f"{metric}_mean"],
                         "cheapest_rel_flops": sm[cheap]["flops_per_sample_mean"] / g_fl})
    return rows


def figures(rows, summary, pool, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[analyze] matplotlib missing - skipping figures")
        return
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    conds = sorted({s["condition"] for s in summary})
    for cond in conds:
        sm = {s["strategy"]: s for s in summary if s["condition"] == cond}
        pts = {s: (x["accuracy_mean"], x["faithfulness_mean"]) for s, x in sm.items()}
        front = set(S.pareto_front(pts))
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        for s, (a, f) in pts.items():
            ax[0].scatter(a, f, s=60, marker="*" if s in front else "o",
                          color="#c0392b" if s in front else "#34495e")
            ax[0].annotate(CELL[s], (a, f), textcoords="offset points", xytext=(4, 4), fontsize=8)
        fr = sorted((pts[s] for s in front))
        if fr:
            ax[0].plot(*zip(*fr), "--", color="#c0392b", lw=1)
        ax[0].set(xlabel="accuracy", ylabel="NLI label support", title=f"{pretty_condition(cond)}: Pareto (H3)")
        for s, x in sm.items():
            ax[1].scatter(x["flops_per_sample_mean"], x["accuracy_mean"], s=50)
            ax[1].annotate(CELL[s], (x["flops_per_sample_mean"], x["accuracy_mean"]), fontsize=8,
                           textcoords="offset points", xytext=(4, 4))
        ax[1].set(xscale="log", xlabel="FLOPs / sample ($\\times10^{12}$)", ylabel="accuracy", title="compute")
        # within one decade matplotlib labels every minor tick, and the labels overlap:
        # label only 1-2-5 ticks, in units of 1e12
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        ax[1].xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e12:g}"))
        ax[1].xaxis.set_minor_formatter(NullFormatter())
        curves = [r["_sc_curve"] for r in rows if r["condition"] == cond and r["strategy"] == "sc_n20" and r["_sc_curve"]]
        if curves:
            Ns = [c["N"] for c in curves[0]]
            acc = np.array([[c["accuracy"] for c in cv] for cv in curves])
            fa = np.array([[c["faithfulness"] for c in cv] for cv in curves])
            ax[2].errorbar(Ns, acc.mean(0), yerr=acc.std(0, ddof=1) if len(acc) > 1 else None,
                           color="#2980b9", marker="o", label="accuracy")
            ax[2].set(xlabel="self-consistency N", ylabel="accuracy", title="H1 N-sweep (nested samples)")
            ax2 = ax[2].twinx()
            ax2.errorbar(Ns, fa.mean(0), yerr=fa.std(0, ddof=1) if len(fa) > 1 else None,
                         color="#e67e22", marker="s", label="label support")
            ax2.set_ylabel("NLI label support")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"{cond}.png"), dpi=150)
        plt.close(fig)
    forest_plot(pool, os.path.join(fig_dir, "forest_pooled_effects.png"))


EFFECT_TITLES = {
    "h1_acc_gain_pp": "H1: \u0394Acc, D5c \u2212 D4 (pp)",
    "h1_faith_change_pp": "H1: \u0394Support, D5c \u2212 D4 (pp)",
    "h2_log_minority_f1_ratio": "H2: log MinF1 ratio, D8 / D1",
    "d8_macro_f1_gain_pp": "\u0394Macro-F1, D8 \u2212 D1 (pp)",
    "d8_acc_gain_pp": "\u0394Acc, D8 \u2212 D1 (pp)",
    "d8_vs_sc20_acc_pp": "\u0394Acc, D8 \u2212 D5c (pp)",
}
BACKBONE_NAMES = {"mistral7b": "Mistral", "llama31_8b": "Llama", "qwen25_7b": "Qwen", "qwen25_14b": "Qwen-14B"}
TASK_NAMES = {"sr_en": "SR", "sr_en_imb": "SR-imb", "pubhealth": "PubHealth", "esnli": "e-SNLI"}


def pretty_condition(cond: str) -> str:
    """'llama31_8b__esnli__post' -> 'Llama / e-SNLI' (template appended only for rationale-first)."""
    parts = cond.split("__")
    if len(parts) != 3:
        return cond
    bb, task, tpl = parts
    out = f"{BACKBONE_NAMES.get(bb, bb)} / {TASK_NAMES.get(task, task)}"
    return out + (" / pre" if tpl == "pre" else "")


def forest_plot(pool, out_path):
    """Per-condition effects with the pre-specified DL estimate and, if present, the exploratory REML-HK one."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [k for k in pool if isinstance(pool[k], dict) and pool[k].get("per_condition")]
    if not names:
        return
    ncol = 3
    nrow = math.ceil(len(names) / ncol)
    n_per = max(len(pool[n]["per_condition"]) for n in names)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, (0.32 * n_per + 1.6) * nrow), squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    for i, (ax, n) in enumerate(zip(axes.flat, names)):
        per = pool[n]["per_condition"]
        y = np.arange(len(per))[::-1] + 2
        ax.errorbar([p["effect"] for p in per], y, xerr=[1.96 * p["se"] for p in per], fmt="o", ms=4,
                    color="#34495e")
        ticks, labels = list(y), [pretty_condition(p["condition"]) for p in per]
        re = pool[n]["random_effects"]
        if "pooled" in re:
            ax.errorbar([re["pooled"]], [1], xerr=[[re["pooled"] - re["ci"][0]], [re["ci"][1] - re["pooled"]]],
                        fmt="D", ms=5, color="#c0392b", capsize=3)
            ticks.append(1)
            labels.append("pooled DL (pre-specified)")
        ex = pool[n].get("exploratory_reml_hk", {})
        if "pooled" in ex:
            lo, hi = ex["ci_hk"]
            ax.errorbar([ex["pooled"]], [0], xerr=[[ex["pooled"] - lo], [hi - ex["pooled"]]],
                        fmt="s", ms=5, color="#2471a3", capsize=3)
            ticks.append(0)
            labels.append("pooled REML-HK (exploratory)")
        ax.axhline(1.5, color="lightgrey", lw=0.8)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_yticks(ticks, labels if i % ncol == 0 else [""] * len(labels), fontsize=8)
        ax.set_title(EFFECT_TITLES.get(n, n), fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def legacy_compare(rows, legacy_root: str, cond: str = "mistral7b__sr_en__post") -> dict:
    out = {}
    for strat in STRAT_ORDER:
        lv = defaultdict(list)
        for p in glob.glob(os.path.join(legacy_root, strat, "seed_*", "results.json")):
            with open(p) as f:
                r = json.load(f)
            lv["seed"].append(int(r["seed"]))
            lv["accuracy"].append(r["classification"]["accuracy"])
            lv["macro_f1"].append(r["classification"]["macro_f1"])
            if r.get("faithfulness") is not None:
                lv["faithfulness"].append(r["faithfulness"])
        if not lv["seed"]:
            continue
        rec = {"legacy_seeds": sorted(lv["seed"])}
        for m in ("accuracy", "macro_f1", "faithfulness"):
            seeds, vals = _vals(rows, cond, strat, m)
            sel = [v for s, v in zip(seeds, vals) if s in lv["seed"]]
            if lv[m] and sel:
                rec[m] = {"legacy": float(np.mean(lv[m])), "journal_same_seeds": float(np.mean(sel)),
                          "diff_pp": 100 * (np.mean(sel) - np.mean(lv[m]))}
        out[strat] = rec
    return out


def _write_csv(path, recs):
    if not recs:
        return
    keys = list(dict.fromkeys(k for r in recs for k in r if not k.startswith("_")))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in recs:
            w.writerow({k: r.get(k) for k in keys})


def pooled_report_lines(pool) -> list[str]:
    """REPORT.md section: registered DL pooling beside the exploratory REML-HK re-analysis."""
    L = ["## Pooled effects (random effects over the backbone x dataset grid, post-thinking)", "",
         "DL = registered DerSimonian-Laird (Wald CI). REML-HK = exploratory, not pre-registered: REML tau^2 with a "
         "Hartung-Knapp-Sidik-Jonkman CI on t(k-1). The log-ratio row is also shown back-transformed to a ratio.", "",
         "| effect | k | DL pooled | DL 95% CI | DL tau2 | I2 | REML-HK pooled | REML-HK 95% CI | p (HK) | REML tau2 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n, x in pool.items():
        if not isinstance(x, dict) or "random_effects" not in x:
            continue
        re, ex = x["random_effects"], x.get("exploratory_reml_hk", {})
        if not re.get("k"):
            continue
        row = (f"| {n} | {re['k']} | {re['pooled']:+.3f} | [{re['ci'][0]:+.3f}, {re['ci'][1]:+.3f}] | "
               f"{re.get('tau2', 0):.3g} | {re.get('I2', 0):.2f} | ")
        if "pooled" in ex:
            row += (f"{ex['pooled']:+.3f} | [{ex['ci_hk'][0]:+.3f}, {ex['ci_hk'][1]:+.3f}] | {ex['p_hk']:.3f} | "
                    f"{ex['tau2']:.3g} |")
        else:
            row += "- | - | - | - |"
        L.append(row)
        if n == "h2_log_minority_f1_ratio" and "pooled" in re:
            r = f"| (as ratio D8/D1) | | {math.exp(re['pooled']):.3f} | [{math.exp(re['ci'][0]):.3f}, {math.exp(re['ci'][1]):.3f}] | | | "
            r += (f"{math.exp(ex['pooled']):.3f} | [{math.exp(ex['ci_hk'][0]):.3f}, {math.exp(ex['ci_hk'][1]):.3f}] | | |"
                  if "pooled" in ex else "- | - | | |")
            L.append(r)
    if any(isinstance(x, dict) and x.get("random_effects", {}).get("tau2", 1) < 1e-3 * max(
            1e-12, np.var([p["effect"] for p in x.get("per_condition", [])] or [0])) for x in pool.values()):
        L += ["", "Note: for at least one effect the DL tau2 is <0.1% of the between-condition variance of the effects "
              "(near-zero within-condition SEs dominate the DL moment estimator). Read the REML-HK column for those rows."]
    return L


def report(ver, pool, mods, prac, out_dir) -> str:
    L = ["# Journal decoding study: analysis digest", "",
         "Strict pre-registered verdicts (thresholds unchanged from the pilot). "
         "Welch + Bonferroni is primary; paired t over matched seeds is secondary.", "",
         "| condition | seeds (D1) | H1 dAcc pp | H1 dFaith pp | H1 | H2 ratio | H2 | H3 front | H3 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c, v in ver.items():
        h1, h2, h3 = v.get("H1", {}), v.get("H2", {}), v.get("H3", {})
        L.append(f"| {c} | {v['n_seeds'].get('greedy', '-')} | {h1.get('acc_gain_pp', float('nan')):+.2f} | "
                 f"{h1.get('faith_change_pp', float('nan')):+.2f} | {'conf' if h1.get('confirmed') else 'rej'} | "
                 f"{h2.get('minority_f1_ratio', float('nan')):.3f} | {'conf' if h2.get('confirmed') else 'rej'} | "
                 f"{len(h3.get('front', []))} | {'conf' if h3.get('confirmed') else 'rej'} |")
    L += [""] + pooled_report_lines(pool)
    L += ["", "## Moderators (pre-registered direction: positive rho)", ""]
    for k in ("h1_acc_vs_entropy", "h1_faith_drop_vs_entropy", "h2_vs_imbalance"):
        L.append(f"- {k}: rho={mods[k]['rho']:.2f}, p={mods[k]['p']:.3f}, n={mods[k]['n']}")
    L += ["", "## Practitioner table", "", "| condition | optimise | best | rel. FLOPs | cheapest within 0.5 pp | rel. FLOPs |",
          "|---|---|---|---|---|---|"]
    for p in prac:
        L.append(f"| {p['condition']} | {p['optimize']} | {p['best']} ({p['best_value']:.4f}) | {p['best_rel_flops']:.1f}x | "
                 f"{p['cheapest_within_0.5pp']} ({p['cheapest_value']:.4f}) | {p['cheapest_rel_flops']:.1f}x |")
    text = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "practitioner_table.md"), "w") as f:
        f.write("\n".join(L[L.index("## Practitioner table"):]) + "\n")
    with open(os.path.join(out_dir, "REPORT.md"), "w") as f:
        f.write(text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--out_dir", default="outputs/journal/analysis")
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--n_boot", type=int, default=None)
    ap.add_argument("--legacy_root", default=None,
                    help="pilot results dir (e.g. outputs/decoding_bench/sft_rationale) for a parity check")
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    hyp = matrix["hypotheses"]
    os.makedirs(args.out_dir, exist_ok=True)

    rows, per_ex = load_results(args.results_root)
    if not rows:
        print(f"[analyze] no results under {args.results_root}")
        return 1
    print(f"[analyze] {len(rows)} result files, {len({r['condition'] for r in rows})} conditions")
    summary = summarize(rows, per_ex, args.n_boot or hyp["bootstrap_resamples"])
    ver = verdicts(rows, summary, hyp)
    grid = [c for c in sorted({r["condition"] for r in rows})
            if parse_condition(c)[0] in GRID_BACKBONES and parse_condition(c)[1] in GRID_DATASETS
            and parse_condition(c)[2] == "post"]
    pool = pooled(rows, grid)
    mods = moderators(pooled(rows, sorted({r["condition"] for r in rows if r["template"] == "post"})),
                      unit_summaries(args.results_root), rows)
    abl = template_ablation(rows)
    prac = practitioner(summary)

    _write_csv(os.path.join(args.out_dir, "tidy.csv"), rows)
    _write_csv(os.path.join(args.out_dir, "summary.csv"), summary)
    _write_csv(os.path.join(args.out_dir, "practitioner_table.csv"), prac)
    for name, obj in (("VERDICTS.json", ver), ("pooled_effects.json", {"grid_conditions": grid, **pool}),
                      ("moderators.json", mods), ("template_ablation.json", abl)):
        with open(os.path.join(args.out_dir, name), "w") as f:
            json.dump(obj, f, indent=1)
    with open(os.path.join(args.out_dir, "practitioner_table.tex"), "w") as f:
        f.write("\\begin{tabular}{llllll}\n\\toprule\nCondition & Optimise & Best & FLOPs & Cheapest ($\\le$0.5pp) & FLOPs\\\\\n\\midrule\n")
        for p in prac:
            f.write(f"{p['condition'].replace('_', chr(92) + '_')} & {p['optimize'].replace('_', ' ')} & {p['best'].split()[0]} & "
                    f"{p['best_rel_flops']:.1f}$\\times$ & {p['cheapest_within_0.5pp'].split()[0]} & "
                    f"{p['cheapest_rel_flops']:.1f}$\\times$\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    if args.legacy_root:
        with open(os.path.join(args.out_dir, "legacy_comparison.json"), "w") as f:
            json.dump(legacy_compare(rows, args.legacy_root), f, indent=1)
    figures(rows, summary, pool, args.out_dir)
    print(report(ver, pool, mods, prac, args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
