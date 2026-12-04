"""Write the LaTeX bodies of the revision-appendix tables from the revision JSON outputs.

Reads (whichever exist) from --analysis_dir:
  item_bootstrap.json, support_crossfit.json, beta_sweep.json, rerank.json, judge_audit.json
and writes tables/rev_*.tex, which main.tex picks up with \\IfFileExists. Missing inputs are
skipped, so the paper keeps its blue placeholder for that table.

    PYTHONPATH=scripts python -m dmj.revision_tables --analysis_dir outputs/journal/analysis --out_dir tables
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

BB = {"mistral7b": "Mistral", "llama31_8b": "Llama", "qwen25_7b": "Qwen", "qwen25_14b": "Qwen-14B"}
DS = {"sr_en": "SR", "sr_en_imb": "SR-imb", "pubhealth": "PubHealth", "esnli": "e-SNLI"}
ORDER_DS = ["sr_en", "sr_en_imb", "pubhealth", "esnli"]
ORDER_BB = ["mistral7b", "llama31_8b", "qwen25_7b", "qwen25_14b"]
PRESPEC_PRE = "mistral7b__sr_en__pre"


def name(cond: str) -> str:
    b, d, t = cond.split("__")
    star = "$^\\ast$" if (t == "pre" and cond != PRESPEC_PRE) else ""
    return f"{BB.get(b, b)} / {DS.get(d, d)} / {t}{star}"


def order(conds):
    def k(c):
        b, d, t = c.split("__")
        return (t != "post", ORDER_DS.index(d) if d in ORDER_DS else 9, ORDER_BB.index(b) if b in ORDER_BB else 9)
    return sorted(conds, key=k)


def ci(x, fmt="{:+.2f}"):
    return f"[{fmt.format(x[0])}, {fmt.format(x[1])}]"


def write(path, body):
    import re
    body = re.sub(r"(?<![\w$.{])([+-]?\d+\.\d+)(?![\w$}])", r"$\1$", body)
    with open(path, "w") as f:
        f.write(body)
    print("wrote", path)


def item_bootstrap(d, out):
    c = d["conditions"]
    rows = []
    for cond in order(c):
        r = c[cond]
        p, a, b = r["point"], r["items"]["ci95"], r["items_seeds"]["ci95"]
        rows.append(f"{name(cond)} & {p['dAcc_sc20_minus_nucleus_pp']:+.2f} & {ci(a['dAcc_sc20_minus_nucleus_pp'])} & "
                    f"{ci(b['dAcc_sc20_minus_nucleus_pp'])} & {ci(b['dSupp_sc20_minus_nucleus_pp'])} & "
                    f"{p['minf1_ratio_d8_over_d1']:.3f} & {ci(b['minf1_ratio_d8_over_d1'], '{:.3f}')} & "
                    f"{r['items_seeds']['H1']} & {r['items_seeds']['H2']} \\\\")
    write(os.path.join(out, "rev_item_bootstrap.tex"),
          "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{l c c c c c c c c}\n\\toprule\n"
          "& \\multicolumn{4}{c}{\\textbf{H1: D5c $-$ D4 (pp)}} & \\multicolumn{2}{c}{\\textbf{H2: MinF1 ratio}} & "
          "\\multicolumn{2}{c}{\\textbf{Reading}} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
          "\\textbf{Condition} & $\\Delta$Acc & items & items + seeds & $\\Delta$Supp, items + seeds & ratio & "
          "items + seeds & H1 & H2 \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n")
    rows = []
    for cond in order(c):
        L = c[cond]["label_standardised_support"]
        cells = []
        for key in ("sc_n20_vs_nucleus", "constrained_prior_vs_greedy", "beam8_vs_greedy"):
            v = L[key]
            cells.append(f"{v['raw_pp']:+.2f} & {v['standardised_pp']:+.2f} {ci(v['standardised_ci95'])}")
        rows.append(f"{name(cond)} & " + " & ".join(cells) + " \\\\")
    write(os.path.join(out, "rev_label_std.tex"),
          "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{l c c c c c c}\n\\toprule\n"
          "& \\multicolumn{2}{c}{\\textbf{SC-20 vs.\\ nucleus}} & \\multicolumn{2}{c}{\\textbf{D8 vs.\\ greedy}} & "
          "\\multicolumn{2}{c}{\\textbf{Beam-8 vs.\\ greedy}} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
          "\\textbf{Condition} & raw & standardized [95\\% CI] & raw & standardized [95\\% CI] & raw & standardized [95\\% CI] \\\\\n"
          "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n")


def crossfit(d, out):
    summ = d.get("_summary", {})
    rows = []
    for cond in order([k for k in d if not k.startswith("_")]):
        r = d[cond]
        rows.append(f"{name(cond)} & {len(r['units'])} & {r['mean_pred_pp']:+.2f} & {r['mean_obs_pp']:+.2f} & "
                    f"{r['obs_minus_pred_pp']:+.2f} {ci(r['obs_minus_pred_ci95'])} \\\\")
    foot = ""
    if summ:
        foot = ("\\midrule\n\\multicolumn{5}{l}{Pre-specified: $r{=}" + f"{summ.get('pearson_r_prespecified', float('nan')):.2f}"
                + "$, MAE " + f"{summ.get('mae_pp_prespecified', float('nan')):.2f}" + "~pp, CI covers 0 in "
                + f"{summ.get('n_ci_covers_zero_prespecified', '?')}" + "; post hoc: $r{=}"
                + f"{summ.get('pearson_r_posthoc_pre', float('nan')):.2f}" + "$, MAE "
                + f"{summ.get('mae_pp_posthoc_pre', float('nan')):.2f}" + "~pp.} \\\\\n")
    write(os.path.join(out, "rev_crossfit.tex"),
          "\\begin{tabular}{l c c c c}\n\\toprule\n\\textbf{Condition} & $n$ & \\textbf{Pred.} & \\textbf{Obs.} & "
          "\\textbf{Obs.\\ $-$ pred.\\ [95\\% CI]} \\\\\n\\midrule\n" + "\n".join(rows) + "\n" + foot +
          "\\bottomrule\n\\end{tabular}\n")


def beta(d, out):
    by = defaultdict(list)
    for key, r in d.items():
        by[key.split("/")[0]].append(r)
    rows = []
    for cond in order(by):
        rs = by[cond]
        sel = [r["selected"]["macro_f1"] for r in rs]
        b1 = [r["selected"]["beta_1"] for r in rs]
        g = [r["greedy"] for r in rs]
        m = lambda xs: float(np.mean(xs))
        bstar = float(np.median([x["beta"] for x in sel]))
        rows.append(
            f"{name(cond)} & {bstar:.2f} & "
            f"{100 * m([x['accuracy'] - y['accuracy'] for x, y in zip(sel, g)]):+.2f} & "
            f"{m([x['minority_f1_sum'] / y['minority_f1_sum'] if y['minority_f1_sum'] else np.nan for x, y in zip(sel, g)]):.3f} & "
            f"{100 * m([x['support'] - y['support'] for x, y in zip(sel, g)]):+.2f} & "
            f"{100 * m([x['accuracy'] - y['accuracy'] for x, y in zip(b1, g)]):+.2f} & "
            f"{m([x['minority_f1_sum'] / y['minority_f1_sum'] if y['minority_f1_sum'] else np.nan for x, y in zip(b1, g)]):.3f} & "
            f"{100 * m([x['support'] - y['support'] for x, y in zip(b1, g)]):+.2f} \\\\")
    write(os.path.join(out, "rev_beta.tex"),
          "\\begin{tabular}{l c c c c c c c}\n\\toprule\n& & \\multicolumn{3}{c}{\\textbf{D8 at $\\beta^\\ast$}} & "
          "\\multicolumn{3}{c}{\\textbf{D8 at $\\beta{=}1$}} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
          "\\textbf{Condition} & $\\beta^\\ast$ & $\\Delta$Acc & MinF1 ratio & $\\Delta$Supp & $\\Delta$Acc & MinF1 ratio & "
          "$\\Delta$Supp \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def rerank(d, out):
    rows = []
    for cond in order(d):
        v = d[cond]["vs_greedy"]
        cells = []
        for c in ("mbr5", "mbr20", "jwv20"):
            if c in v:
                cells.append(f"{v[c]['accuracy']['diff_pp']:+.2f} & {v[c]['support']['diff_pp']:+.2f}")
            else:
                cells.append("-- & --")
        rows.append(f"{name(cond)} & " + " & ".join(cells) + " \\\\")
    write(os.path.join(out, "rev_rerank.tex"),
          "\\begin{tabular}{l c c c c c c}\n\\toprule\n& \\multicolumn{2}{c}{\\textbf{MBR-5}} & "
          "\\multicolumn{2}{c}{\\textbf{MBR-20}} & \\multicolumn{2}{c}{\\textbf{JWV-20}} \\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n\\textbf{Condition} & $\\Delta$Acc & $\\Delta$Supp & "
          "$\\Delta$Acc & $\\Delta$Supp & $\\Delta$Acc & $\\Delta$Supp \\\\\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")


def judge(d, out):
    rows = []
    for ds in [x for x in ORDER_DS if x in d]:
        r = d[ds]
        rows.append(f"{DS[ds]} & {r['n']} & {r['gold_support']:.3f} & {r['wrong_support']:.3f} & {r['label_id_acc']:.3f} \\\\")
    write(os.path.join(out, "rev_judge.tex"),
          "\\begin{tabular}{l c c c c}\n\\toprule\n\\textbf{Task} & $n$ & \\textbf{Gold label entailed} & "
          "\\textbf{Wrong label entailed} & \\textbf{Label recovered} \\\\\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis_dir", default="outputs/journal/analysis")
    ap.add_argument("--out_dir", default="tables")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for fn, f in (("item_bootstrap.json", item_bootstrap), ("support_crossfit.json", crossfit),
                  ("beta_sweep.json", beta), ("rerank.json", rerank), ("judge_audit.json", judge)):
        p = os.path.join(args.analysis_dir, fn)
        if os.path.exists(p):
            with open(p) as fh:
                f(json.load(fh), args.out_dir)
        else:
            print("missing", p, "- table left as placeholder")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
