"""LaTeX tables for the post hoc robustness checks (Appendix S4).

    python3 scripts/paper_tables/robustness_tables.py \
        outputs/journal/analysis_robustness tables [server_dir]

Reads robustness.json (dmj.robustness) and, if present, judge_robustness.json
(dmj.judge_robustness); writes tables/rev_scgreedy_agree.tex, tables/rev_perclass.tex and
tables/rev_judge_robust.tex. If server_dir is given (the folder with calibration.json,
kept_rationale.json and temperature_sweep.json from dmj.calibration, dmj.kept_rationale and
dmj.temperature_sweep), also writes tables/rev_calibration.tex, tables/rev_kept.tex and
tables/rev_tsweep.tex.
"""
import json
import os
import sys

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
R = json.load(open(os.path.join(src, "robustness.json")))
BB = {"mistral7b": "Mistral", "llama31_8b": "Llama", "qwen25_7b": "Qwen", "qwen25_14b": "Qwen-14B"}
TK = {"sr_en": "SR", "pubhealth": "PubHealth", "esnli": "e-SNLI", "sr_en_imb": "SR-imb"}
ORDER = [f"{b}__{t}" for t in ("sr_en", "pubhealth", "esnli") for b in ("mistral7b", "llama31_8b", "qwen25_7b")]
POST = ORDER + ["qwen25_14b__sr_en", "mistral7b__sr_en_imb"]


def name(c):
    b, t = c.split("__")[:2]
    return f"{BB[b]} / {TK[t]}"


# ---- Table: SC-20 vote vs greedy label -------------------------------------------------
L = [r"\begin{tabular}{l c c c @{\quad} c c c}", r"\toprule",
     r"& \multicolumn{3}{c}{\textbf{Label-first}} & \multicolumn{3}{c}{\textbf{Rationale-first}} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"\textbf{Condition} & agree & plurality & zero & agree & plurality & zero \\", r"\midrule"]
for c in POST:
    a = R["sc_greedy"][c + "__post"]["mean"]
    row = f"{name(c)} & {100*a['agree']:.1f} & {100*a['greedy_is_plurality']:.1f} & {a['greedy_zero_votes_total']}"
    pc = c + "__pre"
    if pc in R["sc_greedy"]:
        p = R["sc_greedy"][pc]["mean"]
        row += f" & {100*p['agree']:.1f} & {100*p['greedy_is_plurality']:.1f} & {p['greedy_zero_votes_total']}"
    else:
        row += " & & & "
    L.append(row + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(dst, "rev_scgreedy_agree.tex"), "w").write("\n".join(L) + "\n")

# ---- Table: per-class shares and support under D1 / D8 ------------------------------------
SH = {"negative": r"\textsc{neg}", "neutral": r"\textsc{neu}", "positive": r"\textsc{pos}",
      "true": r"\textsc{true}", "false": r"\textsc{false}", "mixture": r"\textsc{mix}", "unproven": r"\textsc{unprov}"}
L = [r"\begin{tabular}{l l c c c c c c}", r"\toprule",
     r"& & \multicolumn{2}{c}{\textbf{Prior / test share}} & \multicolumn{2}{c}{\textbf{Shown share}} & \multicolumn{2}{c}{\textbf{Support}} \\",
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
     r"\textbf{Condition} & \textbf{Label} & train & test & D1 & D8 & D1 & D8 \\", r"\midrule"]
for t in ("sr_en", "pubhealth"):
    for b in ("mistral7b", "llama31_8b", "qwen25_7b"):
        c = f"{b}__{t}__post"
        k, pc = R["calib"][c], R["per_class"][c]
        for i, y in enumerate(k["labels"]):
            g, d = pc["greedy"][y], pc["constrained_prior"][y]
            f = lambda v: "--" if v is None else f"{100*v:.1f}"
            lead = name(c) if i == 0 else ""
            L.append(f"{lead} & {SH[y]} & {100*k['train_prior'][i]:.1f} & {100*k['test_share'][i]:.1f} & "
                     f"{100*k['greedy_share'][i]:.1f} & {100*k['d8_share'][i]:.1f} & {f(g['supp'])} & {f(d['supp'])} \\\\")
        m = pc["d8_moved_to_nonmajority"]
        L.append(rf"& \emph{{moved by D8}} & & & & {100*m['share_of_items']:.1f} & {100*m['greedy_nonmajority_support']:.1f}$^\dagger$ & {100*m['support']:.1f} \\")
        L.append(r"\addlinespace[2pt]")
    L.append(r"\midrule" if t == "sr_en" else "")
L = [x for x in L if x]
if L[-1] == r"\addlinespace[2pt]":
    L.pop()
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(dst, "rev_perclass.tex"), "w").write("\n".join(L) + "\n")

# ---- Table: judge and verbalization robustness ---------------------------------------------
jp = os.path.join(src, "judge_robustness.json")
if os.path.exists(jp):
    J = json.load(open(jp))
    tags = ["base/V1", "base/V2", "base/V3", "large/V1", "roberta/V1"]
    lab = {"base/V1": "study judge, V1", "base/V2": "study judge, V2", "base/V3": "study judge, V3",
           "large/V1": "DeBERTa-v3-large, V1", "roberta/V1": "RoBERTa-large, V1"}
    CT = [("D5c-D4", "pubhealth"), ("D8-D1", "sr_en"), ("D8-D1", "pubhealth"), ("D3-D1", "sr_en"), ("D3-D1", "esnli")]
    ref = J["models"]["base/V1"]
    L = [r"\begin{tabular}{l c c c c c c c c c}", r"\toprule",
         r"& \multicolumn{3}{c}{\textbf{D1 support (\%)}} & \multicolumn{5}{c}{\textbf{Contrast (pp), mean of 3 backbones}} & \textbf{Signs} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}",
         r"\textbf{Judge, verbalization} & SR & PubH. & e-SNLI & D5c$-$D4 PubH. & D8$-$D1 SR & D8$-$D1 PubH. & D3$-$D1 SR & D3$-$D1 e-SNLI & \textbf{agree} \\",
         r"\midrule"]
    conds = [c + "__post" for c in ORDER]
    for tg in tags:
        M = J["models"][tg]
        sup = []
        for t in ("sr_en", "pubhealth", "esnli"):
            cs = [c for c in conds if c.split("__")[1] == t]
            sup.append(sum(M[c]["support"]["D1"] for c in cs) / 3 * 100)
        ctv = []
        for ct, t in CT:
            cs = [c for c in conds if c.split("__")[1] == t]
            ctv.append(sum(M[c]["contrasts_pp"][ct] for c in cs) / 3)
        agree = tot = 0
        for c in conds:
            for ct in ("D5c-D4", "D8-D1", "D3-D1"):
                r0, r1 = ref[c]["contrasts_pp"][ct], M[c]["contrasts_pp"][ct]
                if abs(r0) < 0.5:          # near-null reference contrasts carry no sign
                    continue
                tot += 1
                agree += (r0 > 0) == (r1 > 0)
        L.append(f"{lab[tg]} & " + " & ".join(f"{v:.1f}" for v in sup) + " & "
                 + " & ".join(f"${v:+.1f}$" for v in ctv) + f" & {agree}/{tot} \\\\")
    L += [r"\midrule", r"& \multicolumn{9}{l}{\emph{Human study round 2: PPV / NPV on model items; false support on label swaps}} \\",
          r"\cmidrule(lr){2-10}",
          r"& \multicolumn{3}{c}{SR} & \multicolumn{3}{c}{e-SNLI} & \multicolumn{3}{c}{PubHealth} \\"]
    for tg in tags:
        H = J["human"][tg]
        cells = []
        for t in ("sr_en", "esnli", "pubhealth"):
            h = H[t]
            fmt = lambda v: "--" if v is None else f"{v + 1e-9:.2f}"   # round half up, as in Table human2
            cells.append(rf"\multicolumn{{3}}{{c}}{{{fmt(h['ppv'])} / {fmt(h['npv'])} / {fmt(h['swap_false_support'])}}}")
        L.append(f"{lab[tg]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(dst, "rev_judge_robust.tex"), "w").write("\n".join(L) + "\n")

# ---- adaptive self-consistency on the cached nested samples (adaptive_sc.json) ----------
ap_ = os.path.join(src, "adaptive_sc.json")
if os.path.exists(ap_):
    A = json.load(open(ap_))["conditions"]
    L = [r"\begin{tabular}{l c c c c @{\quad} c c c c}", r"\toprule",
         r"& \multicolumn{4}{c}{\textbf{Label-first}} & \multicolumn{4}{c}{\textbf{Rationale-first}} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"\textbf{Condition} & $\bar n$ & $\Delta$Acc & $\Delta$Supp & $\Delta$Acc$_{\text{D1}}$ & $\bar n$ & $\Delta$Acc & $\Delta$Supp & $\Delta$Acc$_{\text{D1}}$ \\",
         r"\midrule"]
    def cells_(c):
        if c not in A:
            return " & & & & "
        m = A[c]["0.95"]["mean"]
        return (f" & {m['samples']:.1f} & ${m['acc_minus_sc20_pp']:+.2f}$ & ${m['supp_minus_sc20_pp']:+.2f}$"
                f" & ${m['acc_minus_greedy_pp']:+.2f}$")
    for c in POST:
        L.append(name(c) + cells_(c + "__post") + cells_(c + "__pre") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(dst, "rev_adaptive.tex"), "w").write("\n".join(L) + "\n")

# ---- server analyses ---------------------------------------------------------------------
srv = sys.argv[3] if len(sys.argv) > 3 else None
if srv:
    import numpy as np
    C = json.load(open(os.path.join(srv, "calibration.json")))
    L = [r"\begin{tabular}{l c c c @{\quad} c c c @{\quad} c c @{\quad} c c}", r"\toprule",
         r"& \multicolumn{3}{c}{\textbf{ECE}} & \multicolumn{3}{c}{\textbf{Brier}} & \multicolumn{2}{c}{\textbf{NLL}} & \multicolumn{2}{c}{\textbf{Temp.\ scaled}} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
         r"\textbf{Condition} & $\beta{=}0$ & $\beta{=}1$ & $\beta^\ast$ & $\beta{=}0$ & $\beta{=}1$ & $\beta^\ast$ & $\beta{=}0$ & $\beta{=}1$ & $T^\ast$ & ECE \\",
         r"\midrule"]
    def bstar(v, m):
        xs = [x["beta"][f"{x['beta_star']:g}"][m] for x in v["per_seed"].values() if "beta_star" in x]
        return float(np.mean(xs)) if xs else None
    for c in POST:
        v = C.get(c + "__post")
        if not v:
            continue
        m0, m1 = v["mean"]["0"], v["mean"]["1"]
        f = lambda x: "--" if x is None else f"{x:.3f}"
        ts = v.get("temp_scaled", {})
        L.append(f"{name(c)} & {m0['ece']:.3f} & {m1['ece']:.3f} & {f(bstar(v, 'ece'))} & {m0['brier']:.3f} & {m1['brier']:.3f} & "
                 f"{f(bstar(v, 'brier'))} & {m0['nll']:.3f} & {m1['nll']:.3f} & {v.get('temperature_median', float('nan')):.2f} & {f(ts.get('ece'))} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(dst, "rev_calibration.tex"), "w").write("\n".join(L) + "\n")

    K = json.load(open(os.path.join(srv, "kept_rationale.json")))
    RU = ["last", "random", "mbr", "shortest", "longest", "oracle"]
    L = [r"\begin{tabular}{l l c " + "c" * len(RU) + "}", r"\toprule",
         r"& & \textbf{First} & \multicolumn{" + str(len(RU)) + r"}{c}{\textbf{Change from first-match (pp)}} \\",
         r"\cmidrule(lr){4-" + str(3 + len(RU)) + "}",
         r"\textbf{Condition} & \textbf{Tmpl.} & \textbf{supp.\ (\%)} & last & random & MBR & shortest & longest & oracle$^\ast$ \\", r"\midrule"]
    for tm in ("post", "pre"):
        for c in (ORDER if tm == "pre" else POST):
            v = K.get(f"{c}__{tm}")
            if not v:
                continue
            d = v["vs_first_pp"]["20"]
            cells = []
            for r in RU:
                lo, hi = d[r]["ci95_pp"]
                star = "" if (lo <= 0 <= hi) or r == "oracle" else r"$^\dagger$"
                cells.append(f"${d[r]['diff_pp']:+.1f}${star}")
            L.append(f"{name(c)} & {tm} & {100*v['mean']['20']['first']:.1f} & " + " & ".join(cells) + r" \\")
        if tm == "post":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(dst, "rev_kept.tex"), "w").write("\n".join(L) + "\n")

    TS = json.load(open(os.path.join(srv, "temperature_sweep.json")))
    sets = list(next(iter(TS.values()))["settings"])
    L = [r"\begin{tabular}{l c c c c c c c}", r"\toprule",
         r"& \multicolumn{3}{c}{\textbf{Accuracy minus greedy (pp), mean of 9}} & \textbf{SC-20 $-$ greedy} & \textbf{Agree} & \textbf{Entropy} & \textbf{Zero} \\",
         r"\cmidrule(lr){2-4}",
         r"\textbf{$T$, top-$p$} & D4 & SC-5 & SC-20 & \textbf{[min, max]} & \textbf{(\%)} & & \textbf{votes} \\", r"\midrule"]
    for st in sets:
        rows = [v["settings"][st] for v in TS.values()]
        T, p = st[1:].split("_p")
        d4 = np.mean([100 * (r["acc_N1"] - r["acc_greedy"]) for r in rows])
        s5 = np.mean([r["sc_minus_greedy_pp_N5"] for r in rows])
        s20 = [r["sc_minus_greedy_pp_N20"] for r in rows]
        mark = r"$^\ddagger$" if (T, p) == ("0.7", "0.9") else ""
        L.append(f"{T}, {p}{mark} & ${d4:+.2f}$ & ${s5:+.2f}$ & ${np.mean(s20):+.2f}$ & [${min(s20):+.2f}$, ${max(s20):+.2f}$] & "
                 f"{100*np.mean([r['agree_sc20_greedy'] for r in rows]):.1f} & {np.mean([r['vote_entropy'] for r in rows]):.3f} & "
                 f"{sum(r['greedy_zero_votes'] for r in rows)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(dst, "rev_tsweep.tex"), "w").write("\n".join(L) + "\n")
print("tables written")
