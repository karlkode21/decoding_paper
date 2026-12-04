"""Figure 2 of the revision: every grid condition in the accuracy--support plane relative to greedy.

Reads outputs/journal/analysis/summary.csv; writes figures/journal/summary_tradeoffs.{pdf,png}.
    python scripts/dmj/summary_figure.py
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "outputs/journal/analysis/summary.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "figures/journal/summary_tradeoffs"
S = pd.read_csv(src)
GRID_B = ["mistral7b", "llama31_8b", "qwen25_7b"]
TASKS = {"sr_en": ("SR", "o"), "pubhealth": ("PubHealth", "s"), "esnli": ("e-SNLI", "^")}
CELLS = [("beam8", "Beam-8 (D3)", "#2a78d6"), ("sc_n20", "SC-20 (D5c)", "#eb6834"),
         ("constrained_prior", "Prior-sub. + constraint (D8)", "#1baf7a")]
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e0"

plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "sans-serif"})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharex=True, sharey=True)
for ax, tmpl, title in ((axes[0], "post", "Label-first template (pre-specified)"),
                        (axes[1], "pre", "Rationale-first template (8 of 9 post hoc)")):
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    for b in GRID_B:
        for t, (tname, mk) in TASKS.items():
            cond = f"{b}__{t}__{tmpl}"
            sub = S[S.condition == cond].set_index("strategy")
            if "greedy" not in sub.index:
                continue
            g = sub.loc["greedy"]
            for st, lab, col in CELLS:
                r = sub.loc[st]
                ax.scatter(100 * (r.accuracy_mean - g.accuracy_mean), 100 * (r.faithfulness_mean - g.faithfulness_mean),
                           marker=mk, s=34, c=col, edgecolors="white", linewidths=1.2, zorder=3)
    ax.margins(0.08)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_xlabel("Accuracy change vs. greedy (pp)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.98, 0.97, "better on both", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=MUTED)
axes[0].set_ylabel("NLI label support change vs. greedy (pp)")
h = [plt.Line2D([], [], ls="", marker="o", ms=6, mfc=c, mec="white", label=l) for _, l, c in CELLS]
h += [plt.Line2D([], [], ls="", marker=m, ms=6, mfc="#9a9a96", mec="white", label=n) for n, m in TASKS.values()]
fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, fontsize=7.5, handletextpad=0.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=200)
print("wrote", out)
