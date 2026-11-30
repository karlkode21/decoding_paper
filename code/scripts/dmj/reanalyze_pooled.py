"""Exploratory REML + Hartung-Knapp re-pooling of an existing pooled_effects.json.

Not pre-registered. The registered DerSimonian-Laird estimates are left untouched; this reads the
per-condition effects and SEs that analyze.py already wrote and pools them again, so it runs without
the raw results tree:

  python -m dmj.reanalyze_pooled --in outputs/analysis/pooled_effects.json
  -> outputs/analysis/pooled_effects_reml_hk.json
  -> outputs/analysis/figures/forest_pooled_effects.png (DL and REML-HK pooled rows)
  -> the "Pooled effects" section of outputs/analysis/REPORT.md, if present, rewritten in place
"""

from __future__ import annotations

import argparse
import json
import os

from dmj.analyze import forest_plot, pooled_report_lines, reml_hk_entry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default="outputs/journal/analysis/pooled_effects.json")
    ap.add_argument("--out", default=None, help="default: pooled_effects_reml_hk.json next to --in")
    ap.add_argument("--no_figure", action="store_true", help="skip redrawing the forest plot")
    args = ap.parse_args()
    with open(args.inp) as f:
        pool = json.load(f)
    out = {"note": "exploratory, not pre-registered: REML tau^2, Hartung-Knapp-Sidik-Jonkman CI",
           "grid_conditions": pool.get("grid_conditions")}
    for name, obj in pool.items():
        if isinstance(obj, dict) and "per_condition" in obj:
            out[name] = {"dl_registered": obj["random_effects"],
                         "reml_hk": reml_hk_entry(name, obj["per_condition"])}
    path = args.out or os.path.join(os.path.dirname(args.inp), "pooled_effects_reml_hk.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    for name, v in out.items():
        if isinstance(v, dict) and "reml_hk" in v:
            r, d = v["reml_hk"], v["dl_registered"]
            print(f"{name:26s} DL {d['pooled']:+.3f} [{d['ci'][0]:+.3f},{d['ci'][1]:+.3f}] tau2={d['tau2']:.3g} | "
                  f"REML-HK {r['pooled']:+.3f} [{r['ci_hk'][0]:+.3f},{r['ci_hk'][1]:+.3f}] p={r['p_hk']:.3g} "
                  f"tau2={r['tau2']:.3g} q={r['q_hk']:.2f} adhoc=[{r['ci_hk_adhoc'][0]:+.3f},{r['ci_hk_adhoc'][1]:+.3f}]")
    print(f"[reanalyze_pooled] wrote {path}")
    merged = {n: {**pool[n], "exploratory_reml_hk": out[n]["reml_hk"]} for n in out if isinstance(out[n], dict)
              and "reml_hk" in out[n]}
    rep = os.path.join(os.path.dirname(args.inp), "REPORT.md")
    if os.path.exists(rep):
        with open(rep) as f:
            text = f.read()
        start = text.find("## Pooled effects")
        end = text.find("\n## ", start + 1) if start >= 0 else -1
        if start >= 0:
            section = "\n".join(pooled_report_lines(merged)) + "\n"
            text = text[:start] + section + (text[end:] if end >= 0 else "")
            with open(rep, "w") as f:
                f.write(text)
            print(f"[reanalyze_pooled] updated pooled section of {rep}")
    if not args.no_figure:
        fig_path = os.path.join(os.path.dirname(path), "figures", "forest_pooled_effects.png")
        os.makedirs(os.path.dirname(fig_path), exist_ok=True)
        forest_plot(merged, fig_path)
        print(f"[reanalyze_pooled] wrote {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
