"""Compute-budget report for the paper's remaining compute TBDs.

Reads, on the server:
  <results_root>/_timing.jsonl          wall-clock per (unit, train|decode) step
  <results_root>/../preflight.json      fp16 health check and dtype verdict per backbone
  <results_root>/*/*/seed_*/results.json  per-cell peak GPU memory and dtype

Writes <out>/compute_report.json and prints a summary. Run from the repo root:
  python -m dmj.compute_report
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

from dmj.config import DEFAULT_RESULTS_ROOT, enumerate_units, load_matrix


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--out", default="outputs/analysis")
    args = ap.parse_args()

    matrix = load_matrix(args.matrix)
    all_phases = [p["id"] for p in matrix["phases"]]
    phase_of = {u.label(): u.phase for u in enumerate_units(matrix, all_phases)}

    # ---- wall-clock from _timing.jsonl (every attempt counts: failed attempts also used the GPU)
    rows = []
    with open(os.path.join(args.results_root, "_timing.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    by_phase = defaultdict(lambda: {"train_h": 0.0, "decode_h": 0.0, "failed_h": 0.0})
    per_unit = defaultdict(lambda: defaultdict(float))  # (backbone, step) -> unit -> hours (ok only)
    unknown = set()
    for r in rows:
        h = r["seconds"] / 3600.0
        ph = phase_of.get(r["unit"])
        if ph is None:
            unknown.add(r["unit"])
            ph = "unknown"
        if not r.get("ok", True):
            by_phase[ph]["failed_h"] += h
            continue
        by_phase[ph][f"{r['step']}_h"] += h
        per_unit[(r["backbone"], r["step"])][r["unit"]] += h
    total_h = sum(v for d in by_phase.values() for v in d.values())
    mean_unit = {f"{b}/{s}": {"n_units": len(u), "mean_h": sum(u.values()) / len(u),
                              "max_h": max(u.values())}
                 for (b, s), u in sorted(per_unit.items())}

    # ---- fp16 health / dtype verdict
    pf_path = os.path.join(os.path.dirname(os.path.normpath(args.results_root)), "preflight.json")
    pf = json.load(open(pf_path)) if os.path.exists(pf_path) else {}

    # ---- peak memory and dtype actually used, from results.json
    mem = defaultdict(list)
    dtypes = defaultdict(set)
    for p in glob.glob(os.path.join(args.results_root, "*", "*", "seed_*", "results.json")):
        r = json.load(open(p))
        cond = r.get("condition") or p.split(os.sep)[-4]
        strat = p.split(os.sep)[-3]
        g = (r.get("compute") or {}).get("peak_gpu_mem_gib")
        if g is not None:
            mem[(r.get("backbone", cond.split("__")[0]), strat)].append(g)
        d = (r.get("meta") or {}).get("dtype") or r.get("dtype")
        if d:
            dtypes[r.get("backbone", cond.split("__")[0])].add(d)
    peak = {f"{b}/{s}": {"n": len(v), "max_gib": max(v), "mean_gib": sum(v) / len(v)}
            for (b, s), v in sorted(mem.items())}
    peak_by_backbone = defaultdict(float)
    for (b, _), v in mem.items():
        peak_by_backbone[b] = max(peak_by_backbone[b], max(v))

    out = {
        "total_gpu_hours": total_h,
        "gpu_hours_by_phase": {str(k): v for k, v in sorted(by_phase.items(), key=lambda kv: str(kv[0]))},
        "mean_hours_per_unit": mean_unit,
        "fp16_health": pf.get("fp16_health", {}),
        "dtype_verdict": pf.get("dtype_verdict", {}),
        "dtypes_seen_in_results": {k: sorted(v) for k, v in dtypes.items()},
        "peak_gpu_mem_gib_by_backbone": dict(peak_by_backbone),
        "peak_gpu_mem_gib_by_backbone_strategy": peak,
        "timing_units_not_in_matrix": sorted(unknown),
    }
    os.makedirs(args.out, exist_ok=True)
    dst = os.path.join(args.out, "compute_report.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "peak_gpu_mem_gib_by_backbone_strategy"}, indent=1))
    print(f"[compute_report] wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
