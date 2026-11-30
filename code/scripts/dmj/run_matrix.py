"""Run the journal matrix sequentially on one GPU, resumably.

For every unit (backbone, dataset, template, seed) in phase order: train the
adapter if missing, then decode every strategy whose results.json is missing.
Each step runs in a subprocess so GPU memory is fully released between units.
Re-running skips finished work, so a crash or reboot costs at most one stage
chunk (decode stages are cached per batch under ``_raw/``).

    PYTHONPATH=scripts python -m dmj.run_matrix --plan            # matrix + GPU-hour estimate
    PYTHONPATH=scripts python -m dmj.run_matrix --phases 1 2 3 4  # all P0 work
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from collections import defaultdict

from dmj.config import (DEFAULT_ADAPTERS_ROOT, DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, TimingLog,
                        enumerate_units, load_matrix)
from dmj.decode import missing_strategies
from dmj.train import is_trained

# Planning priors for a Quadro RTX 8000 (fp16, SDPA), refined from _timing.jsonl once units finish.
# Hours per unit for a 7-8B backbone on a ~5.6k-train / ~2.2k-test dataset.
PRIOR_HOURS = {"train": 1.25, "decode": 1.75}
SIZE_FACTOR = {"qwen25_14b": 2.0}


def _status(u, matrix, a_root, r_root) -> tuple[bool, list[str]]:
    trained = os.path.isdir(u.adapter_dir(a_root)) and is_trained(u.adapter_dir(a_root))
    return trained, missing_strategies(u, r_root, matrix["decoding"]["strategies"])


def _estimates(timing: list[dict]) -> dict:
    by = defaultdict(list)
    for t in timing:
        if t.get("ok"):
            by[(t["step"], t["backbone"])].append(t["seconds"] / 3600)
    return {k: sum(v) / len(v) for k, v in by.items()}


def plan(units, matrix, a_root, r_root, timing_path) -> None:
    est = _estimates(TimingLog(timing_path).load())
    tot_left = 0.0
    print(f"{'phase':5} {'prio':4} {'unit':42} {'trained':7} {'todo':>4} {'est_h':>6}")
    for u in units:
        trained, todo = _status(u, matrix, a_root, r_root)
        f = SIZE_FACTOR.get(u.backbone, 1.0)
        h = 0.0
        if not trained:
            h += est.get(("train", u.backbone), PRIOR_HOURS["train"] * f)
        if todo:
            h += est.get(("decode", u.backbone), PRIOR_HOURS["decode"] * f) * len(todo) / 10
        tot_left += h
        print(f"{u.phase:<5} {u.priority:4} {u.label():42} {'yes' if trained else 'no':7} {len(todo):>4} {h:6.1f}")
    print(f"\nunits: {len(units)}   estimated GPU-hours remaining: {tot_left:.0f} (~{tot_left/24:.1f} days on 1 GPU)")
    if not est:
        print("(estimates are priors; they are replaced by measured means after the first units finish)")


def _run(cmd: list[str], log_path: str) -> bool:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print(f"[matrix] $ {' '.join(cmd)}\n[matrix]   log: {log_path}", flush=True)
    with open(log_path, "a") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        return p.wait() == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--phases", nargs="+", type=int, default=None, help="default: all P0 phases")
    ap.add_argument("--backbones", nargs="+", default=None)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--templates", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--adapters_root", default=DEFAULT_ADAPTERS_ROOT)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--plan", action="store_true", help="print the matrix and GPU-hour estimate, run nothing")
    ap.add_argument("--dry_run", action="store_true", help="print commands, run nothing")
    ap.add_argument("--train_only", action="store_true")
    ap.add_argument("--decode_only", action="store_true")
    ap.add_argument("--stop_on_error", action="store_true")
    ap.add_argument("--extra_train_args", default="", help="passed through (smoke tests)")
    ap.add_argument("--extra_decode_args", default="", help="passed through (smoke tests)")
    args = ap.parse_args()

    matrix = load_matrix(args.matrix)
    phases = args.phases or [p["id"] for p in matrix["phases"] if p.get("priority", "P0") == "P0"]
    units = enumerate_units(matrix, phases, args.backbones, args.datasets, args.templates, args.seeds)
    timing_path = os.path.join(args.results_root, "_timing.jsonl")
    if args.plan:
        plan(units, matrix, args.adapters_root, args.results_root, timing_path)
        return 0

    timing = TimingLog(timing_path)
    py = [sys.executable, "-m"]
    common = ["--adapters_root", args.adapters_root, "--results_root", args.results_root,
              "--data_root", args.data_root] + (["--matrix", args.matrix] if args.matrix else [])
    failures = []
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    for i, u in enumerate(units, 1):
        trained, todo = _status(u, matrix, args.adapters_root, args.results_root)
        print(f"\n[matrix] ({i}/{len(units)}) phase {u.phase} {u.label()}  trained={trained} todo={len(todo)}")
        uargs = ["--backbone", u.backbone, "--dataset", u.dataset, "--template", u.template, "--seed", str(u.seed)]
        log = os.path.join("scripts", "logs", "journal", f"{u.condition}_s{u.seed}_{stamp}.log")
        steps = []
        if not trained and not args.decode_only:
            steps.append(("train", py + ["dmj.train"] + uargs + common + args.extra_train_args.split()))
        if todo and not args.train_only:
            steps.append(("decode", py + ["dmj.decode"] + uargs + common + args.extra_decode_args.split()))
        for step, cmd in steps:
            if args.dry_run:
                print("[matrix] DRY", " ".join(cmd))
                continue
            t0 = time.time()
            ok = _run(cmd, log)
            timing.append({"unit": u.label(), "backbone": u.backbone, "step": step, "ok": ok,
                           "seconds": time.time() - t0, "n_strategies": len(todo), "when": stamp})
            if not ok:
                failures.append(f"{step}:{u.label()}")
                print(f"[matrix] FAILED {step} {u.label()} (see {log})")
                if args.stop_on_error:
                    return 1
                break
    print(f"\n[matrix] done. failures: {failures or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
