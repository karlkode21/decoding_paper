"""Per-task audit of the NLI judge on GOLD rationales (post hoc).

For every task's TEST split, the judge (premise = gold human rationale, hypothesis = the
label verbalisation used everywhere in the paper) is asked about every label:

  gold_support      P(Phi(r_gold, y_gold) = 1)            how often a human rationale is
                                                           judged to support its own gold label
  wrong_support     P(Phi(r_gold, y') = 1), y' != y_gold   false-support rate on wrong labels
  label_id_acc      P(argmax_y p_entail(r_gold, h_y) = y_gold)   can the judge recover the label
                                                                 from the rationale alone?
  per-label gold_support, and the same three numbers restricted to each gold label.

No backbone is loaded; the judge runs in fp32 on GPU or CPU (minutes).

    PYTHONPATH=scripts python -m dmj.judge_audit --out outputs/journal/analysis/judge_audit.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .config import DEFAULT_DATA_ROOT, load_matrix
from .data import get_spec, load_split
from .metrics import NLIJudge


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--datasets", nargs="+", default=["sr_en", "pubhealth", "esnli"])
    ap.add_argument("--out", default="outputs/journal/analysis/judge_audit.json")
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    nli = NLIJudge(matrix["evaluation"]["nli_model"])
    report = {}
    for ds in args.datasets:
        spec = get_spec(ds)
        labels = list(spec.labels)
        test = load_split(ds, "test", args.data_root, matrix)
        rats = [r["rationale"] or "" for r in test]
        gold = [r["label"] for r in test]
        A = np.array([nli.probs(rats, [spec.nli_hypotheses[y]] * len(rats)) for y in labels])   # [|Y|, n, 3]
        P = A[:, :, 0].T                                            # [n, |Y|] p_entail
        ent = (A.argmax(-1) == 0).T                                 # [n, |Y|] entailment verdicts
        gi = np.array([labels.index(g) for g in gold])
        n = len(test)
        gs = ent[np.arange(n), gi]
        wrong = np.array([ent[i, j] for i in range(n) for j in range(len(labels)) if j != gi[i]])
        lid = P.argmax(1) == gi
        rep = {"n": n, "gold_support": float(gs.mean()), "wrong_support": float(wrong.mean()),
               "label_id_acc": float(lid.mean()), "per_label": {}}
        for j, y in enumerate(labels):
            m = gi == j
            if m.any():
                rep["per_label"][y] = {"n": int(m.sum()), "gold_support": float(gs[m].mean()),
                                       "label_id_acc": float(lid[m].mean()),
                                       "support_of_this_label_on_other_gold": float(ent[~m, j].mean())}
        report[ds] = rep
        print(f"{ds:10s} n={n} gold_support={rep['gold_support']:.3f} wrong_support={rep['wrong_support']:.3f} "
              f"label_id_acc={rep['label_id_acc']:.3f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
