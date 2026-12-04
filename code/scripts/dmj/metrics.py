"""Quality metrics, generalised from the pilot ``src/evaluation`` modules to any label set.

- classification: accuracy, per-class / macro F1, confusion (with INVALID column),
  minority-F1 sum (H2 statistic; equals pilot PolarF1 = F1_NEG + F1_POS on sr_en)
- rationale: ROUGE-1/2/L/Lsum and BERTScore (roberta-large) against the gold rationale
- faithfulness: NLI(premise = rationale, hypothesis = label verbalisation) == entailment
  (pilot Definition 1); e-SNLI also gets a pair variant NLI(rationale -> sentence2) == label
- keyword consistency: pilot frequency lexicon (top-30, no-hit -> 0.0) plus a TF-IDF
  class-distinctive variant (what the paper text describes)
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import torch

INVALID = "INVALID"


def classification_metrics(pred: list[str | None], gold: list[str], labels: list[str],
                           minority: list[str]) -> dict:
    from sklearn.metrics import confusion_matrix, f1_score

    p = [x if x in labels else INVALID for x in pred]
    acc = float(np.mean([a == b for a, b in zip(p, gold)]))
    per = f1_score(gold, p, labels=labels, average=None, zero_division=0)
    macro = float(f1_score(gold, p, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(gold, p, labels=labels + [INVALID])
    out = {"accuracy": acc, "macro_f1": macro, "invalid_rate": float(np.mean([x == INVALID for x in p])),
           "confusion_matrix": cm[: len(labels), : len(labels)].tolist(),
           "confusion_matrix_with_invalid": cm[: len(labels)].tolist(), "labels": labels}
    for lab, f in zip(labels, per):
        out[f"f1_{lab}"] = float(f)
    out["minority_f1_sum"] = float(sum(out[f"f1_{m}"] for m in minority))
    out["minority_labels"] = minority
    # Collapse into the majority class for every true minority label (pilot Table 3).
    maj = [l for l in labels if l not in minority][0]
    for m in minority:
        rows = [x for x, g in zip(p, gold) if g == m]
        out[f"p_pred_{maj}_given_{m}"] = float(np.mean([x == maj for x in rows])) if rows else 0.0
    return out


def rouge_scores(cands: list[str], refs: list[list[str]]) -> dict:
    from rouge_score import rouge_scorer

    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)
    agg: dict[str, list[float]] = {k: [] for k in ("rouge1", "rouge2", "rougeL", "rougeLsum")}
    for c, rs in zip(cands, refs):
        best = {k: 0.0 for k in agg}
        for r in rs:                      # multi-reference: max over references
            s = sc.score(r, c)
            for k in agg:
                best[k] = max(best[k], s[k].fmeasure)
        for k in agg:
            agg[k].append(best[k])
    return {k: float(np.mean(v)) if v else 0.0 for k, v in agg.items()}


class BertScore:
    def __init__(self, model_type: str = "roberta-large", device: str | None = None):
        from bert_score import BERTScorer

        self.scorer = BERTScorer(model_type=model_type, lang="en", device=device)

    def __call__(self, cands: list[str], refs: list[str]) -> dict:
        P, R, F = self.scorer.score(cands, refs, batch_size=64, verbose=False)
        return {"bertscore_precision": float(P.mean()), "bertscore_recall": float(R.mean()),
                "bertscore_f1": float(F.mean())}


class NLIJudge:
    """Cached DeBERTa-v3 NLI oracle. Runs in fp32 (DeBERTa-v3 is fp16-fragile)."""

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 64):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).float()
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.dev).eval()
        self.bs = batch_size
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.idx = {name: next(i for i, l in id2label.items() if l.startswith(name[:5]))
                    for name in ("entailment", "neutral", "contradiction")}
        self.cache: dict[tuple[str, str], list[float]] = {}

    @torch.no_grad()
    def probs(self, premises: list[str], hyps: list[str]) -> list[list[float]]:
        """[p_entail, p_neutral, p_contradiction] per pair."""
        keys = list(zip(premises, hyps))
        todo = list(dict.fromkeys(k for k in keys if k not in self.cache))
        for s in range(0, len(todo), self.bs):
            chunk = todo[s: s + self.bs]
            enc = self.tok([c[0] for c in chunk], [c[1] for c in chunk], return_tensors="pt",
                           truncation=True, padding=True, max_length=512).to(self.dev)
            pr = torch.softmax(self.model(**enc).logits.float(), -1).cpu().tolist()
            for k, row in zip(chunk, pr):
                self.cache[k] = [row[self.idx["entailment"]], row[self.idx["neutral"]],
                                 row[self.idx["contradiction"]]]
        return [self.cache[k] for k in keys]

    def faithful(self, rationales: list[str], labels: list[str | None], hypotheses: dict[str, str]):
        """pilot Phi: argmax NLI class == entailment. Invalid labels -> not faithful."""
        idx = [i for i, l in enumerate(labels) if l in hypotheses]
        pr = self.probs([rationales[i] or "" for i in idx], [hypotheses[labels[i]] for i in idx])
        flags = [False] * len(labels)
        p_ent = [0.0] * len(labels)
        for i, row in zip(idx, pr):
            flags[i] = int(np.argmax(row)) == 0
            p_ent[i] = row[0]
        return flags, p_ent

    def pair_faithful(self, rationales: list[str], labels: list[str | None], hypotheses2: list[str]):
        """e-SNLI variant: NLI(premise = rationale, hypothesis = sentence 2) predicts the label."""
        names = ["entailment", "neutral", "contradiction"]
        pr = self.probs([r or "" for r in rationales], hypotheses2)
        return [l is not None and names[int(np.argmax(row))] == l for row, l in zip(pr, labels)]


_TOK = re.compile(r"[a-z]+")
_SW = {"the", "and", "a", "is", "to", "of", "in", "for", "on", "with", "this", "that", "it", "as",
       "be", "are", "an", "or", "by", "at"}


def freq_lexicon(rats_by_cls: dict[str, list[str]], top_k: int = 30) -> dict[str, list[str]]:
    """pilot ``build_class_lexicon``: top-k frequent tokens per class (may overlap)."""
    out = {}
    for cls, rats in rats_by_cls.items():
        cnt = Counter(t for r in rats if r for t in _TOK.findall(r.lower()) if t not in _SW and len(t) > 2)
        out[cls] = [w for w, _ in cnt.most_common(top_k)]
    return out


def tfidf_lexicon(rats_by_cls: dict[str, list[str]], top_k: int = 30) -> dict[str, list[str]]:
    """Class-as-document TF-IDF; each term kept only for its highest-scoring class."""
    tf = {c: Counter(t for r in rs if r for t in _TOK.findall(r.lower()) if t not in _SW and len(t) > 2)
          for c, rs in rats_by_cls.items()}
    n_cls = len(tf)
    df = Counter(t for c in tf for t in tf[c])
    score = {c: {t: (1 + math.log(v)) * math.log((1 + n_cls) / (1 + df[t])) for t, v in tf[c].items()}
             for c in tf}
    owner = {}
    for c in score:
        for t, s in score[c].items():
            if s > 0 and (t not in owner or s > score[owner[t]][t]):
                owner[t] = c
    return {c: sorted([t for t, o in owner.items() if o == c], key=lambda t: -score[c][t])[:top_k]
            for c in score}


def keyword_consistency(rationales: list[str], labels: list[str | None], lexicon: dict[str, list[str]]):
    """pilot probe: own-class hits / any-class hits; no hits or invalid label -> 0.0."""
    sets = {c: set(v) for c, v in lexicon.items()}
    per = []
    for rat, lab in zip(rationales, labels):
        if not rat or lab not in sets:
            per.append(0.0)
            continue
        own = anyh = 0
        for t in _TOK.findall(rat.lower()):
            for cls, kws in sets.items():     # dict order, first hit wins (as in the pilot)
                if t in kws:
                    anyh += 1
                    own += cls == lab
                    break
        per.append(own / anyh if anyh else 0.0)
    return float(np.mean(per)) if per else 0.0, per
