"""Datasets, task specs, prompt templates and output parsing.

Every dataset is materialised once into ``<data_root>/<name>/{train,test}.jsonl``
with fixed (seed-0) stratified subsampling, so every backbone and seed sees
byte-identical data. Records:

    {"id": str, "input": str, "label": str, "rationale": str, "aux": {...}}

Templates
---------
post (pilot default):  "<instruction><input>\\n"  ->  "<LABEL> <rationale><eos>"
pre  (ablation):       "<instruction><input>\\n"  ->  "<rationale>\\nLabel: <LABEL><eos>"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

from dmj.config import DEFAULT_DATA_ROOT, load_matrix

PRE_MARKER = "\nLabel:"


@dataclass
class TaskSpec:
    name: str
    labels: list[str]                       # canonical lowercase, fixed order
    display: dict[str, str]                 # label -> string emitted by the model
    instruction_post: str
    instruction_pre: str
    nli_hypotheses: dict[str, str]          # label -> hypothesis for Phi(r, y)
    nli_pair: bool = False                  # e-SNLI: also score NLI(r -> sentence2) == y
    description: str = ""
    extra: dict = field(default_factory=dict)

    def instruction(self, template: str) -> str:
        return self.instruction_post if template == "post" else self.instruction_pre


SR_SPEC = TaskSpec(
    name="sr_en",
    labels=["negative", "neutral", "positive"],
    display={"negative": "NEGATIVE", "neutral": "NEUTRAL", "positive": "POSITIVE"},
    # Exact pilot instruction (src/data/prompt_formatter.py).
    instruction_post="Classify the sentiment and provide a rationale: ",
    instruction_pre="Provide a rationale and then classify the sentiment: ",
    # Exact pilot hypotheses (src/evaluation/faithfulness.py).
    nli_hypotheses={
        "negative": "The sentiment expressed is negative.",
        "neutral": "The sentiment expressed is neutral.",
        "positive": "The sentiment expressed is positive.",
    },
    description="Sentiment Reasoning (EN), leduckhai/Sentiment-Reasoning",
)

PUBHEALTH_SPEC = TaskSpec(
    name="pubhealth",
    labels=["true", "false", "mixture", "unproven"],
    display={"true": "TRUE", "false": "FALSE", "mixture": "MIXTURE", "unproven": "UNPROVEN"},
    instruction_post="Classify the veracity of the health claim and provide a rationale: ",
    instruction_pre="Provide a rationale and then classify the veracity of the health claim: ",
    nli_hypotheses={
        "true": "The claim is true.",
        "false": "The claim is false.",
        "mixture": "The claim is partly true and partly false.",
        "unproven": "The claim is unproven.",
    },
    description="PUBHEALTH (Kotonya & Toni 2020), bigbio/pubhealth parquet",
)

ESNLI_SPEC = TaskSpec(
    name="esnli",
    labels=["entailment", "neutral", "contradiction"],
    display={"entailment": "ENTAILMENT", "neutral": "NEUTRAL", "contradiction": "CONTRADICTION"},
    instruction_post=(
        "Classify the relation between the premise and the hypothesis and provide a rationale: "
    ),
    instruction_pre=(
        "Provide a rationale and then classify the relation between the premise and the hypothesis: "
    ),
    nli_hypotheses={
        "entailment": "The hypothesis follows from the premise.",
        "neutral": "The hypothesis is neither implied nor contradicted by the premise.",
        "contradiction": "The hypothesis contradicts the premise.",
    },
    nli_pair=True,
    description="e-SNLI (Camburu et al. 2018), official human explanations",
)

SPECS: dict[str, TaskSpec] = {
    "sr_en": SR_SPEC,
    "sr_en_imb": TaskSpec(**{**SR_SPEC.__dict__, "name": "sr_en_imb",
                             "description": "Sentiment Reasoning EN, train resampled to 70/20/10"}),
    "pubhealth": PUBHEALTH_SPEC,
    "esnli": ESNLI_SPEC,
}


def get_spec(dataset: str) -> TaskSpec:
    return SPECS[dataset]


# ---------------------------------------------------------------- templates

def format_prompt(spec: TaskSpec, template: str, inp: str) -> str:
    return f"{spec.instruction(template)}{inp}\n"


def format_target(spec: TaskSpec, template: str, label: str, rationale: str) -> str:
    disp = spec.display[label]
    rationale = (rationale or "").strip()
    if template == "post":
        return f"{disp} {rationale}" if rationale else disp
    return f"{rationale}{PRE_MARKER} {disp}"


def label_continuation_prefix(template: str, rationale: str | None = None) -> str:
    """Text that precedes the label inside the target (empty for post-thinking)."""
    if template == "post":
        return ""
    return f"{(rationale or '').strip()}{PRE_MARKER} "


def _match_label(spec: TaskSpec, text: str) -> tuple[str | None, str]:
    up = text.upper()
    for lab in sorted(spec.labels, key=lambda l: -len(spec.display[l])):
        if up.startswith(spec.display[lab]):
            return lab, text[len(spec.display[lab]):]
    return None, text


def parse_output(spec: TaskSpec, template: str, text: str) -> tuple[str | None, str]:
    """(label or None, rationale). Mirrors pilot ``parse_prediction`` for post."""
    text = (text or "").strip()
    if template == "post":
        lab, rest = _match_label(spec, text)
        return (lab, rest.strip()) if lab else (None, "")
    idx = text.rfind(PRE_MARKER.strip())
    if idx < 0:
        return None, text
    lab, _ = _match_label(spec, text[idx + len(PRE_MARKER.strip()):].strip())
    return lab, text[:idx].strip()


# ----------------------------------------------------------------- loading

def _stratified(rows: list[dict], n: int | None, seed: int = 0) -> list[dict]:
    if not n or n >= len(rows):
        return rows
    rng = random.Random(seed)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    quotas = {k: n * len(v) / len(rows) for k, v in by.items()}
    take = {k: math.floor(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: -(quotas[k] - take[k]))[: n - sum(take.values())]:
        take[k] += 1
    out: list[dict] = []
    for k in sorted(by):
        out.extend(rng.sample(by[k], take[k]))
    rng.shuffle(out)
    return out


def _truncate_words(text: str, max_words: int | None) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not max_words:
        return text
    out: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        w = sent.split()
        if not out and len(w) > max_words:
            return " ".join(w[:max_words])
        if sum(len(s.split()) for s in out) + len(w) > max_words:
            break
        out.append(sent)
    return " ".join(out)


def _hf_parquet(repo: str, filename: str, revision: str | None = None) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def _load_sr(split: str) -> list[dict]:
    import pandas as pd

    local = os.environ.get("DMJ_SR_LOCAL")
    if local:
        cands = [os.path.join(local, f) for f in os.listdir(local)
                 if f.startswith(split) and f.endswith(".parquet")]
        path = sorted(cands)[0]
    else:
        path = _hf_parquet("leduckhai/Sentiment-Reasoning", f"data/{split}-00000-of-00001.parquet")
    df = pd.read_parquet(path, columns=["text_en", "human_justification_en", "label"])
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        # Same filter as pilot bench_decoding: non-empty text_en and label.
        if not r.text_en or not r.label:
            continue
        rows.append({"id": f"sr-{split}-{i}", "input": str(r.text_en).strip(),
                     "label": str(r.label).lower().strip(),
                     "rationale": str(r.human_justification_en or "").strip(), "aux": {}})
    return rows


PUBHEALTH_CLASSES = ["true", "false", "unproven", "mixture"]  # bigbio ClassLabel order


def _load_pubhealth(split: str, max_words: int | None) -> list[dict]:
    import pandas as pd

    path = _hf_parquet("bigbio/pubhealth", f"pubhealth_source/{split}/0000.parquet",
                       revision="refs/convert/parquet")
    df = pd.read_parquet(path, columns=["claim_id", "claim", "explanation", "label"])
    rows = []
    for r in df.itertuples(index=False):
        try:
            lab = PUBHEALTH_CLASSES[int(r.label)]
        except (ValueError, IndexError, TypeError):
            continue
        claim, expl = str(r.claim or "").strip(), _truncate_words(str(r.explanation or ""), max_words)
        if not claim or not expl:
            continue
        rows.append({"id": f"ph-{split}-{r.claim_id}", "input": claim, "label": lab,
                     "rationale": expl, "aux": {}})
    return rows


ESNLI_URL = "https://raw.githubusercontent.com/OanaMariaCamburu/e-SNLI/master/dataset/{}"


def _load_esnli(split: str, cache_dir: str) -> list[dict]:
    import pandas as pd

    fname = {"train": "esnli_train_1.csv", "test": "esnli_test.csv"}[split]
    os.makedirs(cache_dir, exist_ok=True)
    local = os.path.join(cache_dir, fname)
    if not os.path.exists(local):
        print(f"[data] downloading {ESNLI_URL.format(fname)}")
        urllib.request.urlretrieve(ESNLI_URL.format(fname), local + ".part")
        os.replace(local + ".part", local)
    df = pd.read_csv(local, keep_default_na=False)
    rows = []
    for r in df.itertuples(index=False):
        lab = str(r.gold_label).strip().lower()
        s1, s2, ex = str(r.Sentence1).strip(), str(r.Sentence2).strip(), str(r.Explanation_1).strip()
        if lab not in ESNLI_SPEC.labels or not s1 or not s2 or not ex:
            continue
        refs = [ex] + [str(getattr(r, f"Explanation_{k}", "")).strip()
                       for k in (2, 3) if getattr(r, f"Explanation_{k}", "")]
        rows.append({"id": f"esnli-{split}-{r.pairID}", "input": f"Premise: {s1} Hypothesis: {s2}",
                     "label": lab, "rationale": ex,
                     "aux": {"premise": s1, "hypothesis": s2, "refs": refs}})
    return rows


def build_dataset(name: str, cfg: dict, data_root: str) -> dict[str, list[dict]]:
    if name in ("sr_en", "sr_en_imb"):
        train, test = _load_sr("train"), _load_sr("test")
        if name == "sr_en_imb":
            rng = random.Random(0)
            by: dict[str, list[dict]] = {}
            for r in train:
                by.setdefault(r["label"], []).append(r)
            n_total = min(len(by["neutral"]) / 0.7, len(by["negative"]) / 0.2, len(by["positive"]) / 0.1)
            quota = {"neutral": 0.7, "negative": 0.2, "positive": 0.1}
            train = [x for lab, q in quota.items() for x in rng.sample(by[lab], int(n_total * q))]
            rng.shuffle(train)
    elif name == "pubhealth":
        mw = cfg.get("max_rationale_words")
        train, test = _load_pubhealth("train", mw), _load_pubhealth("test", mw)
    elif name == "esnli":
        cache = os.path.join(data_root, "_downloads")
        train, test = _load_esnli("train", cache), _load_esnli("test", cache)
    else:
        raise KeyError(name)
    return {"train": _stratified(train, cfg.get("max_train")),
            "test": _stratified(test, cfg.get("max_test"))}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(name: str, matrix: dict, data_root: str = DEFAULT_DATA_ROOT, force: bool = False) -> dict:
    out_dir = os.path.join(data_root, name)
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path) and not force:
        with open(meta_path) as f:
            return json.load(f)
    splits = build_dataset(name, matrix["datasets"].get(name, {}) or {}, data_root)
    os.makedirs(out_dir, exist_ok=True)
    meta = {"dataset": name, "description": get_spec(name).description, "splits": {}}
    for split, rows in splits.items():
        path = os.path.join(out_dir, f"{split}.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta["splits"][split] = {"n": len(rows), "label_counts": dict(Counter(r["label"] for r in rows)),
                                 "sha256": _sha256(path)}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_split(name: str, split: str, data_root: str = DEFAULT_DATA_ROOT,
               matrix: dict | None = None) -> list[dict]:
    path = os.path.join(data_root, name, f"{split}.jsonl")
    if not os.path.exists(path):
        prepare(name, matrix or load_matrix(), data_root)
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def log_prior(spec: TaskSpec, train_rows: list[dict]) -> dict[str, float]:
    """Empirical log-prior over labels from the training split (pilot D6)."""
    c = Counter(r["label"] for r in train_rows)
    tot = sum(c[l] for l in spec.labels)
    return {l: (math.log(c[l] / tot) if c[l] else float("-inf")) for l in spec.labels}


def majority_label(prior: dict[str, float]) -> str:
    return max(prior, key=prior.get)


def main() -> int:
    ap = argparse.ArgumentParser(description="Materialise journal datasets to JSONL.")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    for name in args.datasets or list(matrix["datasets"]):
        meta = prepare(name, matrix, args.data_root, args.force)
        print(json.dumps({k: v for k, v in meta.items() if k != "description"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
