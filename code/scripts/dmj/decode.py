"""Decode one adapter under all ten strategies and write per-strategy results.json.

The ten pilot cells are produced from a few cached, resumable generation stages
(one model load per adapter, large batches; the Quadro RTX 8000 is
memory-bandwidth bound, so 100-200 rows decode in about the time of one):

  greedy        D1. Its rationale is reused by D6-D8 whenever their label
                matches greedy's (so D7 is exactly greedy when the constraint
                is inert, as in the paper).
  label_scores  sequence log-prob of every label string at the label slot
                (post: right after the prompt; pre: after "<rationale>\\nLabel:").
                D7 = argmax, D8 = argmax(score - beta*log p_train), D6 = D8
                unless greedy's label was malformed (no mask -> stays malformed).
                This is Algorithm 1 generalised to multi-token labels, which the
                Llama-3/Qwen tokenizers need; first-token scores are kept too.
  forced        post only: greedy rationale continued from a label that differs
                from greedy's.
  samples       20 nucleus samples (T=0.7, top-p=0.9) per prompt. D4 = sample 1;
                D5a/b/c = majority vote over the first 5/10/20 samples with the
                first-match kept-rationale rule (Algorithm 2). Nested samples
                give a paired N-sweep for H1 / Proposition 1.
  beam4, beam8  D2, D3.
  latency       batch-1 latency probe per strategy on the first K test items.

FLOPs per sample use the pilot formula 2P(T_in + sum_k T_out,k) with true
per-row output lengths. Beam search is charged b x T_out (the pilot table
charged 1x); the legacy number is kept as ``flops_per_sample_legacy``.

    PYTHONPATH=scripts python -m dmj.decode --backbone mistral7b --dataset sr_en \\
        --template post --seed 42
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
import zlib
from collections import Counter

import numpy as np
import torch

from dmj import HARNESS_VERSION
from dmj.config import (DEFAULT_ADAPTERS_ROOT, DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, Unit,
                        load_matrix, resolve_dtype)
from dmj.data import (PRE_MARKER, format_prompt, get_spec, label_continuation_prefix, load_split,
                      log_prior, majority_label, parse_output)
from dmj.metrics import (BertScore, NLIJudge, classification_metrics, freq_lexicon,
                         keyword_consistency, rouge_scores, tfidf_lexicon)
from dmj.train import encode_prompt

ALL_STRATEGIES = ["greedy", "beam4", "beam8", "nucleus", "sc_n5", "sc_n10", "sc_n20",
                  "prior_subtract", "constrained", "constrained_prior"]
LP_STRATEGIES = ("constrained", "prior_subtract", "constrained_prior")
SC_N = {"nucleus": 1, "sc_n5": 5, "sc_n10": 10, "sc_n20": 20}
BEAMS = {"beam4": 4, "beam8": 8}


# ------------------------------------------------------------------ caching

class Stage:
    """Append-only JSONL cache keyed by ``k``; lets a crashed run resume mid-stage."""

    def __init__(self, raw_dir: str, name: str):
        os.makedirs(raw_dir, exist_ok=True)
        self.path = os.path.join(raw_dir, f"{name}.jsonl")
        self.recs: dict[str, dict] = {}
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:   # torn last line after a crash
                        continue
                    self.recs[str(r["k"])] = r

    def done(self, k) -> bool:
        return str(k) in self.recs

    def add(self, recs: list[dict]) -> None:
        with open(self.path, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
                self.recs[str(r["k"])] = r

    def __getitem__(self, k) -> dict:
        return self.recs[str(k)]


# ------------------------------------------------------------- generation

def _pad_left(seqs: list[list[int]], pad_id: int, dev) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, n - len(s):] = torch.tensor(s)
        att[i, n - len(s):] = 1
    return ids.to(dev), att.to(dev)


def _strip(row: list[int], eos: set[int]) -> list[int]:
    for j, t in enumerate(row):
        if t in eos:
            return row[: j + 1]
    return row


def _gen_config(tok, eos: list[int], max_new: int, mode: str, dec: dict, beams: int = 1):
    from transformers import GenerationConfig

    kw = dict(max_new_tokens=max_new, eos_token_id=eos, pad_token_id=tok.pad_token_id)
    if mode == "sample":
        kw.update(do_sample=True, temperature=dec["temperature"], top_p=dec["top_p"], top_k=dec["top_k"])
    else:
        kw.update(do_sample=False, num_beams=beams)
    return GenerationConfig(**kw)


@torch.no_grad()
def generate(model, tok, prompts: list[list[int]], gcfg, n_return: int, eos: set[int]) -> list[list[list[int]]]:
    dev = next(model.parameters()).device
    ids, att = _pad_left(prompts, tok.pad_token_id, dev)
    out = model.generate(input_ids=ids, attention_mask=att, generation_config=gcfg,
                         num_return_sequences=n_return)
    new = out[:, ids.shape[1]:].tolist()
    return [[_strip(new[i * n_return + j], eos) for j in range(n_return)] for i in range(len(prompts))]


def _oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def run_stage(stage: Stage, keys: list, inputs: dict, rows_per_prompt: int, budget: int, fn,
              tag: str, seed: int | None = None) -> None:
    todo = sorted([k for k in keys if not stage.done(k)], key=lambda k: -len(inputs[k]))
    if not todo:
        return
    bs = max(1, budget // rows_per_prompt)
    pos, t_start = 0, time.time()
    print(f"[decode] stage {tag}: {len(todo)} items, {bs} prompts/batch")
    while pos < len(todo):
        chunk = todo[pos: pos + bs]
        try:
            if seed is not None:
                torch.manual_seed(seed * 1_000_003 + zlib.crc32(str(chunk[0]).encode()))
            t0 = time.perf_counter()
            recs = fn(chunk)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / len(chunk)
        except RuntimeError as e:
            if not _oom(e) or bs == 1:
                raise
            bs = max(1, bs // 2)
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[decode]   OOM -> {bs} prompts/batch")
            continue
        for r in recs:
            r["t"] = dt
        stage.add(recs)
        pos += len(chunk)
        if pos == len(todo) or (pos // bs) % 10 == 0:
            el = time.time() - t_start
            print(f"[decode]   {tag}: {pos}/{len(todo)}  {el/60:.1f} min  "
                  f"(eta {el/pos*(len(todo)-pos)/60:.1f} min)", flush=True)


@torch.no_grad()
def score_labels(model, tok, ctx: list[int], cands: list[list[int]]) -> tuple[list[float], list[float]]:
    """Sum log-prob of each candidate continuation after ``ctx`` (+ their common prefix)."""
    k = 0
    while all(len(c) > k for c in cands) and len({c[k] for c in cands}) == 1:
        k += 1
    full = [ctx + c for c in cands]
    n_score = [len(c) - k for c in cands]
    dev = next(model.parameters()).device
    ids, att = _pad_left(full, tok.pad_token_id, dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    keep = max(n_score) + 1
    try:
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=keep).logits
    except TypeError:
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos).logits[:, -keep:]
    lp = torch.log_softmax(logits.float(), -1)
    T = ids.shape[1]
    seq, first = [], []
    for i, c in enumerate(cands):
        s = 0.0
        for j in range(n_score[i]):
            tpos = T - n_score[i] + j               # absolute position of the scored token
            s += float(lp[i, tpos - 1 - (T - keep), c[k + j]])
            if j == 0:
                first.append(s)
        seq.append(s)
    return seq, first


# ------------------------------------------------------------- assembly

def _vote(labels: list[str | None]) -> str | None:
    c = Counter(l for l in labels if l is not None)
    return c.most_common(1)[0][0] if c else None       # ties -> first seen (pilot)


def _entropy(counts: Counter, n_labels: int) -> float:
    tot = sum(counts.values())
    if tot == 0:
        return 1.0
    h = -sum((v / tot) * math.log(v / tot) for v in counts.values() if v)
    return h / math.log(n_labels)


def missing_strategies(unit: Unit, results_root: str, strategies: list[str]) -> list[str]:
    return [s for s in strategies if not os.path.exists(unit.result_path(s, results_root))]


def decode_unit(unit: Unit, matrix: dict, adapters_root: str = DEFAULT_ADAPTERS_ROOT,
                results_root: str = DEFAULT_RESULTS_ROOT, data_root: str = DEFAULT_DATA_ROOT,
                strategies: list[str] | None = None, limit_test: int | None = None,
                skip_bertscore: bool = False, dtype: str | None = None) -> list[str]:
    from dmj.modeling import eos_ids, load_for_inference, n_params

    dec, ev = matrix["decoding"], matrix["evaluation"]
    strategies = strategies or dec["strategies"]
    todo = missing_strategies(unit, results_root, strategies)
    if not todo:
        print(f"[decode] {unit.label()}: all results present - skipping")
        return []
    spec = get_spec(unit.dataset)
    tmpl = unit.template
    train = load_split(unit.dataset, "train", data_root, matrix)
    test = load_split(unit.dataset, "test", data_root, matrix)
    if limit_test:
        test = test[:limit_test]
    prior = log_prior(spec, train)
    prior_safe = {l: max(v, math.log(1e-6)) for l, v in prior.items()}
    maj = majority_label(prior)
    minority = [l for l in spec.labels if l != maj]
    hf_id = matrix["backbones"][unit.backbone]["hf_id"]
    adapter = unit.adapter_dir(adapters_root)
    dtype = dtype or resolve_dtype(matrix, unit.backbone, results_root)
    if not torch.cuda.is_available():
        dtype = "float32"
    budget = int(os.environ.get("DMJ_ROWS_PER_BATCH", matrix["backbones"][unit.backbone]["gen_rows_per_batch"]))
    raw_dir = unit.raw_dir(results_root)
    seed = unit.seed
    t_unit = time.time()

    print(f"[decode] {unit.label()}  base={hf_id}  dtype={dtype}  n_test={len(test)}  todo={todo}")
    model, tok = load_for_inference(hf_id, adapter, dtype)
    model.generation_config.pad_token_id = tok.pad_token_id
    eos = eos_ids(model, tok)
    eos_set = set(eos)
    P = n_params(model)
    max_new = dec["max_new_tokens"]
    prompts = {i: encode_prompt(tok, format_prompt(spec, tmpl, r["input"]),
                                matrix["training"]["max_prompt_tokens"]) for i, r in enumerate(test)}
    keys = list(prompts)
    lab_ids = {l: tok(spec.display[l], add_special_tokens=False)["input_ids"] for l in spec.labels}
    stage_peak: dict[str, float] = {}

    def _reset_peak():
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _peak(name):
        if torch.cuda.is_available():
            stage_peak[name] = torch.cuda.max_memory_allocated() / 2**30

    def gen_fn(gcfg, n_ret, store_ids=False):
        def fn(chunk):
            outs = generate(model, tok, [prompts[k] for k in chunk], gcfg, n_ret, eos_set)
            recs = []
            for k, rows in zip(chunk, outs):
                s = [{"text": tok.decode(r, skip_special_tokens=True), "n_out": len(r)} for r in rows]
                rec = {"k": k, "samples": s} if n_ret > 1 else {"k": k, **s[0]}
                if store_ids and n_ret == 1:
                    rec["ids"] = rows[0]
                recs.append(rec)
            return recs
        return fn

    need_greedy = any(s in todo for s in ("greedy",) + LP_STRATEGIES)
    need_lp = any(s in todo for s in LP_STRATEGIES)
    need_samples = any(s in todo for s in SC_N)

    # ---- greedy (D1; also the base pass for D6-D8)
    greedy = Stage(raw_dir, "greedy")
    if need_greedy:
        _reset_peak()
        run_stage(greedy, keys, prompts, 1, budget, gen_fn(_gen_config(tok, eos, max_new, "greedy", dec), 1, True),
                  "greedy")
        _peak("greedy")

    # ---- label scores at the label slot
    scores = Stage(raw_dir, "label_scores")
    if need_lp:
        ctx_c = {}
        for k in keys:
            rat = None
            if tmpl == "pre":
                _, rat = parse_output(spec, tmpl, greedy[k]["text"])
                if PRE_MARKER.strip() not in greedy[k]["text"]:
                    rat = greedy[k]["text"].strip()
            pre = label_continuation_prefix(tmpl, rat)
            ctx_c[k] = [tok(pre + spec.display[l], add_special_tokens=False)["input_ids"] for l in spec.labels]

        def sc_fn(chunk):
            recs = []
            for k in chunk:
                seq, first = score_labels(model, tok, prompts[k], ctx_c[k])
                recs.append({"k": k, "seq": dict(zip(spec.labels, seq)), "first": dict(zip(spec.labels, first))})
            return recs
        run_stage(scores, keys, {k: prompts[k] + ctx_c[k][0] for k in keys}, len(spec.labels),
                  max(len(spec.labels), budget // 4), sc_fn, "label_scores")

    def lp_decision(k: int, strategy: str) -> str | None:
        s = scores[k]["seq"]
        if strategy == "constrained":
            return max(spec.labels, key=lambda l: s[l])
        adj = max(spec.labels, key=lambda l: s[l] - dec["prior_beta"] * prior_safe[l])
        if strategy == "prior_subtract":
            g_lab, _ = parse_output(spec, tmpl, greedy[k]["text"])
            return adj if g_lab is not None else None
        return adj

    def greedy_reusable(k: int, lab: str) -> bool:
        ids = greedy[k]["ids"]
        return ids[: len(lab_ids[lab])] == lab_ids[lab]

    # ---- forced-label rationale continuation (post-thinking only)
    forced = Stage(raw_dir, "forced")
    if need_lp and tmpl == "post":
        pairs = {}
        for k in keys:
            for st in LP_STRATEGIES:
                lab = lp_decision(k, st)
                if lab is not None and not greedy_reusable(k, lab):
                    pairs[f"{k}:{lab}"] = prompts[k] + lab_ids[lab]
        gcfg = _gen_config(tok, eos, max(1, max_new - max(map(len, lab_ids.values()))), "greedy", dec)

        def f_fn(chunk):
            outs = generate(model, tok, [pairs[c] for c in chunk], gcfg, 1, eos_set)
            recs = []
            for c, rows in zip(chunk, outs):
                lab = c.split(":", 1)[1]
                recs.append({"k": c, "text": tok.decode(lab_ids[lab] + rows[0], skip_special_tokens=True),
                             "n_out": len(lab_ids[lab]) + len(rows[0])})
            return recs
        _reset_peak()
        run_stage(forced, list(pairs), pairs, 1, budget, f_fn, "forced")
        _peak("forced")

    # ---- nucleus samples (D4, D5a-c)
    samples = Stage(raw_dir, "samples")
    if need_samples:
        n_max = dec["sc_max_n"]
        _reset_peak()
        run_stage(samples, keys, prompts, n_max, budget,
                  gen_fn(_gen_config(tok, eos, max_new, "sample", dec), n_max), "samples", seed=seed)
        _peak("samples")

    # ---- beam search (D2, D3)
    beam_stages = {}
    for name, b in BEAMS.items():
        beam_stages[name] = st = Stage(raw_dir, name)
        if name in todo:
            _reset_peak()
            run_stage(st, keys, prompts, b, budget, gen_fn(_gen_config(tok, eos, max_new, "beam", dec, b), 1), name)
            _peak(name)

    # ---- batch-1 latency probe
    lat_path = os.path.join(raw_dir, "latency.json")
    latency = json.load(open(lat_path)) if os.path.exists(lat_path) else {}
    probe = keys[: dec["latency_probe_n"]]
    for st_name in todo:
        if st_name in latency or not probe:
            continue
        times = []
        for k in probe:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if st_name in BEAMS:
                generate(model, tok, [prompts[k]], _gen_config(tok, eos, max_new, "beam", dec, BEAMS[st_name]), 1, eos_set)
            elif st_name in SC_N:
                generate(model, tok, [prompts[k]], _gen_config(tok, eos, max_new, "sample", dec), SC_N[st_name], eos_set)
            elif st_name == "greedy" or tmpl == "pre":
                generate(model, tok, [prompts[k]], _gen_config(tok, eos, max_new, "greedy", dec), 1, eos_set)
                if st_name != "greedy":
                    score_labels(model, tok, prompts[k], ctx_c[k])
            else:
                score_labels(model, tok, prompts[k], ctx_c[k])
                lab = lp_decision(k, st_name) or spec.labels[0]
                generate(model, tok, [prompts[k] + lab_ids[lab]], _gen_config(tok, eos, max_new - 1, "greedy", dec),
                         1, eos_set)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        latency[st_name] = times
        with open(lat_path, "w") as f:
            json.dump(latency, f)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ================================================================ assemble
    preds: dict[str, list[dict]] = {}
    sc_votes: dict[int, list[str | None]] = {}
    for st_name in todo:
        rows = []
        for k in keys:
            if st_name == "greedy":
                g = greedy[k]
                lab, rat = parse_output(spec, tmpl, g["text"])
                rows.append({"label": lab, "rationale": rat, "text": g["text"], "n_out": g["n_out"], "t": g["t"]})
            elif st_name in BEAMS:
                g = beam_stages[st_name][k]
                lab, rat = parse_output(spec, tmpl, g["text"])
                rows.append({"label": lab, "rationale": rat, "text": g["text"], "n_out": g["n_out"],
                             "n_out_charged": g["n_out"] * BEAMS[st_name], "t": g["t"]})
            elif st_name in SC_N:
                N = SC_N[st_name]
                ss = samples[k]["samples"][:N]
                if k not in sc_votes:
                    sc_votes[k] = [parse_output(spec, tmpl, s["text"])[0] for s in samples[k]["samples"]]
                labs = sc_votes[k][:N]
                voted = _vote(labs)
                kept = next((s for s, l in zip(ss, labs) if l == voted), None) if voted else None
                rat = parse_output(spec, tmpl, kept["text"])[1] if kept else ""
                rows.append({"label": voted, "rationale": rat, "text": kept["text"] if kept else "",
                             "n_out": sum(s["n_out"] for s in ss), "votes": dict(Counter(l for l in labs if l)),
                             "t": samples[k]["t"] * N / dec["sc_max_n"]})
            else:
                g = greedy[k]
                lab = lp_decision(k, st_name)
                if lab is None:                                  # D6 on malformed greedy output
                    g_lab, g_rat = parse_output(spec, tmpl, g["text"])
                    rows.append({"label": g_lab, "rationale": g_rat, "text": g["text"], "n_out": g["n_out"]})
                elif tmpl == "pre":
                    _, rat = parse_output(spec, tmpl, g["text"])
                    if PRE_MARKER.strip() not in g["text"]:
                        rat = g["text"].strip()
                    rows.append({"label": lab, "rationale": rat,
                                 "text": f"{rat}{PRE_MARKER} {spec.display[lab]}", "n_out": g["n_out"]})
                elif greedy_reusable(k, lab):
                    _, rat = parse_output(spec, tmpl, g["text"])
                    rows.append({"label": lab, "rationale": rat, "text": g["text"], "n_out": g["n_out"]})
                else:
                    f = forced[f"{k}:{lab}"]
                    _, rat = parse_output(spec, tmpl, f["text"])
                    rows.append({"label": lab, "rationale": rat, "text": f["text"], "n_out": f["n_out"]})
                rows[-1]["t"] = g["t"]
            rows[-1]["n_in"] = len(prompts[k])
        preds[st_name] = rows

    # ================================================================ metrics
    print("[decode] scoring: NLI faithfulness, ROUGE, BERTScore, keyword probes")
    nli = NLIJudge(ev["nli_model"])
    bs = None if skip_bertscore else BertScore(ev["bertscore_model"])
    rats_by_cls = {l: [r["rationale"] for r in train if r["label"] == l] for l in spec.labels}
    lex_f = freq_lexicon(rats_by_cls, ev["keyword_top_k"])
    lex_t = tfidf_lexicon(rats_by_cls, ev["keyword_top_k"])
    gold = [r["label"] for r in test]
    refs = [r["aux"].get("refs") or [r["rationale"]] for r in test]

    def score_rows(rows):
        labs = [r["label"] for r in rows]
        rats = [r["rationale"] or "" for r in rows]
        flags, p_ent = nli.faithful(rats, labs, spec.nli_hypotheses)
        out = {"classification": classification_metrics(labs, gold, spec.labels, minority),
               "faithfulness": float(np.mean(flags)), "_flags": flags, "_p_ent": p_ent}
        if spec.nli_pair:
            pf = nli.pair_faithful(rats, labs, [r["aux"]["hypothesis"] for r in test])
            out["faithfulness_pair"] = float(np.mean(pf))
            out["_pair"] = pf
        return out

    # Unit-level diagnostics: label entropy (H1 moderator), calibration, LP inertness.
    summary = {"harness_version": HARNESS_VERSION, "unit": unit.__dict__, "dtype": dtype, "n_params": P,
               "log_prior": prior, "majority_label": maj, "minority_labels": minority,
               "label_token_ids": lab_ids, "stage_peak_gpu_mem_gib": stage_peak}
    if samples.recs:
        ents = []
        for k in keys:
            labs = sc_votes.get(k) or [parse_output(spec, tmpl, s["text"])[0] for s in samples[k]["samples"]]
            sc_votes[k] = labs
            ents.append(_entropy(Counter(l for l in labs if l), len(spec.labels)))
        summary["label_vote_entropy"] = float(np.mean(ents))
    if scores.recs:
        conf, corr, ents = [], [], []
        for k, r in zip(keys, test):
            s = np.array([scores[k]["seq"][l] for l in spec.labels])
            p = np.exp(s - s.max())
            p /= p.sum()
            ents.append(float(-(p * np.log(p + 1e-12)).sum() / math.log(len(p))))
            conf.append(float(p.max()))
            corr.append(spec.labels[int(p.argmax())] == r["label"])
        bins = np.minimum((np.array(conf) * 10).astype(int), 9)
        ece = sum(abs(np.mean(np.array(corr)[bins == b]) - np.mean(np.array(conf)[bins == b])) * np.mean(bins == b)
                  for b in range(10) if np.any(bins == b))
        summary.update(label_score_entropy=float(np.mean(ents)), label_score_ece=float(ece))
        g_labs = [parse_output(spec, tmpl, greedy[k]["text"])[0] for k in keys]
        summary["greedy_valid_rate"] = float(np.mean([l is not None for l in g_labs]))
        summary["constrained_agrees_with_greedy"] = float(np.mean(
            [lp_decision(k, "constrained") == l for k, l in zip(keys, g_labs)]))
        first_d8 = [max(spec.labels, key=lambda l: scores[k]["first"][l] - prior_safe[l]) for k in keys]
        summary["d8_first_token_agrees_with_sequence"] = float(np.mean(
            [a == lp_decision(k, "constrained_prior") for k, a in zip(keys, first_d8)]))
    with open(os.path.join(raw_dir, "unit_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    written = []
    for st_name in todo:
        rows = preds[st_name]
        sc = score_rows(rows)
        rats = [r["rationale"] or "" for r in rows]
        labs = [r["label"] for r in rows]
        kc, kc_per = keyword_consistency(rats, labs, lex_f)
        kct, _ = keyword_consistency(rats, labs, lex_t)
        rat_m = rouge_scores(rats, refs)
        if bs:
            rat_m.update(bs(rats, [r[0] for r in refs]))
        n_in = float(np.mean([r["n_in"] for r in rows]))
        n_out_final = float(np.mean([r["n_out"] for r in rows]))
        charged = float(np.mean([r.get("n_out_charged", r["n_out"]) for r in rows]))
        if st_name in SC_N:
            per_sample = n_out_final / SC_N[st_name]
            legacy = 2.0 * P * n_in + 2.0 * P * per_sample * SC_N[st_name]
        else:
            legacy = 2.0 * P * (n_in + n_out_final)
        lat = sorted(latency.get(st_name, []))
        stage_key = ("samples" if st_name in SC_N else st_name if st_name in BEAMS else "greedy")
        wall = float(sum(r["t"] for r in rows))
        payload = {
            "strategy": st_name, "adapter_path": adapter, "base_model": hf_id, "seed": seed,
            "backbone": unit.backbone, "dataset": unit.dataset, "template": tmpl, "condition": unit.condition,
            "n_test": len(rows), "wall_seconds": wall, "log_prior": prior,
            "classification": sc["classification"],
            "prediction_counts": dict(Counter(l or "INVALID" for l in labs)),
            "rationale": rat_m, "keyword_consistency": kc, "keyword_consistency_tfidf": kct,
            "faithfulness": sc["faithfulness"],
            "compute": {
                "n_params": P, "avg_input_tokens": n_in, "avg_output_tokens": n_out_final,
                "flops_per_sample": 2.0 * P * (n_in + charged), "flops_per_sample_legacy": legacy,
                "latency_p50": float(np.percentile(lat, 50)) if lat else None,
                "latency_p95": float(np.percentile(lat, 95)) if lat else None,
                "latency_probe_n": len(lat), "peak_gpu_mem_gib": stage_peak.get(stage_key),
                "throughput_per_sec_batched": len(rows) / wall if wall > 0 else None,
                "rows_per_batch_budget": budget,
            },
            "meta": {"harness_version": HARNESS_VERSION, "protocol_version": matrix.get("protocol_version"),
                     "dtype": dtype, "label_scoring": "sequence_logprob", "sc_samples": "nested",
                     "decoding": dec, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                     "unit_seconds": time.time() - t_unit},
            "predictions": [
                {"id": t["id"], "gold": t["label"], "label": r["label"], "rationale": r["rationale"],
                 "text": r["text"], "n_out": r["n_out"], "correct": r["label"] == t["label"],
                 "faithful": sc["_flags"][i], "p_entail": sc["_p_ent"][i], "kc": kc_per[i],
                 **({"faithful_pair": sc["_pair"][i]} if "_pair" in sc else {}),
                 **({"votes": r["votes"]} if "votes" in r else {})}
                for i, (r, t) in enumerate(zip(rows, test))],
        }
        if "faithfulness_pair" in sc:
            payload["faithfulness_pair"] = sc["faithfulness_pair"]
        if st_name == "sc_n20":
            payload["sc_curve"] = sc_curve(dec["sc_curve_n"], keys, samples, sc_votes, spec, tmpl, test,
                                           score_rows)
        path = unit.result_path(st_name, results_root)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(payload, f)
        os.replace(path + ".tmp", path)
        written.append(st_name)
        c = payload["classification"]
        print(f"[decode] {st_name:18s} acc={c['accuracy']:.4f} macroF1={c['macro_f1']:.4f} "
              f"faith={payload['faithfulness']:.4f} minorityF1={c['minority_f1_sum']:.4f}")
    return written


def sc_curve(ns, keys, samples, sc_votes, spec, tmpl, test, score_rows) -> list[dict]:
    """Accuracy / faithfulness of nested self-consistency at every N in ``ns``."""
    out = []
    for N in ns:
        rows = []
        for k in keys:
            labs = sc_votes[k][:N]
            voted = _vote(labs)
            kept = next((s for s, l in zip(samples[k]["samples"][:N], labs) if l == voted), None) if voted else None
            rows.append({"label": voted, "rationale": parse_output(spec, tmpl, kept["text"])[1] if kept else ""})
        sc = score_rows(rows)
        out.append({"N": N, "accuracy": sc["classification"]["accuracy"], "faithfulness": sc["faithfulness"],
                    "macro_f1": sc["classification"]["macro_f1"],
                    "minority_f1_sum": sc["classification"]["minority_f1_sum"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--template", default="post", choices=["post", "pre"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--strategies", nargs="+", default=None, choices=ALL_STRATEGIES)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--adapters_root", default=DEFAULT_ADAPTERS_ROOT)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--limit_test", type=int, default=None, help="smoke runs only")
    ap.add_argument("--skip_bertscore", action="store_true")
    ap.add_argument("--dtype", default=None, choices=["float16", "float32"])
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    unit = Unit(args.backbone, args.dataset, args.template, args.seed)
    decode_unit(unit, matrix, args.adapters_root, args.results_root, args.data_root, args.strategies,
                args.limit_test, args.skip_bertscore, args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
