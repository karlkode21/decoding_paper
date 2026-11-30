# Journal experiment matrix

This folder re-designs the pilot experiment for the journal version, adding
more backbones, more datasets, more seeds, a template ablation, and a human
faithfulness check. Everything else stays as it was: the ten decoding cells, the
pre-registered thresholds, the lemma and the strict reporting.

It targets one **NVIDIA Quadro RTX 8000** (Turing sm_75, 48 GB) with no scheduler.

## 1. The re-designed matrix

| Factor | Pilot | Journal matrix (this code) | Why |
|---|---|---|---|
| Backbones | Mistral-7B-Instruct v0.3 | + **Llama-3.1-8B-Instruct**, + **Qwen2.5-7B-Instruct**; optional Qwen2.5-14B | R1/R2; the paper predicts H1 grows on wider models |
| Datasets | Sentiment Reasoning EN | + **PubHealth** (4-class, 52/31/15/3 %, journalist explanations) + **e-SNLI** (balanced, non-sentiment, official human explanations); optional SR 70/20/10 resample | removes the "one workload" objection; tests the H2 imbalance prediction (PubHealth amplifies it, e-SNLI attenuates it) |
| Seeds | 3 | **12** on the original cell, **5** on every new cell | exact power: 1.5 pp at SD 1 pp needs 12 seeds under Welch + Bonferroni (k=4); the paper's closed form said 8–10 |
| Template | post-thinking only | + **pre-thinking** ablation on Mistral × SR | label-token determinism threat (§X) |
| Faithfulness | DeBERTa NLI + keywords | same + **200-item dual-annotator check** (Cohen's κ, proxy precision/recall) | R1/R2; bounds the proxy |
| Decoding cells | D1–D8 (10 cells) | **unchanged**: no DoLa, contrastive decoding or reranking | "Do not explode the design" |
| H1/H2/H3 thresholds | 1.5 pp / 1.25× / ≥3 points | **unchanged** | no moving thresholds |

Phases run in this order (see `dmj/configs/matrix.yaml`):

| Phase | Priority | Cells | Units |
|---|---|---|---|
| 1 | P0 | Mistral × SR × post, 12 seeds | 12 |
| 2 | P0 | Llama-3.1-8B × SR, Qwen2.5-7B × SR (post, 5 seeds) | 10 |
| 3 | P0 | Mistral × PubHealth, Mistral × e-SNLI (post, 5 seeds) | 10 |
| 4 | P0 | Mistral × SR × **pre**, 5 seeds | 5 |
| 5 | P1 | Llama/Qwen × PubHealth/e-SNLI: completes the 3×3 grid | 20 |
| 6 | P2 | Qwen2.5-14B × SR; Mistral × SR-70/20/10 | 10 |

A *unit* is one adapter: it is trained once (LoRA SFT) and decoded under all ten strategies.

**Compute estimate (Quadro RTX 8000, fp16).** These are planning priors, not measurements:
about 1.25 h of training plus 1.75 h of decoding per 7–8B unit, so **P0 ≈ 110 GPU-h
(about 4.6 days)**, P1 ≈ 60 h, P2 ≈ 45 h. Once real units finish, `PLAN=1 bash
scripts/03_run_matrix.sh` replaces these priors with measured times.

## 2. Running it on the server

Copy this `scripts/` folder over the repo's `scripts/` (repo root = the dir that contains
`scripts/` and `outputs/`), then:

```bash
bash scripts/create_venv.sh                    # or: pip install -r scripts/requirements-journal.txt
huggingface-cli login                          # Llama-3.1 is gated: accept the licence on HF first
bash scripts/00_preflight.sh                   # GPU, deps, HF access, datasets, fp16 health -> dtype
bash scripts/01_prepare_data.sh                # freeze splits (sha256 in data/journal/*/meta.json)
bash scripts/02_smoke_test.sh                  # ~20 min end-to-end on the real GPU
# >>> freeze matrix.yaml here <<<
PLAN=1 bash scripts/03_run_matrix.sh           # matrix, status and GPU-hour estimate
tmux new -s dmj 'bash scripts/03_run_matrix.sh'          # P0 (phases 1-4), resumable
bash scripts/06_analyze.sh                     # any time; safe while runs continue
STEP=sample bash scripts/07_human_eval.sh      # after phases 1-4; two annotators fill the CSVs
STEP=score  bash scripts/07_human_eval.sh
PHASES="5" bash scripts/03_run_matrix.sh       # P1, then PHASES="6" for P2
```

If a run crashes or the server reboots, re-run the same command. Finished adapters
and `results.json` files are skipped, and an interrupted decode resumes from the last
finished batch (`_raw/*.jsonl`). The single-unit launchers are `04_train_unit.sh` and
`05_decode_unit.sh`.

### Outputs

```
outputs/journal/preflight.json                       dtype verdict per backbone
outputs/journal/adapters/<cond>/seed_<s>/checkpoint-final/   LoRA + train_meta.json
outputs/journal/decoding/<cond>/<strategy>/seed_<s>/results.json
outputs/journal/decoding/<cond>/_raw/seed_<s>/       stage caches, latency, unit_summary.json
outputs/journal/analysis/                            VERDICTS.json, pooled_effects.json, moderators.json,
                                                     template_ablation.json, practitioner_table.{md,csv,tex},
                                                     summary.csv, tidy.csv, figures/, REPORT.md
outputs/journal/human_eval/                          annotator sheets, key, scores, disagreements
```
`<cond>` is `<backbone>__<dataset>__<template>`, e.g. `mistral7b__sr_en__post`.
`results.json` keeps the pilot schema (classification / rationale / faithfulness / compute /
predictions) and adds fields, so the old per-adapter tree layout is preserved.

## 3. Turing (RTX 8000) specifics

* **No bf16 and no FlashAttention-2 on sm_75.** Models load in fp16 with PyTorch SDPA.
  LoRA training uses fp16 autocast with fp32 LoRA parameters (GradScaler) and gradient checkpointing.
* **fp16 overflow guard.** `00_preflight.sh` runs a forward pass and a short decode per backbone
  in fp16. If logits are non-finite or the output is degenerate, that backbone falls back to fp32
  (`preflight.json` → `dtype_verdict`), which is about 4–8× slower. You can force a dtype with
  `DMJ_DTYPE_QWEN25_7B=float32`.
* **Decode throughput.** Decoding is memory-bandwidth bound, so each stage decodes about 192
  sequences at once (prompts × samples or beams). On OOM it halves the batch automatically;
  `DMJ_ROWS_PER_BATCH` overrides the size.
* The NLI judge runs in fp32 because DeBERTa-v3 is fragile in fp16.

## 4. Protocol changes vs. the pilot harness (declare these in the pre-registration)

1. **EOS is appended to every SFT target.** The pilot adapter never emitted EOS: every
   generation ran to the 128-token cap (`avg_output_tokens = 128.0` in every pilot results.json),
   and the text the NLI judge scored included run-on continuations. The pilot numbers are
   therefore *not* directly comparable, and all Mistral × SR seeds (including 42/123/456)
   are re-run on this harness. `06_analyze.sh` writes `legacy_comparison.json` as a parity check.
2. **Nested self-consistency samples.** D4 is sample 1 and D5a/b/c vote over the first
   5/10/20 of the *same* 20 samples, which gives a paired N-sweep. The pilot drew each cell
   independently. Per-sample FLOPs are still charged as N independent samples.
3. **Label-position interventions use sequence-level label scores** (sum of label-token
   log-probs), so D6–D8 are exact when a label is several tokens long (`NEUTRAL` = 3 tokens
   on Qwen). D7 reuses greedy's rationale whenever the labels agree, so a constraint with no
   effect still reproduces greedy exactly. First-token scores are kept for a diagnostic.
4. **Beam FLOPs are charged b × T_out** (the pilot charged 1×). The legacy number is kept as
   `flops_per_sample_legacy`.
5. **Latency** is measured at batch size 1 on the first 32 test items per strategy. The
   main sweep runs batched.
6. **Pure nucleus** sampling (`top_k = 0`). The pilot inherited HF's default `top_k = 50`.
7. **The keyword probe is reported two ways:** the pilot frequency lexicon (primary, for
   continuity) and a TF-IDF lexicon, which is what the paper text describes.
8. **MDE** uses the exact noncentral-t power calculation. The paper's closed-form
   approximation understates the MDE.

## 5. Statistical outputs (what goes in the paper)

* **Per condition:** strict H1/H2/H3 verdicts against unchanged thresholds. The primary
  test is Welch + Bonferroni, as in the pilot; the paired t-test over matched seeds is secondary.
  Each condition also gets an MDE and the number of seeds needed to detect 1.5 pp.
  H2 uses the minority-class F1 sum (identical to PolarF1 on SR).
* **Pooled:** DerSimonian–Laird random effects over the 3×3 post-thinking grid for
  ΔAcc(SC20−D4), ΔFaith, log PolarF1 ratio (D8/D1), ΔMacro-F1 and D8−SC20, with I².
  This supports the "across K backbones and J tasks" claim.
* **Moderators** (the pre-registered directions): the H1 effect vs. N=1 label-vote
  entropy, and the H2 effect vs. training-label imbalance (Spearman).
* **Practitioner table:** metric to optimise → best decoding cell → relative FLOPs, plus the
  cheapest cell within 0.5 pp of the best (P1 checklist item).
* **Template ablation:** post vs. pre for every cell.
* **Human check:** κ(A,B), κ(consensus, NLI), NLI precision/recall, and per-strategy human
  faithfulness re-weighted for the NLI-balanced sampling.

## 6. Legacy

The pilot's launchers are not part of this release.
