> Note for reviewers: "pre-registration" is the internal name of this protocol document. It was fixed before any journal run but not deposited with a registry (paper, Appendix B: pre-specified, not pre-registered).

# Pre-registration (expanded protocol, journal version): DRAFT for OSF

**Study:** A pre-specified study of test-time compute for
rationale-augmented LLM classifiers (expansion of the pilot study in Appendix A of the paper).
**Protocol version:** journal-v1 (machine-readable copy: `scripts/dmj/configs/matrix.yaml`).
**Status at registration:** the only data observed are the pilot results (Mistral-7B ×
Sentiment Reasoning, seeds 42/123/456, legacy harness). No journal-harness result exists.

## 1. Hypotheses (thresholds unchanged from the pilot)

* **H1.** Under N-sample self-consistency with the first-match kept-rationale rule,
  accuracy rises and NLI faithfulness falls as N grows.
  *Rejected in a condition if* acc(N=20) − acc(N=1) < 1.5 pp **or** faith(N=20) ≥ faith(N=1).
* **H2.** Constrained label decoding plus empirical-prior subtraction (D8) recovers
  minority-class F1. *Rejected in a condition if* MinorityF1(D8) < 1.25 × MinorityF1(D1),
  where MinorityF1 is the sum of per-class F1 over every label except the training-majority
  label (on Sentiment Reasoning this equals PolarF1 = F1_NEG + F1_POS).
* **H3.** No single strategy co-optimises accuracy and faithfulness. *Rejected in a
  condition if* the mean-coordinate Pareto front has fewer than 3 points, or argmax-accuracy
  equals argmax-faithfulness.

**Moderation predictions (new, directional):** (M1) the H1 accuracy gain and faithfulness drop
grow with the mean N=1 label-vote entropy of the condition; (M2) the H2 ratio grows with
training-label imbalance (1 − normalised entropy of the training prior). Both are tested by
Spearman correlation across conditions and reported as exploratory-confirmatory given small k.

## 2. Design

| Factor | Levels |
|---|---|
| Backbones | Mistral-7B-Instruct-v0.3, Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct (+ optional Qwen2.5-14B-Instruct) |
| Datasets | Sentiment Reasoning EN (5,612 / 2,182); PubHealth (5,612 stratified / 1,231); e-SNLI (5,612 / 2,182 stratified, official explanation 1); optional SR train resampled to 70/20/10 |
| Templates | post-thinking `"<LABEL> <rationale>"`; pre-thinking `"<rationale>\nLabel: <LABEL>"` (Mistral × SR only) |
| Seeds | 12 on Mistral × SR × post {42,123,456,789,1011,2024,3141,5678,8888,9999,1234,4321}; 5 elsewhere {42,123,456,789,1011}. 12 = smallest n giving 80 % power for a 1.5 pp accuracy effect at the pilot cross-seed SD (≈1 pp) under Welch, α = 0.05/4 (exact noncentral-t). New cells rely on the pooled random-effects estimate for power. |
| Decoding cells | D1 greedy, D2 beam-4, D3 beam-8, D4 nucleus (T=0.7, p=0.9), D5a/b/c SC N=5/10/20, D6 prior-sub, D7 constrained, D8 constrained∘prior-sub (unchanged; no new strategies) |
| Training | LoRA r=16, α=32, q/k/v/o, lr 2e-4 cosine, 3 epochs, effective batch 16, EOS-terminated targets, best checkpoint by val loss on a fixed 5 % split |

Phase order and priorities are fixed in `matrix.yaml` (P0: phases 1–4; P1: phase 5; P2: phase 6).
If P1/P2 cannot be completed, the paper reports that and restricts pooled claims to the completed grid.

## 3. Measures

Accuracy, macro-F1, per-class F1, minority-F1 sum, invalid-label rate; NLI faithfulness
(DeBERTa-v3-base-mnli-fever-anli, premise = rationale, hypothesis = label verbalisation;
entailment = faithful); e-SNLI secondary pair-faithfulness (NLI(rationale → hypothesis) equals the
predicted label); keyword consistency (pilot frequency lexicon, primary; TF-IDF, secondary);
ROUGE-1/2/L/Lsum, BERTScore (roberta-large); analytic FLOPs 2P(T_in + ΣT_out), with beams charged
b·T_out; batch-1 latency p50/p95; peak memory.

## 4. Analysis plan

* Primary test per hypothesis and condition: Welch two-tailed t over per-seed values, Bonferroni
  within hypothesis (H1 k=4: {acc, faith} × {D5c, D5a} vs D4; H2 k=2: {acc, faith} for D1 vs D8).
  Verdicts use the effect-size thresholds above, regardless of p-values.
* Secondary: paired t over matched seeds; per-seed BCa bootstrap (B=1,000) with averaged endpoints
  (pilot protocol) and cross-seed t intervals; MDE at the achieved seed count.
* Pooled: DerSimonian–Laird random effects over the backbone × dataset post-thinking grid, with
  the seed as the unit of replication; reported with 95 % CI and I².
* Human check: 200 items stratified over condition × strategy (seed 42, phases 1–4), balanced
  50/50 on the NLI verdict, two independent blinded annotators. Report Cohen's κ (A,B) and
  κ(consensus, NLI), NLI precision/recall, and re-weighted per-strategy human faithfulness.
* All verdicts are reported, including rejections, together with the power analysis.
  We will not change thresholds, add strategies, or drop conditions after seeing data.

## 5. Declared deviations from the pilot harness

EOS-terminated SFT targets (the pilot adapters always decoded to the 128-token cap); nested SC
samples; sequence-level label scoring for D6–D8 (exact for multi-token labels); honest beam FLOPs;
batch-1 latency probe; `top_k = 0`; fp16 on a Quadro RTX 8000 (pilot: RTX 6000 Ada, bf16). For
these reasons, all Mistral × SR seeds, including the three pilot seeds, are re-run on this harness.
