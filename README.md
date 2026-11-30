# Supplementary material: code, protocol, outputs and annotation sheets

Anonymized for review. The public repository will be linked in the camera-ready version.

## Contents

| Folder | What it holds | Paper |
|---|---|---|
| `code/scripts/` | Launchers `00_preflight.sh` … `07_human_eval.sh`, `env.sh`, `requirements-journal.txt`, `README_JOURNAL.md` (design notes) | §6, App. E |
| `code/scripts/dmj/` | The harness: data, training (`train.py`), decoding of all ten cells (`decode.py`), metrics, statistics, analysis (`analyze.py`) and every post hoc analysis (`item_bootstrap`, `support_crossfit`, `beta_sweep`, `rerank`, `judge_audit`, `sample_support`, `latency_reprobe`, `human_eval`, `human_eval_v2`, `revision_tables`, `summary_figure`) | all |
| `code/scripts/dmj/configs/` | `matrix.yaml` (the frozen protocol, phases 1–6), `matrix_ext_pre.yaml` (post hoc phase 7), `PREREGISTRATION.md` (protocol text) | App. B |
| `results/analysis/` | `tidy.csv` (one row per condition × cell × seed), `summary.csv`, `VERDICTS.json`, `pooled_effects.json`, `moderators.json`, `template_ablation.json`, `sample_support.json`, `compute_report.json`, practitioner table, `REPORT.md` | §7–8, App. F–G |
| `results/revision/` | JSON outputs of the post hoc analyses and the LaTeX tables generated from them | App. H |
| `results/latency_reprobe/` | Batch-1 latency re-probe, four seed-42 units | App. E, Table `tab:latency` |
| `results/figures/` | All result figures in the paper | Figs. 2–5 |
| `human_eval/round1/`, `round2/` | Blinded annotator sheets (A, B), the key with NLI verdicts and item provenance, scores, disagreements; round 2 also the guide, practice sheet and pool statistics | §7.7, App. D |
| `per_example.tar.xz` | Every `results.json` (1,070: condition × cell × seed): per-item raw output, parsed label and rationale, correctness, NLI support flag and entailment probability, plus per-run metrics and compute. Unpack with `tar -xJf per_example.tar.xz` (≈0.7 GB) | all |

## Reproducing

```
bash code/scripts/create_venv.sh           # or: pip install -r code/scripts/requirements-journal.txt
bash code/scripts/00_preflight.sh          # GPU, dependencies, model access, fp16 health check
bash code/scripts/01_prepare_data.sh       # download and freeze the public splits (SHA-256 per split)
bash code/scripts/03_run_matrix.sh         # phases 1-6 (pre-specified), resumable
bash code/scripts/06_analyze.sh            # tables and figures of §7-8 and App. F
```

Each launcher changes into `code/` itself, so outputs land under `code/outputs/` and `code/data/`. Hardware: one 48 GB GPU; the paper's runs used fp16 on a Turing-class card (App. E). Llama-3.1 requires accepting its licence on Hugging Face. The post hoc analyses run on cached outputs; their commands are in each module's docstring.

To rebuild only the tables from the released outputs, without a GPU: `PYTHONPATH=code/scripts python -m dmj.revision_tables --analysis_dir results/revision --out_dir tables`.

## Note on `matrix.yaml` and its hash

The paper quotes the SHA-256 of the frozen protocol file (`4a3ec887f03c…`). To keep this release anonymous, a few **comment lines** in that file were redacted (they named the venue of the pilot study and internal planning documents). No setting changed. The file hash therefore differs, but the parsed protocol is identical:

| | SHA-256 |
|---|---|
| original `matrix.yaml` (quoted in the paper) | `4a3ec887f03c357d9fab0f5d73564d8067e0bdc2aeff742b494a3e28d425bf18` |
| this redacted copy | `0c5def3da64fd7d6bd98e1fee422accda6b20974db83640d14d23035b3c9b4fd` |
| parsed protocol (identical for both) | `7f4764405cb4558c03f021d3e0e2f5c82c84e68008decf1f9c8509bb84f788e4` |

Check the parsed hash with:

```
python3 -c "import yaml,json,hashlib;print(hashlib.sha256(json.dumps(yaml.safe_load(open('code/scripts/dmj/configs/matrix.yaml')),sort_keys=True,ensure_ascii=False).encode()).hexdigest())"
```

The unredacted file will be in the public repository.

## Data and annotators

All datasets are public (Sentiment Reasoning, PubHealth, e-SNLI) and are downloaded by `01_prepare_data.sh`; they are not redistributed here except as the items shown to annotators. The annotation sheets contain no information about the annotators.
