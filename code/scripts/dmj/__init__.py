"""dmj: journal-version harness for the decoding-strategy study.

Self-contained (does not import the pilot ``src`` package) so the expanded
matrix -- several backbones, datasets and prompt templates -- runs through
one code path. Run modules from the repo root with ``PYTHONPATH=scripts``:

    PYTHONPATH=scripts python -m dmj.run_matrix --plan
"""

HARNESS_VERSION = "dmj-1.0.0"
