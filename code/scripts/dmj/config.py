"""Matrix config loading, unit enumeration and on-disk layout.

A *unit* is one (backbone, dataset, template, seed) adapter: it is trained
once and decoded under all ten strategies. A *condition* is a unit without
its seed. Layout (mirrors the pilot ``<adapter>/<strategy>/seed_<s>`` tree so
per-condition dirs stay readable by the legacy analysis):

    <adapters_root>/<condition>/seed_<s>/checkpoint-final/
    <results_root>/<condition>/<strategy>/seed_<s>/results.json
    <results_root>/<condition>/_raw/seed_<s>/*.jsonl
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = SCRIPTS_DIR / "dmj" / "configs" / "matrix.yaml"

DEFAULT_ADAPTERS_ROOT = "outputs/journal/adapters"
DEFAULT_RESULTS_ROOT = "outputs/journal/decoding"
DEFAULT_DATA_ROOT = "data/journal"


def load_matrix(path: str | os.PathLike | None = None) -> dict:
    with open(path or DEFAULT_MATRIX) as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class Unit:
    backbone: str
    dataset: str
    template: str
    seed: int
    phase: int = 0
    priority: str = "P0"

    @property
    def condition(self) -> str:
        return condition_name(self.backbone, self.dataset, self.template)

    def adapter_dir(self, adapters_root: str = DEFAULT_ADAPTERS_ROOT) -> str:
        return os.path.join(adapters_root, self.condition, f"seed_{self.seed}", "checkpoint-final")

    def result_path(self, strategy: str, results_root: str = DEFAULT_RESULTS_ROOT) -> str:
        return os.path.join(results_root, self.condition, strategy, f"seed_{self.seed}", "results.json")

    def raw_dir(self, results_root: str = DEFAULT_RESULTS_ROOT) -> str:
        return os.path.join(results_root, self.condition, "_raw", f"seed_{self.seed}")

    def label(self) -> str:
        return f"{self.condition}/seed_{self.seed}"


def condition_name(backbone: str, dataset: str, template: str) -> str:
    return f"{backbone}__{dataset}__{template}"


def parse_condition(name: str) -> tuple[str, str, str]:
    backbone, dataset, template = name.split("__")
    return backbone, dataset, template


def enumerate_units(
    matrix: dict,
    phases: list[int] | None = None,
    backbones: list[str] | None = None,
    datasets: list[str] | None = None,
    templates: list[str] | None = None,
    seeds: list[int] | None = None,
) -> list[Unit]:
    """Units in execution order: phase, then cell order, then seed."""
    units: list[Unit] = []
    for ph in matrix["phases"]:
        if phases and ph["id"] not in phases:
            continue
        for cell in ph["cells"]:
            seed_list = cell["seeds"]
            if isinstance(seed_list, str):
                seed_list = matrix["seeds"][seed_list]
            for s in seed_list:
                u = Unit(cell["backbone"], cell["dataset"], cell["template"], int(s),
                         ph["id"], ph.get("priority", "P0"))
                if backbones and u.backbone not in backbones:
                    continue
                if datasets and u.dataset not in datasets:
                    continue
                if templates and u.template not in templates:
                    continue
                if seeds and u.seed not in seeds:
                    continue
                if u not in units:
                    units.append(u)
    return units


def training_config(matrix: dict, backbone: str) -> dict:
    cfg = dict(matrix["training"])
    cfg.update(matrix["backbones"][backbone].get("train_overrides", {}) or {})
    return cfg


def resolve_dtype(matrix: dict, backbone: str, results_root: str = DEFAULT_RESULTS_ROOT) -> str:
    """'float16' | 'float32'. 'auto' consults the preflight verdict (default fp16)."""
    want = matrix["backbones"][backbone].get("dtype", "auto")
    env = os.environ.get(f"DMJ_DTYPE_{backbone.upper()}")
    if env:
        return env
    if want != "auto":
        return want
    pf = Path(results_root).parent / "preflight.json"
    if pf.exists():
        try:
            verdict = json.loads(pf.read_text()).get("dtype_verdict", {})
            if backbone in verdict:
                return verdict[backbone]
        except (OSError, json.JSONDecodeError):
            pass
    return "float16"


@dataclass
class TimingLog:
    path: str
    rows: list[dict] = field(default_factory=list)

    def append(self, row: dict) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def load(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]
