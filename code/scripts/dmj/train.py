"""LoRA SFT of one rationale-emitting adapter (one matrix unit).

Same protocol for every backbone x dataset x template (configs/matrix.yaml,
``training``): LoRA r=16/alpha=32 on q,k,v,o; lr 2e-4 cosine; loss on target
tokens only; EOS appended to every target; best checkpoint by validation
loss on a fixed 5% split. Turing: fp16 base weights + fp16 autocast with fp32
LoRA parameters (GradScaler), gradient checkpointing, SDPA attention.

    PYTHONPATH=scripts python -m dmj.train --backbone mistral7b --dataset sr_en \\
        --template post --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from dmj import HARNESS_VERSION
from dmj.config import (DEFAULT_ADAPTERS_ROOT, DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, Unit,
                        load_matrix, resolve_dtype, training_config)
from dmj.data import format_prompt, format_target, get_spec, load_split


def encode_prompt(tok, prompt: str, max_tokens: int) -> list[int]:
    """Prompt ids incl. BOS. Over-long prompts keep the head and the final newline."""
    ids = tok(prompt, add_special_tokens=True)["input_ids"]
    if len(ids) > max_tokens:
        ids = ids[: max_tokens - 1] + ids[-1:]
    return ids


def encode_example(tok, spec, template: str, row: dict, cfg: dict) -> dict:
    p_ids = encode_prompt(tok, format_prompt(spec, template, row["input"]), cfg["max_prompt_tokens"])
    t_ids = tok(format_target(spec, template, row["label"], row["rationale"]),
                add_special_tokens=False)["input_ids"][: cfg["max_target_tokens"]]
    if cfg.get("append_eos", True):
        t_ids = t_ids + [tok.eos_token_id]
    return {"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, feats: list[dict]) -> dict:
        n = max(len(f["input_ids"]) for f in feats)
        ids = torch.full((len(feats), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(feats), n), -100, dtype=torch.long)
        att = torch.zeros((len(feats), n), dtype=torch.long)
        for i, f in enumerate(feats):
            L = len(f["input_ids"])
            ids[i, :L] = torch.tensor(f["input_ids"])
            lab[i, :L] = torch.tensor(f["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        return self.rows[i]


def is_trained(adapter_dir: str) -> bool:
    return os.path.exists(os.path.join(adapter_dir, "adapter_config.json")) and any(
        f.startswith("adapter_model") for f in os.listdir(adapter_dir))


def train_unit(unit: Unit, matrix: dict, adapters_root: str, data_root: str, results_root: str,
               limit_train: int | None = None, max_steps: int | None = None, dtype: str | None = None) -> str:
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    from dmj.modeling import load_base, load_tokenizer

    out_dir = unit.adapter_dir(adapters_root)
    if is_trained(out_dir):
        print(f"[train] {out_dir} already trained - skipping")
        return out_dir
    cfg = training_config(matrix, unit.backbone)
    hf_id = matrix["backbones"][unit.backbone]["hf_id"]
    dtype = dtype or resolve_dtype(matrix, unit.backbone, results_root)
    use_cuda = torch.cuda.is_available()
    if not use_cuda:
        dtype = "float32"
    spec = get_spec(unit.dataset)
    set_seed(unit.seed)

    rows = load_split(unit.dataset, "train", data_root, matrix)
    if limit_train:
        rows = rows[:limit_train]
    order = list(range(len(rows)))
    random.Random(0).shuffle(order)          # fixed val split, independent of the seed
    n_val = max(1, int(round(cfg["val_fraction"] * len(rows))))
    val_rows = [rows[i] for i in order[:n_val]]
    tr_rows = [rows[i] for i in order[n_val:]]

    tok = load_tokenizer(hf_id)
    tok.padding_side = "right"
    train_ds = ListDataset([encode_example(tok, spec, unit.template, r, cfg) for r in tr_rows])
    val_ds = ListDataset([encode_example(tok, spec, unit.template, r, cfg) for r in val_rows])

    model = load_base(hf_id, dtype)
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=list(cfg["target_modules"]), bias="none", task_type="CAUSAL_LM"))
    for p in model.parameters():          # fp16 GradScaler needs fp32 master weights
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    eff_bs = cfg["per_device_batch_size"] * cfg["grad_accum"]
    total = max_steps or math.ceil(len(train_ds) / eff_bs) * cfg["num_epochs"]
    eval_steps = min(cfg["eval_steps"], max(1, total // 2))
    work_dir = os.path.join(os.path.dirname(out_dir), "_trainer")
    args = TrainingArguments(
        output_dir=work_dir,
        per_device_train_batch_size=cfg["per_device_batch_size"],
        per_device_eval_batch_size=cfg["per_device_batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["learning_rate"],
        num_train_epochs=cfg["num_epochs"],
        max_steps=max_steps or -1,
        lr_scheduler_type=cfg["lr_scheduler"],
        warmup_steps=math.ceil(cfg["warmup_ratio"] * total),
        weight_decay=cfg["weight_decay"],
        fp16=use_cuda and dtype == "float16",
        logging_steps=max(1, min(25, total // 10)),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=unit.seed,
        data_seed=unit.seed,
        dataloader_num_workers=2 if use_cuda else 0,
        remove_unused_columns=False,
        use_cpu=not use_cuda,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=Collator(tok.pad_token_id))
    last = get_last_checkpoint(work_dir) if os.path.isdir(work_dir) else None
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)
    train_s = time.time() - t0

    os.makedirs(out_dir, exist_ok=True)
    trainer.model.save_pretrained(out_dir)
    tok.padding_side = "left"
    tok.save_pretrained(out_dir)
    meta = {
        "harness_version": HARNESS_VERSION, "unit": unit.__dict__, "hf_id": hf_id, "dtype": dtype,
        "training_config": cfg, "n_train": len(train_ds), "n_val": len(val_ds), "total_steps": total,
        "train_seconds": train_s, "best_eval_loss": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "gpu": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
                     "peft": __import__("peft").__version__},
        "log_history": trainer.state.log_history,
    }
    with open(os.path.join(out_dir, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[train] saved {out_dir} (best eval_loss={trainer.state.best_metric}, {train_s/60:.1f} min)")
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--template", default="post", choices=["post", "pre"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--adapters_root", default=DEFAULT_ADAPTERS_ROOT)
    ap.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--limit_train", type=int, default=None, help="smoke runs only")
    ap.add_argument("--max_steps", type=int, default=None, help="smoke runs only")
    ap.add_argument("--dtype", default=None, choices=["float16", "float32"])
    args = ap.parse_args()
    matrix = load_matrix(args.matrix)
    unit = Unit(args.backbone, args.dataset, args.template, args.seed)
    train_unit(unit, matrix, args.adapters_root, args.data_root, args.results_root,
               args.limit_train, args.max_steps, args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
