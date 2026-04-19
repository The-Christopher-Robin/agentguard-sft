"""DPO preference tuning on top of an SFT adapter.

The trainer builds a frozen reference model from the SFT checkpoint, attaches a
fresh LoRA adapter for the policy, and runs DPO over the chosen/rejected pairs
produced by `pairs_from_trajectories`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import yaml

from ..model.peft_builder import build_peft_model
from ..tracking import close_run, init_run, log_metrics


def load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_pairs(path: str | Path):
    try:
        from datasets import Dataset  # type: ignore
    except Exception as e:
        raise RuntimeError("`datasets` is required for DPO data loading") from e
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return Dataset.from_list(rows)


def run_dpo(config_path: str | Path) -> Dict[str, Any]:
    cfg = load_config(config_path)
    wandb_cfg = cfg.get("wandb", {})
    init_run(
        project=wandb_cfg.get("project", "agentguard-sft"),
        name=cfg.get("run_name", Path(config_path).stem),
        config=cfg,
        tags=wandb_cfg.get("tags", []),
    )

    try:
        from peft import PeftModel  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        from trl import DPOConfig, DPOTrainer  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "transformers, peft, and trl must be installed to run DPO"
        ) from e

    base_cfg = cfg["base"]
    policy_build = build_peft_model(
        {
            "model": {
                "name_or_path": base_cfg["model_name_or_path"],
                "load_in_4bit": base_cfg.get("load_in_4bit", True),
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": "bfloat16",
                "bnb_4bit_use_double_quant": True,
                "torch_dtype": "bfloat16",
            },
            "peft": cfg["peft"],
        }
    )

    # Reference model: same base with the SFT adapter frozen (no new LoRA).
    ref_base = AutoModelForCausalLM.from_pretrained(base_cfg["model_name_or_path"])
    ref_model = PeftModel.from_pretrained(ref_base, base_cfg["sft_adapter_path"])
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(base_cfg["model_name_or_path"], use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    pairs = _load_pairs(cfg["data"]["pairs_path"])

    train_cfg = cfg["train"]
    dpo_args = DPOConfig(
        output_dir=train_cfg["output_dir"],
        beta=train_cfg.get("beta", 0.1),
        loss_type=train_cfg.get("loss_type", "sigmoid"),
        num_train_epochs=train_cfg.get("num_train_epochs", 1),
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.05),
        bf16=train_cfg.get("bf16", True),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        logging_steps=train_cfg.get("logging_steps", 10),
        save_steps=train_cfg.get("save_steps", 500),
        eval_steps=train_cfg.get("eval_steps", 250),
        report_to=train_cfg.get("report_to", "none"),
        max_length=cfg["data"].get("max_seq_len", 2048),
        max_prompt_length=cfg["data"].get("max_prompt_len", 1024),
        seed=cfg.get("seed", 17),
    )

    trainer = DPOTrainer(
        model=policy_build.model,
        ref_model=ref_model,
        args=dpo_args,
        train_dataset=pairs,
        tokenizer=tokenizer,
    )
    result = trainer.train()
    trainer.save_model(train_cfg["output_dir"] + "/checkpoint-final")
    metrics = dict(result.metrics)
    log_metrics({f"dpo/{k}": v for k, v in metrics.items()})
    close_run()
    return metrics
