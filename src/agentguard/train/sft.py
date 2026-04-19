"""Supervised fine-tuning loop using TRL's SFTTrainer.

The heavy imports (transformers, trl) happen inside run_sft so the rest of the
package can be imported for tests and schema work without a GPU stack.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from ..data.loader import load_hf_dataset
from ..model.peft_builder import build_peft_model
from ..tracking import close_run, init_run, log_metrics


def load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_sft(config_path: str | Path) -> Dict[str, Any]:
    cfg = load_config(config_path)
    wandb_cfg = cfg.get("wandb", {})
    init_run(
        project=wandb_cfg.get("project", "agentguard-sft"),
        name=cfg.get("run_name", Path(config_path).stem),
        config=cfg,
        tags=wandb_cfg.get("tags", []),
    )

    try:
        from transformers import TrainingArguments  # type: ignore
        from trl import SFTConfig, SFTTrainer  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "transformers and trl must be installed to run SFT"
        ) from e

    build = build_peft_model(cfg)
    log_metrics(
        {
            "params/trainable": build.trainable_params,
            "params/total": build.total_params,
            "params/trainable_pct": build.trainable_pct(),
        },
        step=0,
    )

    train_ds = load_hf_dataset(cfg["data"]["train_path"], split_name="train")
    eval_ds = load_hf_dataset(cfg["data"]["eval_path"], split_name="validation")

    train_cfg = cfg["train"]
    args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        weight_decay=train_cfg.get("weight_decay", 0.0),
        bf16=train_cfg.get("bf16", True),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        logging_steps=train_cfg.get("logging_steps", 10),
        save_steps=train_cfg.get("save_steps", 500),
        eval_steps=train_cfg.get("eval_steps", 250),
        evaluation_strategy=train_cfg.get("eval_strategy", "steps"),
        report_to=train_cfg.get("report_to", "none"),
        optim=train_cfg.get("optim", "adamw_torch"),
        seed=cfg.get("seed", 17),
    )

    sft_args = SFTConfig(
        **args.to_dict(),
        max_seq_length=cfg["data"].get("max_seq_len", 2048),
        packing=False,
    )

    trainer = SFTTrainer(
        model=build.model,
        tokenizer=build.tokenizer,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field=None,  # we provide prompt/completion manually below
        formatting_func=_format_example,
    )

    result = trainer.train()
    trainer.save_model(train_cfg["output_dir"] + "/checkpoint-final")
    metrics = dict(result.metrics)
    log_metrics({f"train/{k}": v for k, v in metrics.items()})
    close_run()
    return metrics


def _format_example(example: Dict[str, Any]) -> str:
    return example["prompt"] + "\n" + example["completion"]
