"""Build base causal LM plus a LoRA or 4-bit QLoRA adapter.

The builder reads a config dict (already parsed from YAML), loads the base
model with optional 4-bit quantization via bitsandbytes, attaches a LoRA
adapter through PEFT, and returns the tokenizer plus the peft-wrapped model.
Keeping this in one place means the training scripts stay short and the same
code path is exercised by the unit tests with a tiny stand-in model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


class PeftBuildError(RuntimeError):
    pass


@dataclass
class BuildResult:
    model: Any
    tokenizer: Any
    trainable_params: int
    total_params: int

    def trainable_pct(self) -> float:
        if self.total_params == 0:
            return 0.0
        return 100.0 * self.trainable_params / self.total_params


def _parse_dtype(name: str):
    import torch

    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _make_bnb_config(model_cfg: Dict[str, Any]):
    try:
        from transformers import BitsAndBytesConfig  # type: ignore
    except Exception as e:  # pragma: no cover
        raise PeftBuildError("transformers is required for 4-bit loading") from e

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=_parse_dtype(
            model_cfg.get("bnb_4bit_compute_dtype", "bfloat16")
        ),
        bnb_4bit_use_double_quant=model_cfg.get("bnb_4bit_use_double_quant", True),
    )


def build_tokenizer(name_or_path: str, pad_to_eos: bool = True):
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
    if pad_to_eos and tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def build_peft_model(config: Dict[str, Any]) -> BuildResult:
    """Load base model and wrap it in a LoRA / QLoRA adapter per config."""
    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore
        from transformers import AutoModelForCausalLM  # type: ignore
    except Exception as e:
        raise PeftBuildError(
            "transformers and peft must be installed to build the model"
        ) from e

    model_cfg = config["model"]
    peft_cfg = config["peft"]

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": _parse_dtype(model_cfg.get("torch_dtype", "bfloat16")),
    }
    if model_cfg.get("attn_implementation"):
        load_kwargs["attn_implementation"] = model_cfg["attn_implementation"]

    if model_cfg.get("load_in_4bit", False):
        load_kwargs["quantization_config"] = _make_bnb_config(model_cfg)

    base = AutoModelForCausalLM.from_pretrained(
        model_cfg["name_or_path"],
        **load_kwargs,
    )

    if model_cfg.get("load_in_4bit", False):
        base = prepare_model_for_kbit_training(base)

    lora = LoraConfig(
        r=peft_cfg["r"],
        lora_alpha=peft_cfg.get("lora_alpha", peft_cfg["r"] * 2),
        lora_dropout=peft_cfg.get("lora_dropout", 0.05),
        bias=peft_cfg.get("bias", "none"),
        task_type=peft_cfg.get("task_type", "CAUSAL_LM"),
        target_modules=peft_cfg["target_modules"],
    )

    model = get_peft_model(base, lora)
    tok = build_tokenizer(model_cfg["name_or_path"])

    trainable, total = _count_params(model)
    return BuildResult(model=model, tokenizer=tok, trainable_params=trainable, total_params=total)


def _count_params(model) -> Tuple[int, int]:
    trainable = 0
    total = 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total


def estimate_vram_savings(full_precision_gb: float, quantization: Optional[str]) -> float:
    """Rough VRAM multiplier for a given quantization. Used to annotate logs."""
    if quantization is None or quantization == "fp16":
        return full_precision_gb
    if quantization == "bf16":
        return full_precision_gb
    if quantization == "int8":
        return full_precision_gb / 2.0
    if quantization == "nf4":
        return full_precision_gb / 4.0
    raise ValueError(f"unknown quantization {quantization}")
