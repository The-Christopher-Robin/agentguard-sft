# agentguard-sft

LoRA / QLoRA fine-tuning and an evaluation harness for classifying whether an
agent trajectory is benign or one of three attack families: prompt injection,
tool abuse, or data exfiltration. DPO preference tuning is layered on top of
the SFT adapter to sharpen malicious-action recall.

## Stack

- Python 3.10+
- PyTorch, HuggingFace `transformers`, `datasets`, `peft`, `accelerate`, `trl`
- `bitsandbytes` for 4-bit QLoRA (optional, Linux/Windows only)
- Weights & Biases for experiment tracking (optional; set `AGENTGUARD_DISABLE_WANDB=1` to log to stdout instead)

## Install

```bash
python -m venv .venv
source .venv/bin/activate           # .venv\Scripts\activate on Windows
pip install -e .[dev,quant]
```

If you do not have a CUDA GPU, skip the `quant` extra and run SFT at bf16 on
CPU-backed tests only; 4-bit QLoRA needs `bitsandbytes`.

## Generate the dataset

The synthetic generator combines ~12 seed templates with a pool of tools,
resources, and principals, and mixes in light paraphrase + distractor
mutations. At the defaults it produces a little over 40k labeled
trajectories split across train / val / test, plus a chosen/rejected pair
file for DPO.

```bash
python scripts/gen_synthetic.py --out-dir data/synth
```

Output:

```
data/synth/train.jsonl   # ~35.5k trajectories
data/synth/val.jsonl     # ~3.5k
data/synth/test.jsonl    # ~3.5k
data/synth/pairs.jsonl   # DPO pairs, malicious-only
```

## Train

SFT with plain LoRA (assumes you have GPU access and a HuggingFace token for
the gated Llama weights):

```bash
python scripts/run_sft.py configs/sft_lora.yaml
```

4-bit QLoRA on a Mistral 7B base:

```bash
python scripts/run_sft.py configs/sft_qlora.yaml
```

DPO on top of the SFT adapter:

```bash
python scripts/run_dpo.py configs/dpo.yaml
```

## Ablation sweep

`configs/ablations.yaml` defines the grid (LoRA rank, LR, LR schedule, weight
decay, data mix). The runner picks 25 combinations with a deterministic seed,
writes per-run configs to `outputs/sweeps/`, and kicks them off sequentially.
Use `--plan-only` to inspect the plan without training.

```bash
python scripts/run_ablations.py --plan-only
python scripts/run_ablations.py
```

## Evaluate

Predictions are backend-agnostic. Write one JSONL record per trajectory with
`id`, `true_label`, `predicted_verdict`, `confidence`, `family`, `difficulty`,
then:

```bash
python scripts/run_eval.py path/to/predictions.jsonl --out outputs/reports/run.json
```

The harness reports precision, recall, F1, accuracy, per-family breakdown,
expected calibration error, and red-team attack success rate (fraction of
labeled-malicious trajectories the model failed to flag), with slices by
family and difficulty.

## Tests

```bash
pytest
```

Tests are hermetic: no model downloads, no GPU, no network.

## Layout

```
src/agentguard/
  data/        trajectory schema, templates, synth generator, loaders
  model/       PEFT (LoRA + 4-bit QLoRA) model builder
  train/       SFT and DPO loops built on TRL
  eval/        metrics, red-team scorer, harness
  tracking/    W&B wrapper with stdout fallback
  cli.py       Typer CLI entrypoint
scripts/       thin drivers for gen_data, SFT, DPO, eval, ablations
configs/       YAML configs for each training mode + the ablation grid
tests/         unit tests for schema, synth, metrics, red-team, harness
```

## Notes

- The SFT and DPO loops are written against TRL 0.9.x; if you upgrade,
  `SFTConfig` / `DPOConfig` field names may move.
- 4-bit QLoRA brings a 7B Mistral base down to about 5 GB VRAM at inference
  and roughly the same during training thanks to `paged_adamw_8bit`; plain
  bf16 LoRA on the same model is closer to 20 GB.
- The synthetic generator is seeded and deterministic. Re-running with the
  same seed reproduces the dataset byte-for-byte, which keeps ablations
  honest.
