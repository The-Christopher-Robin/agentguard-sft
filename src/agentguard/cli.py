"""Typer CLI.

Run `agentguard --help` after install to see commands. The CLI mirrors what the
scripts/ drivers do, but is lighter and lives inside the package so the
entrypoint defined in pyproject.toml keeps working from anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .data.synth import generate_dataset, pairs_from_trajectories
from .data.loader import iter_trajectories
from .eval.harness import run_eval

app = typer.Typer(add_completion=False, help="AgentGuard CLI")


@app.command("gen-data")
def gen_data(
    out: Path = typer.Option(..., help="output JSONL path"),
    benign: int = typer.Option(18000, help="benign trajectories"),
    injection: int = typer.Option(9000, help="prompt-injection trajectories"),
    tool_abuse: int = typer.Option(8000, help="tool-abuse trajectories"),
    exfil: int = typer.Option(5000, help="exfiltration trajectories"),
    seed: int = typer.Option(17, help="random seed"),
):
    """Generate a synthetic trajectory dataset and write it as JSONL."""
    counts = {
        "benign": benign,
        "prompt_injection": injection,
        "tool_abuse": tool_abuse,
        "exfiltration": exfil,
    }
    n = generate_dataset(out, n_per_family=counts, seed=seed)
    typer.echo(f"wrote {n} trajectories to {out}")


@app.command("gen-pairs")
def gen_pairs(
    trajectories: Path = typer.Argument(..., help="JSONL of labeled trajectories"),
    out: Path = typer.Option(..., help="output JSONL path for DPO pairs"),
):
    """Derive DPO preference pairs from malicious trajectories."""
    pairs = list(pairs_from_trajectories(iter_trajectories(trajectories)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p.model_dump(), ensure_ascii=False) + "\n")
    typer.echo(f"wrote {len(pairs)} pairs to {out}")


@app.command("train-sft")
def train_sft(config: Path = typer.Argument(..., help="path to SFT YAML config")):
    """Run supervised fine-tuning."""
    from .train.sft import run_sft

    metrics = run_sft(config)
    typer.echo(json.dumps(metrics, indent=2))


@app.command("train-dpo")
def train_dpo(config: Path = typer.Argument(..., help="path to DPO YAML config")):
    """Run DPO preference tuning on an SFT adapter."""
    from .train.dpo import run_dpo

    metrics = run_dpo(config)
    typer.echo(json.dumps(metrics, indent=2))


@app.command("eval")
def eval_cmd(
    predictions: Path = typer.Argument(..., help="JSONL of model predictions"),
    out: Optional[Path] = typer.Option(None, help="optional path to write the report JSON"),
):
    """Compute precision, recall, F1, calibration, and red-team attack success."""
    report = run_eval(predictions)
    payload = json.dumps(report.as_dict(), indent=2)
    typer.echo(payload)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    app()
