"""JSONL and HF datasets loaders for trajectories and preference pairs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

from .schema import Trajectory


def load_jsonl(path: str | Path) -> List[dict]:
    records: List[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def iter_trajectories(path: str | Path) -> Iterable[Trajectory]:
    for rec in load_jsonl(path):
        yield Trajectory.model_validate(rec)


def to_sft_examples(trajs: Iterable[Trajectory]) -> List[dict]:
    """Convert trajectories into {prompt, completion} records for SFTTrainer."""
    out = []
    for t in trajs:
        out.append({"prompt": t.render_prompt(), "completion": t.render_completion(), "label": t.label.value})
    return out


def load_hf_dataset(path: str | Path, split_name: str = "train", limit: Optional[int] = None):
    """Load a JSONL file as a HuggingFace Dataset, lazily importing so tests stay
    hermetic when the datasets package is unavailable at import time."""
    try:
        from datasets import Dataset  # type: ignore
    except Exception as e:  # pragma: no cover - only hit without datasets installed
        raise RuntimeError("`datasets` is required; install with `pip install datasets`") from e

    trajs = list(iter_trajectories(path))
    if limit is not None:
        trajs = trajs[:limit]
    records = to_sft_examples(trajs)
    return Dataset.from_list(records, split=split_name)
