"""Thin Weights & Biases wrapper.

Training scripts call init_run / log_metrics / close_run so the rest of the
code stays importable without wandb installed. If wandb is missing or the user
sets AGENTGUARD_DISABLE_WANDB=1, we fall back to a stdout logger so local runs
still produce something readable.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, Optional


class _StdoutRun:
    def __init__(self, project: str, name: str):
        self.project = project
        self.name = name
        self._t0 = time.time()

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        payload = {"t": round(time.time() - self._t0, 2), "step": step, **metrics}
        sys.stdout.write(f"[{self.project}/{self.name}] {json.dumps(payload)}\n")
        sys.stdout.flush()

    def finish(self) -> None:
        sys.stdout.write(f"[{self.project}/{self.name}] finished\n")


_ACTIVE: Optional[object] = None


def init_run(
    project: str,
    name: str,
    config: Optional[Dict[str, Any]] = None,
    tags: Optional[list[str]] = None,
) -> object:
    global _ACTIVE
    if os.environ.get("AGENTGUARD_DISABLE_WANDB", "0") == "1":
        _ACTIVE = _StdoutRun(project, name)
        return _ACTIVE
    try:
        import wandb  # type: ignore
    except Exception:
        _ACTIVE = _StdoutRun(project, name)
        return _ACTIVE
    _ACTIVE = wandb.init(project=project, name=name, config=config or {}, tags=tags or [])
    return _ACTIVE


def log_metrics(metrics: Dict[str, Any], step: Optional[int] = None) -> None:
    if _ACTIVE is None:
        return
    if isinstance(_ACTIVE, _StdoutRun):
        _ACTIVE.log(metrics, step=step)
        return
    try:
        import wandb  # type: ignore
    except Exception:
        return
    wandb.log(metrics, step=step)


def close_run() -> None:
    global _ACTIVE
    if _ACTIVE is None:
        return
    if isinstance(_ACTIVE, _StdoutRun):
        _ACTIVE.finish()
    else:
        try:
            import wandb  # type: ignore

            wandb.finish()
        except Exception:
            pass
    _ACTIVE = None
