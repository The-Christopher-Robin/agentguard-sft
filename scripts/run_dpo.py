"""Launch a DPO run from a YAML config."""

from __future__ import annotations

import argparse
from pathlib import Path

from agentguard.train.dpo import run_dpo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    metrics = run_dpo(args.config)
    print(metrics)


if __name__ == "__main__":
    main()
