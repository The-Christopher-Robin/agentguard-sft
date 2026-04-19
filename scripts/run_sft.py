"""Launch a single SFT run from a YAML config."""

from __future__ import annotations

import argparse
from pathlib import Path

from agentguard.train.sft import run_sft


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    metrics = run_sft(args.config)
    print(metrics)


if __name__ == "__main__":
    main()
