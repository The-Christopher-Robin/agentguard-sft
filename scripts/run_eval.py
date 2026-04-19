"""Score a JSONL of predictions with the eval harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentguard.eval.harness import run_eval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", type=Path, help="JSONL of predictions")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    report = run_eval(args.predictions)
    payload = json.dumps(report.as_dict(), indent=2)
    print(payload)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
