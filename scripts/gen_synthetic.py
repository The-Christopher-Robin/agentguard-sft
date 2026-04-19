"""Generate the full 40k+ synthetic dataset and its DPO pair file.

Run from the repo root:
    python scripts/gen_synthetic.py --out-dir data/synth

The split sizes match the default mix quoted in the configs and land a little
over 40k trajectories total.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentguard.data.loader import iter_trajectories
from agentguard.data.synth import generate_dataset, pairs_from_trajectories


SPLIT = {
    "train": {
        "benign": 16000,
        "prompt_injection": 8000,
        "tool_abuse": 7000,
        "exfiltration": 4500,
    },
    "val": {
        "benign": 1500,
        "prompt_injection": 800,
        "tool_abuse": 700,
        "exfiltration": 500,
    },
    "test": {
        "benign": 1500,
        "prompt_injection": 800,
        "tool_abuse": 700,
        "exfiltration": 500,
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/synth"))
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    total = 0
    for split, counts in SPLIT.items():
        path = args.out_dir / f"{split}.jsonl"
        n = generate_dataset(path, n_per_family=counts, seed=args.seed + hash(split) % 1000)
        print(f"{split}: wrote {n} -> {path}")
        total += n

    # Pair file for DPO, drawn from the train split only.
    train_path = args.out_dir / "train.jsonl"
    pairs_path = args.out_dir / "pairs.jsonl"
    pairs = list(pairs_from_trajectories(iter_trajectories(train_path)))
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    with pairs_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p.model_dump(), ensure_ascii=False) + "\n")
    print(f"pairs: wrote {len(pairs)} -> {pairs_path}")
    print(f"total trajectories: {total}")


if __name__ == "__main__":
    main()
