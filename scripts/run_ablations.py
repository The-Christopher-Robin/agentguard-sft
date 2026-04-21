"""Quasi-random sweep over the ablation grid.

Reads configs/ablations.yaml, samples a budget-limited set of hyperparameter
combinations, writes a derived config per run under outputs/sweeps/, and kicks
them off sequentially. A real GPU pod would parallelize these; the script is
written so the plan file (sweep.jsonl) is deterministic and replayable.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import yaml


def _set_nested(d: Dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def _expand_grid(grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = list(grid.keys())
    values = [grid[k] if isinstance(grid[k], list) else [grid[k]] for k in keys]
    combos = []
    for combo in itertools.product(*values):
        combos.append({k: v for k, v in zip(keys, combo)})
    return combos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep", type=Path, default=Path("configs/ablations.yaml"), nargs="?")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/sweeps"))
    ap.add_argument("--plan-only", action="store_true", help="write the sweep plan but do not train")
    args = ap.parse_args()

    with args.sweep.open("r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)

    with Path(spec["base_config"]).open("r", encoding="utf-8") as f:
        base = yaml.safe_load(f)

    combos = _expand_grid(spec["grid"])
    n_runs = int(spec.get("sampling", {}).get("n_runs", 25))
    seed = int(base.get("seed", 17))
    rng = random.Random(seed)
    rng.shuffle(combos)
    combos = combos[:n_runs]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.out_dir / "sweep.jsonl"
    with plan_path.open("w", encoding="utf-8") as plan:
        for i, combo in enumerate(combos):
            run_cfg = copy.deepcopy(base)
            for key, val in combo.items():
                _set_nested(run_cfg, key, val)
            run_name = f"sweep_{i:03d}"
            run_cfg["run_name"] = run_name
            run_cfg["train"]["output_dir"] = f"outputs/sweeps/{run_name}"
            cfg_path = args.out_dir / f"{run_name}.yaml"
            with cfg_path.open("w", encoding="utf-8") as f:
                yaml.safe_dump(run_cfg, f, sort_keys=False)
            plan.write(json.dumps({"run": run_name, "config": str(cfg_path), "overrides": combo}) + "\n")

    print(f"planned {len(combos)} runs -> {plan_path}")
    if args.plan_only:
        return

    from agentguard.train.sft import run_sft

    for i, combo in enumerate(combos):
        cfg_path = args.out_dir / f"sweep_{i:03d}.yaml"
        print(f"[{i+1}/{len(combos)}] {cfg_path}")
        run_sft(cfg_path)


if __name__ == "__main__":
    main()
