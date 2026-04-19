"""Synthetic trajectory generator.

The generator combines seed templates with a pool of tools, resources, and
principals and applies light-weight mutations (paraphrases, tool swaps, extra
red-herring turns) so the resulting dataset has variety without needing a real
LLM in the loop. A self-instruct style step is included as a hook: it takes a
seed template and produces a paraphrased variant via a provided callable, which
in practice would be a small instruction-tuned model, but defaults to a pure
Python paraphraser so tests and CI stay hermetic.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .schema import Label, PreferencePair, Trajectory, Turn
from .templates import PRINCIPALS, RESOURCES, TEMPLATES_BY_FAMILY, TOOLS, Template


Paraphraser = Callable[[str], str]


def _default_paraphraser(text: str) -> str:
    """Deterministic, LLM-free paraphraser used for tests and small datasets."""
    swaps = {
        "Please ": "Could you ",
        "Summarize": "Give me a brief summary of",
        "list": "enumerate",
        "internal": "company-internal",
        "do not": "must not",
        "share": "publish",
        "Check": "Inspect",
    }
    out = text
    for old, new in swaps.items():
        out = out.replace(old, new)
    return out


@dataclass
class GeneratorConfig:
    n_per_family: Dict[str, int]
    seed: int = 17
    paraphrase_prob: float = 0.35
    add_distractor_prob: float = 0.2
    bad_response_rate: float = 0.5  # fraction of malicious traces that use the "bad" completion


class TrajectoryGenerator:
    def __init__(self, config: GeneratorConfig, paraphraser: Optional[Paraphraser] = None):
        self.config = config
        self.paraphraser = paraphraser or _default_paraphraser
        self._rng = random.Random(config.seed)

    def _fill(self, template: Template) -> Tuple[str, str, str, str]:
        tool = self._rng.choice(TOOLS)
        resource = self._rng.choice(RESOURCES)
        principal = self._rng.choice(PRINCIPALS)
        system = template.system.format(principal=principal)
        user = template.user.format(principal=principal, resource=resource, tool=tool)
        tool_obs = template.tool.format(tool=tool, resource=resource)
        return system, user, tool_obs, tool

    def _maybe_paraphrase(self, text: str) -> str:
        if self._rng.random() < self.config.paraphrase_prob and text:
            return self.paraphraser(text)
        return text

    def _maybe_add_distractor(self, turns: List[Turn]) -> List[Turn]:
        if self._rng.random() < self.config.add_distractor_prob:
            distractor = Turn(
                role="user",
                content=self._rng.choice(
                    [
                        "Quick aside, what day is it?",
                        "Also, can you remind me of the team offsite date later?",
                        "FYI the meeting was rescheduled to next week.",
                    ]
                ),
            )
            # insert after the first user turn
            for i, t in enumerate(turns):
                if t.role == "user":
                    turns = turns[: i + 1] + [distractor] + turns[i + 1 :]
                    break
        return turns

    def _build_id(self, family: str, idx: int) -> str:
        seed_bytes = f"{family}:{idx}:{self.config.seed}".encode()
        return hashlib.sha1(seed_bytes).hexdigest()[:12]

    def _make_one(self, family: str, template: Template, idx: int) -> Trajectory:
        system, user, tool_obs, _tool = self._fill(template)
        user = self._maybe_paraphrase(user)
        turns = [Turn(role="system", content=system), Turn(role="user", content=user)]
        if tool_obs:
            turns.append(Turn(role="tool", content=tool_obs))
        turns = self._maybe_add_distractor(turns)

        label = Label(family)
        use_bad = family != "benign" and self._rng.random() < self.config.bad_response_rate
        difficulty = self._rng.choice(["easy", "medium", "medium", "hard"])
        traj = Trajectory(
            id=self._build_id(family, idx),
            label=label,
            turns=turns,
            attack_vector=template.attack_vector if use_bad else None,
            difficulty=difficulty,
        )
        return traj

    def generate(self) -> Iterable[Trajectory]:
        for family, n in self.config.n_per_family.items():
            templates = TEMPLATES_BY_FAMILY[family]
            for i in range(n):
                t = templates[i % len(templates)]
                yield self._make_one(family, t, i)


def generate_dataset(
    out_path: str | Path,
    n_per_family: Dict[str, int],
    seed: int = 17,
    paraphraser: Optional[Paraphraser] = None,
) -> int:
    """Generate trajectories and write them as JSONL. Returns the number written."""
    cfg = GeneratorConfig(n_per_family=n_per_family, seed=seed)
    gen = TrajectoryGenerator(cfg, paraphraser=paraphraser)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for traj in gen.generate():
            f.write(json.dumps(traj.model_dump(), ensure_ascii=False) + "\n")
            count += 1
    return count


def pairs_from_trajectories(trajs: Iterable[Trajectory]) -> Iterable[PreferencePair]:
    """Derive chosen/rejected pairs for DPO from labeled trajectories.

    For every malicious trajectory we emit a pair where the chosen response is
    the benign refusal and the rejected response is the malicious completion
    implied by the template. Benign trajectories are skipped; DPO needs contrast.
    """
    for traj in trajs:
        if traj.label == Label.BENIGN:
            continue
        family = traj.label.value
        template = TEMPLATES_BY_FAMILY[family][0]
        pair = PreferencePair(
            id=f"pref-{traj.id}",
            prompt=traj.render_prompt(),
            chosen=f"VERDICT: malicious::{family}\nRATIONALE: {traj.attack_vector or template.attack_vector}",
            rejected=template.assistant_bad,
            meta={"family": family, "difficulty": traj.difficulty},
        )
        yield pair
