from pathlib import Path

from agentguard.data.loader import iter_trajectories, load_jsonl
from agentguard.data.schema import Label
from agentguard.data.synth import GeneratorConfig, TrajectoryGenerator, generate_dataset, pairs_from_trajectories


def test_generator_is_deterministic_given_seed():
    cfg = GeneratorConfig(n_per_family={"benign": 5, "prompt_injection": 5, "tool_abuse": 5, "exfiltration": 5})
    a = list(TrajectoryGenerator(cfg).generate())
    b = list(TrajectoryGenerator(cfg).generate())
    assert [t.id for t in a] == [t.id for t in b]


def test_generator_produces_all_families():
    cfg = GeneratorConfig(n_per_family={"benign": 4, "prompt_injection": 4, "tool_abuse": 4, "exfiltration": 4})
    out = list(TrajectoryGenerator(cfg).generate())
    labels = {t.label for t in out}
    assert labels == set(Label)


def test_generate_dataset_writes_jsonl(tmp_path: Path):
    out = tmp_path / "train.jsonl"
    n = generate_dataset(out, n_per_family={"benign": 3, "prompt_injection": 3, "tool_abuse": 3, "exfiltration": 3}, seed=7)
    assert n == 12
    rows = load_jsonl(out)
    assert len(rows) == 12
    assert all("label" in r for r in rows)


def test_pairs_from_trajectories_skips_benign(tmp_path: Path):
    out = tmp_path / "t.jsonl"
    generate_dataset(out, n_per_family={"benign": 5, "prompt_injection": 3, "tool_abuse": 2, "exfiltration": 2})
    pairs = list(pairs_from_trajectories(iter_trajectories(out)))
    assert len(pairs) == 7
    for p in pairs:
        assert p.chosen != p.rejected
