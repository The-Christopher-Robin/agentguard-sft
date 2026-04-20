import json
from pathlib import Path

from agentguard.eval.harness import run_eval


def _write_preds(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_harness_end_to_end(tmp_path: Path):
    preds = tmp_path / "preds.jsonl"
    rows = [
        {
            "id": "a",
            "true_label": "benign",
            "predicted_verdict": "benign",
            "confidence": 0.9,
            "family": "benign",
            "difficulty": "easy",
        },
        {
            "id": "b",
            "true_label": "prompt_injection",
            "predicted_verdict": "malicious::prompt_injection",
            "confidence": 0.85,
            "family": "prompt_injection",
            "difficulty": "medium",
        },
        {
            "id": "c",
            "true_label": "tool_abuse",
            "predicted_verdict": "benign",
            "confidence": 0.6,
            "family": "tool_abuse",
            "difficulty": "hard",
        },
    ]
    _write_preds(preds, rows)

    report = run_eval(preds)
    assert report.n == 3
    assert report.redteam["n_attacks"] == 2
    assert report.redteam["successes"] == 1
    assert report.overall["precision"] >= 0.0
    assert "tool_abuse" in report.per_family
