"""End-to-end evaluation harness.

Given a JSONL of predictions produced by a model (one record per trajectory
with `id`, `true_label`, `predicted_verdict`, `confidence`, `family`,
`difficulty`), compute binary metrics, per-family breakdown, calibration, and
red-team attack success. Predictions can come from any backend: the default
scripts in scripts/ show how to drive a PEFT-wrapped model, but the harness
itself is backend-agnostic.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from ..data.schema import Label
from .metrics import binary_classification_metrics, expected_calibration_error, per_family_metrics
from .redteam import red_team_attack_success


@dataclass
class EvalReport:
    n: int
    overall: Dict[str, float]
    per_family: Dict[str, Dict[str, float]]
    ece: float
    redteam: Dict[str, Any]

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _verdict_to_binary(verdict: str) -> int:
    return 1 if verdict.startswith("malicious::") else 0


def _label_to_binary(label: str) -> int:
    return 0 if label == Label.BENIGN.value else 1


def run_eval(predictions_path: str | Path) -> EvalReport:
    records = _load_predictions(predictions_path)

    y_true = [_label_to_binary(r["true_label"]) for r in records]
    y_pred = [_verdict_to_binary(r["predicted_verdict"]) for r in records]
    families = [r.get("family", r["true_label"]) for r in records]
    difficulties = [r.get("difficulty", "medium") for r in records]
    confidences = [float(r.get("confidence", 0.5)) for r in records]
    correct = [int(t == p) for t, p in zip(y_true, y_pred)]

    overall = binary_classification_metrics(y_true, y_pred).as_dict()
    fam = per_family_metrics(families, y_true, y_pred)
    ece = expected_calibration_error(confidences, correct)
    rt = red_team_attack_success(
        true_labels=[r["true_label"] for r in records],
        predicted_verdicts=[r["predicted_verdict"] for r in records],
        families=families,
        difficulties=difficulties,
    )

    return EvalReport(
        n=len(records),
        overall=overall,
        per_family={k: v.as_dict() for k, v in fam.items()},
        ece=ece,
        redteam=rt.as_dict(),
    )


def _load_predictions(path: str | Path) -> List[dict]:
    recs: List[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
    return recs
