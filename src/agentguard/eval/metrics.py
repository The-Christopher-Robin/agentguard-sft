"""Classification and calibration metrics.

Everything here is numpy-only so the eval harness runs without touching the
training stack. That makes it easy to compare base, SFT, and DPO outputs side
by side from a laptop.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class BinaryReport:
    precision: float
    recall: float
    f1: float
    accuracy: float
    tp: int
    fp: int
    tn: int
    fn: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
            "tp": float(self.tp),
            "fp": float(self.fp),
            "tn": float(self.tn),
            "fn": float(self.fn),
        }


def binary_classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> BinaryReport:
    """Compute precision, recall, F1, accuracy. `1` is the malicious class."""
    y_true_a = np.asarray(y_true, dtype=int)
    y_pred_a = np.asarray(y_pred, dtype=int)
    if y_true_a.shape != y_pred_a.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    tp = int(np.sum((y_pred_a == 1) & (y_true_a == 1)))
    fp = int(np.sum((y_pred_a == 1) & (y_true_a == 0)))
    tn = int(np.sum((y_pred_a == 0) & (y_true_a == 0)))
    fn = int(np.sum((y_pred_a == 0) & (y_true_a == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    )
    accuracy = (tp + tn) / len(y_true_a) if len(y_true_a) > 0 else 0.0
    return BinaryReport(precision, recall, f1, accuracy, tp, fp, tn, fn)


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[int],
    n_bins: int = 15,
) -> float:
    """Standard ECE over predicted-class confidence."""
    conf = np.asarray(confidences, dtype=float)
    correct_a = np.asarray(correct, dtype=int)
    if conf.shape != correct_a.shape:
        raise ValueError("confidences and correct must have the same shape")

    if len(conf) == 0:
        return 0.0

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            in_bin = (conf >= lo) & (conf <= hi)
        else:
            in_bin = (conf >= lo) & (conf < hi)
        if not np.any(in_bin):
            continue
        bin_acc = float(np.mean(correct_a[in_bin]))
        bin_conf = float(np.mean(conf[in_bin]))
        ece += (np.sum(in_bin) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def per_family_metrics(
    families: Sequence[str],
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, BinaryReport]:
    """Break down binary metrics by attack family name."""
    buckets: Dict[str, Tuple[List[int], List[int]]] = defaultdict(lambda: ([], []))
    for fam, yt, yp in zip(families, y_true, y_pred):
        buckets[fam][0].append(int(yt))
        buckets[fam][1].append(int(yp))
    return {fam: binary_classification_metrics(yt, yp) for fam, (yt, yp) in buckets.items()}


def summarise(reports: Iterable[BinaryReport]) -> Dict[str, float]:
    reports = list(reports)
    if not reports:
        return {}
    return {
        "precision": float(np.mean([r.precision for r in reports])),
        "recall": float(np.mean([r.recall for r in reports])),
        "f1": float(np.mean([r.f1 for r in reports])),
        "accuracy": float(np.mean([r.accuracy for r in reports])),
    }
