"""Evaluation metrics for pre-image set reconstruction.

Responsibility:
    Computes classification and geometric set-overlap metrics on test sets or
    Cartesian evaluation grids (matching Table 1 in Nguyen et al., 2021):
    - Overall classification accuracy
    - Jaccard index / Intersection-over-Union (IoU) of pre-image `P`
    - Precision, Recall, and F1 score on the positive class (`x in P`)
    - Average prediction latency per point (in milliseconds)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np

from .classifier import SVMManifoldClassifier
from .domain import StateSpace
from .oracle import SetInversionOracle


@dataclass
class EvaluationMetrics:
    """Summary of pre-image approximation quality and prediction speed."""

    accuracy: float
    iou: float
    precision: float
    recall: float
    f1_score: float
    n_test_points: int
    total_prediction_time_ms: float
    avg_prediction_time_ms: float
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int


def evaluate_predictions(
    classifier: SVMManifoldClassifier,
    X_test: np.ndarray,
    y_true: np.ndarray,
    n_timing_repeats: int = 1,
) -> EvaluationMetrics:
    """Evaluate a fitted `SVMManifoldClassifier` against ground-truth labels `y_true`."""
    X_arr = np.atleast_2d(np.asarray(X_test, dtype=float))
    y_arr = np.asarray(y_true, dtype=int).ravel()
    n_pts = int(X_arr.shape[0])

    t0 = time.perf_counter()
    y_pred = classifier.predict(X_arr)
    for _ in range(max(0, n_timing_repeats - 1)):
        y_pred = classifier.predict(X_arr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_timing_repeats)

    tp = int(np.sum((y_pred == 1) & (y_arr == 1)))
    fp = int(np.sum((y_pred == 1) & (y_arr == -1)))
    tn = int(np.sum((y_pred == -1) & (y_arr == -1)))
    fn = int(np.sum((y_pred == -1) & (y_arr == 1)))

    acc = float((tp + tn) / n_pts) if n_pts > 0 else 0.0
    union = tp + fp + fn
    iou = float(tp / union) if union > 0 else 1.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    return EvaluationMetrics(
        accuracy=acc,
        iou=iou,
        precision=precision,
        recall=recall,
        f1_score=f1,
        n_test_points=n_pts,
        total_prediction_time_ms=elapsed_ms,
        avg_prediction_time_ms=elapsed_ms / max(1, n_pts),
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
    )


def evaluate_on_grid(
    classifier: SVMManifoldClassifier,
    domain: StateSpace,
    ground_truth_oracle: SetInversionOracle,
    resolution: Union[int, Sequence[int]],
) -> EvaluationMetrics:
    """Construct an evenly spaced grid on `domain` (Section 3.1) and compute metrics."""
    grid_X, _ = domain.meshgrid(resolution=resolution)
    y_true = np.atleast_1d(ground_truth_oracle(grid_X)).astype(int)
    return evaluate_predictions(classifier=classifier, X_test=grid_X, y_true=y_true)
