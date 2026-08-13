"""Typed classification and evaluation metrics.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.metrics.classification import (
    ClassificationMetrics,
    ConfusionMatrix,
    classification_evaluation_metrics,
    classification_metrics,
    confusion_matrix,
)

__all__: list[str] = [
    "ClassificationMetrics",
    "ConfusionMatrix",
    "classification_evaluation_metrics",
    "classification_metrics",
    "confusion_matrix",
]
