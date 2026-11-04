# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Calculate binary classification masks, counts, and evaluation metrics.

Masks identify true and false predictions. Count ratios describe classification performance and
return NaN for undefined denominators.
"""

from designoptpy.core.metrics.classification import (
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
