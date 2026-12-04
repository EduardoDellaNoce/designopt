# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Binary classification diagnostics: confusion-matrix masks, counts, and ratio metrics.

:mod:`designoptpy.core.metrics.classification` defines the metrics and their NaN rule.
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
