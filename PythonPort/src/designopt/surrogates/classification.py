"""Optional support-vector classification for active-learning workflows.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class ClassificationPrediction:
    labels: BoolArray
    boundary_distance: FloatArray

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels, dtype=bool).reshape(-1)
        distance = np.asarray(self.boundary_distance, dtype=float).reshape(-1)
        if distance.shape != labels.shape or np.any(~np.isfinite(distance)):
            raise ValueError("classification labels and distances must be finite and aligned")
        object.__setattr__(self, "labels", labels.copy())
        object.__setattr__(self, "boundary_distance", distance.copy())


class ClassificationModel(Protocol):
    @property
    def design_samples(self) -> FloatArray: ...

    @property
    def labels(self) -> BoolArray: ...

    def predict(self, designs: FloatArray) -> ClassificationPrediction: ...


@dataclass(slots=True)
class SklearnSvmClassifier:
    """Typed adapter around a locally imported sklearn SVC or OneClassSVM."""

    estimator: object
    design_samples: FloatArray
    labels: BoolArray
    one_class_label: bool | None = None

    def __post_init__(self) -> None:
        samples = np.asarray(self.design_samples, dtype=np.float64)
        labels = np.asarray(self.labels, dtype=np.bool_).reshape(-1)
        if (
            samples.ndim != 2
            or samples.shape[0] == 0
            or labels.shape != (samples.shape[0],)
            or np.any(~np.isfinite(samples))
        ):
            raise ValueError("classifier training data must be finite and sample-major")
        if self.one_class_label is not None and not np.all(labels == self.one_class_label):
            raise ValueError("one_class_label must match every stored training label")
        self.design_samples = samples.copy()
        self.labels = labels.copy()

    @property
    def is_one_class(self) -> bool:
        return self.one_class_label is not None

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        samples = np.asarray(designs, dtype=float)
        if samples.ndim != 2 or samples.shape[1] != self.design_samples.shape[1]:
            raise ValueError("designs must match the classifier training dimension")
        decision_function = cast(Any, self.estimator).decision_function
        distance = np.asarray(decision_function(samples), dtype=float).reshape(-1)
        if self.one_class_label is not None:
            predicted = np.where(distance >= 0, self.one_class_label, not self.one_class_label)
        else:
            predicted = np.asarray(cast(Any, self.estimator).predict(samples), dtype=bool)
        return ClassificationPrediction(predicted, distance)


def train_svm_classifier(
    design_samples: FloatArray,
    labels: BoolArray,
    *,
    two_class_options: Mapping[str, object] | None = None,
    one_class_options: Mapping[str, object] | None = None,
) -> SklearnSvmClassifier:
    """Train an optional sklearn SVM, including the one-class bootstrap case."""

    try:
        from sklearn.svm import SVC, OneClassSVM
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("install designopt[surrogates] to train SVM classifiers") from error
    samples = np.asarray(design_samples, dtype=float)
    target = np.asarray(labels, dtype=bool).reshape(-1)
    if (
        samples.ndim != 2
        or samples.shape[0] == 0
        or target.shape != (samples.shape[0],)
        or np.any(~np.isfinite(samples))
    ):
        raise ValueError("classification training data must be finite and sample-major")
    unique = np.unique(target)
    if unique.size == 1:
        options: dict[str, Any] = {"kernel": "rbf", "gamma": "scale", "nu": 0.05}
        if one_class_options is not None:
            options.update(cast(dict[str, Any], dict(one_class_options)))
        estimator = OneClassSVM(**options).fit(samples)
        return SklearnSvmClassifier(estimator, samples.copy(), target.copy(), bool(unique[0]))
    options = {"kernel": "rbf", "gamma": "scale", "class_weight": "balanced"}
    if two_class_options is not None:
        options.update(cast(dict[str, Any], dict(two_class_options)))
    estimator = SVC(**options).fit(samples, target)
    return SklearnSvmClassifier(estimator, samples.copy(), target.copy())
