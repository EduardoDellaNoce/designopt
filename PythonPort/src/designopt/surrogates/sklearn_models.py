"""Optional scikit-learn model adapter.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from designopt.surrogates.models import Prediction

FloatArray = NDArray[np.float64]


@dataclass(slots=True)
class SklearnRegressorSurrogate:
    """Wrap one cloned scikit-learn regressor per output measure."""

    estimator: Any
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    _models: list[Any] = field(default_factory=list, init=False, repr=False)

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        try:
            from sklearn.base import clone
        except ImportError as error:  # pragma: no cover - optional dependency
            raise ImportError("install designopt[surrogates] to use sklearn models") from error
        x = np.asarray(design_samples, dtype=np.float64)
        y = np.asarray(measures, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("training data must be sample-major matrices with matching rows")
        self._models = [clone(self.estimator).fit(x, y[:, index]) for index in range(y.shape[1])]
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        if self.design_samples is None or self.measures is None:
            return self.fit(design_samples, measures)
        x = np.asarray(design_samples, dtype=np.float64)
        y = np.asarray(measures, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("new data must be sample-major matrices with matching rows")
        if x.shape[1] != self.design_samples.shape[1] or y.shape[1] != self.measures.shape[1]:
            raise ValueError("new data dimensions must match the fitted data")
        return self.fit(
            np.vstack((self.design_samples, x)),
            np.vstack((self.measures, y)),
        )

    def predict(self, design_samples: FloatArray) -> Prediction:
        if not self._models:
            raise RuntimeError("the surrogate has not been fitted")
        x = np.asarray(design_samples, dtype=np.float64)
        if x.ndim != 2 or self.design_samples is None:
            raise ValueError("design_samples must be a sample-major matrix")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted data")
        mean = np.column_stack([model.predict(x) for model in self._models])
        standard_deviation: FloatArray | None = None
        try:
            predictions = [model.predict(x, return_std=True) for model in self._models]
            standard_deviation = np.column_stack([entry[1] for entry in predictions])
        except TypeError:
            pass
        return Prediction(mean, standard_deviation)
