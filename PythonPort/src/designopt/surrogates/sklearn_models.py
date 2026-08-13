"""Optional scikit-learn model adapter.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray

from designopt.surrogates.models import CascadeForwardSurrogate, Prediction

FloatArray = NDArray[np.float64]


class _AdaptiveStepwiseRegressor:
    """Sequential linear selector that also supports one-dimensional data."""

    _estimator_type = "regressor"

    def __init__(
        self,
        number_features: int | float | Literal["auto"] = "auto",
        direction: Literal["forward", "backward"] = "forward",
        tolerance: float | None = None,
        cross_validation: int = 5,
        selector_options: dict[str, object] | None = None,
    ) -> None:
        self.number_features = number_features
        self.direction = direction
        self.tolerance = tolerance
        self.cross_validation = cross_validation
        self.selector_options = selector_options
        self.model_: Any | None = None

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return constructor parameters for scikit-learn cloning."""

        del deep
        return {
            "number_features": self.number_features,
            "direction": self.direction,
            "tolerance": self.tolerance,
            "cross_validation": self.cross_validation,
            "selector_options": self.selector_options,
        }

    def __sklearn_tags__(self) -> object:
        """Expose estimator tags without importing scikit-learn eagerly."""

        from sklearn.base import BaseEstimator

        base_tags = getattr(BaseEstimator, "__sklearn_tags__", None)
        if base_tags is None:  # pragma: no cover - scikit-learn before 1.6
            return {"requires_y": True}
        tags: Any = base_tags(self)
        from sklearn.utils import RegressorTags

        tags.estimator_type = "regressor"
        tags.regressor_tags = RegressorTags()
        tags.target_tags.required = True
        return tags

    def _more_tags(self) -> dict[str, bool]:
        """Declare the legacy scikit-learn requirement for a target array."""

        return {"requires_y": True}

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit direct or sequentially selected linear regression."""

        from sklearn.feature_selection import SequentialFeatureSelector
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import make_pipeline

        x = np.asarray(design_samples, dtype=np.float64)
        y = np.asarray(measures, dtype=np.float64).reshape(-1)
        selects_all = (
            x.shape[1] == 1
            or (isinstance(self.number_features, int)
            and self.number_features >= x.shape[1])
            or (isinstance(self.number_features, float)
            and self.number_features >= 1.0)
        )
        if selects_all:
            self.model_ = LinearRegression().fit(x, y)
        else:
            base = LinearRegression()
            selector = SequentialFeatureSelector(
                base,
                n_features_to_select=self.number_features,
                direction=self.direction,
                tol=self.tolerance,
                cv=self.cross_validation,
                **(self.selector_options or {}),
            )
            self.model_ = make_pipeline(selector, LinearRegression()).fit(x, y)
        return self

    def predict(self, design_samples: FloatArray) -> FloatArray:
        """Predict with the fitted selected linear model."""

        if self.model_ is None:
            raise RuntimeError("the stepwise estimator has not been fitted")
        return np.asarray(self.model_.predict(design_samples), dtype=np.float64)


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
        valid = np.all(np.isfinite(x), axis=1) & np.all(np.isfinite(y), axis=1)
        x, y = x[valid], y[valid]
        if x.shape[0] == 0:
            raise ValueError("no finite training samples are available")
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


def regression_tree_surrogate(**estimator_options: object) -> SklearnRegressorSurrogate:
    """Create a scikit-learn decision-tree regression surrogate."""

    try:
        from sklearn.tree import DecisionTreeRegressor
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("install designopt[surrogates] to use regression trees") from error
    return SklearnRegressorSurrogate(DecisionTreeRegressor(**estimator_options))


def ensemble_tree_surrogate(**estimator_options: object) -> SklearnRegressorSurrogate:
    """Create a random-forest ensemble regression surrogate."""

    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("install designopt[surrogates] to use tree ensembles") from error
    options = {"n_estimators": 100, "random_state": 0, **estimator_options}
    return SklearnRegressorSurrogate(RandomForestRegressor(**options))


def kernel_surrogate(**estimator_options: object) -> SklearnRegressorSurrogate:
    """Create a standardized kernel-ridge regression surrogate."""

    try:
        from sklearn.kernel_ridge import KernelRidge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("install designopt[surrogates] to use kernel models") from error
    options = {"kernel": "rbf", **estimator_options}
    return SklearnRegressorSurrogate(make_pipeline(StandardScaler(), KernelRidge(**options)))


def svm_regression_surrogate(**estimator_options: object) -> SklearnRegressorSurrogate:
    """Create a standardized support-vector regression surrogate."""

    try:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVR
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("install designopt[surrogates] to use SVM regression") from error
    options = {"kernel": "rbf", **estimator_options}
    return SklearnRegressorSurrogate(make_pipeline(StandardScaler(), SVR(**options)))


def neural_network_surrogate(**estimator_options: object) -> SklearnRegressorSurrogate:
    """Create a standardized multilayer-perceptron regression surrogate."""

    try:
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("install designopt[surrogates] to use neural networks") from error
    options = {"hidden_layer_sizes": (100,), "max_iter": 1_000, "random_state": 0}
    options.update(estimator_options)
    return SklearnRegressorSurrogate(make_pipeline(StandardScaler(), MLPRegressor(**options)))


def stepwise_linear_surrogate(
    *,
    number_features: int | float | Literal["auto"] = "auto",
    direction: Literal["forward", "backward"] = "forward",
    tolerance: float | None = None,
    cross_validation: int = 5,
    **selector_options: object,
) -> SklearnRegressorSurrogate:
    """Create linear regression with sequential feature selection."""

    try:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("install designopt[surrogates] to use stepwise regression") from error
    if (
        isinstance(cross_validation, bool)
        or not isinstance(cross_validation, int)
        or cross_validation < 2
    ):
        raise ValueError("cross_validation must be an integer of at least two")
    estimator = _AdaptiveStepwiseRegressor(
        number_features=number_features,
        direction=direction,
        tolerance=tolerance,
        cross_validation=cross_validation,
        selector_options=selector_options,
    )
    return SklearnRegressorSurrogate(make_pipeline(StandardScaler(), estimator))


def cascade_forward_network_surrogate(
    *,
    hidden_layer_sizes: tuple[int, ...] = (10,),
    activation: Literal["tanh", "logistic", "relu", "identity"] = "tanh",
    standardize_inputs: bool = True,
    standardize_outputs: bool = True,
    l2_regularization: float = 1e-6,
    maximum_iterations: int = 500,
    tolerance: float = 1e-8,
    initial_weight_scale: float = 0.1,
    random_state: int | None = 0,
) -> CascadeForwardSurrogate:
    """Create the dependency-free native cascade-forward regressor."""

    return CascadeForwardSurrogate(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        standardize_inputs=standardize_inputs,
        standardize_outputs=standardize_outputs,
        l2_regularization=l2_regularization,
        maximum_iterations=maximum_iterations,
        tolerance=tolerance,
        initial_weight_scale=initial_weight_scale,
        random_state=random_state,
    )
