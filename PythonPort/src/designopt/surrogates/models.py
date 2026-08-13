"""Lean surrogate-model implementations with sample-major array contracts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _matrix(value: FloatArray, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite one- or two-dimensional array")
    return array


@dataclass(frozen=True, slots=True)
class Prediction:
    """Mean predictions and optional marginal standard deviations."""

    mean: FloatArray
    standard_deviation: FloatArray | None = None

    def __post_init__(self) -> None:
        mean = _matrix(self.mean, "mean")
        object.__setattr__(self, "mean", mean)
        if self.standard_deviation is not None:
            deviation = _matrix(self.standard_deviation, "standard_deviation")
            if deviation.shape != mean.shape or np.any(deviation < 0):
                raise ValueError("standard_deviation must be nonnegative and match mean")
            object.__setattr__(self, "standard_deviation", deviation)


@runtime_checkable
class SurrogateModel(Protocol):
    """Behavior shared by all fast-forward models."""

    @property
    def design_samples(self) -> FloatArray | None: ...

    @property
    def measures(self) -> FloatArray | None: ...

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self: ...

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self: ...

    def predict(self, design_samples: FloatArray) -> Prediction: ...


@dataclass(slots=True)
class LinearSurrogate:
    """Multi-output ordinary or weighted linear least-squares surrogate."""

    include_intercept: bool = True
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    coefficients: FloatArray | None = field(default=None, init=False)

    def fit(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        *,
        sample_weights: FloatArray | None = None,
    ) -> Self:
        x = _matrix(design_samples, "design_samples")
        y = _matrix(measures, "measures")
        if x.shape[0] != y.shape[0] or x.shape[0] == 0:
            raise ValueError("design_samples and measures need the same nonzero row count")
        design = np.column_stack((np.ones(x.shape[0]), x)) if self.include_intercept else x
        if sample_weights is not None:
            weights = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
            if weights.shape != (x.shape[0],) or np.any(weights < 0) or not np.any(weights > 0):
                raise ValueError(
                    "sample_weights must be nonnegative with at least one positive entry"
                )
            root = np.sqrt(weights / np.mean(weights[weights > 0]))
            design = design * root[:, None]
            target = y * root[:, None]
        else:
            target = y
        self.coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        x = _matrix(design_samples, "design_samples")
        y = _matrix(measures, "measures")
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y)
        if x.shape[1] != self.design_samples.shape[1] or y.shape[1] != self.measures.shape[1]:
            raise ValueError("new data dimensions must match the fitted data")
        return self.fit(np.vstack((self.design_samples, x)), np.vstack((self.measures, y)))

    def predict(self, design_samples: FloatArray) -> Prediction:
        if self.coefficients is None or self.design_samples is None:
            raise RuntimeError("the surrogate has not been fitted")
        x = _matrix(design_samples, "design_samples")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted model")
        design = np.column_stack((np.ones(x.shape[0]), x)) if self.include_intercept else x
        return Prediction(design @ self.coefficients)


def polynomial_exponents(n_dimensions: int, degree: int) -> IntArray:
    """Return total-degree polynomial exponents in deterministic graded order."""
    if n_dimensions < 1 or degree < 0:
        raise ValueError("n_dimensions must be positive and degree nonnegative")
    rows = [
        entry for entry in product(range(degree + 1), repeat=n_dimensions) if sum(entry) <= degree
    ]
    rows.sort(key=lambda entry: (sum(entry), tuple(reversed(entry))))
    return np.asarray(rows, dtype=np.int64)


def polynomial_features(samples: FloatArray, exponents: IntArray) -> FloatArray:
    """Evaluate monomials described by exponent rows."""
    x = _matrix(samples, "samples")
    powers = np.asarray(exponents, dtype=np.int64)
    if powers.ndim != 2 or powers.shape[1] != x.shape[1] or np.any(powers < 0):
        raise ValueError("exponents must be a nonnegative matrix matching sample dimensions")
    return np.prod(x[:, None, :] ** powers[None, :, :], axis=2)


@dataclass(slots=True)
class PolynomialSurrogate:
    """Multi-output total-degree polynomial least-squares surrogate."""

    degree: int = 2
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    exponents: IntArray | None = field(default=None, init=False)
    coefficients: FloatArray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.degree < 0:
            raise ValueError("degree must be nonnegative")

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        x = _matrix(design_samples, "design_samples")
        y = _matrix(measures, "measures")
        if x.shape[0] != y.shape[0] or x.shape[0] == 0:
            raise ValueError("design_samples and measures need the same nonzero row count")
        exponents = polynomial_exponents(x.shape[1], self.degree)
        self.coefficients = np.linalg.lstsq(polynomial_features(x, exponents), y, rcond=None)[0]
        self.exponents = exponents
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        x = _matrix(design_samples, "design_samples")
        y = _matrix(measures, "measures")
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y)
        if x.shape[1] != self.design_samples.shape[1] or y.shape[1] != self.measures.shape[1]:
            raise ValueError("new data dimensions must match the fitted data")
        return self.fit(np.vstack((self.design_samples, x)), np.vstack((self.measures, y)))

    def predict(self, design_samples: FloatArray) -> Prediction:
        if self.coefficients is None or self.exponents is None or self.design_samples is None:
            raise RuntimeError("the surrogate has not been fitted")
        x = _matrix(design_samples, "design_samples")
        return Prediction(polynomial_features(x, self.exponents) @ self.coefficients)


@dataclass(slots=True)
class GaussianProcessSurrogate:
    """Small independent-output Gaussian process with an RBF kernel.

    The implementation keeps Bayesian optimization available without making
    scikit-learn a core dependency. Inputs and outputs are standardized, and a
    single isotropic length scale and noise level are fitted by marginal
    likelihood unless explicitly supplied.
    """

    length_scale: float | None = None
    noise: float = 1e-8
    optimize_hyperparameters: bool = True
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    _x_mean: FloatArray | None = field(default=None, init=False, repr=False)
    _x_scale: FloatArray | None = field(default=None, init=False, repr=False)
    _y_mean: FloatArray | None = field(default=None, init=False, repr=False)
    _y_scale: FloatArray | None = field(default=None, init=False, repr=False)
    _factor: tuple[FloatArray, bool] | None = field(default=None, init=False, repr=False)
    _alpha: FloatArray | None = field(default=None, init=False, repr=False)
    _fitted_length_scale: float | None = field(default=None, init=False)
    _fitted_noise: float | None = field(default=None, init=False)

    @staticmethod
    def _kernel(left: FloatArray, right: FloatArray, length_scale: float) -> FloatArray:
        distance_squared = np.sum((left[:, None, :] - right[None, :, :]) ** 2, axis=2)
        return np.exp(-0.5 * distance_squared / (length_scale * length_scale))

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        x = _matrix(design_samples, "design_samples")
        y = _matrix(measures, "measures")
        if x.shape[0] != y.shape[0] or x.shape[0] == 0:
            raise ValueError("design_samples and measures need the same nonzero row count")
        self._x_mean = np.mean(x, axis=0)
        self._x_scale = np.std(x, axis=0)
        self._x_scale[self._x_scale <= np.finfo(float).eps] = 1.0
        self._y_mean = np.mean(y, axis=0)
        self._y_scale = np.std(y, axis=0)
        self._y_scale[self._y_scale <= np.finfo(float).eps] = 1.0
        xs = (x - self._x_mean) / self._x_scale
        ys = (y - self._y_mean) / self._y_scale
        initial_length = self.length_scale or max(np.sqrt(x.shape[1]), 1.0)
        initial_noise = max(self.noise, 1e-12)

        def likelihood(log_parameters: FloatArray) -> float:
            length, noise = np.exp(log_parameters)
            covariance = self._kernel(xs, xs, float(length))
            covariance.flat[:: x.shape[0] + 1] += float(noise)
            try:
                factor = cho_factor(covariance, lower=True, check_finite=False)
                alpha = cho_solve(factor, ys, check_finite=False)
            except np.linalg.LinAlgError:
                return np.inf
            return float(
                0.5 * np.sum(ys * alpha)
                + ys.shape[1] * np.sum(np.log(np.diag(factor[0])))
                + 0.5 * x.shape[0] * ys.shape[1] * np.log(2 * np.pi)
            )

        if self.optimize_hyperparameters and x.shape[0] > 1:
            solution = minimize(
                likelihood,
                np.log([initial_length, initial_noise]),
                method="L-BFGS-B",
                bounds=[(-8.0, 8.0), (-25.0, 0.0)],
            )
            fitted_length, fitted_noise = np.exp(solution.x)
        else:
            fitted_length, fitted_noise = initial_length, initial_noise
        covariance = self._kernel(xs, xs, float(fitted_length))
        covariance.flat[:: x.shape[0] + 1] += float(fitted_noise)
        self._factor = cho_factor(covariance, lower=True, check_finite=False)
        self._alpha = cho_solve(self._factor, ys, check_finite=False)
        self._fitted_length_scale = float(fitted_length)
        self._fitted_noise = float(fitted_noise)
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        x = _matrix(design_samples, "design_samples")
        y = _matrix(measures, "measures")
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y)
        return self.fit(np.vstack((self.design_samples, x)), np.vstack((self.measures, y)))

    def predict(self, design_samples: FloatArray) -> Prediction:
        if any(
            item is None
            for item in (
                self.design_samples,
                self._x_mean,
                self._x_scale,
                self._y_mean,
                self._y_scale,
                self._factor,
                self._alpha,
                self._fitted_length_scale,
            )
        ):
            raise RuntimeError("the surrogate has not been fitted")
        assert self.design_samples is not None
        assert self._x_mean is not None and self._x_scale is not None
        assert self._y_mean is not None and self._y_scale is not None
        assert self._factor is not None and self._alpha is not None
        assert self._fitted_length_scale is not None
        x = _matrix(design_samples, "design_samples")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted model")
        train = (self.design_samples - self._x_mean) / self._x_scale
        query = (x - self._x_mean) / self._x_scale
        cross_covariance = self._kernel(query, train, self._fitted_length_scale)
        normalized_mean = cross_covariance @ self._alpha
        solved = cho_solve(self._factor, cross_covariance.T, check_finite=False)
        variance = np.maximum(1.0 - np.sum(cross_covariance * solved.T, axis=1), 0.0)
        mean = normalized_mean * self._y_scale + self._y_mean
        deviation = np.sqrt(variance)[:, None] * self._y_scale[None, :]
        return Prediction(mean, deviation)
