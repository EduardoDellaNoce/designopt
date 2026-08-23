"""Lean surrogate-model implementations with sample-major array contracts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any, Literal, Protocol, Self, cast, runtime_checkable

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, IntArray

NonlinearModelFunction = Callable[[FloatArray, FloatArray], FloatArray]
GaussianKernelFunction = Callable[[FloatArray, FloatArray, FloatArray], FloatArray]
GaussianBasisFunction = Callable[[FloatArray], FloatArray]
GaussianKernelName = Literal[
    "squared_exponential",
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
]
GaussianBasisName = Literal["zero", "constant", "linear", "quadratic"]


def _matrix(value: FloatArray, name: str) -> FloatArray:
    """Normalize a finite vector or matrix to a sample-major two-dimensional array."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite one- or two-dimensional array")
    return array


def _training_matrices(
    design_samples: FloatArray,
    measures: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Filter paired design/measure matrices to rows finite in every column."""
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
    return x, y


@dataclass(frozen=True, slots=True)
class Prediction(ImmutableArrayRecord):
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
        ImmutableArrayRecord.__post_init__(self)


def select_prediction(
    prediction: Prediction,
    measure_index: int | Sequence[int] | IntArray | None = None,
) -> Prediction:
    """Select zero-based output measures from a prediction.

    A caller can select output measures by an optional measure index.
    Keeping selection as a shared function lets third-party Python surrogate
    implementations retain the small ``predict(samples)`` protocol.

    Parameters
    ----------
    prediction : Prediction
        Sample-major predictive means and optional standard deviations.
    measure_index : int or sequence of int, optional
        Zero-based output columns to retain. ``None`` or an empty sequence
        retains every output.

    Returns
    -------
    Prediction
        Prediction containing the selected columns in the requested order.

    Raises
    ------
    IndexError
        If any requested output index is outside the available range.
    """

    if measure_index is None:
        return prediction
    indices = np.asarray(measure_index, dtype=np.int64).reshape(-1)
    if indices.size == 0:
        return prediction
    if np.any(indices < 0) or np.any(indices >= prediction.mean.shape[1]):
        raise IndexError("measure_index contains an unavailable output column")
    deviation = prediction.standard_deviation
    return Prediction(
        prediction.mean[:, indices],
        None if deviation is None else deviation[:, indices],
    )


def predict_measures(
    model: SurrogateModel,
    design_samples: FloatArray,
    measure_index: int | Sequence[int] | IntArray | None = None,
) -> Prediction:
    """Predict all or selected zero-based measures from any surrogate model.

    Parameters
    ----------
    model : SurrogateModel
        Fitted surrogate implementing the common prediction protocol.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Sample-major query designs.
    measure_index : int or sequence of int, optional
        Zero-based output columns to retain. ``None`` selects all outputs.

    Returns
    -------
    Prediction
        Selected mean and optional standard-deviation columns, each with
        ``n_samples`` rows.
    """

    return select_prediction(model.predict(design_samples), measure_index)


@runtime_checkable
class SurrogateModel(Protocol):
    """Behavior shared by all fast-forward models."""

    @property
    def design_samples(self) -> FloatArray | None:
        """Return fitted sample-major input designs, or ``None`` before fitting.

        Returns
        -------
        ndarray of shape (n_training_samples, n_dimensions) or None
            A copy or stored view of the accepted finite training designs.
        """
        ...

    @property
    def measures(self) -> FloatArray | None:
        """Return fitted output measures, or ``None`` before fitting.

        Returns
        -------
        ndarray of shape (n_training_samples, n_measures) or None
            Finite measures paired with :attr:`design_samples`.
        """
        ...

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit the model from paired sample-major training data.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs; rows containing nonfinite data may be discarded.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses paired row-for-row with ``design_samples``.

        Returns
        -------
        Self
            The fitted model instance.
        """
        ...

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append compatible observations and refit the model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New sample-major training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New responses matching the fitted input and output widths.

        Returns
        -------
        Self
            The refitted model instance.
        """
        ...

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Predict output means and optional marginal uncertainty.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major query designs matching the fitted input width.

        Returns
        -------
        Prediction
            Means and optional standard deviations of shape
            ``(n_samples, n_measures)``.
        """
        ...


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
        """Fit an ordinary or weighted multi-output linear model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major training designs. Rows with nonfinite data are removed.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Responses paired with the training designs.
        sample_weights : ndarray, optional
            Nonnegative row weights of shape ``(n_samples,)`` or a symmetric
            positive-semidefinite matrix of shape ``(n_samples, n_samples)``.

        Returns
        -------
        Self
            This instance with fitted coefficients and filtered training data.

        Raises
        ------
        ValueError
            If shapes disagree or the supplied weights are invalid.
        """
        raw_x = np.asarray(design_samples, dtype=np.float64)
        raw_y = np.asarray(measures, dtype=np.float64)
        if raw_y.ndim == 1:
            raw_y = raw_y[:, None]
        if raw_x.ndim != 2 or raw_y.ndim != 2 or raw_x.shape[0] != raw_y.shape[0]:
            raise ValueError("training data must be sample-major matrices with matching rows")
        valid = np.all(np.isfinite(raw_x), axis=1) & np.all(np.isfinite(raw_y), axis=1)
        x, y = raw_x[valid], raw_y[valid]
        if x.shape[0] == 0:
            raise ValueError("no finite training samples are available")
        design = np.column_stack((np.ones(x.shape[0]), x)) if self.include_intercept else x
        if sample_weights is not None:
            weights = np.asarray(sample_weights, dtype=np.float64)
            if weights.ndim == 1:
                if weights.shape != (raw_x.shape[0],):
                    raise ValueError("sample_weights vector must match the original sample count")
                weights = weights[valid]
                if np.any(~np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights > 0):
                    raise ValueError(
                        "sample_weights must be finite, nonnegative, and contain a positive entry"
                    )
                root_weights = np.sqrt(weights / np.mean(weights[weights > 0]))
                design = design * root_weights[:, None]
                target = y * root_weights[:, None]
            elif weights.ndim == 2:
                if weights.shape != (raw_x.shape[0], raw_x.shape[0]):
                    raise ValueError("sample_weights matrix must be square with one row per sample")
                weights = weights[np.ix_(valid, valid)]
                if np.any(~np.isfinite(weights)) or not np.allclose(weights, weights.T):
                    raise ValueError("sample_weights matrix must be finite and symmetric")
                eigenvalues, eigenvectors = np.linalg.eigh(weights)
                tolerance = (
                    np.finfo(float).eps
                    * max(weights.shape[0], 1)
                    * max(float(np.max(np.abs(eigenvalues))), 1.0)
                )
                if np.any(eigenvalues < -tolerance) or not np.any(eigenvalues > tolerance):
                    raise ValueError(
                        "sample_weights matrix must be positive semidefinite and nonzero"
                    )
                root_matrix = np.sqrt(np.maximum(eigenvalues, 0.0))[:, None] * eigenvectors.T
                design = root_matrix @ design
                target = root_matrix @ y
            else:
                raise ValueError("sample_weights must be a vector or square matrix")
        else:
            target = y
        self.coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        *,
        sample_weights: FloatArray | None = None,
    ) -> Self:
        """Append observations and refit the weighted linear model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New sample-major training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New output observations.
        sample_weights : ndarray, optional
            Weights passed to :meth:`fit` for the combined data set.

        Returns
        -------
        Self
            This refitted model.
        """
        x, y = _training_matrices(design_samples, measures)
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y, sample_weights=sample_weights)
        if x.shape[1] != self.design_samples.shape[1] or y.shape[1] != self.measures.shape[1]:
            raise ValueError("new data dimensions must match the fitted data")
        return self.fit(
            np.vstack((self.design_samples, x)),
            np.vstack((self.measures, y)),
            sample_weights=sample_weights,
        )

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Predict outputs from the fitted linear coefficients.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs matching the fitted design width.

        Returns
        -------
        Prediction
            Mean array of shape ``(n_samples, n_measures)`` without uncertainty.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        """
        if self.coefficients is None or self.design_samples is None:
            raise RuntimeError("the surrogate has not been fitted")
        x = _matrix(design_samples, "design_samples")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted model")
        design = np.column_stack((np.ones(x.shape[0]), x)) if self.include_intercept else x
        return Prediction(design @ self.coefficients)


def polynomial_exponents(n_dimensions: int, degree: int) -> IntArray:
    """Return total-degree polynomial exponents in deterministic graded order.

    Parameters
    ----------
    n_dimensions : int
        Positive number of input variables.
    degree : int
        Maximum nonnegative total polynomial degree.

    Returns
    -------
    ndarray of int, shape (n_terms, n_dimensions)
        Exponent vectors sorted first by total degree and then deterministically
        within a degree.
    """
    if n_dimensions < 1 or degree < 0:
        raise ValueError("n_dimensions must be positive and degree nonnegative")
    rows = [
        entry for entry in product(range(degree + 1), repeat=n_dimensions) if sum(entry) <= degree
    ]
    rows.sort(key=lambda entry: (sum(entry), tuple(reversed(entry))))
    return np.asarray(rows, dtype=np.int64)


def polynomial_features(samples: FloatArray, exponents: IntArray) -> FloatArray:
    """Evaluate monomials described by exponent rows.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, n_dimensions)
        Sample-major input coordinates.
    exponents : ndarray of int, shape (n_terms, n_dimensions)
        Nonnegative power of each input variable in each monomial.

    Returns
    -------
    ndarray of shape (n_samples, n_terms)
        Monomial feature matrix.
    """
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
        if isinstance(self.degree, bool) or not isinstance(self.degree, int) or self.degree < 0:
            raise ValueError("degree must be a nonnegative integer")

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit total-degree polynomial coefficients by least squares.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major training designs.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses.

        Returns
        -------
        Self
            This fitted polynomial model.
        """
        x, y = _training_matrices(design_samples, measures)
        exponents = polynomial_exponents(x.shape[1], self.degree)
        self.coefficients = np.linalg.lstsq(polynomial_features(x, exponents), y, rcond=None)[0]
        self.exponents = exponents
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append compatible observations and refit polynomial coefficients.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New training responses.

        Returns
        -------
        Self
            This refitted polynomial model.
        """
        x, y = _training_matrices(design_samples, measures)
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y)
        if x.shape[1] != self.design_samples.shape[1] or y.shape[1] != self.measures.shape[1]:
            raise ValueError("new data dimensions must match the fitted data")
        return self.fit(np.vstack((self.design_samples, x)), np.vstack((self.measures, y)))

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Evaluate the fitted polynomial at query designs.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major query designs.

        Returns
        -------
        Prediction
            Polynomial means of shape ``(n_samples, n_measures)`` without uncertainty.
        """
        if self.coefficients is None or self.exponents is None or self.design_samples is None:
            raise RuntimeError("the surrogate has not been fitted")
        x = _matrix(design_samples, "design_samples")
        return Prediction(polynomial_features(x, self.exponents) @ self.coefficients)


def quadratic_response(parameters: FloatArray, design_samples: FloatArray) -> FloatArray:
    """Evaluate an intercept plus independent linear and quadratic terms.

    Parameters
    ----------
    parameters : ndarray of shape (1 + 2 * n_dimensions,)
        Intercept followed by linear and elementwise-square coefficients.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Query designs.

    Returns
    -------
    ndarray of shape (n_samples,)
        Scalar quadratic response for each design.
    """

    x = _matrix(design_samples, "design_samples")
    beta = np.asarray(parameters, dtype=np.float64).reshape(-1)
    expected = 1 + 2 * x.shape[1]
    if beta.size != expected:
        raise ValueError(f"quadratic response requires {expected} parameters")
    return np.asarray(
        beta[0] + x @ beta[1 : 1 + x.shape[1]] + x**2 @ beta[1 + x.shape[1] :],
        dtype=np.float64,
    )


@dataclass(slots=True)
class NonlinearSurrogate:
    """Independent-output nonlinear least-squares surrogate.

    The default model is the intercept-plus-linear-plus-quadratic
    response.  A failed nonlinear fit can either raise or use a transparent
    linear least-squares fallback for that output.
    """

    model_function: NonlinearModelFunction = quadratic_response
    initial_parameters: FloatArray | Sequence[FloatArray] | None = None
    least_squares_options: Mapping[str, Any] = field(default_factory=dict)
    fit_failure_action: Literal["fallback", "error"] = "fallback"
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    parameters: tuple[FloatArray, ...] = field(default=(), init=False)
    used_fallback: tuple[bool, ...] = field(default=(), init=False)

    def __post_init__(self) -> None:
        if not callable(self.model_function):
            raise TypeError("model_function must be callable")
        if self.fit_failure_action not in ("fallback", "error"):
            raise ValueError("fit_failure_action must be 'fallback' or 'error'")

    def _initial_for_measure(self, x: FloatArray, y: FloatArray, index: int) -> FloatArray:
        """Choose the explicit or inferred nonlinear-fit parameter seed for one output."""
        if self.initial_parameters is None:
            if self.model_function is not quadratic_response:
                raise ValueError("custom nonlinear models require initial_parameters")
            design = np.column_stack((np.ones(x.shape[0]), x))
            linear = np.linalg.lstsq(design, y, rcond=None)[0]
            scale = float(np.std(y)) / (float(np.max(np.std(x, axis=0))) ** 2 + np.finfo(float).eps)
            return np.concatenate((linear, np.full(x.shape[1], 0.01 * scale)))
        if isinstance(self.initial_parameters, np.ndarray):
            return np.asarray(self.initial_parameters, dtype=np.float64).reshape(-1)
        assert self.measures is not None
        if len(self.initial_parameters) != self.measures.shape[1]:
            raise ValueError("initial parameter sequence must have one entry per measure")
        return np.asarray(self.initial_parameters[index], dtype=np.float64).reshape(-1)

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit one nonlinear least-squares model per output measure.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major training designs; nonfinite rows are discarded.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Responses paired with the training designs.

        Returns
        -------
        Self
            This model with one parameter vector per output and fallback flags.

        Raises
        ------
        ValueError
            If training shapes or initial parameters are invalid.
        """
        raw_x = np.asarray(design_samples, dtype=np.float64)
        raw_y = np.asarray(measures, dtype=np.float64)
        if raw_x.ndim != 2:
            raise ValueError("design_samples must be a sample-major matrix")
        if raw_y.ndim == 1:
            raw_y = raw_y[:, None]
        if raw_y.ndim != 2 or raw_y.shape[0] != raw_x.shape[0]:
            raise ValueError("design_samples and measures must have matching rows")
        valid = np.all(np.isfinite(raw_x), axis=1) & np.all(np.isfinite(raw_y), axis=1)
        x, y = raw_x[valid], raw_y[valid]
        if x.shape[0] == 0:
            raise ValueError("no finite training samples are available")
        self.design_samples = x.copy()
        self.measures = y.copy()
        parameters: list[FloatArray] = []
        fallback: list[bool] = []
        linear_design = np.column_stack((np.ones(x.shape[0]), x))
        for index in range(y.shape[1]):
            initial = self._initial_for_measure(x, y[:, index], index)
            if initial.size == 0 or np.any(~np.isfinite(initial)):
                raise ValueError("initial parameters must be nonempty and finite")
            try:
                target = y[:, index].copy()

                def residual(
                    beta: FloatArray,
                    target_measure: FloatArray = target,
                ) -> FloatArray:
                    """Return nonlinear least-squares residuals for one output.

                    Parameters
                    ----------
                    beta : ndarray
                        Candidate parameter vector for ``model_function``.
                    target_measure : ndarray of shape (n_samples,)
                        Captured training values for the current output.

                    Returns
                    -------
                    ndarray of shape (n_samples,)
                        Prediction minus target at each training design.
                    """
                    return (
                        np.asarray(self.model_function(beta, x), dtype=np.float64).reshape(-1)
                        - target_measure
                    )

                result = least_squares(
                    residual,
                    initial,
                    **dict(self.least_squares_options),
                )
                if not result.success or np.any(~np.isfinite(result.x)):
                    raise RuntimeError(result.message)
                fitted = np.asarray(result.x, dtype=np.float64)
                used_fallback = False
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                if self.fit_failure_action == "error":
                    raise
                fitted = np.linalg.lstsq(linear_design, y[:, index], rcond=None)[0]
                used_fallback = True
            parameters.append(fitted)
            fallback.append(used_fallback)
        self.parameters = tuple(parameters)
        self.used_fallback = tuple(fallback)
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append observations and refit every nonlinear output model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New sample-major designs matching the fitted input width.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New responses matching the fitted output width.

        Returns
        -------
        Self
            This refitted nonlinear surrogate.
        """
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
        return self.fit(np.vstack((self.design_samples, x)), np.vstack((self.measures, y)))

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Evaluate each fitted nonlinear or fallback response model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major query designs.

        Returns
        -------
        Prediction
            Means of shape ``(n_samples, n_measures)`` without uncertainty.

        Raises
        ------
        RuntimeError
            If the surrogate has not been fitted.
        """
        if self.design_samples is None or not self.parameters:
            raise RuntimeError("the surrogate has not been fitted")
        x = _matrix(design_samples, "design_samples")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted model")
        columns: list[FloatArray] = []
        linear_design = np.column_stack((np.ones(x.shape[0]), x))
        for parameters, fallback in zip(self.parameters, self.used_fallback, strict=True):
            predicted = (
                linear_design @ parameters
                if fallback
                else np.asarray(self.model_function(parameters, x), dtype=np.float64).reshape(-1)
            )
            if predicted.shape != (x.shape[0],) or np.any(~np.isfinite(predicted)):
                raise ValueError("model_function returned invalid predictions")
            columns.append(predicted)
        return Prediction(np.column_stack(columns))


@dataclass(slots=True)
class CascadeForwardSurrogate:
    """Native cascade-forward neural-network regressor.

    Each hidden layer receives the standardized original inputs and every
    preceding hidden activation.  The linear output layer likewise receives
    the original inputs plus every hidden activation.  This preserves the
    defining direct and cascading connections of a cascade-forward network
    without introducing another required dependency.
    """

    hidden_layer_sizes: tuple[int, ...] = (10,)
    activation: Literal["tanh", "logistic", "relu", "identity"] = "tanh"
    standardize_inputs: bool = True
    standardize_outputs: bool = True
    l2_regularization: float = 1e-6
    maximum_iterations: int = 500
    tolerance: float = 1e-8
    initial_weight_scale: float = 0.1
    random_state: int | None = 0
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    hidden_weights: tuple[FloatArray, ...] = field(default=(), init=False)
    hidden_biases: tuple[FloatArray, ...] = field(default=(), init=False)
    output_weights: FloatArray | None = field(default=None, init=False)
    output_bias: FloatArray | None = field(default=None, init=False)
    optimization_result: object | None = field(default=None, init=False, repr=False)
    _x_mean: FloatArray | None = field(default=None, init=False, repr=False)
    _x_scale: FloatArray | None = field(default=None, init=False, repr=False)
    _y_mean: FloatArray | None = field(default=None, init=False, repr=False)
    _y_scale: FloatArray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.hidden_layer_sizes or any(
            isinstance(size, bool) or not isinstance(size, int) or size <= 0
            for size in self.hidden_layer_sizes
        ):
            raise ValueError("hidden_layer_sizes must contain positive integers")
        if self.activation not in ("tanh", "logistic", "relu", "identity"):
            raise ValueError("activation must be tanh, logistic, relu, or identity")
        if (
            isinstance(self.maximum_iterations, bool)
            or not isinstance(self.maximum_iterations, int)
            or self.maximum_iterations <= 0
        ):
            raise ValueError("maximum_iterations must be a positive integer")
        for name, value, allow_zero in (
            ("l2_regularization", self.l2_regularization, True),
            ("tolerance", self.tolerance, False),
            ("initial_weight_scale", self.initial_weight_scale, False),
        ):
            if not np.isfinite(value) or value < 0 or (not allow_zero and value == 0):
                qualifier = "nonnegative" if allow_zero else "positive"
                raise ValueError(f"{name} must be finite and {qualifier}")
        if self.random_state is not None and (
            isinstance(self.random_state, bool) or not isinstance(self.random_state, int)
        ):
            raise ValueError("random_state must be an integer or None")

    def _activate(self, value: FloatArray) -> FloatArray:
        """Apply the configured cascade-network hidden activation."""
        if self.activation == "tanh":
            return np.tanh(value)
        if self.activation == "logistic":
            clipped = np.clip(value, -40.0, 40.0)
            return 1.0 / (1.0 + np.exp(-clipped))
        if self.activation == "relu":
            return np.maximum(value, 0.0)
        return value

    def _activation_derivative(
        self,
        preactivation: FloatArray,
        activation: FloatArray,
    ) -> FloatArray:
        """Evaluate the configured hidden-activation derivative for backpropagation."""
        if self.activation == "tanh":
            return 1.0 - activation**2
        if self.activation == "logistic":
            return activation * (1.0 - activation)
        if self.activation == "relu":
            return np.asarray(preactivation > 0.0, dtype=np.float64)
        return np.ones_like(preactivation)

    def _parameter_shapes(
        self,
        input_dimension: int,
        output_dimension: int,
    ) -> tuple[tuple[tuple[int, int], ...], tuple[int, int]]:
        """Return deterministic hidden and output weight shapes for the cascade topology."""
        hidden_shapes: list[tuple[int, int]] = []
        preceding = 0
        for size in self.hidden_layer_sizes:
            hidden_shapes.append((input_dimension + preceding, size))
            preceding += size
        return tuple(hidden_shapes), (input_dimension + preceding, output_dimension)

    def _unpack(
        self,
        parameters: FloatArray,
        input_dimension: int,
        output_dimension: int,
    ) -> tuple[tuple[FloatArray, ...], tuple[FloatArray, ...], FloatArray, FloatArray]:
        """Reshape one flat optimizer vector into cascade weights and biases."""
        hidden_shapes, output_shape = self._parameter_shapes(input_dimension, output_dimension)
        offset = 0
        hidden_weights: list[FloatArray] = []
        hidden_biases: list[FloatArray] = []
        for shape in hidden_shapes:
            size = shape[0] * shape[1]
            hidden_weights.append(parameters[offset : offset + size].reshape(shape))
            offset += size
            hidden_biases.append(parameters[offset : offset + shape[1]])
            offset += shape[1]
        output_size = output_shape[0] * output_shape[1]
        output_weights = parameters[offset : offset + output_size].reshape(output_shape)
        offset += output_size
        output_bias = parameters[offset : offset + output_shape[1]]
        offset += output_shape[1]
        if offset != parameters.size:
            raise ValueError("cascade-forward parameter vector has an invalid size")
        return (
            tuple(hidden_weights),
            tuple(hidden_biases),
            output_weights,
            output_bias,
        )

    def _forward(
        self,
        samples: FloatArray,
        hidden_weights: tuple[FloatArray, ...],
        hidden_biases: tuple[FloatArray, ...],
        output_weights: FloatArray,
        output_bias: FloatArray,
    ) -> tuple[FloatArray, tuple[FloatArray, ...], tuple[FloatArray, ...], tuple[FloatArray, ...]]:
        """Evaluate direct and cascading hidden connections and the linear output layer."""
        activations: list[FloatArray] = []
        preactivations: list[FloatArray] = []
        layer_inputs: list[FloatArray] = []
        for weights, bias in zip(hidden_weights, hidden_biases, strict=True):
            layer_input = np.column_stack((samples, *activations))
            preactivation = layer_input @ weights + bias
            activation = self._activate(preactivation)
            layer_inputs.append(layer_input)
            preactivations.append(preactivation)
            activations.append(activation)
        output_features = np.column_stack((samples, *activations))
        prediction = output_features @ output_weights + output_bias
        return prediction, tuple(layer_inputs), tuple(preactivations), tuple(activations)

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit cascade-forward network weights with L-BFGS-B.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major training designs.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses.

        Returns
        -------
        Self
            This fitted network, including normalization and optimizer state.
        """
        x, y = _training_matrices(design_samples, measures)
        self._x_mean = np.mean(x, axis=0) if self.standardize_inputs else np.zeros(x.shape[1])
        self._x_scale = np.std(x, axis=0) if self.standardize_inputs else np.ones(x.shape[1])
        self._y_mean = np.mean(y, axis=0) if self.standardize_outputs else np.zeros(y.shape[1])
        self._y_scale = np.std(y, axis=0) if self.standardize_outputs else np.ones(y.shape[1])
        self._x_scale[self._x_scale <= np.finfo(float).eps] = 1.0
        self._y_scale[self._y_scale <= np.finfo(float).eps] = 1.0
        normalized_x = (x - self._x_mean) / self._x_scale
        normalized_y = (y - self._y_mean) / self._y_scale
        hidden_shapes, output_shape = self._parameter_shapes(x.shape[1], y.shape[1])
        generator = np.random.default_rng(self.random_state)
        initial_parts: list[FloatArray] = []
        for shape in hidden_shapes:
            scale = self.initial_weight_scale / np.sqrt(max(shape[0], 1))
            initial_parts.extend(
                (
                    generator.normal(scale=scale, size=shape).reshape(-1),
                    np.zeros(shape[1]),
                )
            )
        output_scale = self.initial_weight_scale / np.sqrt(max(output_shape[0], 1))
        initial_parts.extend(
            (
                generator.normal(scale=output_scale, size=output_shape).reshape(-1),
                np.zeros(output_shape[1]),
            )
        )
        initial = np.concatenate(initial_parts)

        def objective(parameters: FloatArray) -> tuple[float, FloatArray]:
            """Return regularized training loss and its flattened gradient.

            Parameters
            ----------
            parameters : ndarray of shape (n_network_parameters,)
                Flattened hidden- and output-layer weights and biases.

            Returns
            -------
            float, ndarray
                Scalar half-squared-error loss and matching analytic gradient.
            """
            hidden_weights, hidden_biases, output_weights, output_bias = self._unpack(
                parameters, x.shape[1], y.shape[1]
            )
            prediction, layer_inputs, preactivations, activations = self._forward(
                normalized_x,
                hidden_weights,
                hidden_biases,
                output_weights,
                output_bias,
            )
            residual = prediction - normalized_y
            weight_norm = sum(float(np.sum(weights**2)) for weights in hidden_weights)
            weight_norm += float(np.sum(output_weights**2))
            loss = 0.5 * float(np.sum(residual**2)) / x.shape[0]
            loss += 0.5 * self.l2_regularization * weight_norm
            output_gradient = residual / x.shape[0]
            output_features = np.column_stack((normalized_x, *activations))
            gradient_output_weights = output_features.T @ output_gradient
            gradient_output_weights += self.l2_regularization * output_weights
            gradient_output_bias = np.sum(output_gradient, axis=0)
            hidden_gradients: list[FloatArray] = []
            offset = normalized_x.shape[1]
            for activation in activations:
                width = activation.shape[1]
                hidden_gradients.append(output_gradient @ output_weights[offset : offset + width].T)
                offset += width
            gradient_hidden_weights: list[FloatArray] = [
                np.empty_like(weights) for weights in hidden_weights
            ]
            gradient_hidden_biases: list[FloatArray] = [
                np.empty_like(bias) for bias in hidden_biases
            ]
            for index in range(len(hidden_weights) - 1, -1, -1):
                preactivation_gradient = hidden_gradients[index] * self._activation_derivative(
                    preactivations[index], activations[index]
                )
                gradient_hidden_weights[index] = (
                    layer_inputs[index].T @ preactivation_gradient
                    + self.l2_regularization * hidden_weights[index]
                )
                gradient_hidden_biases[index] = np.sum(preactivation_gradient, axis=0)
                propagated = preactivation_gradient @ hidden_weights[index].T
                previous_offset = normalized_x.shape[1]
                for previous in range(index):
                    width = activations[previous].shape[1]
                    hidden_gradients[previous] += propagated[
                        :, previous_offset : previous_offset + width
                    ]
                    previous_offset += width
            gradient_parts: list[FloatArray] = []
            for weights, bias in zip(gradient_hidden_weights, gradient_hidden_biases, strict=True):
                gradient_parts.extend((weights.reshape(-1), bias))
            gradient_parts.extend((gradient_output_weights.reshape(-1), gradient_output_bias))
            return loss, np.concatenate(gradient_parts)

        solution = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": self.maximum_iterations,
                "ftol": self.tolerance,
                "gtol": self.tolerance,
            },
        )
        hidden_weights, hidden_biases, output_weights, output_bias = self._unpack(
            np.asarray(solution.x, dtype=np.float64), x.shape[1], y.shape[1]
        )
        self.hidden_weights = tuple(weights.copy() for weights in hidden_weights)
        self.hidden_biases = tuple(bias.copy() for bias in hidden_biases)
        self.output_weights = output_weights.copy()
        self.output_bias = output_bias.copy()
        self.optimization_result = solution
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append compatible observations and retrain the cascade network.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New sample-major training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New response rows.

        Returns
        -------
        Self
            This retrained network.
        """
        x, y = _training_matrices(design_samples, measures)
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y)
        if x.shape[1] != self.design_samples.shape[1] or y.shape[1] != self.measures.shape[1]:
            raise ValueError("new data dimensions must match the fitted data")
        return self.fit(np.vstack((self.design_samples, x)), np.vstack((self.measures, y)))

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Predict outputs with the fitted cascade-forward network.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs matching the fitted input width.

        Returns
        -------
        Prediction
            Destandardized means of shape ``(n_samples, n_measures)``.

        Raises
        ------
        RuntimeError
            If network parameters have not been fitted.
        """
        if any(
            value is None
            for value in (
                self.design_samples,
                self.output_weights,
                self.output_bias,
                self._x_mean,
                self._x_scale,
                self._y_mean,
                self._y_scale,
            )
        ):
            raise RuntimeError("the cascade-forward surrogate has not been fitted")
        assert self.design_samples is not None
        assert self.output_weights is not None and self.output_bias is not None
        assert self._x_mean is not None and self._x_scale is not None
        assert self._y_mean is not None and self._y_scale is not None
        x = _matrix(design_samples, "design_samples")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted model")
        normalized_x = (x - self._x_mean) / self._x_scale
        normalized_prediction = self._forward(
            normalized_x,
            self.hidden_weights,
            self.hidden_biases,
            self.output_weights,
            self.output_bias,
        )[0]
        return Prediction(normalized_prediction * self._y_scale + self._y_mean)


@dataclass(slots=True)
class GaussianProcessSurrogate:
    """Dependency-free multi-output Gaussian-process surrogate.

    The native backend supports this continuous configuration: standardization,
    basis/mean choice, kernel choice, scalar or
    automatic-relevance length scales, noise, hyperparameter optimization,
    optimizer options, an observable fit-failure policy, and optional
    cross-validated search over discrete kernel and basis families.
    """

    kernel: GaussianKernelName | GaussianKernelFunction = "squared_exponential"
    basis: GaussianBasisName | GaussianBasisFunction = "constant"
    length_scale: float | Sequence[float] | None = None
    noise: float = 1e-8
    standardize: bool = True
    optimize_hyperparameters: bool | str | Sequence[str] = True
    optimizer_method: str = "L-BFGS-B"
    optimizer_options: Mapping[str, Any] = field(default_factory=dict)
    length_scale_bounds: tuple[float, float] = (np.exp(-8.0), np.exp(8.0))
    noise_bounds: tuple[float, float] = (np.exp(-25.0), 1.0)
    rational_quadratic_alpha: float = 1.0
    fit_failure_action: Literal["fallback", "error"] = "fallback"
    kernel_candidates: Sequence[GaussianKernelName] | None = None
    basis_candidates: Sequence[GaussianBasisName] | None = None
    model_selection_folds: int = 5
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    used_fallback: tuple[bool, ...] = field(default=(), init=False)
    fit_failures: tuple[str | None, ...] = field(default=(), init=False)
    _x_mean: FloatArray | None = field(default=None, init=False, repr=False)
    _x_scale: FloatArray | None = field(default=None, init=False, repr=False)
    _y_mean: FloatArray | None = field(default=None, init=False, repr=False)
    _y_scale: FloatArray | None = field(default=None, init=False, repr=False)
    _basis_coefficients: FloatArray | None = field(default=None, init=False, repr=False)
    _factor: tuple[FloatArray, bool] | None = field(default=None, init=False, repr=False)
    _alpha: FloatArray | None = field(default=None, init=False, repr=False)
    _fitted_length_scale: FloatArray | None = field(default=None, init=False)
    _fitted_noise: float | None = field(default=None, init=False)
    _fitted_kernel: str | GaussianKernelFunction | None = field(
        default=None, init=False, repr=False
    )
    selected_kernel: GaussianKernelName | GaussianKernelFunction | None = field(
        default=None,
        init=False,
    )
    selected_basis: GaussianBasisName | GaussianBasisFunction | None = field(
        default=None,
        init=False,
    )
    model_selection_scores: tuple[tuple[object, object, float], ...] = field(
        default=(),
        init=False,
    )

    def __post_init__(self) -> None:
        if not np.isfinite(self.noise) or self.noise < 0:
            raise ValueError("noise must be a nonnegative finite scalar")
        if self.fit_failure_action not in {"fallback", "error"}:
            raise ValueError("fit_failure_action must be 'fallback' or 'error'")
        if (
            isinstance(self.model_selection_folds, bool)
            or not isinstance(self.model_selection_folds, int)
            or self.model_selection_folds < 2
        ):
            raise ValueError("model_selection_folds must be an integer of at least two")
        if self.kernel_candidates is not None and not self.kernel_candidates:
            raise ValueError("kernel_candidates must be nonempty when supplied")
        if self.basis_candidates is not None and not self.basis_candidates:
            raise ValueError("basis_candidates must be nonempty when supplied")
        for name, bounds in (
            ("length_scale_bounds", self.length_scale_bounds),
            ("noise_bounds", self.noise_bounds),
        ):
            if (
                len(bounds) != 2
                or not np.all(np.isfinite(bounds))
                or bounds[0] <= 0
                or bounds[0] >= bounds[1]
            ):
                raise ValueError(f"{name} must contain increasing positive finite values")
        if not np.isfinite(self.rational_quadratic_alpha) or self.rational_quadratic_alpha <= 0:
            raise ValueError("rational_quadratic_alpha must be positive and finite")
        if not callable(self.kernel):
            kernel_name = self.kernel.casefold().replace("_", "").replace("-", "")
            aliases: dict[str, GaussianKernelName] = {
                "rbf": "squared_exponential",
                "squaredexponential": "squared_exponential",
                "ardsquaredexponential": "squared_exponential",
                "exponential": "exponential",
                "ardexponential": "exponential",
                "matern32": "matern32",
                "ardmatern32": "matern32",
                "matern52": "matern52",
                "ardmatern52": "matern52",
                "rationalquadratic": "rational_quadratic",
                "ardrationalquadratic": "rational_quadratic",
            }
            if kernel_name not in aliases:
                raise ValueError("kernel is not a supported native kernel")
            self.kernel = aliases[kernel_name]
        if not callable(self.basis):
            basis_name = self.basis.casefold().replace("_", "").replace("-", "")
            basis_aliases: dict[str, GaussianBasisName] = {
                "none": "zero",
                "zero": "zero",
                "constant": "constant",
                "linear": "linear",
                "quadratic": "quadratic",
                "purequadratic": "quadratic",
            }
            if basis_name not in basis_aliases:
                raise ValueError("basis must be zero, constant, linear, quadratic, or callable")
            self.basis = basis_aliases[basis_name]

    def _select_discrete_configuration(self, x: FloatArray, y: FloatArray) -> None:
        """Choose kernel/basis families by deterministic out-of-fold mean-square error."""

        if self.kernel_candidates is None and self.basis_candidates is None:
            self.selected_kernel = self.kernel
            self.selected_basis = self.basis
            self.model_selection_scores = ()
            return
        kernel_choices: Sequence[GaussianKernelName | GaussianKernelFunction] = (
            (self.kernel,) if self.kernel_candidates is None else self.kernel_candidates
        )
        basis_choices: Sequence[GaussianBasisName | GaussianBasisFunction] = (
            (self.basis,) if self.basis_candidates is None else self.basis_candidates
        )
        folds = min(self.model_selection_folds, x.shape[0])
        if folds < 2:
            self.kernel = kernel_choices[0]
            self.basis = basis_choices[0]
            self.selected_kernel = self.kernel
            self.selected_basis = self.basis
            self.model_selection_scores = ((self.kernel, self.basis, np.nan),)
            return
        fold_index = np.arange(x.shape[0]) % folds
        scores: list[tuple[object, object, float]] = []
        for kernel_name, basis_name in product(kernel_choices, basis_choices):
            squared_error = 0.0
            value_count = 0
            try:
                for fold in range(folds):
                    validation = fold_index == fold
                    candidate = replace(
                        self,
                        kernel=kernel_name,
                        basis=basis_name,
                        kernel_candidates=None,
                        basis_candidates=None,
                    ).fit(x[~validation], y[~validation])
                    difference = candidate.predict(x[validation]).mean - y[validation]
                    squared_error += float(np.sum(difference**2))
                    value_count += difference.size
                score = squared_error / value_count
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                score = np.inf
            scores.append((kernel_name, basis_name, score))
        finite = [entry for entry in scores if np.isfinite(entry[2])]
        if not finite:
            raise RuntimeError("no Gaussian-process kernel/basis candidate could be fitted")
        selected_kernel, selected_basis, _ = min(finite, key=lambda entry: entry[2])
        self.kernel = cast(GaussianKernelName | GaussianKernelFunction, selected_kernel)
        self.basis = cast(GaussianBasisName | GaussianBasisFunction, selected_basis)
        self.selected_kernel = self.kernel
        self.selected_basis = self.basis
        self.model_selection_scores = tuple(scores)

    @property
    def fitted_length_scale(self) -> FloatArray | None:
        """Return fitted scalar/ARD length scales.

        Returns
        -------
        ndarray of shape (n_dimensions,) or None
            A defensive copy of fitted scales, or ``None`` before fitting.
        """

        return None if self._fitted_length_scale is None else self._fitted_length_scale.copy()

    @property
    def fitted_noise(self) -> float | None:
        """Return the fitted diagonal covariance noise.

        Returns
        -------
        float or None
            Nonnegative fitted noise, or ``None`` before fitting.
        """

        return self._fitted_noise

    def _initial_length_scale(self, dimension: int) -> FloatArray:
        """Broadcast and validate initial scalar or ARD GP length scales."""
        if self.length_scale is None:
            return np.full(dimension, max(np.sqrt(dimension), 1.0), dtype=np.float64)
        values = np.asarray(self.length_scale, dtype=np.float64).reshape(-1)
        if values.size == 1:
            values = np.full(dimension, float(values[0]), dtype=np.float64)
        if values.shape != (dimension,) or np.any(~np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("length_scale must be positive and scalar or match the design width")
        return values

    def _basis_matrix(self, designs: FloatArray) -> FloatArray:
        """Build the selected finite Gaussian-process mean-function matrix."""
        if callable(self.basis):
            matrix = np.asarray(self.basis(designs), dtype=np.float64)
            if matrix.ndim == 1:
                matrix = matrix[:, None]
        elif self.basis == "zero":
            matrix = np.empty((designs.shape[0], 0), dtype=np.float64)
        elif self.basis == "constant":
            matrix = np.ones((designs.shape[0], 1), dtype=np.float64)
        elif self.basis == "linear":
            matrix = np.column_stack((np.ones(designs.shape[0]), designs))
        else:
            matrix = np.column_stack((np.ones(designs.shape[0]), designs, designs**2))
        if matrix.ndim != 2 or matrix.shape[0] != designs.shape[0] or np.any(~np.isfinite(matrix)):
            raise ValueError("basis callable must return a finite sample-major matrix")
        return matrix

    def _kernel_matrix(
        self,
        left: FloatArray,
        right: FloatArray,
        length_scale: FloatArray,
        kernel: str | GaussianKernelFunction | None = None,
    ) -> FloatArray:
        """Evaluate and validate the configured GP covariance matrix between sample sets."""
        selected = self.kernel if kernel is None else kernel
        if callable(selected):
            matrix = np.asarray(selected(left, right, length_scale), dtype=np.float64)
        else:
            scaled = (left[:, None, :] - right[None, :, :]) / length_scale
            distance_squared = np.sum(scaled**2, axis=2)
            distance = np.sqrt(distance_squared)
            if selected == "squared_exponential":
                matrix = np.exp(-0.5 * distance_squared)
            elif selected == "exponential":
                matrix = np.exp(-distance)
            elif selected == "matern32":
                scaled_distance = np.sqrt(3.0) * distance
                matrix = (1.0 + scaled_distance) * np.exp(-scaled_distance)
            elif selected == "matern52":
                scaled_distance = np.sqrt(5.0) * distance
                matrix = (1.0 + scaled_distance + 5.0 * distance_squared / 3.0) * np.exp(
                    -scaled_distance
                )
            else:
                matrix = (1.0 + distance_squared / (2.0 * self.rational_quadratic_alpha)) ** (
                    -self.rational_quadratic_alpha
                )
        if matrix.shape != (left.shape[0], right.shape[0]) or np.any(~np.isfinite(matrix)):
            raise ValueError("kernel must return a finite left-sample by right-sample matrix")
        return matrix

    def _optimization_flags(self) -> tuple[bool, bool]:
        """Resolve whether GP length-scale and noise likelihood optimization are enabled."""
        if isinstance(self.optimize_hyperparameters, bool):
            return self.optimize_hyperparameters, self.optimize_hyperparameters
        if isinstance(self.optimize_hyperparameters, str):
            normalized = self.optimize_hyperparameters.casefold().replace("_", "").replace("-", "")
            if normalized in {"all", "auto"}:
                return True, True
            if normalized in {"none", "off"}:
                return False, False
            requested: Sequence[str] = (self.optimize_hyperparameters,)
        else:
            requested = self.optimize_hyperparameters
        names = {str(name).casefold().replace("_", "").replace("-", "") for name in requested}
        recognized = {"kernelscale", "lengthscale", "sigma", "noise"}
        unknown = names - recognized - {"basisfunction", "kernelfunction"}
        if unknown:
            raise ValueError(f"unrecognized hyperparameters: {sorted(unknown)}")
        return bool(names & {"kernelscale", "lengthscale"}), bool(names & {"sigma", "noise"})

    def _fit_configuration(
        self,
        xs: FloatArray,
        residual: FloatArray,
        initial_length: FloatArray,
        initial_noise: float,
    ) -> tuple[FloatArray, float, tuple[FloatArray, bool], FloatArray]:
        """Optimize configured GP hyperparameters and produce a Cholesky factorization."""
        optimize_length, optimize_noise = self._optimization_flags()
        optimize_length = optimize_length and xs.shape[0] > 1
        optimize_noise = optimize_noise and xs.shape[0] > 1
        parameter_parts: list[float] = []
        bounds: list[tuple[float, float]] = []
        if optimize_length:
            parameter_parts.extend(np.log(initial_length).tolist())
            bounds.extend([tuple(np.log(self.length_scale_bounds))] * xs.shape[1])
        if optimize_noise:
            parameter_parts.append(float(np.log(initial_noise)))
            bounds.append(tuple(np.log(self.noise_bounds)))

        def unpack(log_parameters: FloatArray) -> tuple[FloatArray, float]:
            """Decode log parameters into length scales and covariance noise.

            Parameters
            ----------
            log_parameters : ndarray
                Optimized log length scales followed by log noise when enabled.

            Returns
            -------
            ndarray, float
                Positive length-scale vector and diagonal covariance noise.
            """
            cursor = 0
            if optimize_length:
                length = np.exp(log_parameters[: xs.shape[1]])
                cursor = xs.shape[1]
            else:
                length = initial_length
            noise = float(np.exp(log_parameters[cursor])) if optimize_noise else initial_noise
            return np.asarray(length, dtype=np.float64), noise

        def likelihood(log_parameters: FloatArray) -> float:
            """Evaluate negative log marginal likelihood for GP hyperparameters.

            Parameters
            ----------
            log_parameters : ndarray
                Candidate transformed length scales and noise.

            Returns
            -------
            float
                Negative log marginal likelihood, or infinity when covariance
                factorization fails.
            """
            length, noise = unpack(log_parameters)
            covariance = self._kernel_matrix(xs, xs, length)
            covariance.flat[:: xs.shape[0] + 1] += noise
            try:
                factor = cho_factor(covariance, lower=True, check_finite=False)
                alpha = cho_solve(factor, residual, check_finite=False)
            except (np.linalg.LinAlgError, ValueError):
                return np.inf
            return float(
                0.5 * np.sum(residual * alpha)
                + residual.shape[1] * np.sum(np.log(np.diag(factor[0])))
                + 0.5 * xs.shape[0] * residual.shape[1] * np.log(2 * np.pi)
            )

        if parameter_parts:
            supported_methods = {
                "nelder-mead",
                "powell",
                "cg",
                "bfgs",
                "newton-cg",
                "l-bfgs-b",
                "tnc",
                "cobyla",
                "cobyqa",
                "slsqp",
                "trust-constr",
                "dogleg",
                "trust-ncg",
                "trust-exact",
                "trust-krylov",
            }
            if self.optimizer_method.casefold() not in supported_methods:
                raise ValueError("optimizer_method is not supported by scipy.optimize.minimize")
            solution = minimize(
                likelihood,
                np.asarray(parameter_parts),
                method=self.optimizer_method,
                bounds=bounds,
                options=dict(self.optimizer_options),
            )
            if np.any(~np.isfinite(solution.x)) or not np.isfinite(solution.fun):
                raise RuntimeError("Gaussian-process hyperparameter optimization failed")
            fitted_length, fitted_noise = unpack(np.asarray(solution.x, dtype=np.float64))
        else:
            fitted_length, fitted_noise = initial_length, initial_noise
        covariance = self._kernel_matrix(xs, xs, fitted_length)
        covariance.flat[:: xs.shape[0] + 1] += fitted_noise
        factor = cho_factor(covariance, lower=True, check_finite=False)
        alpha = cho_solve(factor, residual, check_finite=False)
        return fitted_length, fitted_noise, factor, alpha

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit basis, covariance, and optional GP hyperparameters.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major training designs.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Paired output measures.

        Returns
        -------
        Self
            This fitted Gaussian-process model.

        Raises
        ------
        RuntimeError
            If fitting fails and ``fit_failure_action`` is ``"error"``.
        """
        x, y = _training_matrices(design_samples, measures)
        self._select_discrete_configuration(x, y)
        self._x_mean = np.mean(x, axis=0) if self.standardize else np.zeros(x.shape[1])
        self._x_scale = np.std(x, axis=0) if self.standardize else np.ones(x.shape[1])
        self._x_scale[self._x_scale <= np.finfo(float).eps] = 1.0
        self._y_mean = np.mean(y, axis=0) if self.standardize else np.zeros(y.shape[1])
        self._y_scale = np.std(y, axis=0) if self.standardize else np.ones(y.shape[1])
        self._y_scale[self._y_scale <= np.finfo(float).eps] = 1.0
        xs = (x - self._x_mean) / self._x_scale
        ys = (y - self._y_mean) / self._y_scale
        basis = self._basis_matrix(xs)
        self._basis_coefficients = (
            np.linalg.lstsq(basis, ys, rcond=None)[0]
            if basis.shape[1]
            else np.empty((0, ys.shape[1]), dtype=np.float64)
        )
        residual = ys - basis @ self._basis_coefficients
        initial_length = self._initial_length_scale(x.shape[1])
        initial_noise = max(self.noise, 1e-12)
        try:
            fitted_length, fitted_noise, factor, alpha = self._fit_configuration(
                xs, residual, initial_length, initial_noise
            )
            fitted_kernel: str | GaussianKernelFunction = self.kernel
            failures: tuple[str | None, ...] = (None,) * y.shape[1]
            fallback = (False,) * y.shape[1]
        except Exception as error:
            if self.fit_failure_action == "error":
                raise RuntimeError("Gaussian-process fitting failed") from error
            fitted_length = np.full(x.shape[1], max(np.sqrt(x.shape[1]), 1.0))
            fitted_noise = max(1e-8, initial_noise)
            fitted_kernel = "squared_exponential"
            covariance = self._kernel_matrix(xs, xs, fitted_length, kernel=fitted_kernel)
            covariance.flat[:: x.shape[0] + 1] += fitted_noise
            factor = cho_factor(covariance, lower=True, check_finite=False)
            alpha = cho_solve(factor, residual, check_finite=False)
            failures = (str(error),) * y.shape[1]
            fallback = (True,) * y.shape[1]
        self._factor = factor
        self._alpha = alpha
        self._fitted_length_scale = np.asarray(fitted_length, dtype=np.float64)
        self._fitted_noise = float(fitted_noise)
        self._fitted_kernel = fitted_kernel
        self.fit_failures = failures
        self.used_fallback = fallback
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append observations and refit the Gaussian process.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New sample-major designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New output observations.

        Returns
        -------
        Self
            This refitted Gaussian-process model.
        """
        x, y = _training_matrices(design_samples, measures)
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y)
        return self.fit(np.vstack((self.design_samples, x)), np.vstack((self.measures, y)))

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Predict GP posterior means and marginal standard deviations.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs matching the fitted input width.

        Returns
        -------
        Prediction
            Mean and standard-deviation matrices of shape
            ``(n_samples, n_measures)``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        """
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
                self._basis_coefficients,
                self._fitted_kernel,
            )
        ):
            raise RuntimeError("the surrogate has not been fitted")
        assert self.design_samples is not None
        assert self._x_mean is not None and self._x_scale is not None
        assert self._y_mean is not None and self._y_scale is not None
        assert self._factor is not None and self._alpha is not None
        assert self._fitted_length_scale is not None
        assert self._basis_coefficients is not None
        assert self._fitted_kernel is not None
        x = _matrix(design_samples, "design_samples")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted model")
        train = (self.design_samples - self._x_mean) / self._x_scale
        query = (x - self._x_mean) / self._x_scale
        cross_covariance = self._kernel_matrix(
            query, train, self._fitted_length_scale, self._fitted_kernel
        )
        normalized_mean = (
            self._basis_matrix(query) @ self._basis_coefficients + cross_covariance @ self._alpha
        )
        solved = cho_solve(self._factor, cross_covariance.T, check_finite=False)
        variance = np.maximum(1.0 - np.sum(cross_covariance * solved.T, axis=1), 0.0)
        mean = normalized_mean * self._y_scale + self._y_mean
        deviation = np.sqrt(variance)[:, None] * self._y_scale[None, :]
        return Prediction(mean, deviation)


def gaussian_process_search_surrogate(
    *,
    kernel_candidates: Sequence[GaussianKernelName] = (
        "squared_exponential",
        "exponential",
        "matern32",
        "matern52",
        "rational_quadratic",
    ),
    basis_candidates: Sequence[GaussianBasisName] = (
        "zero",
        "constant",
        "linear",
        "quadratic",
    ),
    model_selection_folds: int = 5,
    **model_options: object,
) -> GaussianProcessSurrogate:
    """Create a native GP with cross-validated kernel/basis family search.

    Continuous length-scale and noise optimization remains controlled by
    :class:`GaussianProcessSurrogate`; this factory adds the discrete family
    selection by cross-validated search.

    Parameters
    ----------
    kernel_candidates : sequence of str
        Kernel families compared by deterministic cross-validation.
    basis_candidates : sequence of str
        Mean-basis families compared by deterministic cross-validation.
    model_selection_folds : int, default=5
        Maximum number of folds used to score each discrete configuration.
    **model_options : object
        Remaining options forwarded to ``GaussianProcessSurrogate``.

    Returns
    -------
    GaussianProcessSurrogate
        Unfitted native surrogate configured to select its kernel and basis.
    """

    return GaussianProcessSurrogate(
        kernel_candidates=kernel_candidates,
        basis_candidates=basis_candidates,
        model_selection_folds=model_selection_folds,
        **cast(dict[str, Any], model_options),
    )
