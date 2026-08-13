"""Lean surrogate-model implementations with sample-major array contracts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Literal, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
NonlinearModelFunction = Callable[[FloatArray, FloatArray], FloatArray]


def _matrix(value: FloatArray, name: str) -> FloatArray:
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
        x, y = _training_matrices(design_samples, measures)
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
        x, y = _training_matrices(design_samples, measures)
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
        x, y = _training_matrices(design_samples, measures)
        exponents = polynomial_exponents(x.shape[1], self.degree)
        self.coefficients = np.linalg.lstsq(polynomial_features(x, exponents), y, rcond=None)[0]
        self.exponents = exponents
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        x, y = _training_matrices(design_samples, measures)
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


def quadratic_response(parameters: FloatArray, design_samples: FloatArray) -> FloatArray:
    """Evaluate an intercept plus independent linear and quadratic terms."""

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
        hidden_shapes, output_shape = self._parameter_shapes(
            input_dimension, output_dimension
        )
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
                hidden_gradients.append(
                    output_gradient @ output_weights[offset : offset + width].T
                )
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
            for weights, bias in zip(
                gradient_hidden_weights, gradient_hidden_biases, strict=True
            ):
                gradient_parts.extend((weights.reshape(-1), bias))
            gradient_parts.extend(
                (gradient_output_weights.reshape(-1), gradient_output_bias)
            )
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
        x, y = _training_matrices(design_samples, measures)
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y)
        if x.shape[1] != self.design_samples.shape[1] or y.shape[1] != self.measures.shape[1]:
            raise ValueError("new data dimensions must match the fitted data")
        return self.fit(np.vstack((self.design_samples, x)), np.vstack((self.measures, y)))

    def predict(self, design_samples: FloatArray) -> Prediction:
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
        x, y = _training_matrices(design_samples, measures)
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
        x, y = _training_matrices(design_samples, measures)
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
