"""Native cascade-forward neural-network surrogate model.

This capability module owns cascade topology, optimization, and prediction. It
depends only on core arrays and shared surrogate model contracts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Self

import numpy as np
from scipy.optimize import minimize

from designopt.core.arrays import FloatArray
from designopt.surrogate.model_protocols import (
    Prediction,
    _matrix,
    _OptimizerConvergenceError,
    _training_matrices,
)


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

    _fitted_activation: str | None = field(default=None, init=False, repr=False)

    optimizer: Callable[..., Any] | None = field(default=None, repr=False)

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

    def _activate(self, value: FloatArray, activation: str | None = None) -> FloatArray:
        """Apply the configured cascade-network hidden activation."""
        selected = self.activation if activation is None else activation
        if selected == "tanh":
            return np.tanh(value)
        if selected == "logistic":
            clipped = np.clip(value, -40.0, 40.0)
            return 1.0 / (1.0 + np.exp(-clipped))
        if selected == "relu":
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
        activation_name: str | None = None,
    ) -> tuple[FloatArray, tuple[FloatArray, ...], tuple[FloatArray, ...], tuple[FloatArray, ...]]:
        """Evaluate direct and cascading hidden connections and the linear output layer."""
        activations: list[FloatArray] = []
        preactivations: list[FloatArray] = []
        layer_inputs: list[FloatArray] = []
        for weights, bias in zip(hidden_weights, hidden_biases, strict=True):
            layer_input = np.column_stack((samples, *activations))
            preactivation = layer_input @ weights + bias
            activation = self._activate(preactivation, activation_name)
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

        Raises
        ------
        RuntimeError
            If L-BFGS-B does not converge or returns nonfinite parameters.
        """
        x, y = _training_matrices(design_samples, measures)
        x_mean = np.mean(x, axis=0) if self.standardize_inputs else np.zeros(x.shape[1])
        x_scale = np.std(x, axis=0) if self.standardize_inputs else np.ones(x.shape[1])
        y_mean = np.mean(y, axis=0) if self.standardize_outputs else np.zeros(y.shape[1])
        y_scale = np.std(y, axis=0) if self.standardize_outputs else np.ones(y.shape[1])
        x_scale = np.where(x_scale <= np.finfo(float).eps, 1.0, x_scale)
        y_scale = np.where(y_scale <= np.finfo(float).eps, 1.0, y_scale)
        normalized_x = (x - x_mean) / x_scale
        normalized_y = (y - y_mean) / y_scale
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

        solution = (self.optimizer or minimize)(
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
        if not solution.success:
            raise _OptimizerConvergenceError(
                f"cascade-forward optimizer did not converge: {solution.message}"
            )
        if np.any(~np.isfinite(solution.x)) or not np.isfinite(solution.fun):
            raise _OptimizerConvergenceError("cascade-forward optimizer returned nonfinite results")
        hidden_weights, hidden_biases, output_weights, output_bias = self._unpack(
            np.asarray(solution.x, dtype=np.float64), x.shape[1], y.shape[1]
        )
        self._fitted_activation = self.activation
        self.hidden_weights = tuple(weights.copy() for weights in hidden_weights)
        self.hidden_biases = tuple(bias.copy() for bias in hidden_biases)
        self.output_weights = output_weights.copy()
        self.output_bias = output_bias.copy()
        self.optimization_result = solution
        self._x_mean = x_mean
        self._x_scale = x_scale
        self._y_mean = y_mean
        self._y_scale = y_scale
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
                self._fitted_activation,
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
            self._fitted_activation,
        )[0]
        return Prediction(normalized_prediction * self._y_scale + self._y_mean)


__all__ = ["CascadeForwardSurrogate"]
