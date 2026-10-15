"""Fit and predict with a cascade-forward neural-network surrogate.

Each hidden layer receives the original standardized inputs and earlier hidden activations.
The output layer uses those direct and cascading inputs to predict response measures.
This module depends on core arrays and shared model interfaces.

Standardization subtracts a column mean and divides by its standard deviation.
An activation is a hidden unit output after applying its configured nonlinear function.
Cascade-forward connections carry the original inputs and earlier hidden outputs
directly to later layers.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

import numpy as np
from scipy.optimize import minimize

from designopt.core.arrays import FloatArray
from designopt.surrogate.model_protocols import (
    FitFailureKind,
    Prediction,
    _appended_training_matrices,
    _column_mean_scale,
    _matrix,
    _OptimizerConvergenceError,
    _real_numeric_array,
    _training_matrices,
)


@dataclass(slots=True)
class CascadeForwardSurrogate:
    """Fit a cascade-forward neural network to multiple response outputs.

    Each hidden layer receives the standardized original inputs and every
    preceding hidden activation.  The linear output layer likewise receives
    the original inputs plus every hidden activation.  This preserves the
    defining direct and cascading connections of a cascade-forward network
    without introducing another required dependency.

    Standardization subtracts the training mean and divides by the training standard
    deviation for each column.
    A hidden activation is a unit output after applying its configured activation
    function.
    Weights multiply inputs; biases add constants. Training adjusts them to reduce
    prediction error.

    ``nonconvergence`` selects what happens when L-BFGS-B stops at its iteration or
    evaluation limit with finite weights. ``"use_result"`` (default) keeps those weights
    and records a ``"convergence"`` entry in ``fit_failures`` and ``fit_failure_kinds``.
    ``"error"`` raises instead. Other optimizer failures always raise.
    A limit-stopped fit can be useful, because L-BFGS-B decreases the loss at every
    accepted step. ``optimization_result`` keeps the final loss and gradient for review.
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
    nonconvergence: Literal["use_result", "error"] = "use_result"
    fit_failures: tuple[str | None, ...] = field(default=(), init=False)
    fit_failure_kinds: tuple[FitFailureKind | None, ...] = field(default=(), init=False)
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
    optimizer_options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.optimizer_options, Mapping):
            raise TypeError("optimizer_options must be a mapping")
        if self.nonconvergence not in ("use_result", "error"):
            raise ValueError("nonconvergence must be 'use_result' or 'error'")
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
        """Apply the configured cascade-network hidden activation.

        An activation function transforms each hidden unit input after weights and
        biases are applied.
        The choices are hyperbolic tangent, logistic sigmoid, rectified linear unit
        (ReLU), and the unchanged input.
        """
        selected = self.activation if activation is None else activation
        if selected == "tanh":
            return np.tanh(value)
        if selected == "logistic":
            clipped = np.clip(value, -40.0, 40.0)
            return 1.0 / (1.0 + np.exp(-clipped))
        if selected == "relu":
            return np.maximum(value, 0.0)
        if selected == "identity":
            return value
        raise ValueError("activation is not supported")

    def _activation_derivative(
        self,
        preactivation: FloatArray,
        activation: FloatArray,
    ) -> FloatArray:
        """Evaluate the configured hidden-activation derivative for backpropagation.

        Backpropagation applies the chain rule from outputs toward earlier layers to
        calculate weight derivatives.
        This function supplies the derivative of each hidden unit activation.
        """
        if self.activation == "tanh":
            return 1.0 - activation**2
        if self.activation == "logistic":
            return activation * (1.0 - activation)
        if self.activation == "relu":
            return np.asarray(preactivation > 0.0, dtype=np.float64)
        if self.activation == "identity":
            return np.ones_like(preactivation)
        raise ValueError("activation is not supported")

    def _parameter_shapes(
        self,
        input_dimension: int,
        output_dimension: int,
    ) -> tuple[tuple[tuple[int, int], ...], tuple[int, int]]:
        """Return deterministic (reproducible for the same inputs) hidden and output weight shapes
        for the cascade topology.

        The topology is the pattern of layer connections. Each layer includes original
        inputs and all preceding hidden outputs.
        """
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
        """Reshape one flat optimizer vector into cascade weights and biases.

        Weights multiply layer inputs, and biases add constants. Flattening stores all
        their entries in one vector.
        """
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
        """Evaluate direct and cascading hidden connections and the linear output layer.

        A forward calculation passes inputs through the fitted network to produce
        predictions.
        Hidden activations are transformed unit outputs; the final output uses a
        weighted sum plus a constant.
        """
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
        """Fit cascade-forward network weights with limited-memory Broyden-Fletcher-Goldfarb-Shanno
        optimization with bounds (L-BFGS-B).

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) training designs.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses.

        Returns
        -------
        Self
            This fitted network, including normalization and optimizer state.

        Raises
        ------
        RuntimeError
            If L-BFGS-B fails, returns NaN or infinite parameters, or stops at its
            iteration or evaluation limit while ``nonconvergence`` is ``"error"``.

        Notes
        -----
        Standardize configured inputs and outputs, initialize network weights from the
        configured random source, and minimize regularized squared error with a
        formula-based gradient. Commit fitted state only after an accepted optimizer
        result, so a failed refit keeps the previous network.

        Standardization subtracts column means and divides by column standard
        deviations.
        Regularization penalizes large weights through an added squared-weight term. This is
        L2 regularization, also called weight decay.
        The gradient gives derivatives of the loss. Formulas and the chain rule calculate
        these derivatives directly; this is an analytic gradient.
        L-BFGS-B approximates second-derivative information using a limited history of
        parameter and gradient changes.
        """
        self.__post_init__()
        x, y = _training_matrices(design_samples, measures)
        x_mean, x_scale = (
            _column_mean_scale(x)
            if self.standardize_inputs
            else (np.zeros(x.shape[1]), np.ones(x.shape[1]))
        )
        y_mean, y_scale = (
            _column_mean_scale(y)
            if self.standardize_outputs
            else (np.zeros(y.shape[1]), np.ones(y.shape[1]))
        )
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
                Scalar half-squared-error loss and matching formula-based gradient.

            Notes
            -----
            Loss measures prediction error plus the squared-weight penalty, called L2
            regularization. The gradient gives its derivative for every network parameter.
            Direct derivative formulas produce an analytic gradient.
            Backpropagation applies the chain rule through all direct and cascading
            connections.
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
                **dict(self.optimizer_options),
            },
        )
        # SciPy reports status 1 when L-BFGS-B stops at its iteration or evaluation limit.
        stopped_at_limit = not solution.success and getattr(solution, "status", None) == 1
        if not solution.success and not (stopped_at_limit and self.nonconvergence == "use_result"):
            raise _OptimizerConvergenceError(
                f"cascade-forward optimizer did not converge: {solution.message}"
            )
        solution_parameters = _real_numeric_array(solution.x, "optimizer parameters")
        if solution_parameters.shape != initial.shape:
            raise ValueError("optimizer parameters must match the requested parameter vector")
        solution_objective = _real_numeric_array(solution.fun, "optimizer objective")
        if solution_objective.ndim != 0:
            raise ValueError("optimizer objective must be a scalar")
        if np.any(~np.isfinite(solution_parameters)) or not np.isfinite(solution_objective):
            raise _OptimizerConvergenceError("cascade-forward optimizer returned nonfinite results")
        hidden_weights, hidden_biases, output_weights, output_bias = self._unpack(
            solution_parameters, x.shape[1], y.shape[1]
        )
        self._fitted_activation = self.activation
        self.hidden_weights = tuple(weights.copy() for weights in hidden_weights)
        self.hidden_biases = tuple(bias.copy() for bias in hidden_biases)
        self.output_weights = output_weights.copy()
        self.output_bias = output_bias.copy()
        self.optimization_result = solution
        failure = (
            None
            if solution.success
            else f"cascade-forward optimizer stopped at its limit: {solution.message}"
        )
        self.fit_failures = (failure,) * y.shape[1]
        self.fit_failure_kinds = (None if failure is None else "convergence",) * y.shape[1]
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
            New sample-major (one row per sample) training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New response rows.

        Returns
        -------
        Self
            This retrained network.
        """
        x, y = _appended_training_matrices(
            design_samples, measures, self.design_samples, self.measures
        )
        return self.fit(x, y)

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

        Notes
        -----
        Pass standardized query inputs through every direct and cascading connection.
        Convert the linear output back to response units.

        Standardization uses fitted training means and standard deviations.
        Destandardization reverses this transformation for response outputs.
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
