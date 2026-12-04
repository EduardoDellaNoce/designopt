# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Cascade-forward neural-network surrogate.

A cascade-forward network connects every layer to all earlier ones. Each hidden layer
receives the inputs and the activations of every earlier hidden layer. An activation is
the output of a hidden unit: a nonlinear function of its preactivation, the weighted sum
of the unit inputs plus a bias. The linear output layer receives the inputs and all
hidden activations. The direct input connections let the output layer represent a linear
trend without the hidden units, and the hidden units add nonlinear corrections.

Training coordinates. Standardization subtracts the training mean of each column and
divides by its population standard deviation (1 for a constant column). It is a change
of coordinates, not a fit, so it uses every accepted row. Another affine input scaling,
such as to ``[-1, 1]``, gives an equivalent model, because the first-layer weights absorb
an affine input transform.

Training. The fit minimizes ``0.5 * sum(r**2) / n + 0.5 * l2_regularization * ||W||**2``
in the training coordinates, where ``r`` holds the residuals of the ``n`` training rows
and ``W`` holds every weight (biases are not penalized). The penalty is L2
regularization (weight decay). Backpropagation applies the chain rule from the outputs
back through all connections and gives the exact (analytic) gradient. L-BFGS-B
(limited-memory Broyden-Fletcher-Goldfarb-Shanno with bounds) minimizes the loss; it
approximates second-derivative information from a short history of gradient changes. The
loss is not convex, so the result depends on the start.

Start. Each layer draws its weights and biases uniformly on ``[-b, b]``, with
``b = scale * sqrt(6 / (n_layer_inputs + n_layer_units))`` (Glorot or Xavier uniform
start). Random biases give each unit its own offset. A small start with zero biases
leaves every unit almost linear and almost interchangeable, which fits smooth responses
worse.

Validation early stopping. While the training loss decreases, the network can start to
fit the noise of the training rows; the loss on held-out rows then rises. Early stopping
holds out validation rows and keeps the iterate with the lowest validation loss, a form of
regularization:

1. Each fit draws the validation rows uniformly from the accepted rows, before the
   initial weights. The other rows train.
2. The validation loss is ``0.5 * sum(r**2) / n_validation`` over the validation rows and
   all outputs, in the training coordinates, without the penalty. The fit evaluates it
   at the start and after each optimizer iteration.
3. An iterate whose loss is not finite or not strictly lower than the lowest loss so far
   is a failure; a new lowest loss resets the count. Training stops after
   ``validation_patience`` failures in a row, so a plateau also stops training.
4. The fitted network is the iterate of the lowest validation loss, whatever ended
   training. A patience stop is a regular stop; it does not claim a stationary point.

Tradeoff: the held-out rows do not train the weights, and the result depends on the
random division.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.surrogate.model_protocols import (
    FitFailureKind,
    Prediction,
    _appended_training_matrices,
    _column_mean_scale,
    _finite_training_rows,
    _matrix,
    _OptimizerConvergenceError,
    _real_numeric_array,
    _training_row_record,
)


@dataclass(slots=True)
class _ValidationMonitor:
    """Record the validation loss of the training iterates and apply the patience rule.

    The module docstring explains validation early stopping.

    Parameters
    ----------
    loss : callable
        ``loss(parameters) -> float`` of one flat parameter vector. A nonfinite value marks
        an unusable iterate.
    patience : int
        Positive number of failures in a row that ends training.

    Attributes
    ----------
    losses : list of float
        Loss of each recorded iterate: the start, then one entry per iteration.
    best_iteration : int or None
        Index into ``losses`` of the lowest finite loss. None while no loss is finite.
    best_parameters : ndarray or None
        Copy of the parameter vector of ``best_iteration``.
    last_parameters : ndarray or None
        Copy of the last recorded parameter vector.
    failures : int
        Recorded iterates since the last new lowest loss.
    stopped : bool
        True when the patience rule raised ``StopIteration``.
    """

    loss: Callable[[FloatArray], float]
    patience: int
    losses: list[float] = field(default_factory=list)
    best_iteration: int | None = None
    best_parameters: FloatArray | None = None
    last_parameters: FloatArray | None = None
    failures: int = 0
    stopped: bool = False

    @property
    def best_loss(self) -> float | None:
        """Return ``losses[best_iteration]``, or None while no recorded loss is finite."""
        return None if self.best_iteration is None else self.losses[self.best_iteration]

    def record(self, parameters: FloatArray) -> None:
        """Evaluate and record a copy of one iterate, and update the best iterate and the count."""
        value = self.loss(parameters)
        self.last_parameters = np.array(parameters, dtype=np.float64, copy=True)
        self.losses.append(value)
        best = self.best_loss
        if math.isfinite(value) and (best is None or value < best):
            self.best_iteration = len(self.losses) - 1
            self.best_parameters = self.last_parameters
            self.failures = 0
        else:
            self.failures += 1

    def callback(self, intermediate_result: OptimizeResult) -> None:
        """Record the iterate ``intermediate_result.x`` and apply the patience rule.

        Raises
        ------
        StopIteration
            When ``patience`` iterates in a row brought no new lowest loss. SciPy then ends
            the optimization with status 99.
        """
        self.record(_real_numeric_array(intermediate_result.x, "optimizer parameters"))
        if self.failures >= self.patience:
            self.stopped = True
            raise StopIteration


@dataclass(slots=True)
class CascadeForwardSurrogate:
    """Fit a cascade-forward neural network to all outputs.

    The module docstring explains the network, the training, and validation early stopping.
    The fit uses NumPy and SciPy only.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(10,)
        Nonempty sequence of positive unit counts, one per hidden layer.
    activation : {"tanh", "logistic", "relu", "identity"}, default="tanh"
        Activation function of the hidden units.
    standardize_inputs, standardize_outputs : bool, default=True
        True standardizes the design columns or the response columns for training.
    l2_regularization : float, default=0.0
        Finite nonnegative penalty coefficient. The default 0 minimizes the plain mean
        squared error. A positive value reduces overfitting on noisy data, but it biases
        the weights toward zero.
    maximum_iterations : int, default=500
        Positive L-BFGS-B iteration limit (SciPy ``maxiter``).
    tolerance : float, default=1e-8
        Finite positive L-BFGS-B tolerance, used as both ``ftol`` and ``gtol``.
    initial_weight_scale : float, default=1.0
        Finite positive multiplier ``scale`` of the Glorot uniform start.
    rng : numpy.random.Generator, int, or None, default=0
        Random source of the start and the validation division. Each fit converts it with
        ``numpy.random.default_rng``. A nonnegative integer seed gives the same start and
        division at every fit, so equal options and data give equal networks. A Generator
        advances with each fit. None uses fresh operating-system entropy.
    nonconvergence : {"use_result", "error"}, default="use_result"
        Action when L-BFGS-B stops at its iteration or evaluation limit with finite
        weights. ``"use_result"`` keeps the weights and records the failure in
        ``fit_failures``. Such a fit can be useful, because L-BFGS-B decreases the loss at
        every accepted step. ``"error"`` raises. Other optimizer failures always raise.
    optimizer : callable or None, default=None
        Replacement of :func:`scipy.optimize.minimize` with the same call and result fields
        (``x``, ``fun``, ``success``, ``status``, ``message``). With validation, the call
        also passes ``callback``, a function of one ``intermediate_result`` whose ``x`` is
        the current parameter vector, to call after each iteration. When it raises
        ``StopIteration``, the optimizer must stop and return its result, as SciPy does. An
        optimizer that never calls it still works: the fit then compares only the start and
        the final vector. None uses SciPy.
    optimizer_options : mapping, default={}
        Extra L-BFGS-B options. Its keys override ``maxiter``, ``ftol``, and ``gtol``.
    prediction_block_rows : int or None, default=None
        Positive number of query rows that :meth:`predict` passes through the network at
        one time. None passes all rows at once. A block size bounds the temporary memory of
        a large query, such as a pool of 1,000,000 rows. Tradeoff: a block product can
        round differently from one product over all rows, so a prediction can change in its
        last bits, and a ranking of almost equal predictions can change. Training is not
        affected.
    warm_start : bool, default=False
        True makes :meth:`update` start L-BFGS-B from the fitted weights, when their shapes
        match the topology of the combined data. See Notes.
    validation_fraction : float, default=0.0
        Finite share in ``[0, 1)`` of the accepted rows held out for validation early
        stopping. The default 0 trains on every row. A positive value holds out
        ``max(1, floor(validation_fraction * n + 0.5))`` of the ``n`` accepted rows. The
        model has no test subset, because it reports no test error.
    validation_patience : int, default=6
        Positive number of iterates in a row without a new lowest validation loss that ends
        training. Used only with a positive ``validation_fraction``.

    Attributes
    ----------
    design_samples, measures : ndarray or None
        Accepted finite training rows. None before fitting.
    accepted_rows : ndarray of int64 or None
        Ascending indices of the input rows that the last fit or update kept, because all
        their values are finite. After :meth:`update`, they index
        ``[previous design_samples; new rows as passed]``. None before the first fit.
    discarded_rows : int or None
        Number of input rows of the last fit or update with a NaN or infinite value. None
        before the first fit.
    hidden_weights, hidden_biases : tuple of ndarray
        Weights of shape ``(n_dimensions + n_preceding_units, layer_size)`` and biases of
        shape ``(layer_size,)`` of each hidden layer, in the training coordinates.
    output_weights : ndarray of shape (n_dimensions + n_hidden_units, n_measures) or None
        Output-layer weights. None before fitting.
    output_bias : ndarray of shape (n_measures,) or None
        Output-layer bias. None before fitting.
    fit_failures : tuple of str or None
        One entry per output, all equal. A message when the fit stopped at its limit and
        ``nonconvergence="use_result"`` kept it. None for a converged fit or a patience
        stop.
    fit_failure_kinds : tuple of {"convergence", None}
        ``"convergence"`` for each message in ``fit_failures``, otherwise None.
    optimization_result : object or None
        Optimizer result of the last accepted fit. With validation, it describes the last
        iterate, not the returned network. A patience stop gives ``success=False`` and
        ``status=99``.
    validation_rows : ndarray of int64 or None
        Ascending indices of the held-out rows of the last fit, into ``design_samples``.
        None without validation.
    validation_losses : ndarray or None
        Validation loss of each recorded iterate of the last fit: the start, one entry per
        iteration, and one last entry when the optimizer returned a vector that it did not
        pass to the callback. None without validation.
    best_validation_iteration : int or None
        Index into ``validation_losses`` of the returned network. None without validation.
    best_validation_loss : float or None
        Lowest finite entry of ``validation_losses``. None without validation.
    validation_stopped : bool or None
        True when the patience rule ended training, False when the optimizer stopped by
        itself. None without validation.

    Raises
    ------
    TypeError
        If ``optimizer_options`` is not a mapping, ``warm_start`` is not bool, ``rng`` has
        an unsupported type, or ``validation_fraction`` is bool or not a real number.
    ValueError
        If an option lies outside its stated domain.

    Notes
    -----
    ``warm_start`` trades reproducibility for update speed. One update adds a few rows, so
    the new optimum usually lies near the fitted weights, and L-BFGS-B needs far fewer
    iterations from there. The new rows shift the standardization a little, so the start
    only approximates the previous network. The loss is not convex, so a warm-started fit
    can end in another local minimum, and the network then depends on the update history.
    A Generator ``rng`` advances at a warm-started update only for the validation division.
    In one measurement (40 rows, 2 inputs, 2 outputs), ten one-row updates took 0.54 s with
    27 to 124 iterations each, instead of 5.6 s with 387 to 500 iterations; the
    root-mean-square test error was 0.0061 instead of 0.0053.
    """

    hidden_layer_sizes: tuple[int, ...] = (10,)
    activation: Literal["tanh", "logistic", "relu", "identity"] = "tanh"
    standardize_inputs: bool = True
    standardize_outputs: bool = True
    l2_regularization: float = 0.0
    maximum_iterations: int = 500
    tolerance: float = 1e-8
    initial_weight_scale: float = 1.0
    rng: np.random.Generator | int | None = 0
    nonconvergence: Literal["use_result", "error"] = "use_result"
    fit_failures: tuple[str | None, ...] = field(default=(), init=False)
    fit_failure_kinds: tuple[FitFailureKind | None, ...] = field(default=(), init=False)
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    accepted_rows: IntArray | None = field(default=None, init=False)
    discarded_rows: int | None = field(default=None, init=False)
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
    prediction_block_rows: int | None = None
    warm_start: bool = False
    validation_fraction: float = 0.0
    validation_patience: int = 6
    validation_rows: IntArray | None = field(default=None, init=False)
    validation_losses: FloatArray | None = field(default=None, init=False)
    best_validation_iteration: int | None = field(default=None, init=False)
    best_validation_loss: float | None = field(default=None, init=False)
    validation_stopped: bool | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Validate the topology and the optimizer options.

        Raises
        ------
        TypeError
            As stated in the class docstring.
        ValueError
            If an option lies outside its domain, for example ``"validation_fraction must be
            finite and lie in [0, 1)"``.
        """
        if not isinstance(self.optimizer_options, Mapping):
            raise TypeError("optimizer_options must be a mapping")
        if not isinstance(self.warm_start, bool):
            raise TypeError("warm_start must be bool")
        object.__setattr__(
            self,
            "nonconvergence",
            parse_choice(self.nonconvergence, ("use_result", "error"), name="nonconvergence"),
        )
        if not self.hidden_layer_sizes or any(
            isinstance(size, bool) or not isinstance(size, int) or size <= 0
            for size in self.hidden_layer_sizes
        ):
            raise ValueError("hidden_layer_sizes must contain positive integers")
        object.__setattr__(
            self,
            "activation",
            parse_choice(
                self.activation, ("tanh", "logistic", "relu", "identity"), name="activation"
            ),
        )
        if (
            isinstance(self.maximum_iterations, bool)
            or not isinstance(self.maximum_iterations, int)
            or self.maximum_iterations <= 0
        ):
            raise ValueError("maximum_iterations must be a positive integer")
        if self.prediction_block_rows is not None and (
            isinstance(self.prediction_block_rows, bool)
            or not isinstance(self.prediction_block_rows, int)
            or self.prediction_block_rows <= 0
        ):
            raise ValueError("prediction_block_rows must be None or a positive integer")
        for name, value, allow_zero in (
            ("l2_regularization", self.l2_regularization, True),
            ("tolerance", self.tolerance, False),
            ("initial_weight_scale", self.initial_weight_scale, False),
        ):
            if not np.isfinite(value) or value < 0 or (not allow_zero and value == 0):
                qualifier = "nonnegative" if allow_zero else "positive"
                raise ValueError(f"{name} must be finite and {qualifier}")
        if self.rng is not None and not isinstance(self.rng, np.random.Generator):
            if isinstance(self.rng, bool) or not isinstance(self.rng, (int, np.integer)):
                raise TypeError("rng must be a numpy.random.Generator, an integer seed, or None")
            if self.rng < 0:
                raise ValueError("rng integer seed must be nonnegative")
        # A caller can set any object, so the type check reads the field as an object.
        fraction: object = self.validation_fraction
        if isinstance(fraction, bool) or not isinstance(
            fraction, (int, float, np.integer, np.floating)
        ):
            raise TypeError("validation_fraction must be a real number")
        if not (math.isfinite(fraction) and 0.0 <= fraction < 1.0):
            raise ValueError("validation_fraction must be finite and lie in [0, 1)")
        if (
            isinstance(self.validation_patience, bool)
            or not isinstance(self.validation_patience, int)
            or self.validation_patience < 1
        ):
            raise ValueError("validation_patience must be a positive integer")

    def _activate(self, value: FloatArray, activation: str | None = None) -> FloatArray:
        """Apply the hidden activation to the preactivations ``value``.

        Parameters
        ----------
        value : ndarray
            Preactivations of any shape.
        activation : str or None, default=None
            Activation name. None uses ``self.activation``.

        Returns
        -------
        ndarray
            Activations with the shape of ``value``: in ``[-1, 1]`` for tanh, ``[0, 1]`` for
            logistic, ``[0, inf)`` for relu, and unchanged for identity. Rounding reaches the
            closed ends, for example ``tanh(40) == 1.0``.

        Raises
        ------
        ValueError
            If the activation name is not supported.

        Notes
        -----
        The logistic branch clips its input to ``[-40, 40]`` so that ``exp`` cannot overflow.
        The clipping changes the value by less than ``4.3e-18``, below the rounding near 1.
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
        """Return the derivative of the hidden activation for backpropagation.

        The derivative is ``1 - a**2`` for tanh and ``a * (1 - a)`` for logistic, from the
        computed activation ``a``; 1 where the preactivation is positive and 0 elsewhere
        (including 0) for relu; and 1 for identity. Outside the logistic clipping interval, the
        exact derivative is zero, and ``a * (1 - a)`` gives less than ``4.3e-18``.

        Raises
        ------
        ValueError
            If ``self.activation`` is not supported.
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
        """Return the hidden and output weight shapes of the cascade topology.

        Returns
        -------
        hidden_shapes : tuple of (int, int)
            ``(input_dimension + n_preceding_units, layer_size)`` of each hidden layer.
        output_shape : (int, int)
            ``(input_dimension + n_hidden_units, output_dimension)``.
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
        """Split one flat parameter vector into the weights and biases of all layers.

        Parameters
        ----------
        parameters : ndarray of shape (n_network_parameters,)
            Layer 1 weights, layer 1 biases, ..., output weights, output bias. Weight matrices
            are in row-major (C) order.
        input_dimension, output_dimension : int
            Design and response widths.

        Returns
        -------
        tuple
            ``(hidden_weights, hidden_biases, output_weights, output_bias)``, as views of
            ``parameters``.

        Raises
        ------
        ValueError
            If ``parameters`` does not have the parameter count of the topology.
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
        keep_intermediates: bool = True,
    ) -> tuple[
        FloatArray,
        FloatArray,
        tuple[FloatArray, ...],
        tuple[FloatArray, ...],
        tuple[FloatArray, ...],
    ]:
        """Evaluate the network on inputs in the training coordinates.

        The first hidden layer reads ``samples``; each later layer and the output layer read a
        new matrix ``[samples | layer 1 | layer 2 | ...]``.

        Parameters
        ----------
        samples : ndarray of shape (n_samples, n_dimensions)
            Inputs in the training coordinates.
        hidden_weights, hidden_biases : tuple of ndarray
            Weights and biases of each hidden layer.
        output_weights, output_bias : ndarray
            Output-layer weights and bias.
        activation_name : str or None, default=None
            Activation name. None uses ``self.activation``.
        keep_intermediates : bool, default=True
            True keeps the layer inputs and preactivations for backpropagation. False, for a
            prediction, releases each preactivation early and returns empty tuples for both.

        Returns
        -------
        prediction : ndarray of shape (n_samples, n_measures)
            Outputs in the training coordinates.
        output_features : ndarray of shape (n_samples, n_dimensions + n_hidden_units)
            Inputs of the output layer, reused by the gradient.
        layer_inputs, preactivations, activations : tuple of ndarray
            Per-layer values for backpropagation.
        """
        activations: list[FloatArray] = []
        preactivations: list[FloatArray] = []
        layer_inputs: list[FloatArray] = []
        for weights, bias in zip(hidden_weights, hidden_biases, strict=True):
            layer_input = np.column_stack((samples, *activations)) if activations else samples
            preactivation = layer_input @ weights + bias
            activation = self._activate(preactivation, activation_name)
            if keep_intermediates:
                layer_inputs.append(layer_input)
                preactivations.append(preactivation)
            activations.append(activation)
            # Without the lists, this releases the layer temporaries before the next allocation.
            del layer_input, preactivation
        output_features = np.column_stack((samples, *activations))
        prediction = output_features @ output_weights + output_bias
        return (
            prediction,
            output_features,
            tuple(layer_inputs),
            tuple(preactivations),
            tuple(activations),
        )

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit the network weights with L-BFGS-B from the random start.

        The fit draws the validation rows (when ``validation_fraction`` is positive), then the
        start. A failed fit leaves the previous network unchanged.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs. Rows with a NaN or infinite value are removed.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses.

        Returns
        -------
        Self
            This model.

        Raises
        ------
        RuntimeError
            If L-BFGS-B fails or returns nonfinite results, or stops at its limit with
            ``nonconvergence="error"``. With validation, also if no recorded validation loss
            is finite.
        ValueError
            If an option is invalid, no training row is finite, the validation division leaves
            no training row (``"validation_fraction leaves no training row: ..."``), or the
            optimizer returns a parameter vector or objective of the wrong shape.
        """
        return self._fit_from(design_samples, measures, None)

    def _fit_from(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        start: FloatArray | None,
    ) -> Self:
        """Fit the network from ``start``, or from the random start when ``start`` is None.

        ``start`` is a flat parameter vector in the order of :meth:`_unpack`. The errors are
        those of :meth:`fit`.
        """
        self.__post_init__()
        x, y, valid = _finite_training_rows(design_samples, measures)
        # Validation division: hold out a sorted random subset of the accepted rows.
        # With the default fraction 0, nothing is drawn and every row trains.
        generator: np.random.Generator | None = None
        validation_rows: IntArray | None = None
        if self.validation_fraction > 0.0:
            n_rows = x.shape[0]
            n_validation = max(1, math.floor(self.validation_fraction * n_rows + 0.5))
            if n_validation >= n_rows:
                raise ValueError(
                    "validation_fraction leaves no training row: "
                    f"{n_rows} accepted rows and {n_validation} validation rows"
                )
            generator = np.random.default_rng(self.rng)
            validation_rows = np.sort(
                generator.choice(n_rows, size=n_validation, replace=False)
            ).astype(np.int64)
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
        # Standardization uses every accepted row; it is a change of coordinates, not a fit.
        normalized_x = (x - x_mean) / x_scale
        normalized_y = (y - y_mean) / y_scale
        if validation_rows is None:
            train_x, train_y = normalized_x, normalized_y
        else:
            is_training = np.ones(x.shape[0], dtype=bool)
            is_training[validation_rows] = False
            train_x, train_y = normalized_x[is_training], normalized_y[is_training]
        hidden_shapes, output_shape = self._parameter_shapes(x.shape[1], y.shape[1])
        if start is not None:
            initial = start
        else:
            if generator is None:
                generator = np.random.default_rng(self.rng)
            initial_parts: list[FloatArray] = []
            # Glorot (Xavier) uniform start: every weight and bias of a layer is uniform on
            # [-b, b], with b = initial_weight_scale * sqrt(6 / (fan_in + fan_out)). Random
            # biases give each unit its own offset, so units do not start almost linear and
            # almost interchangeable.
            for shape in (*hidden_shapes, output_shape):
                bound = self.initial_weight_scale * np.sqrt(6.0 / (shape[0] + shape[1]))
                initial_parts.extend(
                    (
                        generator.uniform(-bound, bound, size=shape).reshape(-1),
                        generator.uniform(-bound, bound, size=shape[1]),
                    )
                )
            initial = np.concatenate(initial_parts)

        def objective(parameters: FloatArray) -> tuple[float, FloatArray]:
            """Return the penalized training loss and its analytic gradient by backpropagation."""
            hidden_weights, hidden_biases, output_weights, output_bias = self._unpack(
                parameters, x.shape[1], y.shape[1]
            )
            prediction, output_features, layer_inputs, preactivations, activations = self._forward(
                train_x,
                hidden_weights,
                hidden_biases,
                output_weights,
                output_bias,
            )
            n_inputs = train_x.shape[1]
            penalty = self.l2_regularization
            residual = prediction - train_y
            loss = 0.5 * float(np.sum(residual**2)) / train_x.shape[0]
            output_gradient = residual / train_x.shape[0]
            gradient_output_weights = output_features.T @ output_gradient
            gradient_output_bias = np.sum(output_gradient, axis=0)
            if penalty != 0.0:
                # The penalty term and its gradient are skipped when they have zero weight.
                weight_norm = sum(float(np.sum(weights**2)) for weights in hidden_weights)
                weight_norm += float(np.sum(output_weights**2))
                loss += 0.5 * penalty * weight_norm
                gradient_output_weights += penalty * output_weights
            hidden_gradients: list[FloatArray] = []
            offset = n_inputs
            for activation in activations:
                width = activation.shape[1]
                hidden_gradients.append(output_gradient @ output_weights[offset : offset + width].T)
                offset += width
            # Backpropagation from the last hidden layer to the first; reversed at the end.
            reversed_parts: list[tuple[FloatArray, FloatArray]] = []
            for index in range(len(hidden_weights) - 1, -1, -1):
                preactivation_gradient = hidden_gradients[index] * self._activation_derivative(
                    preactivations[index], activations[index]
                )
                gradient_weights = layer_inputs[index].T @ preactivation_gradient
                if penalty != 0.0:
                    gradient_weights += penalty * hidden_weights[index]
                reversed_parts.append((gradient_weights, np.sum(preactivation_gradient, axis=0)))
                if index == 0:
                    continue
                # The inputs need no gradient, so only the weight rows of the earlier
                # activations, after the first ``n_inputs`` rows, pass the gradient back.
                propagated = preactivation_gradient @ hidden_weights[index][n_inputs:].T
                previous_offset = 0
                for previous in range(index):
                    width = activations[previous].shape[1]
                    hidden_gradients[previous] += propagated[
                        :, previous_offset : previous_offset + width
                    ]
                    previous_offset += width
            gradient_parts: list[FloatArray] = []
            for weights, bias in reversed(reversed_parts):
                gradient_parts.extend((weights.reshape(-1), bias))
            gradient_parts.extend((gradient_output_weights.reshape(-1), gradient_output_bias))
            return loss, np.concatenate(gradient_parts)

        options = {
            "maxiter": self.maximum_iterations,
            "ftol": self.tolerance,
            "gtol": self.tolerance,
            **dict(self.optimizer_options),
        }
        monitor: _ValidationMonitor | None = None
        if validation_rows is None:
            # The default call passes no callback, so default fits stay unchanged.
            solution = (self.optimizer or minimize)(
                objective, initial, method="L-BFGS-B", jac=True, options=options
            )
        else:
            validation_x = normalized_x[validation_rows]
            validation_y = normalized_y[validation_rows]
            n_validation = int(validation_rows.size)

            def validation_loss(parameters: FloatArray) -> float:
                """Return the validation loss of one vector; NaN or inf for a nonfinite output."""
                with np.errstate(over="ignore", invalid="ignore"):
                    prediction = self._forward(
                        validation_x,
                        *self._unpack(parameters, x.shape[1], y.shape[1]),
                        keep_intermediates=False,
                    )[0]
                    residual = prediction - validation_y
                    return 0.5 * float(np.sum(residual**2)) / n_validation

            monitor = _ValidationMonitor(validation_loss, self.validation_patience)
            monitor.record(initial)
            solution = (self.optimizer or minimize)(
                objective,
                initial,
                method="L-BFGS-B",
                jac=True,
                options=options,
                callback=monitor.callback,
            )
        # SciPy reports status 1 when L-BFGS-B stops at its iteration or evaluation limit.
        # A stop of the validation patience rule (SciPy status 99) is a regular stop.
        stopped_at_limit = not solution.success and getattr(solution, "status", None) == 1
        stopped_by_patience = monitor is not None and monitor.stopped
        if (
            not solution.success
            and not stopped_by_patience
            and not (stopped_at_limit and self.nonconvergence == "use_result")
        ):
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
        fitted_parameters = solution_parameters
        if monitor is not None:
            # A replacement optimizer can ignore the callback; then its final vector is one
            # more candidate beside the start.
            if monitor.last_parameters is None or not np.array_equal(
                solution_parameters, monitor.last_parameters
            ):
                monitor.record(solution_parameters)
            if monitor.best_parameters is None:
                raise _OptimizerConvergenceError(
                    "cascade-forward validation loss is not finite at any recorded iterate"
                )
            fitted_parameters = monitor.best_parameters
        hidden_weights, hidden_biases, output_weights, output_bias = self._unpack(
            fitted_parameters, x.shape[1], y.shape[1]
        )
        self._fitted_activation = self.activation
        self.hidden_weights = tuple(weights.copy() for weights in hidden_weights)
        self.hidden_biases = tuple(bias.copy() for bias in hidden_biases)
        self.output_weights = output_weights.copy()
        self.output_bias = output_bias.copy()
        self.optimization_result = solution
        failure = (
            None
            if solution.success or stopped_by_patience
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
        self.accepted_rows, self.discarded_rows = _training_row_record(valid)
        self.validation_rows = validation_rows
        if monitor is None:
            self.validation_losses = None
            self.best_validation_iteration = None
            self.best_validation_loss = None
            self.validation_stopped = None
        else:
            self.validation_losses = np.asarray(monitor.losses, dtype=np.float64)
            self.best_validation_iteration = monitor.best_iteration
            self.best_validation_loss = monitor.best_loss
            self.validation_stopped = monitor.stopped
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append observations and retrain the network.

        Without ``warm_start``, or without fitted weights of matching shapes, the method calls
        :meth:`fit` on the combined rows, so a subclass override of :meth:`fit` also applies.
        A warm-started refit starts from the fitted weights and does not call :meth:`fit`. With
        validation, every refit draws a new validation division of all accepted rows.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New training responses.

        Returns
        -------
        Self
            This model.

        Raises
        ------
        ValueError
            If the new widths differ from the fitted widths or no new row is finite.
        RuntimeError
            If the refit fails as in :meth:`fit`. The previous network then stays.
        """
        x, y = _appended_training_matrices(
            design_samples, measures, self.design_samples, self.measures
        )
        start = None
        if self.warm_start and self.output_weights is not None and self.output_bias is not None:
            hidden_shapes, output_shape = self._parameter_shapes(x.shape[1], y.shape[1])
            if (
                tuple(weights.shape for weights in self.hidden_weights) == hidden_shapes
                and self.output_weights.shape == output_shape
            ):
                # The order of the parts matches the random start and ``_unpack``.
                parts = [
                    part
                    for weights, bias in zip(self.hidden_weights, self.hidden_biases, strict=True)
                    for part in (weights.reshape(-1), bias)
                ]
                start = np.concatenate((*parts, self.output_weights.reshape(-1), self.output_bias))
        if start is None:
            return self.fit(x, y)
        return self._fit_from(x, y, start)

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Predict the outputs with the fitted network.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs with the fitted width.

        Returns
        -------
        Prediction
            Means of shape ``(n_samples, n_measures)`` in response units, without uncertainty.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If the queries are not finite or have the wrong width.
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
        block_rows = self.prediction_block_rows or max(x.shape[0], 1)
        mean = np.empty((x.shape[0], self.output_weights.shape[1]), dtype=np.float64)
        for start in range(0, x.shape[0], block_rows):
            stop = min(start + block_rows, x.shape[0])
            normalized_x = (x[start:stop] - self._x_mean) / self._x_scale
            normalized_prediction = self._forward(
                normalized_x,
                self.hidden_weights,
                self.hidden_biases,
                self.output_weights,
                self.output_bias,
                self._fitted_activation,
                keep_intermediates=False,
            )[0]
            mean[start:stop] = normalized_prediction * self._y_scale + self._y_mean
        return Prediction(mean)


__all__ = ["CascadeForwardSurrogate"]
