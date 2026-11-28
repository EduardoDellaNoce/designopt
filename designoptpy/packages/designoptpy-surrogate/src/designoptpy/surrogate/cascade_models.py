# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit and predict with a cascade-forward neural-network surrogate.

Each hidden layer receives the original standardized inputs and earlier hidden activations.
The output layer uses those direct and cascading inputs to predict response measures.
This module depends on core arrays and shared model interfaces.

Standardization subtracts a column mean and divides by its standard deviation.
An activation is a hidden unit output after applying its configured nonlinear function.
Cascade-forward connections carry the original inputs and earlier hidden outputs
directly to later layers.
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
    """Track the validation loss of the training iterates and stop on lost patience.

    Parameters
    ----------
    loss : callable
        ``loss(parameters) -> float`` returns the validation loss of one flat parameter
        vector. A nonfinite value marks an unusable iterate.
    patience : int
        Positive number of recorded iterates without a new lowest loss that ends training.

    Attributes
    ----------
    losses : list of float
        Validation loss of each recorded iterate: the start first, then one entry per
        optimizer iteration.
    best_iteration : int or None
        Index into ``losses`` of the lowest finite loss. None while no loss is finite.
    best_parameters : ndarray or None
        Copy of the parameter vector of ``best_iteration``.
    last_parameters : ndarray or None
        Copy of the last recorded parameter vector.
    failures : int
        Recorded iterates since the last new lowest loss.
    stopped : bool
        True when the patience rule raised ``StopIteration`` in :meth:`callback`.

    Notes
    -----
    An iterate counts as a failure unless its loss is finite and strictly lower than the
    best loss so far, so an equal loss (a plateau) is a failure too. A new best resets
    the count. Keeping the best iterate and stopping after ``patience`` failures is
    validation early stopping.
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
        """Return the lowest finite validation loss recorded so far.

        No call-time inputs.

        Returns
        -------
        float or None
            ``losses[best_iteration]``, or None while no recorded loss is finite.
        """
        return None if self.best_iteration is None else self.losses[self.best_iteration]

    def record(self, parameters: FloatArray) -> None:
        """Evaluate and record one iterate, and update the best iterate and the count.

        Parameters
        ----------
        parameters : ndarray of shape (n_network_parameters,)
            Flat parameter vector of the iterate. The method stores a copy.

        Returns
        -------
        None
            No return value.
        """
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
        """Record the iterate of one optimizer iteration and apply the patience rule.

        Parameters
        ----------
        intermediate_result : scipy.optimize.OptimizeResult
            Result of the current iteration. The method reads its parameter vector ``x``.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        StopIteration
            When ``patience`` recorded iterates in a row brought no new lowest loss.
            SciPy then ends the optimization with status 99.
        """
        self.record(_real_numeric_array(intermediate_result.x, "optimizer parameters"))
        if self.failures >= self.patience:
            self.stopped = True
            raise StopIteration


@dataclass(slots=True)
class CascadeForwardSurrogate:
    """Fit a cascade-forward neural network to multiple response outputs.

    Each hidden layer receives the standardized original inputs and every preceding
    hidden activation. The linear output layer likewise receives the original inputs
    plus every hidden activation. These direct and cascading connections define a
    cascade-forward network. The implementation uses
    only NumPy and SciPy for fitting.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(10,)
        Nonempty sequence of positive unit counts, one per hidden layer.
    activation : {"tanh", "logistic", "relu", "identity"}, default="tanh"
        Hidden-unit activation function.
    standardize_inputs, standardize_outputs : bool, default=True
        Standardize design columns and response columns before training.
    l2_regularization : float, default=0.0
        Finite nonnegative coefficient of the optional squared-weight penalty. Biases
        are not penalized. The default 0 minimizes the plain mean squared error. A
        positive value reduces overfitting on noisy data, but it also biases the fitted
        weights toward zero.
    maximum_iterations : int, default=500
        Positive L-BFGS-B iteration limit (SciPy ``maxiter``).
    tolerance : float, default=1e-8
        Finite positive L-BFGS-B tolerance, used as both ``ftol`` and ``gtol``.
    initial_weight_scale : float, default=1.0
        Finite positive multiplier of the Glorot (Xavier) uniform start. Each layer draws
        its weights and biases uniformly on ``[-b, b]``, with
        ``b = initial_weight_scale * sqrt(6 / (n_layer_inputs + n_layer_units))``, as
        scikit-learn and the Rust port do. A small Gaussian start with zero biases leaves
        every unit almost linear and almost interchangeable, and it fitted smooth responses
        2 to 5 times worse in a comparison over 10 seeds.
    rng : numpy.random.Generator, int, or None, default=0
        Random source of the initial weights and of the validation division. An integer
        seed must be nonnegative.
    nonconvergence : {"use_result", "error"}, default="use_result"
        Keep or reject a fit that stops at the L-BFGS-B iteration or evaluation limit.
    optimizer : callable, optional
        Replacement for :func:`scipy.optimize.minimize` with the same call and result
        fields (``x``, ``fun``, ``success``, ``status``, ``message``). With a positive
        ``validation_fraction``, the call also passes ``callback``, a function of one
        ``intermediate_result`` argument whose ``x`` is the current parameter vector. The
        optimizer calls it after each iteration. It can raise ``StopIteration``; the
        optimizer must then stop and return its result, as SciPy does. A replacement that
        never calls it still works: the fit then compares the start and the final vector
        only, without the patience rule.
    optimizer_options : mapping, default={}
        Extra L-BFGS-B options. Its keys override ``maxiter``, ``ftol``, and ``gtol``.
    prediction_block_rows : int or None, default=None
        Positive number of query rows that :meth:`predict` passes through the network at
        one time. None (the default) passes all rows in one batch. A block size bounds the
        temporary memory of a large query, such as a candidate pool of 1,000,000 rows, by
        the block size instead of the query size. Tradeoff: a matrix product over one
        block can round differently from one product over all rows, so a predicted value
        can change in its last bits, and a ranking of candidates with almost equal
        predictions can change. Training is not affected.
    warm_start : bool, default=False
        True makes :meth:`update` start L-BFGS-B from the fitted weights instead of a
        new random start, when the fitted weight shapes match the current topology and
        data widths. Otherwise every fit starts from the random start of ``rng``. See
        Notes for the tradeoff.
    validation_fraction : float, default=0.0
        Share of the accepted rows that each fit holds out for validation early stopping,
        finite in ``[0, 1)``. The default 0 trains on every accepted row. A positive
        value holds out ``max(1, floor(validation_fraction * n + 0.5))`` of the ``n``
        accepted rows; the fit raises ``ValueError`` when no training row remains. See
        Notes for the rule and its tradeoff.
    validation_patience : int, default=6
        Positive number of recorded iterates without a new lowest validation loss that
        ends training. Used only with a positive ``validation_fraction``.

    Attributes
    ----------
    design_samples, measures : ndarray or None
        Accepted finite training data, one row per sample. None before fitting.
    accepted_rows : ndarray of int64 or None
        Ascending zero-based indices of the input rows that the last fit or update kept,
        because every design and measure value of the row is finite. After :meth:`fit`,
        they index the rows passed to it. After :meth:`update` of a fitted model, they
        index ``[previous design_samples; new rows as passed]``, so the previous rows are
        ``0 .. n_previous - 1``. None before the first successful fit. A failed fit or
        update keeps the previous value.
    discarded_rows : int or None
        Number of input rows of the last fit or update that held a NaN or infinite value.
        The discarded indices are the complement of ``accepted_rows`` in
        ``range(accepted_rows.size + discarded_rows)``. None before the first successful
        fit.
    hidden_weights, hidden_biases : tuple of ndarray
        Weights of shape ``(n_dimensions + n_preceding_units, layer_size)`` and biases
        of shape ``(layer_size,)`` for each hidden layer. They act on the training
        coordinates, which are standardized when standardization is on.
    output_weights : ndarray of shape (n_dimensions + n_hidden_units, n_measures) or None
        Linear output-layer weights. None before fitting.
    output_bias : ndarray of shape (n_measures,) or None
        Output-layer bias. None before fitting.
    fit_failures : tuple of str or None
        One entry per output. None for a converged fit and for a stop of the validation
        patience rule; a message when the fit stopped at its limit and
        ``nonconvergence="use_result"`` kept it.
    fit_failure_kinds : tuple of {"convergence", None}
        Machine-readable kind of each ``fit_failures`` entry.
    optimization_result : object or None
        Optimizer result of the last accepted fit. With a validation division, it
        describes the last optimizer iterate (``x``, ``fun``), not the returned network,
        which is the iterate of the lowest validation loss. A patience stop gives SciPy's
        ``success=False`` and ``status=99``.
    validation_rows : ndarray of int64 or None
        Ascending zero-based indices of the held-out rows of the last fit, into the
        accepted rows (the rows of ``design_samples``). None without validation.
    validation_losses : ndarray or None
        Validation loss of each recorded iterate of the last fit: index 0 is the start,
        then one entry per optimizer iteration, and one last entry when the optimizer
        returned a vector that it did not pass to the callback. None without validation.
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
        If ``optimizer_options`` is not a mapping, ``rng`` has an unsupported type, or
        ``validation_fraction`` is a Boolean or not a real number.
    ValueError
        If an option lies outside its stated domain.

    Notes
    -----
    Standardization subtracts the training mean and divides by the training standard
    deviation for each column. A hidden activation is a unit output after applying its
    configured activation function. Weights multiply inputs; biases add constants.
    Training adjusts them to reduce prediction error.

    By default (``validation_fraction=0``), training uses every accepted row. It minimizes
    ``0.5 * sum(r**2) / n + 0.5 * l2_regularization * ||W||**2`` in the training
    coordinates, where ``r`` holds the residuals of the ``n`` rows and ``W`` holds every
    weight. The inputs use the
    z-score. Another affine input scaling, such as to ``[-1, 1]``, would give an
    equivalent model, because the first-layer weights absorb an affine input transform.

    A positive ``validation_fraction`` turns on validation early stopping:

    1. Each fit and each update draws ``n_validation`` distinct accepted rows uniformly
       from ``rng``, before the initial weights, and sorts them (``validation_rows``).
       The other accepted rows are the training rows.
    2. Standardization still uses every accepted row. The training loss above uses the
       training rows only.
    3. The validation loss is ``0.5 * sum(r**2) / n_validation`` over the validation rows
       and all outputs, in the training coordinates, without the weight penalty. The fit
       evaluates it at the start and after each optimizer iteration.
    4. An iterate whose loss is not finite or not strictly lower than the lowest loss so
       far counts as one failure; a new lowest loss resets the count. When the count
       reaches ``validation_patience``, training stops. So a plateau also stops training.
    5. The fitted network is the iterate of the lowest validation loss, whatever ended
       training. A patience stop is a regular stop: it records no fit failure, and it
       does not claim a stationary point of the training loss. A stop at the iteration
       limit keeps the ``nonconvergence`` rule. When no recorded loss is finite, the fit
       raises ``RuntimeError``.

    Theory: the held-out rows estimate the prediction error at unseen designs. While the
    training loss keeps decreasing, the network can start to fit the noise of the training
    rows; the validation loss then rises. Stopping at the lowest validation loss is early
    stopping, a form of regularization. Tradeoff: the held-out rows do not train the
    weights, and the result depends on the random division. The model offers no test
    subset, because it reports no test error.

    ``nonconvergence`` selects what happens when L-BFGS-B stops at its iteration or
    evaluation limit with finite weights. ``"use_result"`` (default) keeps those weights.
    It records a failure message, which includes the optimizer stop message, in
    ``fit_failures`` and the kind ``"convergence"`` in ``fit_failure_kinds``. ``"error"``
    raises instead. Other optimizer failures always raise.
    A limit-stopped fit can be useful, because L-BFGS-B decreases the loss at every
    accepted step. ``optimization_result`` keeps the final loss and gradient for review.

    ``rng`` is the random number generator (RNG) of the initial weights and of the
    validation division: a NumPy ``Generator``, a nonnegative integer seed (default 0), or
    None for fresh operating-system entropy. Each fit converts it with
    ``numpy.random.default_rng``. An integer seed therefore gives the same division and
    initial weights at every fit, so equal options and data give equal networks. A
    Generator advances with each fit.

    ``warm_start`` trades reproducibility for update speed. One update adds a few rows, so
    the optimum of the new loss usually lies near the fitted weights, and L-BFGS-B
    starting there needs far fewer iterations than from a random start. The fitted
    weights act on the earlier standardization; the new rows shift the means and scales
    a little, so the start only approximates the previous network. The loss is not
    convex, so a warm-started fit can end in another local minimum than a fit from the
    random start. The fitted network then depends on the update history, not only on the
    data. A Generator ``rng`` advances at a warm-started update only for the validation
    division, so it does not advance with the default ``validation_fraction=0``. In a
    measurement with 40 rows, 2 inputs, and 2 outputs, ten one-row updates took 0.54 s
    with 27 to 124 iterations each, instead of 5.6 s with 387 to 500 iterations; the
    root-mean-square test error was 0.0061 instead of 0.0053. ``fit`` always uses the
    random start, and the ``fit_failures`` rule does not change.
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
        """Validate cascade-network architecture and optimizer controls.

        No call-time inputs.

        The method reads the optimizer options, nonconvergence policy, hidden-layer
        sizes, activation, iteration cap, regularization, tolerance, initial weight
        scale, random source, prediction block size, validation fraction, and validation
        patience. Layer sizes, the iteration cap, a prediction block size, and the
        validation patience are positive integers. Regularization is nonnegative
        finite; tolerance and initial scale are positive finite. The validation fraction is
        finite in ``[0, 1)``. A random source is a Generator, a nonnegative integer seed,
        or None. These checks preserve the configured training policy without claiming the
        later optimizer will converge.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``optimizer_options`` is not a mapping, ``warm_start`` is not a bool,
            ``rng`` has an unsupported type, or ``validation_fraction`` is a Boolean or not
            a real number.
        ValueError
            If another option lies outside its stated domain, for example
            ``"validation_fraction must be finite and lie in [0, 1)"`` or
            ``"validation_patience must be a positive integer"``.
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
        """Apply the configured cascade-network hidden activation.

        Parameters
        ----------
        value : ndarray
            Real preactivations of any shape: the weighted layer inputs plus biases.
        activation : str, optional
            Activation name. None uses :attr:`activation`.

        Returns
        -------
        ndarray
            Activations with the shape of ``value``. The computed ranges are ``[-1, 1]``
            for tanh, ``[0, 1]`` for logistic, ``[0, inf)`` for relu, and the real line
            for identity. Floating-point rounding reaches the closed ends, for example
            ``tanh(40) == 1.0``.

        Raises
        ------
        ValueError
            If the activation name is not supported.

        Notes
        -----
        An activation function transforms each hidden unit input after weights and
        biases are applied. The choices are hyperbolic tangent, logistic sigmoid,
        rectified linear unit (ReLU), and the unchanged input.

        The logistic branch clips its input to ``[-40, 40]`` before ``exp``. This keeps
        ``exp`` from overflowing for large negative inputs. In exact arithmetic, the
        clipping changes the logistic value by less than ``4.3e-18``. Floating-point
        rounding near 1 is of order ``1e-16``, so the clipping adds no visible error.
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

        Parameters
        ----------
        preactivation : ndarray
            Weighted layer inputs plus biases.
        activation : ndarray
            Activations computed from ``preactivation``, with the same shape.

        Returns
        -------
        ndarray
            Elementwise derivative of the activation with respect to its input:

            - tanh: ``1 - a**2``;
            - logistic: ``a * (1 - a)``;
            - relu: 1 where the input is positive and 0 elsewhere;
            - identity: 1.

        Raises
        ------
        ValueError
            If :attr:`activation` is not supported.

        Notes
        -----
        Backpropagation applies the chain rule from outputs toward earlier layers to
        calculate weight derivatives. This function supplies the derivative of each
        hidden unit activation. The tanh and logistic derivatives reuse the computed
        activation ``a``. The relu derivative at exactly zero is taken as 0.

        Outside the logistic clipping interval ``[-40, 40]``, the clipped activation is
        constant, so its exact derivative is zero. There, ``a * (1 - a)`` returns the
        sigmoid derivative at the nearest interval end instead. That value is below
        ``4.3e-18``, so it approximates zero.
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

        Parameters
        ----------
        input_dimension : int
            Number of design columns.
        output_dimension : int
            Number of response columns.

        Returns
        -------
        hidden_shapes : tuple of (int, int)
            ``(n_layer_inputs, layer_size)`` for each hidden layer.
        output_shape : (int, int)
            ``(input_dimension + n_hidden_units, output_dimension)``.

        Notes
        -----
        The topology is the pattern of layer connections. Each layer includes original
        inputs and all preceding hidden outputs, so layer ``k`` has
        ``input_dimension`` plus the unit count of layers ``0..k-1`` as inputs.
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

        Parameters
        ----------
        parameters : ndarray of shape (n_network_parameters,)
            Flat vector ordered as layer 1 weights, layer 1 biases, ..., output
            weights, output bias. Weight matrices use row-major (C) order.
        input_dimension, output_dimension : int
            Design and response widths.

        Returns
        -------
        tuple
            ``(hidden_weights, hidden_biases, output_weights, output_bias)``. The arrays
            are views of ``parameters``.

        Raises
        ------
        ValueError
            If ``parameters`` does not have exactly the topology's parameter count.

        Notes
        -----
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
        keep_intermediates: bool = True,
    ) -> tuple[
        FloatArray,
        FloatArray,
        tuple[FloatArray, ...],
        tuple[FloatArray, ...],
        tuple[FloatArray, ...],
    ]:
        """Evaluate direct and cascading hidden connections and the linear output layer.

        Parameters
        ----------
        samples : ndarray of shape (n_samples, n_dimensions)
            Inputs in training coordinates, one row per sample.
        hidden_weights, hidden_biases : tuple of ndarray
            Weights and biases of each hidden layer.
        output_weights, output_bias : ndarray
            Linear output-layer weights and bias.
        activation_name : str, optional
            Activation name. None uses :attr:`activation`.
        keep_intermediates : bool, default=True
            Keep the layer inputs and preactivations for backpropagation. False, for a
            prediction, releases each preactivation after its activation is computed and
            returns empty tuples for both.

        Returns
        -------
        prediction : ndarray of shape (n_samples, n_measures)
            Network outputs in training response coordinates.
        output_features : ndarray of shape (n_samples, n_dimensions + n_hidden_units)
            Inputs of the output layer: ``samples`` followed by every hidden activation.
            The gradient of the output weights reuses this matrix.
        layer_inputs, preactivations, activations : tuple of ndarray
            Per-layer values that backpropagation reuses.

        Notes
        -----
        A forward calculation passes inputs through the fitted network to produce
        predictions. Hidden activations are transformed unit outputs; the final output
        uses a weighted sum plus a constant.

        The first hidden layer reads ``samples`` itself, because it has no earlier
        activations to append. Later layers and the output layer read a new matrix with
        the columns ``[samples | layer 1 | layer 2 | ...]``.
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
        """Fit cascade-forward network weights with the L-BFGS-B optimizer.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) training designs. Rows with NaN or
            infinite data are removed.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses paired with ``design_samples``.

        Returns
        -------
        Self
            This fitted network, including normalization and optimizer state.

        Raises
        ------
        RuntimeError
            If L-BFGS-B fails, returns NaN or infinite parameters, or stops at its
            iteration or evaluation limit while ``nonconvergence`` is ``"error"``. With a
            validation division, also if no recorded validation loss is finite.
        ValueError
            If an option is invalid, no training row is finite, the validation division
            leaves no training row (``"validation_fraction leaves no training row: ..."``),
            or the optimizer returns a parameter vector or objective of the wrong shape.

        Notes
        -----
        L-BFGS-B means limited-memory Broyden-Fletcher-Goldfarb-Shanno with bounds.
        Standardize configured inputs and outputs, initialize network weights from the
        configured random source, and minimize regularized squared error with a
        formula-based gradient. Commit fitted state only after an accepted optimizer
        result, so a failed refit keeps the previous network. ``fit`` always starts from
        the random start; only :meth:`update` can start from the fitted weights. With a
        positive ``validation_fraction``, the fit first draws the validation rows, then
        trains with validation early stopping (see the class Notes).

        Standardization subtracts column means and divides by column standard
        deviations.
        Regularization penalizes large weights through an added squared-weight term. This is
        L2 regularization, also called weight decay.
        The gradient gives derivatives of the loss. Formulas and the chain rule calculate
        these derivatives directly; this is an analytic gradient.
        L-BFGS-B approximates second-derivative information using a limited history of
        parameter and gradient changes.
        """
        return self._fit_from(design_samples, measures, None)

    def _fit_from(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        start: FloatArray | None,
    ) -> Self:
        """Fit the network from a given parameter vector or from the random start.

        Parameters
        ----------
        design_samples, measures : ndarray
            Training data, as in :meth:`fit`.
        start : ndarray of shape (n_network_parameters,) or None
            Flattened weights and biases in the order of :meth:`_unpack`. None draws the
            Glorot uniform start from ``rng``.

        Returns
        -------
        Self
            This fitted network.

        Raises
        ------
        RuntimeError, ValueError
            As described in :meth:`fit`.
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
            Loss measures prediction error plus the optional squared-weight penalty,
            called L2 regularization. The penalty is zero by default. The gradient gives
            its derivative for every network parameter.
            Direct derivative formulas produce an analytic gradient.
            Backpropagation applies the chain rule through all direct and cascading
            connections. The loss uses the training rows only; without a validation
            division, these are all accepted rows.
            """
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
                """Return the validation loss of one parameter vector.

                Parameters
                ----------
                parameters : ndarray of shape (n_network_parameters,)
                    Flattened hidden- and output-layer weights and biases.

                Returns
                -------
                float
                    ``0.5 * sum(r**2) / n_validation`` over the validation rows and all
                    outputs, in the training coordinates, without the weight penalty.
                    NaN or infinity when the network output is not finite.
                """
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

        Raises
        ------
        ValueError
            If the new data widths differ from the fitted widths or no new row is finite.
        RuntimeError
            If the refit fails as described in :meth:`fit`. The previous network then
            stays in place.

        Notes
        -----
        By default, the refit calls :meth:`fit` on the combined rows, so a subclass
        override of :meth:`fit` also applies to every update. With ``warm_start=True``,
        the refit starts from the fitted weights when their shapes match the topology of
        the combined data; see the class Notes. That warm-started refit does not call
        :meth:`fit`. Without compatible fitted weights, the refit calls :meth:`fit`.

        The combined data keep the new rows as passed, and the fit removes rows with NaN or
        infinite values. ``accepted_rows`` and ``discarded_rows`` therefore use the
        coordinates ``[previous design_samples; new rows as passed]``. With a positive
        ``validation_fraction``, the refit draws a new validation division of all accepted
        rows, also when it starts from the fitted weights.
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
        """Predict outputs with the fitted cascade-forward network.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs matching the fitted input width.

        Returns
        -------
        Prediction
            Destandardized means of shape ``(n_samples, n_measures)``. The standard
            deviation is None: this network does not model uncertainty.

        Raises
        ------
        RuntimeError
            If network parameters have not been fitted.
        ValueError
            If the queries are not finite or their width differs from the fitted width.

        Notes
        -----
        The method passes standardized query inputs through every direct and cascading
        connection. It converts the linear output back to response units.

        Standardization uses fitted training means and standard deviations.
        Destandardization reverses this transformation for response outputs.

        With ``prediction_block_rows``, the method standardizes and predicts one row
        block at a time and writes each block into one result matrix. Each row is
        predicted independently, so only rounding of the block matrix products differs
        from one batch.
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
