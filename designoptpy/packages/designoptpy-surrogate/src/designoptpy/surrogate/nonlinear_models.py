# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit independent nonlinear least-squares models for each response output.

The module predicts with fitted parameters or an explicitly reported linear fallback.
Numerical failures or optimizer nonconvergence can permit fallback.
Malformed callbacks and configuration errors propagate instead.
This module depends on core arrays and shared model interfaces.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from inspect import signature
from typing import Any, Literal, Self

import numpy as np
from scipy.optimize import least_squares

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.surrogate.model_protocols import (
    FitFailureKind,
    Prediction,
    _appended_training_matrices,
    _matrix,
    _OptimizerConvergenceError,
    _real_numeric_array,
    _training_row_record,
)

NonlinearModelFunction = Callable[[FloatArray, FloatArray], FloatArray]


def quadratic_response(parameters: FloatArray, design_samples: FloatArray) -> FloatArray:
    """Evaluate an intercept plus independent linear and quadratic terms.

    Parameters
    ----------
    parameters : ndarray of shape (1 + 2 * n_dimensions,)
        Intercept followed by linear and elementwise-square coefficients.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Finite query designs, one row per design.

    Returns
    -------
    ndarray of shape (n_samples,)
        Scalar quadratic response for each design.

    Raises
    ------
    ValueError
        If the designs are not finite or ``parameters`` does not have
        ``1 + 2 * n_dimensions`` entries.

    Notes
    -----
    The function evaluates the intercept, independent first powers, and independent
    squares. This response form contains no cross-variable products.

    The intercept is a constant. Each linear coefficient multiplies one coordinate; each
    quadratic coefficient multiplies its square.
    """

    x = _matrix(design_samples, "design_samples")
    beta = _real_numeric_array(parameters, "parameters").reshape(-1)
    expected = 1 + 2 * x.shape[1]
    if beta.size != expected:
        raise ValueError(f"quadratic response requires {expected} parameters")
    return _real_numeric_array(
        beta[0] + x @ beta[1 : 1 + x.shape[1]] + x**2 @ beta[1 + x.shape[1] :], "numeric values"
    )


@dataclass(slots=True)
class NonlinearSurrogate:
    """Fit a separate nonlinear least-squares model to each output.

    The default model is an intercept-plus-linear-plus-quadratic response. A failed
    nonlinear fit can either raise or use a transparent linear least-squares fallback
    for that output. Only numerical arithmetic failures or explicit optimizer
    nonconvergence permit fallback; malformed callback outputs, configuration errors,
    and other callback exceptions propagate.

    Parameters
    ----------
    model_function : callable, default=quadratic_response
        Response callback with signature ``model_function(parameters, design_samples)``.
        Parameters form a vector of shape ``(n_parameters,)``. Design samples have shape
        ``(n_samples, n_dimensions)`` in original design coordinates.
        The callback returns one finite real response per row, with shape
        ``(n_samples,)`` or ``(n_samples, 1)``. The same callback is fitted separately to
        each output.
        The default contains an intercept, each coordinate, and each coordinate's square.
        It contains no cross-variable products.
    initial_parameters : ndarray, sequence of ndarray, or None, default=None
        Starting parameter values. One NumPy array supplies the same initial vector
        to every output. A sequence supplies one vector per output, in output order.
        Each vector must be nonempty and finite. Custom model callbacks require
        explicit initial parameters: construction raises ``ValueError`` without them, and
        :meth:`fit` checks again after a field change. None initializes only the default
        quadratic model. It fits an intercept-plus-linear least-squares seed and appends
        small square-term coefficients. See Notes for their scale. The automatic seed
        describes only the default model's parameters, so it has no defined meaning, and
        possibly the wrong length, for another formula.
    least_squares_options : mapping, optional
        Keyword options passed to :func:`scipy.optimize.least_squares`, excluding
        ``fun`` and ``x0``. An empty mapping retains SciPy defaults.
        ``loss="linear"`` minimizes squared residuals. ``"soft_l1"``, ``"huber"``,
        ``"cauchy"``, ``"arctan"``, or a callable loss changes the fitting objective.
        ``f_scale`` sets the residual scale for nondefault losses, in response units.
        Loss functions and method restrictions follow SciPy's contract; see References.
        An unknown option name, or a ``ftol``, ``xtol``, ``gtol``, or ``f_scale`` that is
        not positive and finite, raises ``ValueError`` at construction. SciPy accepts such
        values silently. With the default optimizer, an invalid ``method``, ``tr_solver``, or
        ``loss`` raises SciPy's own ``ValueError`` when :meth:`fit` runs; it never triggers
        the fallback. A custom ``optimizer`` receives the options unchanged. Without
        ``jac``, ``args``, and ``kwargs``, the default model with SciPy's optimizer gets the
        exact Jacobian (see Notes); a caller ``jac`` replaces it.
    fit_failure_action : {"fallback", "error"}, default="fallback"
        ``"fallback"`` uses an intercept-plus-linear ordinary least-squares fallback
        after permitted numerical failure or optimizer nonconvergence. ``"error"`` raises
        the failure. Fallback always minimizes squared residuals, including when the nonlinear fit
        requests a different loss. ``used_fallback``, ``fit_failures``, and
        ``fit_failure_kinds`` report each output's result.
    optimizer : callable or None, default=None
        Optional optimizer replacing :func:`scipy.optimize.least_squares`.
        The model calls ``optimizer(residual, initial, **least_squares_options)`` once
        per output. The residual callback returns prediction minus observation for each
        training row. The optimizer returns a result with ``success``, a finite parameter
        vector ``x`` with the shape of ``initial``, and failure ``message``. A vector of
        another shape, or a complex or nonnumeric vector, raises ValueError under either
        ``fit_failure_action`` and whatever ``success`` reports. None uses SciPy's
        optimizer.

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
    parameters : tuple of ndarray
        One fitted parameter vector per output. A fallback output holds the
        ``1 + n_dimensions`` linear coefficients instead.
    used_fallback : tuple of bool
        One entry per output. True when that output uses the linear fallback.
    fit_failures : tuple of str or None
        One entry per output. The failure that caused the fallback, or None.
    fit_failure_kinds : tuple of {"convergence", "numerical", None}
        Machine-readable kind of each ``fit_failures`` entry.

    Raises
    ------
    TypeError
        If ``model_function`` is not callable, or ``least_squares_options`` is not a
        mapping with string keys.
    ValueError
        If ``fit_failure_action`` or a checked option value is invalid, an option name
        is unknown, or a custom ``model_function`` has no ``initial_parameters``.

    Notes
    -----
    The default seed uses ordinary least squares for the intercept and linear terms.
    One least-squares solve with every output as a right-hand side gives these terms for
    all outputs; the linear fallback of an output reuses its column.
    Every square-term seed is ``0.01 * std(y) / (max(std(x))**2 + eps)`` for that output.
    Here, ``std`` uses population standard deviations and ``eps`` is floating-point machine epsilon.
    A seed is the optimizer's starting parameter vector, not a random-generator seed.

    The default quadratic response is nonlinear in design coordinates but linear in
    its fitted coefficients. Its Jacobian, the derivative of the residuals with respect
    to the parameters, is therefore the constant matrix ``[1, x, x**2]``. With SciPy's
    optimizer and no caller ``jac``, ``args``, or ``kwargs`` option, :meth:`fit` passes
    this exact Jacobian. The optimizer then needs one residual call per iteration instead
    of one more per parameter for a finite-difference estimate, and it reaches the
    least-squares solution to rounding accuracy instead of the finite-difference
    accuracy. A custom optimizer or model keeps the documented call without ``jac``.
    The optimizer can also fit custom responses nonlinear
    in their parameters. A residual is a prediction minus its observed response.
    The default loss minimizes the sum of squared residuals. Robust losses reduce
    the influence of large residuals; custom losses follow their supplied definitions.
    They can change the fitted parameters and prediction quality.
    The intercept is a constant response term.
    A fallback is the alternative linear fit used only when the configured
    numerical-failure policy permits it.

    References
    ----------
    .. [1] SciPy, ``scipy.optimize.least_squares``, loss and ``f_scale`` contracts.
       https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html
    """

    model_function: NonlinearModelFunction = quadratic_response
    initial_parameters: FloatArray | Sequence[FloatArray] | None = None
    least_squares_options: Mapping[str, Any] = field(default_factory=dict)
    fit_failure_action: Literal["fallback", "error"] = "fallback"
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    accepted_rows: IntArray | None = field(default=None, init=False)
    discarded_rows: int | None = field(default=None, init=False)
    parameters: tuple[FloatArray, ...] = field(default=(), init=False)
    used_fallback: tuple[bool, ...] = field(default=(), init=False)
    fit_failures: tuple[str | None, ...] = field(default=(), init=False)
    fit_failure_kinds: tuple[FitFailureKind | None, ...] = field(default=(), init=False)
    _fitted_model_function: NonlinearModelFunction | None = field(
        default=None, init=False, repr=False
    )

    optimizer: Callable[..., Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Validate a nonlinear model and its least-squares configuration.

        No call-time inputs.

        The method reads ``model_function``, the optional ``initial_parameters``,
        ``fit_failure_action``, and ``least_squares_options``. It requires a callable
        model and explicit initial parameters for a custom model. The failure action is
        fallback or error. Options have supported string keys; supplied ftol, xtol,
        gtol, and f_scale are positive finite. The method copies the option mapping.
        SciPy validates remaining solver choices at fit time, so construction does not
        establish that a nonlinear fit will succeed.

        Returns
        -------
        None
            No return value.
        """
        if not callable(self.model_function):
            raise TypeError("model_function must be callable")
        # The automatic seed describes only the default quadratic model.
        if self.initial_parameters is None and self.model_function is not quadratic_response:
            raise ValueError("custom nonlinear models require initial_parameters")
        object.__setattr__(
            self,
            "fit_failure_action",
            parse_choice(self.fit_failure_action, ("fallback", "error"), name="fit_failure_action"),
        )
        if not isinstance(self.least_squares_options, Mapping):
            raise TypeError("least_squares_options must be a mapping")
        option_names = set(self.least_squares_options)
        if any(not isinstance(name, str) for name in option_names):
            raise TypeError("least_squares_options keys must be strings")
        supported = set(signature(least_squares).parameters) - {"fun", "x0"}
        unknown = option_names - supported
        if unknown:
            raise ValueError(f"unsupported least_squares_options: {sorted(unknown)}")
        options = self.least_squares_options
        # SciPy itself rejects an invalid method, tr_solver, or loss when the fit calls it.
        # It accepts any tolerance and f_scale value, so check those here.
        for name in ("ftol", "xtol", "gtol", "f_scale"):
            value = options.get(name)
            if value is not None and (
                not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"least_squares_options {name} must be positive and finite")
        object.__setattr__(self, "least_squares_options", dict(options))

    def _initial_for_measure(
        self,
        y: FloatArray,
        index: int,
        measure_count: int,
        linear_fit: FloatArray | None,
        design_spread: float | None,
    ) -> FloatArray:
        """Choose the explicit or inferred nonlinear-fit parameter seed for one output.

        Parameters
        ----------
        y : ndarray of shape (n_samples,)
            Accepted finite responses of this output.
        index : int
            Zero-based output index.
        measure_count : int
            Number of outputs.
        linear_fit : ndarray of shape (1 + n_dimensions,) or None
            Intercept-plus-linear least-squares coefficients of this output, which the
            inferred seed starts from. None when ``initial_parameters`` is set.
        design_spread : float or None
            Largest population standard deviation of a design column. None when
            ``initial_parameters`` is explicit, because only the inferred seed reads it.

        Returns
        -------
        ndarray of shape (n_parameters,)
            Starting parameters. The caller checks that they are nonempty and finite.

        Raises
        ------
        ValueError
            If a custom model has no initial parameters, or an initial-parameter sequence
            does not hold one entry per output.

        Notes
        -----
        A parameter seed is the starting parameter vector used by the optimizer, not a
        random-generator seed. The inferred seed for the default quadratic model is the
        intercept-plus-linear least-squares fit followed by the small square-term value
        described in the class Notes.
        """
        if self.initial_parameters is None:
            if self.model_function is not quadratic_response:
                raise ValueError("custom nonlinear models require initial_parameters")
            assert linear_fit is not None and design_spread is not None
            scale = float(np.std(y)) / (design_spread**2 + np.finfo(float).eps)
            dimension = linear_fit.size - 1
            return np.concatenate((linear_fit, np.full(dimension, 0.01 * scale)))
        if isinstance(self.initial_parameters, np.ndarray):
            initial = _real_numeric_array(self.initial_parameters, "initial_parameters")
            return initial.reshape(-1)
        if len(self.initial_parameters) != measure_count:
            raise ValueError("initial parameter sequence must have one entry per measure")
        initial = _real_numeric_array(self.initial_parameters[index], "initial_parameters")
        return initial.reshape(-1)

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit one nonlinear least-squares model per output measure.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) training designs; NaN or infinite rows are discarded.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Responses paired with the training designs.

        Returns
        -------
        Self
            This model with one parameter vector per output and fallback flags.

        Raises
        ------
        ValueError
            If training shapes or initial parameters are invalid, or if the optimizer
            returns a parameter vector whose shape differs from the initial parameters.
        ArithmeticError
            If a numerical failure occurs while ``fit_failure_action`` is ``"error"``.
        RuntimeError
            If the optimizer does not converge, or returns non-finite parameters, while
            ``fit_failure_action`` is ``"error"``.

        Notes
        -----
        The method fits a parameter vector separately for each output. Numerical
        arithmetic failures or completed optimizer nonconvergence can use the configured
        linear fallback. The method validates callback outputs before it commits any
        replacement fitted state.
        A parameter vector of another shape does not describe the model that the initial
        parameters describe. Installing it would replace the prior fit with parameters
        that ``model_function`` can reject at prediction, so the fit raises first.

        The default loss minimizes squared prediction errors. Nondefault losses
        change this objective according to ``least_squares_options``.
        The fallback uses ordinary linear least squares after permitted numerical failure.
        A callback is a caller-supplied response function. Its output must meet the
        declared dimensions and numeric rules.
        """
        self.__post_init__()
        raw_x = _real_numeric_array(design_samples, name="design_samples")
        raw_y = _real_numeric_array(measures, name="measures")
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
        parameters: list[FloatArray] = []
        fallback: list[bool] = []
        failures: list[str | None] = []
        failure_kinds: list[FitFailureKind | None] = []
        # The seed and the fallback of every output use the same linear design.
        linear_design = np.column_stack((np.ones(x.shape[0]), x))
        # Only the inferred seed reads the design spread. Explicit parameters skip it, so a
        # design matrix without columns (a constant model) stays valid for them.
        design_spread = (
            None if self.initial_parameters is not None else float(np.max(np.std(x, axis=0)))
        )
        # The inferred seed starts from the intercept-plus-linear least-squares fit of each
        # output. One solve with every output as a right-hand side gives all of them.
        linear_fits = (
            np.linalg.lstsq(linear_design, y, rcond=None)[0]
            if self.initial_parameters is None
            else None
        )
        options = dict(self.least_squares_options)
        # The default quadratic model is linear in its parameters, so its exact Jacobian is
        # the constant matrix [1, x, x**2]. SciPy's optimizer gets it instead of a
        # finite-difference estimate, unless the caller sets jac, args, or kwargs (SciPy
        # also passes args and kwargs to a Jacobian callback).
        if (
            self.optimizer is None
            and self.model_function is quadratic_response
            and options.keys().isdisjoint({"jac", "args", "kwargs"})
        ):
            # Nonfinite squares never reach the optimizer: the first residual call
            # rejects them, so the overflow warning is suppressed here.
            with np.errstate(over="ignore"):
                quadratic_design = np.column_stack((linear_design, x**2))

            def quadratic_jacobian(beta: FloatArray) -> FloatArray:
                """Return the exact Jacobian of the default quadratic residuals.

                Parameters
                ----------
                beta : ndarray of shape (1 + 2 * n_dimensions,)
                    Candidate parameter vector. SciPy passes it; the Jacobian of a
                    parameter-linear model does not depend on it.

                Returns
                -------
                ndarray of shape (n_samples, 1 + 2 * n_dimensions)
                    New copy of ``[1, x, x**2]``. Older SciPy versions scale the returned
                    Jacobian in place for a robust loss, so each call gets its own copy.
                """
                return quadratic_design.copy()

            options["jac"] = quadratic_jacobian
        for index in range(y.shape[1]):
            failure_kind: FitFailureKind | None
            linear_fit = None if linear_fits is None else linear_fits[:, index].copy()
            initial = self._initial_for_measure(
                y[:, index], index, y.shape[1], linear_fit, design_spread
            )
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

                    Raises
                    ------
                    ValueError
                        If ``model_function`` does not return one finite prediction per row.

                    Notes
                    -----
                    Each difference between a prediction and its target is a residual.
                    The default loss minimizes their squared sum. A configured robust or custom
                    loss instead transforms their squares according to SciPy's contract.
                    Either consistent residual sign convention gives the same loss.
                    """
                    prediction = _real_numeric_array(
                        self.model_function(beta, x), name="model_function"
                    )
                    if prediction.shape not in {(x.shape[0],), (x.shape[0], 1)} or np.any(
                        ~np.isfinite(prediction)
                    ):
                        raise ValueError("model_function must return one finite prediction per row")
                    return prediction.reshape(-1) - target_measure

                result = (self.optimizer or least_squares)(residual, initial, **options)
                fitted = _real_numeric_array(result.x, "x")
                # A wrong-width result is a callback defect, not a numerical failure.
                # Check it before the success flag, so neither policy falls back on it,
                # and raise before commit, so the prior fit stays usable.
                if fitted.shape != initial.shape:
                    raise ValueError(
                        "optimizer returned a parameter vector whose shape differs from "
                        "the initial parameters"
                    )
                if not result.success or np.any(~np.isfinite(fitted)):
                    raise _OptimizerConvergenceError(
                        f"nonlinear optimizer did not converge: {result.message}"
                    )
                used_fallback = False
                failure = None
                failure_kind = None
            except (ArithmeticError, _OptimizerConvergenceError) as error:
                if self.fit_failure_action == "error":
                    raise
                # The inferred seed already solved this linear least-squares problem.
                fitted = (
                    np.linalg.lstsq(linear_design, y[:, index], rcond=None)[0]
                    if linear_fit is None
                    else linear_fit
                )
                used_fallback = True
                failure = f"{type(error).__name__}: {error}"
                failure_kind = (
                    "convergence" if isinstance(error, _OptimizerConvergenceError) else "numerical"
                )
            parameters.append(fitted)
            fallback.append(used_fallback)
            failures.append(failure)
            failure_kinds.append(failure_kind)
        self.design_samples = x.copy()
        self.measures = y.copy()
        self.accepted_rows, self.discarded_rows = _training_row_record(valid)
        self.parameters = tuple(parameters)
        self.used_fallback = tuple(fallback)
        self.fit_failures = tuple(failures)
        self.fit_failure_kinds = tuple(failure_kinds)
        self._fitted_model_function = self.model_function
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append observations and refit every nonlinear output model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New sample-major (one row per sample) designs matching the fitted input width.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New responses matching the fitted output width.

        Returns
        -------
        Self
            This refitted nonlinear surrogate.

        Raises
        ------
        ValueError
            If shapes disagree or no new row is finite in every column.

        Notes
        -----
        The combined data keep the new rows as passed. :meth:`fit` then removes rows with
        NaN or infinite values, so ``accepted_rows`` and ``discarded_rows`` use the
        coordinates ``[previous design_samples; new rows as passed]``.
        """
        x, y = _appended_training_matrices(
            design_samples, measures, self.design_samples, self.measures
        )
        return self.fit(x, y)

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Evaluate each fitted nonlinear or fallback response model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite sample-major (one row per sample) query designs.

        Returns
        -------
        Prediction
            Means of shape ``(n_samples, n_measures)`` without uncertainty.

        Raises
        ------
        RuntimeError
            If the surrogate has not been fitted.
        ValueError
            If the queries are not finite, their width differs from the fitted width, or
            ``model_function`` returns invalid predictions.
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
                else _real_numeric_array(
                    (self._fitted_model_function or self.model_function)(parameters, x),
                    "model_function",
                ).reshape(-1)
            )
            if predicted.shape != (x.shape[0],) or np.any(~np.isfinite(predicted)):
                raise ValueError("model_function returned invalid predictions")
            columns.append(predicted)
        return Prediction(np.column_stack(columns))


__all__ = ["NonlinearSurrogate", "quadratic_response"]
