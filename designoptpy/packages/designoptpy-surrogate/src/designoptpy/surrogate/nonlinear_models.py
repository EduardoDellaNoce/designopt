# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Nonlinear least-squares surrogate with one independent model per output.

The model is a caller formula ``f(parameters, x)``. A residual is a prediction minus its
observed response. The fit minimizes the loss of the residuals of one output over the
parameters: by default their sum of squares. A robust loss reduces the influence of large
residuals, which changes the fitted parameters. The optimizer starts from a parameter
seed: a starting parameter vector, not a random-generator seed.

The default formula, :func:`quadratic_response`, has an intercept, a linear term, and a
square term per coordinate, and no cross products. It is nonlinear in the design
coordinates but linear in its parameters. Its seed therefore comes from an ordinary least
squares fit of the intercept and linear terms, plus small square-term coefficients. Its
Jacobian (the derivative of the residuals with respect to the parameters) is the constant
matrix ``[1, x, x**2]``. With the exact Jacobian, the optimizer needs one residual call per
iteration instead of one more per parameter, and it reaches the least-squares solution to
rounding accuracy instead of finite-difference accuracy.

A fit can fail numerically or stop without convergence. The fallback then fits the
intercept and linear terms of that output by ordinary least squares, so the model still
predicts and reports the failure. Only arithmetic failures and optimizer nonconvergence
permit the fallback. A malformed callback output or a configuration error is a defect of
the caller, so it propagates.

Examples
--------
>>> import numpy as np
>>> from designoptpy.surrogate import NonlinearSurrogate
>>> x = np.linspace(0.0, 1.0, 6).reshape(-1, 1)
>>> model = NonlinearSurrogate().fit(x, 1.0 + 2.0 * x - x**2)
>>> model.used_fallback, np.round(model.predict(np.array([[0.5]])).mean, 6)
((False,), array([[1.75]]))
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
    """Evaluate an intercept plus a linear and a square term per coordinate.

    The response is ``b0 + x @ b_linear + x**2 @ b_square``, without cross products.

    Parameters
    ----------
    parameters : ndarray of shape (1 + 2 * n_dimensions,)
        Intercept, then the linear coefficients, then the square coefficients.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Finite query designs.

    Returns
    -------
    ndarray of shape (n_samples,)
        Response of each design.

    Raises
    ------
    ValueError
        If the designs are not finite, or ``parameters`` does not have
        ``1 + 2 * n_dimensions`` entries.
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

    The module docstring explains the fit, the default formula, and the fallback.

    Parameters
    ----------
    model_function : callable, default=quadratic_response
        Formula ``model_function(parameters, design_samples)`` with a parameter vector of
        shape ``(n_parameters,)`` and designs of shape ``(n_samples, n_dimensions)`` in
        original coordinates. It returns one finite real response per row, with shape
        ``(n_samples,)`` or ``(n_samples, 1)``. Each output is fitted separately.
    initial_parameters : ndarray, sequence of ndarray, or None, default=None
        Nonempty finite parameter seed. One array applies to every output; a sequence
        gives one vector per output, in output order. None is allowed only for the default
        formula. Its seed is the intercept-plus-linear least-squares fit, followed by the
        square coefficient ``0.01 * std(y) / (max(std(x))**2 + eps)`` (population standard
        deviations, machine epsilon ``eps``). A custom formula requires explicit values.
    least_squares_options : mapping, default={}
        Keyword options of :func:`scipy.optimize.least_squares`, except ``fun`` and ``x0``.
        Empty keeps the SciPy defaults. ``loss`` selects the loss (``"linear"`` is the sum of
        squares); ``f_scale`` is the residual scale of a nondefault loss, in response units.
        An unknown name, or a ``ftol``, ``xtol``, ``gtol``, or ``f_scale`` that is not
        positive and finite, raises at construction, because SciPy accepts these values
        silently. SciPy rejects an invalid ``method``, ``tr_solver``, or ``loss`` with its
        own ``ValueError`` during :meth:`fit`; this never triggers the fallback. With the
        default formula and optimizer, the fit passes the exact Jacobian unless the options
        set ``jac``, ``args``, or ``kwargs``.
    fit_failure_action : {"fallback", "error"}, default="fallback"
        ``"fallback"`` replaces a failed output with the linear fallback, which always
        minimizes squared residuals, also for another loss. ``"error"`` raises the failure.
    optimizer : callable or None, default=None
        Replacement of :func:`scipy.optimize.least_squares`, called once per output as
        ``optimizer(residual, initial, **least_squares_options)``. It returns a result with
        ``success``, a parameter vector ``x`` of the shape of ``initial``, and a failure
        ``message``. A vector of another shape, or a complex or nonnumeric vector, raises
        ``ValueError`` under either failure action. A custom optimizer gets no exact
        Jacobian. None uses SciPy.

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
    parameters : tuple of ndarray
        Fitted parameter vector of each output. A fallback output holds the
        ``1 + n_dimensions`` linear coefficients instead.
    used_fallback : tuple of bool
        True for each output that uses the linear fallback.
    fit_failures : tuple of str or None
        Failure message that caused the fallback of each output, or None.
    fit_failure_kinds : tuple of {"convergence", "numerical", None}
        Kind of each failure. ``"convergence"`` means that the optimizer reported no
        success or returned nonfinite parameters. ``"numerical"`` means an
        ``ArithmeticError``. None means no failure.

    Raises
    ------
    TypeError
        If ``model_function`` is not callable, or ``least_squares_options`` is not a
        mapping with string keys.
    ValueError
        If ``fit_failure_action`` or a checked option is invalid, an option name is
        unknown, or a custom ``model_function`` has no ``initial_parameters``.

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
        """Validate the formula and the options, and store a copy of the option mapping."""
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
        """Return the explicit or inferred parameter seed of one output.

        Parameters
        ----------
        y : ndarray of shape (n_samples,)
            Accepted responses of this output.
        index : int
            Zero-based output index.
        measure_count : int
            Number of outputs.
        linear_fit : ndarray of shape (1 + n_dimensions,) or None
            Intercept-plus-linear coefficients of this output. None for explicit seeds.
        design_spread : float or None
            Largest population standard deviation of a design column. None for explicit seeds.

        Returns
        -------
        ndarray of shape (n_parameters,)
            The seed. The caller checks that it is nonempty and finite.

        Raises
        ------
        ValueError
            If a custom formula has no seed, or a seed sequence does not hold one entry per
            output.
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
        """Fit one nonlinear least-squares model per output.

        A failed fit leaves the model unchanged.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs. Rows with a NaN or infinite value are discarded.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Responses of the training designs.

        Returns
        -------
        Self
            This model.

        Raises
        ------
        ValueError
            If the shapes or seeds are invalid, no row is finite, or the optimizer returns a
            parameter vector of another shape than the seed. A vector of another shape does
            not describe the model, so it raises under either failure action.
        ArithmeticError
            If a numerical failure occurs and ``fit_failure_action="error"``.
        RuntimeError
            If the optimizer does not converge or returns nonfinite parameters, and
            ``fit_failure_action="error"``.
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
                """Return a new copy of the exact Jacobian ``[1, x, x**2]``.

                Some SciPy versions scale the returned Jacobian in place for a robust loss, so
                each call gets its own copy.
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
                    """Return the residuals ``prediction - target`` of one output.

                    Raises
                    ------
                    ValueError
                        If ``model_function`` does not return one finite prediction per row.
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
        """Append observations and refit every output.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New designs with the fitted width.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New responses with the fitted width.

        Returns
        -------
        Self
            This model.

        Raises
        ------
        ValueError
            If the shapes disagree or no new row is finite. :meth:`fit` raises the other
            errors.
        """
        x, y = _appended_training_matrices(
            design_samples, measures, self.design_samples, self.measures
        )
        return self.fit(x, y)

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Predict each output with its fitted formula or its linear fallback.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs.

        Returns
        -------
        Prediction
            Means of shape ``(n_samples, n_measures)``, without uncertainty.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If the queries are not finite or have the wrong width, or ``model_function``
            returns invalid predictions.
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
