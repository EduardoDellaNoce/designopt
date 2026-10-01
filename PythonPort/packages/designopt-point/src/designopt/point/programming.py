"""Callback-to-coefficient adapters for linear and quadratic programs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from designopt.point.coefficients import (
    AffineCoefficients,
    QuadraticCoefficients,
    extract_affine_coefficients,
    extract_quadratic_coefficients,
)
from designopt.point.evaluation import evaluate_optimization_constraint
from designopt.point.methods.active_set import (
    ActiveSetOptions,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)
from designopt.point.methods.linear_program import solve_linear_program
from designopt.point.methods.simplex import SimplexOptions
from designopt.point.problem import Bounds, FloatArray, _as_real_array, _as_real_scalar
from designopt.point.program_models import LinearProgram, QuadraticProgram
from designopt.point.results import (
    LinearProgrammingResult,
)


def optimization_linear_programming(
    objective_function: Callable[..., object],
    initial_design: object,
    lower_bound: object,
    upper_bound: object,
    constraint_function: Callable[..., object] | None = None,
    *,
    objective_options: Mapping[str, object] | None = None,
    constraint_options: Mapping[str, object] | None = None,
    options: SimplexOptions | None = None,
    validate_model: bool = True,
    validation_tolerance: float = 1e-8,
) -> LinearProgrammingResult:
    """Recover an affine callback problem and solve it with SciPy HiGHS.

    Parameters
    ----------
    objective_function : Callable[..., object]
        Sample-major scalar callback assumed affine in the design variables.
    initial_design : object
        Initial design point or sample-major starting population.
    lower_bound : object
        Per-variable lower bounds.
    upper_bound : object
        Per-variable upper bounds.
    constraint_function : Callable[..., object] | None
        Constraint callback returning inequality and equality values.
    objective_options : Mapping[str, object] | None
        Keyword arguments forwarded whenever the objective callback is probed.
    constraint_options : Mapping[str, object] | None
        Keyword arguments forwarded whenever the constraint callback is probed.
    options : SimplexOptions | None
        The max_iterations budget is forwarded to HiGHS. Pivot tolerance and
        tableau controls apply only to the separate native simplex API.
    validate_model : bool
        Re-evaluate callbacks at independent points and reject non-affine behavior.
    validation_tolerance : float
        Relative and absolute tolerance for callback-versus-coefficient comparisons.

    Returns
    -------
    LinearProgrammingResult
        HiGHS design/objective, slack values, translated termination status,
        and evaluation counts. Pivot history is empty; use simplex for tableaux.

    """

    initial = _as_real_array(initial_design, name="initial_design").reshape(-1)
    bounds = Bounds(
        _as_real_array(lower_bound, name="lower_bound"),
        _as_real_array(upper_bound, name="upper_bound"),
    )
    if initial.size != bounds.dimension:
        raise ValueError("initial_design and bounds have incompatible dimensions.")
    objective_kwargs = {} if objective_options is None else dict(objective_options)
    constraint_kwargs = {} if constraint_options is None else dict(constraint_options)
    linear, constant = _extract_affine_callback(
        objective_function, bounds.dimension, objective_kwargs
    )
    if linear.shape[0] != 1:
        raise ValueError("objective_function must return one scalar per sample.")
    inequality, inequality_constant, equality, equality_constant = _extract_constraints(
        constraint_function, bounds.dimension, constraint_kwargs
    )
    program = LinearProgram(
        linear=linear[0],
        constant=float(constant[0]),
        bounds=bounds,
        inequality_matrix=inequality,
        inequality_rhs=-inequality_constant,
        equality_matrix=equality,
        equality_rhs=-equality_constant,
    )
    if validate_model:
        _validate_callback_program(
            objective_function,
            constraint_function,
            program,
            objective_kwargs,
            constraint_kwargs,
            validation_tolerance,
        )
    return solve_linear_program(program, options=options)


def optimization_quadratic_programming(
    objective_function: Callable[..., object],
    initial_design: object,
    lower_bound: object,
    upper_bound: object,
    constraint_function: Callable[..., object] | None = None,
    *,
    objective_options: Mapping[str, object] | None = None,
    constraint_options: Mapping[str, object] | None = None,
    options: ActiveSetOptions | None = None,
    validate_model: bool = True,
    validation_tolerance: float = 1e-8,
) -> QuadraticProgrammingResult:
    """Recover a quadratic callback problem and solve it by active set.

    Parameters
    ----------
    objective_function : Callable[..., object]
        Sample-major scalar callback assumed quadratic in the design variables.
    initial_design : object
        Initial design point or sample-major starting population.
    lower_bound : object
        Per-variable lower bounds.
    upper_bound : object
        Per-variable upper bounds.
    constraint_function : Callable[..., object] | None
        Constraint callback returning inequality and equality values.
    objective_options : Mapping[str, object] | None
        Keyword arguments forwarded whenever the objective callback is probed.
    constraint_options : Mapping[str, object] | None
        Keyword arguments forwarded whenever the constraint callback is probed.
    options : ActiveSetOptions | None
        Active-set iteration budget, feasibility/Lagrange tolerances, and
        tableau retention/printing controls; :class:`ActiveSetOptions` defaults
        are used when omitted.
    validate_model : bool
        Re-evaluate callbacks at independent points and reject objective terms
        above degree two or non-affine constraints.
    validation_tolerance : float
        Relative and absolute tolerance for callback-versus-coefficient comparisons.

    Returns
    -------
    QuadraticProgrammingResult
        Optimal design/objective, inequality/equality multipliers, active-set
        mask, termination data, and tableau history when retained.

    """

    initial = _as_real_array(initial_design, name="initial_design").reshape(-1)
    bounds = Bounds(
        _as_real_array(lower_bound, name="lower_bound"),
        _as_real_array(upper_bound, name="upper_bound"),
    )
    if initial.size != bounds.dimension:
        raise ValueError("initial_design and bounds have incompatible dimensions.")
    objective_kwargs = {} if objective_options is None else dict(objective_options)
    constraint_kwargs = {} if constraint_options is None else dict(constraint_options)
    quadratic, linear, constant = _extract_quadratic_callback(
        objective_function, bounds.dimension, objective_kwargs
    )
    if quadratic.shape[0] != 1:
        raise ValueError("objective_function must return one scalar per sample.")
    inequality, inequality_constant, equality, equality_constant = _extract_constraints(
        constraint_function, bounds.dimension, constraint_kwargs
    )
    program = QuadraticProgram(
        quadratic=quadratic[0],
        linear=linear[0],
        constant=float(constant[0]),
        bounds=bounds,
        inequality_matrix=inequality,
        inequality_rhs=-inequality_constant,
        equality_matrix=equality,
        equality_rhs=-equality_constant,
    )
    if validate_model:
        _validate_callback_program(
            objective_function,
            constraint_function,
            program,
            objective_kwargs,
            constraint_kwargs,
            validation_tolerance,
        )
    return solve_quadratic_program(program, initial, options=options)


def _callback_matrix(
    function: Callable[..., object], points: FloatArray, options: Mapping[str, object]
) -> FloatArray:
    """Evaluate callbacks and stack their outputs as matrix columns."""
    values = _as_real_array(function(points, **dict(options)), name="objective_function")
    if values.ndim == 0:
        if points.shape[0] != 1:
            raise ValueError("callback returned one value for multiple samples.")
        values = values.reshape(1, 1)
    elif values.ndim == 1:
        values = (
            values.reshape(points.shape[0], 1)
            if values.size == points.shape[0]
            else values.reshape(1, -1)
        )
    if values.ndim != 2 or values.shape[0] != points.shape[0]:
        raise ValueError("callback must return one row per sample.")
    if not np.all(np.isfinite(values)):
        raise ValueError("callback returned non-finite values.")
    return values


def _extract_affine_callback(
    function: Callable[..., object], dimension: int, options: Mapping[str, object]
) -> tuple[FloatArray, FloatArray]:
    """Extract affine coefficients from one callback, preserving empty input."""
    model = extract_affine_coefficients(
        lambda points: _callback_matrix(function, points, options), dimension
    )
    assert isinstance(model, AffineCoefficients)
    return model.linear, model.constant


def _extract_quadratic_callback(
    function: Callable[..., object], dimension: int, options: Mapping[str, object]
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Extract quadratic coefficients from one callback, preserving empties."""
    model = extract_quadratic_coefficients(
        lambda points: _callback_matrix(function, points, options), dimension
    )
    assert isinstance(model, QuadraticCoefficients)
    return model.quadratic, model.linear, model.constant


def _extract_constraints(
    function: Callable[..., object] | None,
    dimension: int,
    options: Mapping[str, object],
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Extract linear or quadratic coefficients for each constraint group."""
    if function is None:
        empty_matrix = np.empty((0, dimension), dtype=np.float64)
        empty_vector = np.empty(0, dtype=np.float64)
        return empty_matrix, empty_vector, empty_matrix.copy(), empty_vector.copy()

    def inequality(points: FloatArray, **kwargs: object) -> FloatArray:
        """Evaluate the locally assembled inequality constraints.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.
        **kwargs : object
            Additional keyword arguments forwarded to the wrapped callback.

        Returns
        -------
        ndarray of shape (n_samples, n_inequalities)
            Inequality portion of the normalized callback output.

        """
        return evaluate_optimization_constraint(function, points, **kwargs)[0]

    def equality(points: FloatArray, **kwargs: object) -> FloatArray:
        """Evaluate the locally assembled equality constraints.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.
        **kwargs : object
            Additional keyword arguments forwarded to the wrapped callback.

        Returns
        -------
        ndarray of shape (n_samples, n_equalities)
            Equality portion of the normalized callback output.

        """
        return evaluate_optimization_constraint(function, points, **kwargs)[1]

    inequality_linear, inequality_constant = _extract_affine_callback(
        inequality, dimension, options
    )
    equality_linear, equality_constant = _extract_affine_callback(equality, dimension, options)
    return inequality_linear, inequality_constant, equality_linear, equality_constant


def _validate_callback_program(
    objective: Callable[..., object],
    constraints: Callable[..., object] | None,
    program: LinearProgram | QuadraticProgram,
    objective_options: Mapping[str, object],
    constraint_options: Mapping[str, object],
    tolerance: float,
) -> None:
    """Compare coefficient-model and callback values at representative points."""
    tolerance = _as_real_scalar(tolerance, name="validation_tolerance")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("validation_tolerance must be finite and nonnegative.")
    dimension = program.bounds.dimension
    base = np.linspace(-0.73, 0.91, dimension)
    points = np.vstack((base, -0.41 * base + 0.19, 1.37 * base - 0.23))
    actual = _callback_matrix(objective, points, objective_options)[:, 0]
    predicted = points @ program.linear + program.constant
    if isinstance(program, QuadraticProgram):
        predicted += np.einsum("ni,ij,nj->n", points, program.quadratic, points)
    if not np.allclose(actual, predicted, rtol=tolerance, atol=tolerance):
        raise ValueError("objective_function is not of the requested polynomial degree.")
    if constraints is None:
        return
    inequality, equality, _ = evaluate_optimization_constraint(
        constraints, points, **dict(constraint_options)
    )
    expected_inequality = points @ np.asarray(program.inequality_matrix).T - np.asarray(
        program.inequality_rhs
    )
    expected_equality = points @ np.asarray(program.equality_matrix).T - np.asarray(
        program.equality_rhs
    )
    if not np.allclose(inequality, expected_inequality, rtol=tolerance, atol=tolerance):
        raise ValueError("inequality constraints are not affine.")
    if not np.allclose(equality, expected_equality, rtol=tolerance, atol=tolerance):
        raise ValueError("equality constraints are not affine.")
