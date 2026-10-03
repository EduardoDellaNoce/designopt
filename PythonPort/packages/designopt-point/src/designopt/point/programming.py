"""Callback-to-coefficient adapters for linear and quadratic programs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np

from designopt.point.coefficients import (
    AffineCoefficients,
    CoefficientProbeOptions,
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
from designopt.point.methods.linear_program import LPBackendOptions, solve_linear_program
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
    options: LPBackendOptions | None = None,
    validate_model: bool = True,
    validation_tolerance: float = 1e-8,
    probe_options: CoefficientProbeOptions | None = None,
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
    options : LPBackendOptions | None
        HiGHS backend method, iteration cap, and validated backend controls.
    validate_model : bool
        Re-evaluate callbacks at independent points and reject non-affine behavior.
    validation_tolerance : float
        Relative and absolute tolerance for callback-versus-coefficient comparisons.

    probe_options : CoefficientProbeOptions | None
        Centered/scaled callback probes. Omitted, use the supplied design bounds;
        finite intervals and fixed coordinates stay within the declared domain.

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
    if not bool(bounds.contains(initial)[0]):
        raise ValueError("initial_design must lie inside the supplied bounds.")
    probes = CoefficientProbeOptions(bounds=bounds) if probe_options is None else probe_options
    if not isinstance(probes, CoefficientProbeOptions):
        raise TypeError("probe_options must be CoefficientProbeOptions or None.")
    if probes.bounds is None:
        probes = replace(probes, bounds=bounds)
    rows = {"objective": 0, "constraints": 0}
    batches = {"objective": 0, "constraints": 0}
    objective_function = _count_callback(objective_function, "objective", rows, batches)
    if constraint_function is not None:
        constraint_function = _count_callback(constraint_function, "constraints", rows, batches)
    objective_kwargs = {} if objective_options is None else dict(objective_options)
    constraint_kwargs = {} if constraint_options is None else dict(constraint_options)
    linear, constant = _extract_affine_callback(
        objective_function, bounds.dimension, objective_kwargs, probes
    )
    if linear.shape[0] != 1:
        raise ValueError("objective_function must return one scalar per sample.")
    inequality, inequality_constant, equality, equality_constant = _extract_constraints(
        constraint_function, bounds.dimension, constraint_kwargs, probes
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
            probes,
        )
    return _add_callback_counts(solve_linear_program(program, options=options), rows, batches)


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
    probe_options: CoefficientProbeOptions | None = None,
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

    probe_options : CoefficientProbeOptions | None
        Centered/scaled callback probes within the supplied design bounds.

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
    if not bool(bounds.contains(initial)[0]):
        raise ValueError("initial_design must lie inside the supplied bounds.")
    probes = CoefficientProbeOptions(bounds=bounds) if probe_options is None else probe_options
    if not isinstance(probes, CoefficientProbeOptions):
        raise TypeError("probe_options must be CoefficientProbeOptions or None.")
    if probes.bounds is None:
        probes = replace(probes, bounds=bounds)
    rows = {"objective": 0, "constraints": 0}
    batches = {"objective": 0, "constraints": 0}
    objective_function = _count_callback(objective_function, "objective", rows, batches)
    if constraint_function is not None:
        constraint_function = _count_callback(constraint_function, "constraints", rows, batches)
    objective_kwargs = {} if objective_options is None else dict(objective_options)
    constraint_kwargs = {} if constraint_options is None else dict(constraint_options)
    quadratic, linear, constant = _extract_quadratic_callback(
        objective_function, bounds.dimension, objective_kwargs, probes
    )
    if quadratic.shape[0] != 1:
        raise ValueError("objective_function must return one scalar per sample.")
    inequality, inequality_constant, equality, equality_constant = _extract_constraints(
        constraint_function, bounds.dimension, constraint_kwargs, probes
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
            probes,
        )
    return _add_callback_counts(
        solve_quadratic_program(program, initial, options=options), rows, batches
    )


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
    function: Callable[..., object],
    dimension: int,
    options: Mapping[str, object],
    probe_options: CoefficientProbeOptions,
) -> tuple[FloatArray, FloatArray]:
    """Extract affine coefficients from one callback, preserving empty input."""
    model = extract_affine_coefficients(
        lambda points: _callback_matrix(function, points, options),
        dimension,
        probe_options=probe_options,
    )
    assert isinstance(model, AffineCoefficients)
    return model.linear, model.constant


def _extract_quadratic_callback(
    function: Callable[..., object],
    dimension: int,
    options: Mapping[str, object],
    probe_options: CoefficientProbeOptions,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Extract quadratic coefficients from one callback, preserving empties."""
    model = extract_quadratic_coefficients(
        lambda points: _callback_matrix(function, points, options),
        dimension,
        probe_options=probe_options,
    )
    assert isinstance(model, QuadraticCoefficients)
    return model.quadratic, model.linear, model.constant


def _extract_constraints(
    function: Callable[..., object] | None,
    dimension: int,
    options: Mapping[str, object],
    probe_options: CoefficientProbeOptions,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Extract linear or quadratic coefficients for each constraint group."""
    if function is None:
        empty_matrix = np.empty((0, dimension), dtype=np.float64)
        empty_vector = np.empty(0, dtype=np.float64)
        return empty_matrix, empty_vector, empty_matrix.copy(), empty_vector.copy()

    widths: tuple[int, int] | None = None

    def combined(points: FloatArray, **kwargs: object) -> FloatArray:
        """Recover both affine channels from one batch without duplicate callback work."""
        nonlocal widths
        inequality, equality, _ = evaluate_optimization_constraint(function, points, **kwargs)
        observed_widths = inequality.shape[1], equality.shape[1]
        if widths is not None and widths != observed_widths:
            raise ValueError("constraint_function must keep inequality/equality output widths.")
        widths = observed_widths
        return np.hstack((inequality, equality))

    linear, constant = _extract_affine_callback(combined, dimension, options, probe_options)
    assert widths is not None
    inequality_width = widths[0]
    return (
        linear[:inequality_width],
        constant[:inequality_width],
        linear[inequality_width:],
        constant[inequality_width:],
    )


def _validate_callback_program(
    objective: Callable[..., object],
    constraints: Callable[..., object] | None,
    program: LinearProgram | QuadraticProgram,
    objective_options: Mapping[str, object],
    constraint_options: Mapping[str, object],
    tolerance: float,
    probe_options: CoefficientProbeOptions,
) -> None:
    """Compare coefficient-model and callback values at representative points."""
    tolerance = _as_real_scalar(tolerance, name="validation_tolerance")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("validation_tolerance must be finite and nonnegative.")
    dimension = program.bounds.dimension
    base = np.linspace(-0.73, 0.91, dimension)
    finite_interval = np.isfinite(program.bounds.lower) & np.isfinite(program.bounds.upper)
    center = program.bounds.clip(np.zeros(dimension))[0]
    center[finite_interval] = (
        0.5 * program.bounds.lower[finite_interval] + 0.5 * program.bounds.upper[finite_interval]
    )
    scale = np.ones(dimension)
    scale[finite_interval] = (
        0.5 * program.bounds.upper[finite_interval] - 0.5 * program.bounds.lower[finite_interval]
    )
    if probe_options.center is not None:
        center = np.asarray(probe_options.center)
    if probe_options.scale is not None:
        scale = np.asarray(probe_options.scale)
    normalized = np.vstack((base, -0.41 * base + 0.19, 0.57 * base - 0.23))
    points = program.bounds.clip(center + normalized * scale)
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


def _count_callback(
    callback: Callable[..., object],
    channel: str,
    rows: dict[str, int],
    batches: dict[str, int],
) -> Callable[..., object]:
    """Count actual callback rows/batches across recovery and independent validation."""

    def evaluate(points: FloatArray, **kwargs: object) -> object:
        """Invoke one model batch while retaining its actual work units."""
        rows[channel] += points.shape[0]
        batches[channel] += 1
        return callback(points, **kwargs)

    return evaluate


def _add_callback_counts[T: LinearProgrammingResult | QuadraticProgrammingResult](
    result: T,
    rows: dict[str, int],
    batches: dict[str, int],
) -> T:
    """Include recovery work without conflating coefficient arithmetic with model work."""
    return replace(
        result,
        counts=replace(
            result.counts,
            objective=result.counts.objective + rows["objective"],
            constraints=result.counts.constraints + rows["constraints"],
            objective_batches=(result.counts.objective_batches or 0) + batches["objective"],
            constraint_batches=(result.counts.constraint_batches or 0) + batches["constraints"],
        ),
    )
