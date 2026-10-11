"""Recover callback coefficients and solve the resulting linear or quadratic program.

Keep probe and independent validation callback counts separate from coefficient arithmetic.
The coefficient representation lets program solvers operate without repeatedly calling the original
model.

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
    _evaluate_outputs,
    _objective_model_matches,
    _program_probe_preflight,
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
    """Recover an affine (linear terms plus a constant) callback problem and solve it with SciPy
    HiGHS.

    Return a SciPy HiGHS solve result with callback recovery and validation counts included.
    Probe the callback within its design domain, convert residual constants to right-hand sides, and
    solve the coefficient model.
    Independent finite samples check the affine assumption but cannot prove it globally.
    The returned problem evaluates the recovered coefficient model, not the original callback.
    Its objective and residuals therefore describe that model; callback counts include recovery and
    validation.

    Parameters
    ----------
    objective_function : Callable[..., object]
        Scalar callback with one sample per row, assumed affine in the design variables.
        Affine means linear terms plus a constant.
    initial_design : object
        One design point used only to validate design width and membership in the supplied bounds.
        This point does not seed HiGHS or select coefficient recovery points.
    lower_bound : object
        Per-variable lower bounds.
    upper_bound : object
        Per-variable upper bounds.
    constraint_function : Callable[..., object] | None
        Constraint callback returning inequality and equality values.
    objective_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded whenever the objective callback is probed.
    constraint_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded whenever the constraint callback is probed.
    options : LPBackendOptions | None
        HiGHS solver method, iteration cap, and validated solver controls.
    validate_model : bool
        Re-evaluate callbacks at independent points and reject non-affine behavior.
    validation_tolerance : float
        Relative and absolute tolerance for callback-versus-coefficient comparisons.

    probe_options : CoefficientProbeOptions | None
        Control coefficient recovery points independently of initial_design.
        Centered/scaled callback probes. Omitted, use the supplied design bounds;
        finite intervals and fixed coordinates stay within the declared domain.
        Batch size covers recovery and validation. The evaluation limit covers
        all objective and constraint callback rows before the solve begins.

    Returns
    -------
    LinearProgrammingResult
        HiGHS design/objective, slack values, translated termination status,
        and evaluation counts. Pivot history is empty; use simplex for tableaux.

    Notes
    -----
    HiGHS solves the recovered coefficient model independently of initial_design.
    CoefficientProbeOptions and the design bounds determine the callback probes.
    The supplied point must satisfy the bounds but does not control the linear-program search.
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
    _program_probe_preflight(
        bounds.dimension,
        False,
        int(constraint_function is not None),
        3 if validate_model else 0,
        probes,
    )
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

    Return an active-set quadratic program result with callback recovery and validation counts
    included.
    Recover the quadratic objective and affine (linear terms plus a constant) constraints within
    bounds before solving the convex
    coefficient model.
    Independent sample checks support the model assumption without proving polynomial degree.
    The returned problem evaluates the validated symmetric coefficient model, not the original
    callback.
    The solver uses that effective model; callback counts include recovery and validation.

    Parameters
    ----------
    objective_function : Callable[..., object]
        Scalar callback with one sample per row, assumed quadratic in the design variables.
    initial_design : object
        One initial design point matching the bound dimension and lying within the supplied bounds.
        Pass this point to the active-set solver.
        If its constraints are infeasible, that solver repairs the starting point when possible.
        CoefficientProbeOptions controls recovery points independently of this starting point.
    lower_bound : object
        Per-variable lower bounds.
    upper_bound : object
        Per-variable upper bounds.
    constraint_function : Callable[..., object] | None
        Constraint callback returning inequality and equality values.
    objective_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded whenever the objective callback is probed.
    constraint_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded whenever the constraint callback is probed.
    options : ActiveSetOptions | None
        Active-set iteration budget, feasibility/Lagrange tolerances, and
        tableau retention/printing controls; :class:`ActiveSetOptions` defaults
        are used when omitted.
    validate_model : bool
        Re-evaluate callbacks at independent points and reject a quadratic objective or affine
        constraints inconsistent with sampled callback values.
    validation_tolerance : float
        Relative and absolute tolerance for callback-versus-coefficient comparisons.

    probe_options : CoefficientProbeOptions | None
        Centered/scaled callback probes within the supplied design bounds.
        Batch size covers recovery and validation. The evaluation limit covers
        all objective and constraint callback rows before the solve begins.

    Returns
    -------
    QuadraticProgrammingResult
        Selected design and coefficient-model objective, inequality/equality multipliers,
        active-set mask, termination evidence, and tableau history when retained.
        Optimality requires the corresponding successful termination evidence.
        Iteration-limit, infeasible, and unbounded outcomes do not certify an optimum.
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
    _program_probe_preflight(
        bounds.dimension,
        True,
        int(constraint_function is not None),
        3 if validate_model else 0,
        probes,
    )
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
    """Evaluate callbacks and stack their outputs as matrix columns.

    Forward callback keyword options and normalize outputs to a finite real matrix with one row per
    sample.
    A scalar output is valid only for one requested sample.
    """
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
    """Extract affine coefficients from one callback, retaining zero-column output groups.

    Return the linear rows and constants recovered through the shared affine probe routine.
    The callback matrix adapter ensures each probe keeps the requested sample-row layout.
    """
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
    """Extract quadratic coefficients from one callback, retaining zero-column output groups.

    Return quadratic, linear, and constant arrays recovered through the shared quadratic probe
    routine.
    The callback matrix adapter normalizes output layout before extracting coefficients.
    """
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
    """Extract affine coefficients for inequality and equality callback residuals.

    Return affine (linear terms plus a constant) coefficients for both nonlinear callback
    residual groups, or empty arrays when
    absent.
    Combine both groups during each probe, then split them using their validated widths.
    This avoids duplicate callback work for inequality and equality recovery.
    """
    if function is None:
        empty_matrix = np.empty((0, dimension), dtype=np.float64)
        empty_vector = np.empty(0, dtype=np.float64)
        return empty_matrix, empty_vector, empty_matrix.copy(), empty_vector.copy()

    widths: tuple[int, int] | None = None

    def combined(points: FloatArray, **kwargs: object) -> FloatArray:
        """Recover both affine (linear terms plus a constant) channels from one batch without
        duplicate callback work.

        Evaluate both residual groups once and concatenate their columns.
        Require stable inequality and equality widths so the recovered rows can be split
        consistently.
        """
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
    """Compare coefficient-model and callback values at representative points.

    Compare callback outputs with coefficient objective and residual predictions at bounded
    representative points.
    Evaluate each callback in bounded batches. Check objective changes separately from its constant.
    Use supplied relative and absolute tolerances; finite comparisons cannot establish a global
    polynomial identity.
    """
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
    values = _evaluate_outputs(
        lambda batch: _callback_matrix(objective, batch, objective_options),
        points,
        None,
        probe_options,
    )[0]
    if values.shape[1] != 1:
        raise ValueError("objective_function must return one scalar per sample.")
    hessian = 2.0 * program.quadratic if isinstance(program, QuadraticProgram) else None
    if not _objective_model_matches(
        points, values[:, 0], program.linear, program.constant, hessian, tolerance
    ):
        raise ValueError("objective_function is not of the requested polynomial degree.")
    if constraints is None:
        return
    inequality, equality = _evaluate_outputs(
        lambda batch: evaluate_optimization_constraint(
            constraints, batch, **dict(constraint_options)
        )[:2],
        points,
        None,
        probe_options,
    )
    expected_inequality = points @ np.asarray(program.inequality_matrix).T - np.asarray(
        program.inequality_rhs
    )
    expected_equality = points @ np.asarray(program.equality_matrix).T - np.asarray(
        program.equality_rhs
    )
    if inequality.shape != expected_inequality.shape or not np.allclose(
        inequality, expected_inequality, rtol=tolerance, atol=tolerance
    ):
        raise ValueError("inequality constraints are not affine.")
    if equality.shape != expected_equality.shape or not np.allclose(
        equality, expected_equality, rtol=tolerance, atol=tolerance
    ):
        raise ValueError("equality constraints are not affine.")


def _count_callback(
    callback: Callable[..., object],
    channel: str,
    rows: dict[str, int],
    batches: dict[str, int],
) -> Callable[..., object]:
    """Count actual callback rows/batches across recovery and independent validation.

    Return a callback that records actual design rows and batches before evaluation.
    Count recovery and validation work at the user callback interface, excluding coefficient
    arithmetic.
    """

    def evaluate(points: FloatArray, **kwargs: object) -> object:
        """Invoke one model batch while retaining its actual work units.

        Increase row and batch counts, then forward one callback batch and its keyword options.
        Counts describe requested model work even when the callback raises an error.
        """
        rows[channel] += points.shape[0]
        batches[channel] += 1
        return callback(points, **kwargs)

    return evaluate


def _add_callback_counts[T: LinearProgrammingResult | QuadraticProgrammingResult](
    result: T,
    rows: dict[str, int],
    batches: dict[str, int],
) -> T:
    """Include recovery work without conflating coefficient arithmetic with model work.

    Add recovery and validation counts to the existing solver result counts.
    Keep coefficient arithmetic excluded because it does not invoke the user model.
    """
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
