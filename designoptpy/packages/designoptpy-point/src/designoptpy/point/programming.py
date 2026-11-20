# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Recover callback coefficients and solve the resulting linear or quadratic program.

The module keeps probe and independent validation callback counts separate from coefficient
arithmetic.
The coefficient representation lets program solvers operate without repeatedly calling the original
model. After the solve, one constraint callback row qualifies the returned design, so a candidate
that the true callbacks reject cannot report success.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np

from designoptpy.core.arrays import FloatArray, as_float_array, as_output_group
from designoptpy.point.coefficients import (
    _VALIDATION_ROWS,
    AffineCoefficients,
    CoefficientProbeOptions,
    QuadraticCoefficients,
    _evaluate_outputs,
    _model_values_match,
    _require_row_budget,
    _validation_designs,
    extract_affine_coefficients,
    extract_quadratic_coefficients,
)
from designoptpy.point.evaluation import evaluate_optimization_constraint
from designoptpy.point.methods.active_set import (
    ActiveSetOptions,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.problem import Bounds, _as_real_scalar
from designoptpy.point.program_models import LinearProgram, QuadraticProgram
from designoptpy.point.results import (
    LinearProgrammingResult,
    OptimizationStatus,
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
    probe_options: CoefficientProbeOptions | None = None,
) -> LinearProgrammingResult:
    """Recover an affine callback model and solve it with the Python dense two-phase simplex.

    The function returns a :func:`~designoptpy.point.simplex` result with callback recovery and
    validation counts included. It probes the callback within its design domain, converts
    residual constants to right-hand sides, and solves the coefficient model. Independent finite
    samples check the affine (linear terms plus a constant) assumption but cannot prove it globally.
    The returned problem evaluates the recovered coefficient model, not the original callback. Its
    objective and residuals therefore describe that model; callback counts include recovery and
    validation.

    The simplex retains the pivots that ``retain_tableau`` and ``history_limit`` keep, reports
    separate Phase I and Phase II statuses, and takes its status from its own primal feasibility
    and dual-certificate checks.
    These relative checks keep a small objective slope material: a solver with an absolute
    reduced-cost tolerance can report a suboptimal vertex as optimal at a small objective scale.
    Free coordinates (lower bound -inf) are split into two nonnegative parts. Dense tableaus grow
    with rows times columns, so this route is slower than HiGHS for large programs. Solve a large
    coefficient model with :func:`~designoptpy.point.solve_linear_program`, the HiGHS adapter.

    The wrapper runs four steps:

    1. It recovers the affine objective and constraint coefficients inside the probe domain.
    2. If ``validate_model`` is true, it compares the model with the callbacks at four
       validation designs.
    3. It solves the coefficient model with the dense simplex.
    4. It evaluates the constraint callback once at the returned design and qualifies it.

    Step 4 accepts an inequality residual r when ``r <= tolerance * (1 + |b| + |A| @ |x|)``, and
    an equality residual when ``|r|`` is at most that allowance. Here ``A @ x - b`` is the
    recovered affine model of r, and tolerance is ``SimplexOptions.tolerance``. The allowance
    grows with the summed terms, because their rounding grows with them, so a design that the
    simplex accepts is not rejected for rounding alone.

    Agreement at four validation designs is evidence, not proof, of the affine model, and
    ``validate_model=False`` skips it. Step 4 therefore keeps the result truthful when the true
    callback rejects the design: ``feasible=False``, ``success=False``, and an OPTIMAL status
    becomes INFEASIBLE. Other statuses stay. This INFEASIBLE does not certify that the callback
    problem is infeasible. A passing check keeps the simplex ``feasible`` value. Step 4 costs one
    constraint row, counted in ``counts.constraints``.

    Parameters
    ----------
    objective_function : Callable[..., object]
        Scalar callback with one sample per row, assumed affine in the design variables.
        Affine means linear terms plus a constant.
    initial_design : object
        One design point used only to validate design width and membership in the supplied bounds.
        This point does not seed the simplex or select coefficient recovery points.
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
    options : SimplexOptions | None
        Simplex pivot budget, relative tolerance, pivot rule, and pivot-record retention. If
        omitted, the function uses ``SimplexOptions()``: 100 total pivots, tolerance 1e-10, the
        Dantzig rule, and every pivot record with its tableau.
    validate_model : bool
        Re-evaluate callbacks at independent points and reject non-affine behavior.
    validation_tolerance : float
        Positive finite relative and absolute tolerance for callback-versus-coefficient
        comparisons, default 1e-8. It is checked before any callback runs, even when
        ``validate_model`` is False. A zero tolerance is not accepted: it would demand bit-exact
        agreement and reject an affine callback for the rounding of its recovered coefficients.

    probe_options : CoefficientProbeOptions | None
        Centered and scaled callback probes. They control coefficient recovery points
        independently of initial_design. If omitted, the function uses the supplied design
        bounds; finite intervals and fixed coordinates stay within the declared domain.
        Batch size covers recovery and validation. Its ``max_evaluations`` caps each recovery
        and validation operation; the final constraint check row is not capped, and any cap
        that admits a recovery admits it.

    Returns
    -------
    LinearProgrammingResult
        Simplex design/objective, slack values, Phase I and Phase II statuses, termination
        status, evaluation counts, and the pivots that ``retain_tableau`` and ``history_limit``
        keep, as ``SimplexIteration`` records. ``feasible`` is False when the step-4 callback
        check fails, else the simplex value (None when Phase I stopped first). The simplex
        evidence (multipliers, dual bound, dual certificate, ray, infeasibility certificate,
        and candidates) describes the recovered coefficient model, with the presence rules of
        :func:`~designoptpy.point.simplex`. A step-4 INFEASIBLE keeps the dual evidence of the
        solved model and carries no ``infeasibility_certificate``, because the callback check,
        not a simplex proof, decided it.

    Raises
    ------
    TypeError
        ``options`` is not SimplexOptions or ``probe_options`` is not CoefficientProbeOptions.
    ValueError
        The design, bounds, callback outputs, or ``validation_tolerance`` are invalid, or
        validation rejects the model. A recovery needs more probe rows than
        ``max_evaluations``, or ``validate_model`` is true and ``max_evaluations`` is below the
        four validation rows. These two checks raise before any callback runs.

    Notes
    -----
    The simplex solves the recovered coefficient model independently of initial_design.
    CoefficientProbeOptions and the design bounds determine the callback probes.
    The supplied point must satisfy the bounds but does not control the linear-program search.
    The pivot budget counts pivots of both simplex phases, not HiGHS iterations.
    """

    initial = as_float_array(initial_design, name="initial_design").reshape(-1)
    bounds = Bounds(
        as_float_array(lower_bound, name="lower_bound"),
        as_float_array(upper_bound, name="upper_bound"),
    )
    if initial.size != bounds.dimension:
        raise ValueError("initial_design and bounds have incompatible dimensions.")
    if not bool(bounds.contains(initial)[0]):
        raise ValueError("initial_design must lie inside the supplied bounds.")
    if options is not None and not isinstance(options, SimplexOptions):
        raise TypeError("options must be SimplexOptions or None.")
    simplex_options = SimplexOptions() if options is None else options
    # Check the option before any callback work.
    validation_tolerance = _as_real_scalar(validation_tolerance, name="validation_tolerance")
    if validation_tolerance <= 0.0 or not np.isfinite(validation_tolerance):
        raise ValueError("validation_tolerance must be finite and positive.")
    probes = CoefficientProbeOptions(bounds=bounds) if probe_options is None else probe_options
    if not isinstance(probes, CoefficientProbeOptions):
        raise TypeError("probe_options must be CoefficientProbeOptions or None.")
    if probes.bounds is None:
        probes = replace(probes, bounds=bounds)
    if validate_model:
        # Check the validation rows before any callback. The objective recovery comes first and
        # needs at least as many rows as the constraint recovery, so it applies the cap next.
        _require_row_budget(_VALIDATION_ROWS, probes, "validation")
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
    result = simplex(
        program.linear,
        program.constant,
        program.inequality_matrix,
        program.inequality_rhs,
        program.equality_matrix,
        program.equality_rhs,
        program.bounds.lower,
        program.bounds.upper,
        options=simplex_options,
    )
    # 4. Qualify the candidate with the true constraint callback.
    result = _qualify_callback_candidate(
        result, constraint_function, program, constraint_kwargs, simplex_options.tolerance
    )
    return _add_callback_counts(result, rows, batches)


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

    The function returns an active-set quadratic program result with callback recovery and
    validation counts included. It recovers the quadratic objective and affine (linear terms
    plus a constant) constraints within bounds before solving the convex coefficient model.
    Independent sample checks support the model assumption without proving polynomial degree. The
    returned problem evaluates the validated symmetric coefficient model, not the original callback.
    The solver uses that effective model; callback counts include recovery, validation, and the
    final candidate check.

    The wrapper runs the four steps of :func:`optimization_linear_programming`, with the
    active-set solver in step 3. Step 4 evaluates the constraint callback once at the returned
    design. It accepts an inequality residual r when
    ``r <= tolerance * (1 + |b| + |A| @ |x|)`` and an equality residual when ``|r|`` is at most
    that allowance. Here tolerance is ``ActiveSetOptions.tolerance`` and ``A @ x - b`` is the
    recovered affine model of r. The scaled allowance does not reject a design that the
    active-set solver accepts for rounding alone.

    Model validation at four designs is evidence, not proof, and ``validate_model=False`` skips
    it. Step 4 still checks the design: a violated callback sets ``feasible=False`` and
    ``success=False``, and an OPTIMAL status becomes INFEASIBLE. Other statuses stay. This
    INFEASIBLE does not certify that the callback problem is infeasible. A passing check keeps
    the solver ``feasible`` value. Step 4 costs one constraint row.

    Parameters
    ----------
    objective_function : Callable[..., object]
        Scalar callback with one sample per row, assumed quadratic in the design variables.
    initial_design : object
        One initial design point matching the bound dimension and lying within the supplied bounds.
        The function passes this point to the active-set solver.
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
        Active-set iteration budget, start-repair pivot budget (``feasibility_max_iterations``),
        feasibility/Lagrange tolerances, and tableau retention/printing controls;
        :class:`ActiveSetOptions` defaults are used when omitted.
    validate_model : bool
        Re-evaluate callbacks at independent points and reject a quadratic objective or affine
        constraints inconsistent with sampled callback values.
    validation_tolerance : float
        Positive finite relative and absolute tolerance for callback-versus-coefficient
        comparisons, default 1e-8. It is checked before any callback runs, also when
        ``validate_model`` is False.

    probe_options : CoefficientProbeOptions | None
        Centered/scaled callback probes within the supplied design bounds.
        Batch size covers recovery and validation. Its ``max_evaluations`` caps each recovery
        and validation operation; the final constraint check row is not capped, and any cap
        that admits a recovery admits it.

    Returns
    -------
    QuadraticProgrammingResult
        Selected design and coefficient-model objective, inequality/equality multipliers,
        active-set mask, termination evidence, and tableau history when retained.
        Optimality requires the corresponding successful termination evidence.
        Iteration-limit, infeasible, and unbounded outcomes do not certify an optimum.
        A failed start repair returns the clipped start with its repair status and
        ``preparation_iterations``; see :func:`~designoptpy.point.solve_quadratic_program`.
        ``feasible`` is False when the step-4 callback check fails, else the solver value.
        ``optimality_certificate`` describes the recovered coefficient model, with the
        presence rule of :func:`~designoptpy.point.solve_quadratic_program`. A step-4
        INFEASIBLE keeps the certificate of the solved model, because the callback check, not
        the certificate, decided that status.

    Raises
    ------
    TypeError
        ``probe_options`` is not CoefficientProbeOptions.
    ValueError
        The design, bounds, callback outputs, or ``validation_tolerance`` are invalid, or
        validation rejects the model. A recovery needs more probe rows than
        ``max_evaluations``, or ``validate_model`` is true and ``max_evaluations`` is below the
        four validation rows. These two checks raise before any callback runs.
    """

    initial = as_float_array(initial_design, name="initial_design").reshape(-1)
    bounds = Bounds(
        as_float_array(lower_bound, name="lower_bound"),
        as_float_array(upper_bound, name="upper_bound"),
    )
    if initial.size != bounds.dimension:
        raise ValueError("initial_design and bounds have incompatible dimensions.")
    if not bool(bounds.contains(initial)[0]):
        raise ValueError("initial_design must lie inside the supplied bounds.")
    active_set_options = ActiveSetOptions() if options is None else options
    # Check the option before any callback work.
    validation_tolerance = _as_real_scalar(validation_tolerance, name="validation_tolerance")
    if validation_tolerance <= 0.0 or not np.isfinite(validation_tolerance):
        raise ValueError("validation_tolerance must be finite and positive.")
    probes = CoefficientProbeOptions(bounds=bounds) if probe_options is None else probe_options
    if not isinstance(probes, CoefficientProbeOptions):
        raise TypeError("probe_options must be CoefficientProbeOptions or None.")
    if probes.bounds is None:
        probes = replace(probes, bounds=bounds)
    if validate_model:
        # Check the validation rows before any callback. The objective recovery comes first and
        # needs at least as many rows as the constraint recovery, so it applies the cap next.
        _require_row_budget(_VALIDATION_ROWS, probes, "validation")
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
    result = solve_quadratic_program(program, initial, options=active_set_options)
    # 4. Qualify the candidate with the true constraint callback.
    result = _qualify_callback_candidate(
        result, constraint_function, program, constraint_kwargs, active_set_options.tolerance
    )
    return _add_callback_counts(result, rows, batches)


def _callback_matrix(
    function: Callable[..., object], points: FloatArray, options: Mapping[str, object]
) -> FloatArray:
    """Evaluate callbacks and stack their outputs as matrix columns.

    The function forwards callback keyword options and normalizes outputs to a finite real matrix
    with one row per sample. The output-group shape rule of
    :func:`designoptpy.core.arrays.as_output_group` applies: for example, a scalar output is valid
    only for one requested sample.

    Parameters
    ----------
    function : Callable[..., object]
        Callback ``function(points, **options)``.
    points : FloatArray
        Design rows, shape (n_samples, n_variables).
    options : Mapping[str, object]
        Keyword options forwarded to the callback.

    Returns
    -------
    FloatArray
        Finite real outputs, shape (n_samples, n_columns).

    Raises
    ------
    ValueError
        The output is not finite or cannot align with the requested rows.
    """
    return as_output_group(
        function(points, **dict(options)), points.shape[0], name="objective_function", finite=True
    )


def _extract_affine_callback(
    function: Callable[..., object],
    dimension: int,
    options: Mapping[str, object],
    probe_options: CoefficientProbeOptions,
) -> tuple[FloatArray, FloatArray]:
    """Extract affine coefficients from one callback, retaining zero-column output groups.

    The function returns the linear rows and constants recovered through the shared affine probe
    routine.
    The callback matrix adapter ensures each probe keeps the requested sample-row layout.

    Parameters
    ----------
    function : Callable[..., object]
        Callback assumed affine in the design coordinates.
    dimension : int
        Number of design variables.
    options : Mapping[str, object]
        Keyword options forwarded to the callback.
    probe_options : CoefficientProbeOptions
        Probe geometry and batch controls.

    Returns
    -------
    linear : FloatArray
        Coefficient rows, shape (n_outputs, dimension).
    constant : FloatArray
        Constants, shape (n_outputs,). An output is ``linear @ x + constant``.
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

    The function returns quadratic, linear, and constant arrays recovered through the shared
    quadratic probe routine. The callback matrix adapter normalizes output layout before extracting
    coefficients.

    Parameters
    ----------
    function : Callable[..., object]
        Callback assumed quadratic in the design coordinates.
    dimension : int
        Number of design variables.
    options : Mapping[str, object]
        Keyword options forwarded to the callback.
    probe_options : CoefficientProbeOptions
        Probe geometry and batch controls.

    Returns
    -------
    quadratic : FloatArray
        Symmetric matrices, shape (n_outputs, dimension, dimension), without the one-half factor.
    linear : FloatArray
        Coefficient rows, shape (n_outputs, dimension).
    constant : FloatArray
        Constants, shape (n_outputs,). An output is ``x @ Q @ x + linear @ x + constant``.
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

    The function returns affine (linear terms plus a constant) coefficients for both nonlinear
    callback residual groups, or empty arrays when absent. It combines both groups during each
    probe, then splits them using their validated widths. This avoids duplicate callback work for
    inequality and equality recovery.

    Parameters
    ----------
    function : Callable[..., object] | None
        Constraint callback that returns inequality and equality residuals, or None.
    dimension : int
        Number of design variables.
    options : Mapping[str, object]
        Keyword options forwarded to the callback.
    probe_options : CoefficientProbeOptions
        Probe geometry and batch controls.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        Inequality rows, inequality constants, equality rows, and equality constants. Rows have
        shape (n_constraints, dimension); a residual is ``rows @ x + constants``.
    """
    if function is None:
        empty_matrix = np.empty((0, dimension), dtype=np.float64)
        empty_vector = np.empty(0, dtype=np.float64)
        return empty_matrix, empty_vector, empty_matrix.copy(), empty_vector.copy()

    widths: tuple[int, int] | None = None

    def combined(points: FloatArray, **kwargs: object) -> FloatArray:
        """Return both residual groups of one probe batch from one callback call.

        The function evaluates both residual groups once and concatenates their columns, so
        affine (linear terms plus a constant) recovery of both groups needs no duplicate
        callback work. It requires stable inequality and equality widths so the recovered rows
        can be split consistently.

        Parameters
        ----------
        points : FloatArray
            Probe design rows, shape (n_samples, n_variables).
        **kwargs : object
            Keyword options forwarded to the constraint callback.

        Returns
        -------
        FloatArray
            Inequality columns followed by equality columns, n_samples rows.

        Raises
        ------
        ValueError
            The inequality or equality width differs from an earlier probe batch.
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

    The function compares callback outputs with coefficient objective and residual predictions at
    bounded representative points. It evaluates each callback in bounded batches. For the
    objective and for every constraint column, it checks the values and also the changes from
    the first design, so a large constant cannot hide a wrong design dependence. It uses supplied
    relative and absolute tolerances; finite comparisons cannot establish a global polynomial
    identity.

    The four validation designs come from
    :func:`designoptpy.point.coefficients._validation_designs`, the rule that
    :func:`~designoptpy.point.coefficients.extract_program_coefficients` also uses: the probe
    center and three fixed off-center patterns, scaled by the probe half-steps and clipped to the
    bounds.

    Parameters
    ----------
    objective : Callable[..., object]
        Scalar objective callback.
    constraints : Callable[..., object] | None
        Constraint callback, or None.
    program : LinearProgram | QuadraticProgram
        Recovered coefficient program.
    objective_options, constraint_options : Mapping[str, object]
        Keyword options forwarded to the callbacks.
    tolerance : float
        Positive finite relative and absolute comparison tolerance; the public wrappers
        validate it before any callback runs.
    probe_options : CoefficientProbeOptions
        Probe geometry and batch controls.

    Returns
    -------
    None
        The function returns normally when the sampled callback values agree with the
        coefficient model. It raises ValueError on disagreement.

    Raises
    ------
    ValueError
        The objective has more than one output, or the objective or a constraint group
        disagrees with the program beyond ``tolerance``.
    """
    points = _validation_designs(program.bounds.dimension, probe_options)
    values = _evaluate_outputs(
        lambda batch: _callback_matrix(objective, batch, objective_options),
        points,
        None,
        probe_options,
    )[0]
    if values.shape[1] != 1:
        raise ValueError("objective_function must return one scalar per sample.")
    hessian = 2.0 * program.quadratic if isinstance(program, QuadraticProgram) else None
    if not _model_values_match(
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
    for actual, matrix, rhs, name in (
        (inequality, program.inequality_matrix, program.inequality_rhs, "inequality"),
        (equality, program.equality_matrix, program.equality_rhs, "equality"),
    ):
        rows = np.asarray(matrix)
        bound = np.asarray(rhs)
        # A residual is rows @ x - bound, so its constant term is -bound.
        if actual.shape != (points.shape[0], rows.shape[0]) or not all(
            _model_values_match(
                points, actual[:, column], rows[column], -float(bound[column]), None, tolerance
            )
            for column in range(rows.shape[0])
        ):
            raise ValueError(f"{name} constraints are not affine.")


def _qualify_callback_candidate[T: LinearProgrammingResult | QuadraticProgrammingResult](
    result: T,
    constraints: Callable[..., object] | None,
    program: LinearProgram | QuadraticProgram,
    constraint_options: Mapping[str, object],
    tolerance: float,
) -> T:
    """Evaluate the constraint callback once at the solver design and reject a violation.

    This is step 4 of the callback wrappers. Without a constraint callback, the function returns
    the result unchanged. Otherwise it evaluates the callback at ``result.point`` through the
    counting wrapper, so the row joins the constraint counts. A violation sets ``feasible=False``
    and ``success=False``. An OPTIMAL status (and solver status) becomes INFEASIBLE with a
    message that names the violation. Other statuses stay, because they already claim no optimum. A
    pass keeps the solver ``feasible`` value, because the callback check cannot certify the bounds
    or a feasibility that the solver left unavailable.

    An inequality residual r passes when ``r <= tolerance * (1 + |b| + |A| @ |x|)``, and an
    equality residual when ``|r|`` is at most that allowance. ``A @ x - b`` is the recovered
    affine model of r. This is the scaled residual rule of the coefficient solvers. Rounding error
    grows with the magnitude of the summed terms, so a design that the solver accepts is not
    rejected for rounding alone. An absolute allowance would fail: for ``37 * x - 1e6 <= 0`` the
    vertex residual is about 1e-10 from rounding, above the default tolerance 1e-10. A NaN residual
    fails the comparison and therefore counts as a violation.

    Parameters
    ----------
    result : LinearProgrammingResult | QuadraticProgrammingResult
        Coefficient-solver result with a finite design ``point``.
    constraints : Callable[..., object] | None
        Counted constraint callback, or None.
    program : LinearProgram | QuadraticProgram
        Recovered coefficient program; its rows give the residual allowances.
    constraint_options : Mapping[str, object]
        Keyword options forwarded to the constraint callback.
    tolerance : float
        Positive solver tolerance (``SimplexOptions.tolerance`` or
        ``ActiveSetOptions.tolerance``).

    Returns
    -------
    LinearProgrammingResult | QuadraticProgrammingResult
        The unchanged result when the callback accepts the design, else a qualified copy.

    Raises
    ------
    ValueError
        The callback changes its inequality or equality output width.
    """
    if constraints is None:
        return result
    point = result.point
    inequality, equality, _ = evaluate_optimization_constraint(
        constraints, point[None, :], **dict(constraint_options)
    )
    inequality_matrix = np.asarray(program.inequality_matrix)
    inequality_rhs = np.asarray(program.inequality_rhs)
    equality_matrix = np.asarray(program.equality_matrix)
    equality_rhs = np.asarray(program.equality_rhs)
    if inequality.shape[1] != inequality_rhs.size or equality.shape[1] != equality_rhs.size:
        raise ValueError("constraint_function must keep inequality/equality output widths.")
    inequality_allowance = tolerance * (
        1.0 + np.abs(inequality_rhs) + np.abs(inequality_matrix) @ np.abs(point)
    )
    equality_allowance = tolerance * (
        1.0 + np.abs(equality_rhs) + np.abs(equality_matrix) @ np.abs(point)
    )
    if np.all(inequality[0] <= inequality_allowance) and np.all(
        np.abs(equality[0]) <= equality_allowance
    ):
        return result
    rejects_optimum = result.status is OptimizationStatus.OPTIMAL
    return replace(
        result,
        feasible=False,
        success=False,
        status=OptimizationStatus.INFEASIBLE if rejects_optimum else result.status,
        solver_status=OptimizationStatus.INFEASIBLE if rejects_optimum else result.solver_status,
        message="The numeric model candidate violates callback constraints."
        if rejects_optimum
        else result.message,
    )


def _count_callback(
    callback: Callable[..., object],
    callback_kind: str,
    rows: dict[str, int],
    batches: dict[str, int],
) -> Callable[..., object]:
    """Count actual callback rows/batches across recovery and independent validation.

    The function returns a callback that records actual design rows and batches before
    evaluation. It counts recovery and validation work at the user callback interface, excluding
    coefficient arithmetic.

    Parameters
    ----------
    callback : Callable[..., object]
        User callback ``callback(points, **kwargs)``.
    callback_kind : str
        Counter key, ``"objective"`` or ``"constraints"``.
    rows, batches : dict[str, int]
        Shared counters that the returned callback increases.

    Returns
    -------
    Callable[..., object]
        Counting callback with the same inputs and output.
    """

    def evaluate(points: FloatArray, **kwargs: object) -> object:
        """Invoke one model batch while retaining its actual work units.

        The function increases row and batch counts, then forwards one callback batch and its
        keyword options.
        Counts describe requested model work even when the callback raises an error.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).
        **kwargs : object
            Keyword options forwarded to the callback.

        Returns
        -------
        object
            Callback output, unchanged.
        """
        rows[callback_kind] += points.shape[0]
        batches[callback_kind] += 1
        return callback(points, **kwargs)

    return evaluate


def _add_callback_counts[T: LinearProgrammingResult | QuadraticProgrammingResult](
    result: T,
    rows: dict[str, int],
    batches: dict[str, int],
) -> T:
    """Include recovery work without conflating coefficient arithmetic with model work.

    The function adds recovery and validation counts to the existing solver result counts.
    It keeps coefficient arithmetic excluded because it does not invoke the user model.

    Parameters
    ----------
    result : LinearProgrammingResult | QuadraticProgrammingResult
        Coefficient-solver result.
    rows, batches : dict[str, int]
        Recovery and validation rows and batches per callback kind.

    Returns
    -------
    LinearProgrammingResult | QuadraticProgrammingResult
        Copy with the callback rows and batches added. An unavailable (None) batch count of
        the solver counts as zero, because the coefficient solver calls no user callback.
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
