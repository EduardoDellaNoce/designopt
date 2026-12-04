# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve a linear or quadratic program that callbacks define.

The two wrappers recover a coefficient model from the callbacks, so the coefficient solver
needs no further model calls. :mod:`designoptpy.point.coefficients` explains the recovery and
its limits. Each wrapper runs four steps:

1. Recover the objective and the affine constraint coefficients inside the probe domain.
2. If ``validate_model`` is True, compare the model with the callbacks at four validation
   designs.
3. Solve the coefficient model: with the dense two-phase simplex for a linear program, or with
   the active-set method for a quadratic program.
4. Evaluate the constraint callback once at the returned design, and qualify the design.

Step 2 gives evidence, not proof, of the model, and ``validate_model=False`` skips it. Step 4
keeps the result truthful when the true callback rejects the design;
:func:`optimization_linear_programming` states its effect on the result.

Step 4 accepts an inequality residual r when ``r <= tolerance * (1 + |b| + |A| @ |x|)``, and an
equality residual when ``|r|`` is at most that allowance. Here ``A @ x - b`` is the recovered
affine model of r, and tolerance is the solver tolerance. Rounding error grows with the
magnitude of the summed terms, so the allowance grows with them, and a design that the solver
accepts is not rejected for rounding alone. A NaN residual counts as a violation.

The result counts include the callback rows and batches of all four steps. The result
``problem`` evaluates the recovered coefficient model, not the callbacks, and the solver
evidence (multipliers, certificates) describes that model.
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
    """Recover an affine callback model and solve it with the dense two-phase simplex.

    The module docstring describes the four steps and the final callback check. The simplex
    solves the recovered model independently of ``initial_design``. Its dense tableau grows with
    rows times columns, so this route is slow for large programs. Solve a large coefficient model
    with :func:`~designoptpy.point.solve_linear_program`, the HiGHS adapter.
    :func:`~designoptpy.point.simplex` describes the simplex statuses, checks, and evidence.

    Parameters
    ----------
    objective_function : Callable[..., object]
        Scalar callback ``objective_function(points, **objective_options)`` with one design per
        row, assumed affine in the design variables.
    initial_design : object
        One design inside the bounds. The function uses it only to check the design width and the
        bounds; it does not seed the simplex or select the probes.
    lower_bound, upper_bound : object
        Lower and upper bound of each variable.
    constraint_function : Callable[..., object] | None
        Constraint callback that returns the inequality and equality values, or None.
    objective_options, constraint_options : Mapping[str, object] | None
        Keyword arguments forwarded at every call of the objective or constraint callback.
    options : SimplexOptions | None
        Simplex options. None uses ``SimplexOptions()``.
    validate_model : bool
        True compares the model with the callbacks at independent designs (step 2) and rejects a
        callback that is not affine.
    validation_tolerance : float
        Relative and absolute tolerance of step 2, finite and positive. It is checked before any
        callback runs, also when ``validate_model`` is False. Zero is rejected: it would demand
        bit-exact agreement and reject an affine callback for the rounding of its coefficients.
    probe_options : CoefficientProbeOptions | None
        Probe controls of steps 1 and 2. None probes the supplied bounds; a record without bounds
        gets them. ``max_evaluations`` caps each recovery and each validation. It does not cap the
        row of step 4, and any cap that admits a recovery admits that row.

    Returns
    -------
    LinearProgrammingResult
        The simplex result with the callback counts added. When step 4 rejects the design,
        ``feasible`` and ``success`` become False, and an OPTIMAL ``status`` and
        ``solver_status`` become INFEASIBLE. Other statuses stay, because they claim no optimum.
        This INFEASIBLE is not a proof of infeasibility (see
        ``LinearProgrammingResult.infeasibility_certificate``); the result keeps the dual
        evidence of the solved model. When step 4 passes, ``feasible`` is the
        simplex value (None when Phase I stopped first).

    Raises
    ------
    TypeError
        ``options`` is not SimplexOptions, or ``probe_options`` is not CoefficientProbeOptions.
    ValueError
        The design, bounds, callback outputs, or ``validation_tolerance`` are invalid, or step 2
        rejects the model. Also, a recovery needs more probe rows than ``max_evaluations``, or
        ``validate_model`` is True and ``max_evaluations`` is below 4; these checks raise before
        any callback runs.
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
    """Recover a quadratic callback model and solve it with the active-set method.

    The module docstring describes the four steps and the final callback check. The coefficient
    model must be convex; :class:`~designoptpy.point.program_models.QuadraticProgram` states the
    check. :func:`~designoptpy.point.solve_quadratic_program` describes the solver statuses,
    certificates, and the start repair.

    Parameters
    ----------
    objective_function : Callable[..., object]
        Scalar callback ``objective_function(points, **objective_options)`` with one design per
        row, assumed quadratic in the design variables.
    initial_design : object
        One design inside the bounds. The active-set solver starts here, and it repairs a start
        that violates the constraints when it can. The probes do not depend on it.
    lower_bound, upper_bound : object
        Lower and upper bound of each variable.
    constraint_function : Callable[..., object] | None
        Constraint callback that returns the inequality and equality values, or None.
    objective_options, constraint_options : Mapping[str, object] | None
        Keyword arguments forwarded at every call of the objective or constraint callback.
    options : ActiveSetOptions | None
        Active-set options. None uses ``ActiveSetOptions()``.
    validate_model : bool
        True compares the model with the callbacks at independent designs (step 2) and rejects a
        callback inconsistent with a quadratic objective or affine constraints.
    validation_tolerance : float
        Relative and absolute tolerance of step 2, as for
        :func:`optimization_linear_programming`.
    probe_options : CoefficientProbeOptions | None
        Probe controls, as for :func:`optimization_linear_programming`.

    Returns
    -------
    QuadraticProgrammingResult
        The active-set result with the callback counts added. Step 4 changes the flags and
        statuses as in :func:`optimization_linear_programming`; a passing check keeps the
        ``feasible`` value of the solver. A step-4 INFEASIBLE keeps the
        ``optimality_certificate`` of the solved model, because the callback check, not the
        certificate, decided that status.

    Raises
    ------
    TypeError
        ``options`` is not ActiveSetOptions or None, or ``probe_options`` is not
        CoefficientProbeOptions.
    ValueError
        The design, bounds, callback outputs, or ``validation_tolerance`` are invalid, the
        recovered objective is not convex, or step 2 rejects the model. Also, a recovery needs more
        probe rows than ``max_evaluations``, or ``validate_model`` is True and ``max_evaluations``
        is below 4; these checks raise before any callback runs.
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
    if options is not None and not isinstance(options, ActiveSetOptions):
        raise TypeError("options must be ActiveSetOptions or None.")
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
    """Call a callback with keyword options and normalize its output to one row per design.

    :func:`designoptpy.core.arrays.as_output_group` gives the shape rule: for example, a scalar
    output is valid only for one design.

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
        The output is not finite or cannot align with the rows.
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
    """Recover the affine coefficients of one callback with keyword options.

    Parameters
    ----------
    function : Callable[..., object]
        Callback assumed affine in the design coordinates.
    dimension : int
        Number of design variables.
    options : Mapping[str, object]
        Keyword options forwarded to the callback.
    probe_options : CoefficientProbeOptions
        Probe controls.

    Returns
    -------
    linear : FloatArray
        Coefficient rows, shape (n_outputs, dimension). A callback with zero output columns gives
        zero rows.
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
    """Recover the quadratic coefficients of one callback with keyword options.

    Parameters
    ----------
    function : Callable[..., object]
        Callback assumed quadratic in the design coordinates.
    dimension : int
        Number of design variables.
    options : Mapping[str, object]
        Keyword options forwarded to the callback.
    probe_options : CoefficientProbeOptions
        Probe controls.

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
    """Recover the affine coefficients of the inequality and equality residuals.

    One probe call evaluates both residual groups and joins their columns, so the recovery calls the
    callback once per probe batch. The recorded widths then split the rows.

    Parameters
    ----------
    function : Callable[..., object] | None
        Constraint callback that returns the inequality and equality residuals, or None.
    dimension : int
        Number of design variables.
    options : Mapping[str, object]
        Keyword options forwarded to the callback.
    probe_options : CoefficientProbeOptions
        Probe controls.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        Inequality rows, inequality constants, equality rows, and equality constants. Rows have
        shape (n_constraints, dimension); a residual is ``rows @ x + constants``. A None callback
        gives zero rows.
    """
    if function is None:
        empty_matrix = np.empty((0, dimension), dtype=np.float64)
        empty_vector = np.empty(0, dtype=np.float64)
        return empty_matrix, empty_vector, empty_matrix.copy(), empty_vector.copy()

    widths: tuple[int, int] | None = None

    def combined(points: FloatArray, **kwargs: object) -> FloatArray:
        """Return the inequality columns, then the equality columns, of one probe batch.

        Parameters
        ----------
        points : FloatArray
            Probe designs, shape (n_samples, n_variables).
        **kwargs : object
            Keyword options forwarded to the constraint callback.

        Returns
        -------
        FloatArray
            Inequality columns followed by equality columns, one row per design.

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
    """Compare the coefficient program with the callbacks at the four validation designs.

    This is step 2 of the wrappers. It uses the designs of
    :func:`designoptpy.point.coefficients._validation_designs` and the level and change comparison
    of :func:`designoptpy.point.coefficients._model_values_match`, the rules of
    :func:`~designoptpy.point.coefficients.extract_program_coefficients`. Each callback is evaluated
    in batches of at most ``batch_size`` rows.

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
        Positive finite relative and absolute tolerance, checked by the public wrappers.
    probe_options : CoefficientProbeOptions
        Probe geometry and batch size.

    Raises
    ------
    ValueError
        The objective has more than one output, or the objective or a constraint group disagrees
        with the program beyond ``tolerance``.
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

    This is step 4 of the wrappers. The module docstring states its rule, and
    :func:`optimization_linear_programming` states its effect on the result. Without a constraint
    callback, the result is returned unchanged. The callback row goes through the counting
    wrapper, so it joins the constraint counts. A rejected OPTIMAL result also gets a message that
    names the violation.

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
        Positive solver tolerance (``SimplexOptions.tolerance`` or ``ActiveSetOptions.tolerance``).

    Returns
    -------
    LinearProgrammingResult | QuadraticProgrammingResult
        The unchanged result when the callback accepts the design, else a qualified copy.

    Raises
    ------
    ValueError
        The callback changes its inequality or equality output width.

    Notes
    -----
    An absolute allowance would fail: for ``37 * x - 1e6 <= 0`` the residual at the vertex is about
    1e-10 from rounding alone, above the default simplex tolerance 1e-10.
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
    """Wrap a callback so that it counts its design rows and batches.

    The counts cover the recovery and validation calls at the user callback interface; coefficient
    arithmetic calls no callback and adds nothing.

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
        """Count one batch and its rows, then call the callback.

        The counts increase before the call, so they include a batch whose callback raises.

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
    """Add the callback rows and batches to the counts of a coefficient-solver result.

    Parameters
    ----------
    result : LinearProgrammingResult | QuadraticProgrammingResult
        Coefficient-solver result.
    rows, batches : dict[str, int]
        Callback rows and batches per callback kind.

    Returns
    -------
    LinearProgrammingResult | QuadraticProgrammingResult
        Copy with the callback counts added. An unavailable (None) batch count of the solver
        counts as zero, because the coefficient solver calls no user callback.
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
