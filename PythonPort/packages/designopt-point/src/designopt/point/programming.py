"""Coefficient-form linear and quadratic programming.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.coefficients import (
    AffineCoefficients,
    ProgramCoefficients,
    QuadraticCoefficients,
    extract_affine_coefficients,
    extract_quadratic_coefficients,
)
from designopt.point.evaluation import evaluate_optimization_constraint
from designopt.point.options import ActiveSetOptions, SimplexOptions
from designopt.point.problem import (
    BoolArray,
    Bounds,
    FloatArray,
    IntArray,
    OptimizationProblem,
)
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    LinearProgrammingResult,
    OptimizationStatus,
    QuadraticProgrammingResult,
    SimplexIteration,
)


@dataclass(frozen=True, slots=True)
class _TableauPivot:
    """Internal post-pivot snapshot."""

    tableau: FloatArray
    design: FloatArray
    tableau_objective: float
    entering_variable: int
    leaving_row: int
    basis: IntArray


@dataclass(frozen=True, slots=True)
class _TableauSolve:
    """Internal result from solving one simplex phase."""

    tableau: FloatArray
    pivots: tuple[_TableauPivot, ...]
    status: OptimizationStatus
    message: str


def _matrix(value: object | None, columns: int) -> FloatArray:
    """Coerce an optional coefficient matrix to the requested column count."""
    if value is None:
        return np.empty((0, columns), dtype=np.float64)
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        return np.empty((0, columns), dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError("constraint matrix has incompatible shape.")
    if not np.all(np.isfinite(array)):
        raise ValueError("constraint coefficients must be finite.")
    return array


def _rhs(value: object | None, rows: int) -> FloatArray:
    """Coerce a right-hand-side vector and validate its row count."""
    if value is None:
        array = np.empty(0, dtype=np.float64)
    else:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != rows:
        raise ValueError("constraint right-hand side has incompatible shape.")
    if not np.all(np.isfinite(array)):
        raise ValueError("constraint coefficients must be finite.")
    return array


@dataclass(frozen=True, slots=True)
class LinearProgram(ImmutableArrayRecord):
    """A bounded linear program ``linear @ x + constant``.

    Attributes
    ----------
    linear : FloatArray
        Linear coefficient vector.
    constant : float
        Constant offset in the coefficient model.
    bounds : Bounds
        Closed lower/upper variable bounds; infinite endpoints are allowed for LPs.
    inequality_matrix : FloatArray | None
        Affine inequality rows A in A @ x <= b.
    inequality_rhs : FloatArray | None
        Right-hand sides b of affine inequalities.
    equality_matrix : FloatArray | None
        Affine equality rows Aeq in Aeq @ x == beq.
    equality_rhs : FloatArray | None
        Right-hand sides beq of affine equalities.
    """

    linear: FloatArray
    constant: float
    bounds: Bounds
    inequality_matrix: FloatArray | None = None
    inequality_rhs: FloatArray | None = None
    equality_matrix: FloatArray | None = None
    equality_rhs: FloatArray | None = None

    @classmethod
    def from_coefficients(cls, coefficients: ProgramCoefficients, bounds: Bounds) -> LinearProgram:
        """Construct an affine program from the standard coefficient record.

        Parameters
        ----------
        coefficients : ProgramCoefficients
            Standard-form objective and affine constraints; quadratic must be absent.
        bounds : Bounds
            Variable bounds with the coefficient model's dimension.

        Returns
        -------
        LinearProgram
            Independently owned linear coefficients and residual constraints.
        """
        if coefficients.quadratic is not None:
            raise ValueError("quadratic coefficients require QuadraticProgram.from_coefficients.")
        return cls(
            coefficients.linear,
            coefficients.constant,
            bounds,
            coefficients.inequality,
            coefficients.inequality_bound,
            coefficients.equality,
            coefficients.equality_bound,
        )

    def __post_init__(self) -> None:
        linear = np.asarray(self.linear, dtype=np.float64).reshape(-1)
        if linear.size != self.bounds.dimension:
            raise ValueError("linear objective and bounds have incompatible dimensions.")
        if not np.all(np.isfinite(linear)) or not np.isfinite(self.constant):
            raise ValueError("linear and constant coefficients must be finite.")
        inequality = _matrix(self.inequality_matrix, linear.size)
        equality = _matrix(self.equality_matrix, linear.size)
        object.__setattr__(self, "linear", linear.copy())
        object.__setattr__(self, "inequality_matrix", inequality)
        object.__setattr__(self, "inequality_rhs", _rhs(self.inequality_rhs, inequality.shape[0]))
        object.__setattr__(self, "equality_matrix", equality)
        object.__setattr__(self, "equality_rhs", _rhs(self.equality_rhs, equality.shape[0]))
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class QuadraticProgram(ImmutableArrayRecord):
    """A bounded quadratic program ``x.T @ quadratic @ x + linear @ x + constant``.

    Attributes
    ----------
    quadratic : FloatArray
        Coefficients of x.T @ Q @ x; the symmetric part must be positive semidefinite.
    linear : FloatArray
        Linear coefficient vector.
    constant : float
        Constant offset in the coefficient model.
    bounds : Bounds
        Closed lower/upper variable bounds; infinite endpoints are allowed for LPs.
    inequality_matrix : FloatArray | None
        Affine inequality rows A in A @ x <= b.
    inequality_rhs : FloatArray | None
        Right-hand sides b of affine inequalities.
    equality_matrix : FloatArray | None
        Affine equality rows Aeq in Aeq @ x == beq.
    equality_rhs : FloatArray | None
        Right-hand sides beq of affine equalities.
    """

    quadratic: FloatArray
    linear: FloatArray
    constant: float
    bounds: Bounds
    inequality_matrix: FloatArray | None = None
    inequality_rhs: FloatArray | None = None
    equality_matrix: FloatArray | None = None
    equality_rhs: FloatArray | None = None

    @classmethod
    def from_coefficients(
        cls, coefficients: ProgramCoefficients, bounds: Bounds
    ) -> QuadraticProgram:
        """Convert standard half-quadratic coefficients without a factor-of-two ambiguity.

        Parameters
        ----------
        coefficients : ProgramCoefficients
            Objective uses ``0.5 * x.T @ Q @ x``. Missing Q is a zero Hessian.
        bounds : Bounds
            Variable bounds with the coefficient model's dimension.

        Returns
        -------
        QuadraticProgram
            Equivalent ``x.T @ quadratic @ x`` model with half the input Q.
        """
        quadratic = (
            np.zeros((bounds.dimension, bounds.dimension))
            if coefficients.quadratic is None
            else 0.5 * coefficients.quadratic
        )
        return cls(
            quadratic,
            coefficients.linear,
            coefficients.constant,
            bounds,
            coefficients.inequality,
            coefficients.inequality_bound,
            coefficients.equality,
            coefficients.equality_bound,
        )

    def __post_init__(self) -> None:
        quadratic = np.asarray(self.quadratic, dtype=np.float64)
        linear = np.asarray(self.linear, dtype=np.float64).reshape(-1)
        dimension = self.bounds.dimension
        if not np.all(np.isfinite(quadratic)):
            raise ValueError("quadratic coefficients must be finite.")
        if quadratic.shape != (dimension, dimension) or linear.size != dimension:
            raise ValueError("quadratic objective and bounds have incompatible dimensions.")
        if not np.all(np.isfinite(linear)) or not np.isfinite(self.constant):
            raise ValueError("linear and constant coefficients must be finite.")
        symmetric = 0.5 * (quadratic + quadratic.T)
        if np.min(np.linalg.eigvalsh(symmetric)) < -1e-12 * max(
            1.0, np.linalg.norm(symmetric, ord=2)
        ):
            raise ValueError("quadratic symmetric part must be positive semidefinite.")
        inequality = _matrix(self.inequality_matrix, dimension)
        equality = _matrix(self.equality_matrix, dimension)
        object.__setattr__(self, "quadratic", quadratic.copy())
        object.__setattr__(self, "linear", linear.copy())
        object.__setattr__(self, "inequality_matrix", inequality)
        object.__setattr__(self, "inequality_rhs", _rhs(self.inequality_rhs, inequality.shape[0]))
        object.__setattr__(self, "equality_matrix", equality)
        object.__setattr__(self, "equality_rhs", _rhs(self.equality_rhs, equality.shape[0]))
        ImmutableArrayRecord.__post_init__(self)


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

    initial = np.asarray(initial_design, dtype=np.float64).reshape(-1)
    bounds = Bounds(
        np.asarray(lower_bound, dtype=np.float64), np.asarray(upper_bound, dtype=np.float64)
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

    initial = np.asarray(initial_design, dtype=np.float64).reshape(-1)
    bounds = Bounds(
        np.asarray(lower_bound, dtype=np.float64), np.asarray(upper_bound, dtype=np.float64)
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
    values = np.asarray(function(points, **dict(options)), dtype=np.float64)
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


def solve_linear_program(
    program: LinearProgram, *, options: SimplexOptions | None = None
) -> LinearProgrammingResult:
    """Solve a coefficient-form LP and return normalized explicit termination.

    Parameters
    ----------
    program : LinearProgram
        Validated coefficient-form objective, affine constraints, and bounds.
    options : SimplexOptions | None
        The max_iterations budget is forwarded to HiGHS. Pivot tolerance and
        tableau controls apply only to the separate native simplex API.

    Returns
    -------
    LinearProgrammingResult
        Optimal design/objective, slack values, phase summaries, termination
        data, and empty pivot history. Use simplex for native pivot diagnostics.

    """

    options = SimplexOptions() if options is None else options
    inequality_matrix, inequality_rhs, equality_matrix, equality_rhs = _constraints(program)
    bounds = list(zip(program.bounds.lower, program.bounds.upper, strict=True))
    scipy_result = linprog(
        program.linear,
        A_ub=inequality_matrix if inequality_matrix.size else None,
        b_ub=inequality_rhs if inequality_rhs.size else None,
        A_eq=equality_matrix if equality_matrix.size else None,
        b_eq=equality_rhs if equality_rhs.size else None,
        bounds=bounds,
        method="highs",
        options={"maxiter": options.max_iterations},
    )
    status_map = {
        0: OptimizationStatus.OPTIMAL,
        1: OptimizationStatus.MAX_ITERATIONS,
        2: OptimizationStatus.INFEASIBLE,
        3: OptimizationStatus.UNBOUNDED,
        4: OptimizationStatus.NUMERICAL_ERROR,
    }
    status = status_map.get(int(scipy_result.status), OptimizationStatus.NUMERICAL_ERROR)
    candidate = (
        np.asarray(scipy_result.x, dtype=np.float64)
        if scipy_result.x is not None
        else np.clip(np.zeros(program.bounds.dimension), program.bounds.lower, program.bounds.upper)
    )
    objective = float(program.linear @ candidate + program.constant)
    inequality_slack = (
        inequality_rhs - inequality_matrix @ candidate
        if inequality_matrix.size
        else np.empty(0, dtype=np.float64)
    )
    lower_slack = candidate - program.bounds.lower
    upper_slack = program.bounds.upper - candidate
    slack = np.concatenate((inequality_slack, lower_slack, upper_slack))
    problem = OptimizationProblem(
        objective=lambda points: points @ program.linear + program.constant,
        initial_design=candidate,
        bounds=program.bounds,
        name="linear_program",
    )
    return LinearProgrammingResult(
        problem=problem,
        x=candidate,
        fun=objective,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=str(scipy_result.message),
        n_iterations=int(getattr(scipy_result, "nit", 0)),
        counts=EvaluationCounts(),
        initial_x=candidate.copy(),
        initial_fun=objective,
        history=(),
        slack_values=slack,
        phase_one_status=(
            OptimizationStatus.OPTIMAL if status is OptimizationStatus.OPTIMAL else status
        ),
        phase_two_status=status if status is not OptimizationStatus.INFEASIBLE else None,
    )


def simplex(
    linear: object,
    constant: float,
    inequality_matrix: object | None,
    inequality_rhs: object | None,
    equality_matrix: object | None,
    equality_rhs: object | None,
    lower: object,
    upper: object,
    *,
    options: SimplexOptions | None = None,
) -> LinearProgrammingResult:
    """Solve an LP with an inspectable dense two-phase simplex tableau.

    Empty lower bounds use the classical nonnegative-variable convention.
    Empty upper bounds leave every variable unbounded above. Every completed
    Gauss--Jordan pivot is retained as a :class:`SimplexIteration`.

    Parameters
    ----------
    linear : object
        One objective coefficient per design variable.
    constant : float
        Additive objective offset, excluded from pivot decisions but included in ``fun``.
    inequality_matrix : object | None
        Inequality coefficient matrix with one constraint per row.
    inequality_rhs : object | None
        Right-hand side corresponding to inequality rows.
    equality_matrix : object | None
        Equality coefficient matrix with one constraint per row.
    equality_rhs : object | None
        Right-hand side corresponding to equality rows.
    lower : object
        Per-variable lower bounds.
    upper : object
        Per-variable upper bounds.
    options : SimplexOptions | None
        The max_iterations budget is forwarded to HiGHS. Pivot tolerance and
        tableau controls apply only to the separate native simplex API.

    Returns
    -------
    LinearProgrammingResult
        Optimal design/objective, slack values, phase summaries, termination
        data, and empty pivot history. Use simplex for native pivot diagnostics.

    """

    simplex_options = SimplexOptions() if options is None else options
    coefficients = np.asarray(linear, dtype=np.float64).reshape(-1)
    if coefficients.size == 0 or not np.all(np.isfinite(coefficients)):
        raise ValueError("linear must contain at least one finite coefficient.")
    dimension = coefficients.size
    inequalities = _matrix(inequality_matrix, dimension)
    inequality_values = _rhs(inequality_rhs, inequalities.shape[0])
    equalities = _matrix(equality_matrix, dimension)
    equality_values = _rhs(equality_rhs, equalities.shape[0])
    lower_values = _simplex_lower_bound(lower, dimension)
    upper_values = _simplex_upper_bound(upper, dimension)
    bounds = Bounds(lower_values, upper_values)
    return _dense_two_phase_simplex(
        coefficients,
        float(constant),
        inequalities,
        inequality_values,
        equalities,
        equality_values,
        bounds,
        simplex_options,
    )


def _simplex_lower_bound(value: object, dimension: int) -> FloatArray:
    """Normalize an optional simplex lower bound; empty means zero."""

    if value is None or np.asarray(value).size == 0:
        return np.zeros(dimension, dtype=np.float64)
    lower = np.asarray(value, dtype=np.float64).reshape(-1)
    if lower.size != dimension or not np.all(np.isfinite(lower)):
        raise ValueError("simplex lower bounds must be finite and match the objective dimension.")
    return lower


def _simplex_upper_bound(value: object, dimension: int) -> FloatArray:
    """Normalize an optional simplex upper bound; empty means +infinity."""

    if value is None or np.asarray(value).size == 0:
        return np.full(dimension, np.inf, dtype=np.float64)
    upper = np.asarray(value, dtype=np.float64).reshape(-1)
    if upper.size != dimension or np.any(np.isnan(upper)) or np.any(np.isneginf(upper)):
        raise ValueError("simplex upper bounds must match the objective dimension and not be NaN.")
    return upper


def _dense_two_phase_simplex(
    linear: FloatArray,
    constant: float,
    inequality_matrix: FloatArray,
    inequality_rhs: FloatArray,
    equality_matrix: FloatArray,
    equality_rhs: FloatArray,
    bounds: Bounds,
    options: SimplexOptions,
) -> LinearProgrammingResult:
    """Construct and solve a dense two-phase simplex tableau."""

    dimension = linear.size
    finite_upper = np.isfinite(bounds.upper)
    if np.any(finite_upper):
        upper_rows = np.eye(dimension, dtype=np.float64)[finite_upper]
        inequality_matrix = np.vstack((inequality_matrix, upper_rows))
        inequality_rhs = np.concatenate((inequality_rhs, bounds.upper[finite_upper]))
    shifted_inequality_rhs = inequality_rhs - inequality_matrix @ bounds.lower
    shifted_equality_rhs = equality_rhs - equality_matrix @ bounds.lower

    verification_equality_matrix = equality_matrix.copy()
    negative_equalities = shifted_equality_rhs < 0.0
    equality_matrix = equality_matrix.copy()
    equality_matrix[negative_equalities] *= -1.0
    shifted_equality_rhs[negative_equalities] *= -1.0

    inequality_count = inequality_matrix.shape[0]
    equality_count = equality_matrix.shape[0]
    violated = shifted_inequality_rhs < 0.0
    violated_rows = np.flatnonzero(violated)
    violated_count = violated_rows.size
    artificial_count = equality_count + violated_count

    normalized_inequalities = inequality_matrix.copy()
    normalized_inequality_rhs = shifted_inequality_rhs.copy()
    normalized_inequalities[violated] *= -1.0
    normalized_inequality_rhs[violated] *= -1.0
    slack_coefficients = np.eye(inequality_count, dtype=np.float64)
    slack_coefficients[violated] *= -1.0
    artificial_inequalities = np.zeros((inequality_count, violated_count))
    if violated_count:
        artificial_inequalities[violated_rows, np.arange(violated_count)] = 1.0

    inequality_rows = np.column_stack(
        (
            normalized_inequalities,
            slack_coefficients,
            artificial_inequalities,
            np.zeros((inequality_count, equality_count)),
            normalized_inequality_rhs,
        )
    )
    equality_rows = np.column_stack(
        (
            equality_matrix,
            np.zeros((equality_count, inequality_count + violated_count)),
            np.eye(equality_count, dtype=np.float64),
            shifted_equality_rhs,
        )
    )
    phase_two_objective = np.concatenate(
        (
            -linear,
            np.zeros(inequality_count + artificial_count),
            np.array([constant]),
        )
    )
    constraint_count = inequality_count + equality_count
    history: list[SimplexIteration] = []
    phase_one_status: OptimizationStatus | None = None
    phase_two_status: OptimizationStatus | None = None

    if artificial_count:
        phase_one_objective = np.concatenate(
            (
                np.zeros(dimension + inequality_count),
                -np.ones(artificial_count),
                np.zeros(1),
            )
        )
        tableau = np.vstack(
            (inequality_rows, equality_rows, phase_two_objective, phase_one_objective)
        )
        first_artificial = dimension + inequality_count
        for column in range(first_artificial, first_artificial + artificial_count):
            candidate_rows = np.flatnonzero(
                np.abs(tableau[:constraint_count, column]) > options.tolerance
            )
            if candidate_rows.size != 1:
                return _simplex_result(
                    linear,
                    constant,
                    inequality_matrix,
                    inequality_rhs,
                    verification_equality_matrix,
                    equality_rhs,
                    bounds,
                    tableau,
                    constraint_count,
                    inequality_count,
                    history,
                    OptimizationStatus.NUMERICAL_ERROR,
                    "An artificial variable did not identify exactly one constraint row.",
                    OptimizationStatus.NUMERICAL_ERROR,
                    None,
                    options.tolerance,
                )
            row = int(candidate_rows[0])
            factor = tableau[-1, column] / tableau[row, column]
            tableau[-1] -= factor * tableau[row]

        phase_one = _solve_tableau(
            tableau,
            dimension,
            constraint_count,
            options.max_iterations,
            options.tolerance,
        )
        history.extend(
            _simplex_iterations(
                phase_one.pivots,
                phase=1,
                start_iteration=0,
                lower=bounds.lower,
                linear=linear,
                constant=constant,
            )
        )
        tableau = phase_one.tableau
        phase_one_status = phase_one.status
        if phase_one.status is not OptimizationStatus.OPTIMAL:
            return _simplex_result(
                linear,
                constant,
                inequality_matrix,
                inequality_rhs,
                verification_equality_matrix,
                equality_rhs,
                bounds,
                tableau,
                constraint_count,
                inequality_count,
                history,
                phase_one.status,
                f"Phase I terminated before feasibility was established. {phase_one.message}",
                phase_one_status,
                None,
                options.tolerance,
            )
        if tableau[-1, -1] > options.tolerance:
            return _simplex_result(
                linear,
                constant,
                inequality_matrix,
                inequality_rhs,
                verification_equality_matrix,
                equality_rhs,
                bounds,
                tableau,
                constraint_count,
                inequality_count,
                history,
                OptimizationStatus.INFEASIBLE,
                "Phase I could not reduce the sum of artificial variables to zero.",
                phase_one_status,
                None,
                options.tolerance,
            )

        artificial_mask = np.zeros(tableau.shape[1] - 1, dtype=np.bool_)
        artificial_mask[first_artificial : first_artificial + artificial_count] = True
        tableau, constraint_count, cleanup_message = _remove_artificial_basis(
            tableau, artificial_mask, constraint_count, options.tolerance
        )
        if cleanup_message is not None:
            return _simplex_result(
                linear,
                constant,
                inequality_matrix,
                inequality_rhs,
                verification_equality_matrix,
                equality_rhs,
                bounds,
                tableau,
                constraint_count,
                inequality_count,
                history,
                OptimizationStatus.NUMERICAL_ERROR,
                cleanup_message,
                phase_one_status,
                None,
                options.tolerance,
            )
        tableau = tableau[:-1]
        tableau = tableau[:, np.concatenate((~artificial_mask, np.ones(1, dtype=np.bool_)))]
    else:
        tableau = np.vstack((inequality_rows, phase_two_objective))

    phase_two = _solve_tableau(
        tableau,
        dimension,
        constraint_count,
        options.max_iterations,
        options.tolerance,
    )
    history.extend(
        _simplex_iterations(
            phase_two.pivots,
            phase=2,
            start_iteration=len(history),
            lower=bounds.lower,
            linear=linear,
            constant=constant,
        )
    )
    phase_two_status = phase_two.status
    return _simplex_result(
        linear,
        constant,
        inequality_matrix,
        inequality_rhs,
        verification_equality_matrix,
        equality_rhs,
        bounds,
        phase_two.tableau,
        constraint_count,
        inequality_count,
        history,
        phase_two.status,
        phase_two.message,
        phase_one_status,
        phase_two_status,
        options.tolerance,
    )


def _find_basic_variables(tableau: FloatArray, tolerance: float) -> tuple[BoolArray, IntArray]:
    """Identify leftmost unit columns while assigning every row at most once."""

    coefficients = tableau[:, :-1]
    nonzero = np.abs(coefficients) > tolerance
    exactly_one = np.sum(nonzero, axis=0) == 1
    rows = np.full(coefficients.shape[1], -1, dtype=np.int64)
    eligible = np.zeros(coefficients.shape[1], dtype=np.bool_)
    for column in np.flatnonzero(exactly_one):
        row = int(np.flatnonzero(nonzero[:, column])[0])
        rows[column] = row
        eligible[column] = abs(coefficients[row, column] - 1.0) <= tolerance
    basic = np.zeros(coefficients.shape[1], dtype=np.bool_)
    assigned_rows = np.zeros(tableau.shape[0], dtype=np.bool_)
    for column in np.flatnonzero(eligible):
        row = rows[column]
        if not assigned_rows[row]:
            basic[column] = True
            assigned_rows[row] = True
    return basic, rows


def _basis_tableau(tableau: FloatArray, constraint_count: int) -> FloatArray:
    """Select constraint rows and the active objective row for basis detection."""

    return np.vstack((tableau[:constraint_count], tableau[-1:]))


def _select_pivot(
    tableau: FloatArray,
    basic: BoolArray,
    constraint_count: int,
    tolerance: float,
) -> tuple[int, int | None]:
    """Select the first maximum-coefficient entering column and minimum-ratio row."""

    nonbasic_columns = np.flatnonzero(~basic)
    objective_coefficients = tableau[-1, nonbasic_columns]
    entering = int(nonbasic_columns[int(np.argmax(objective_coefficients))])
    column = tableau[:constraint_count, entering]
    right_hand_side = tableau[:constraint_count, -1]
    if column.size == 0:
        return entering, None
    coefficient_tolerance = tolerance * max(1.0, float(np.max(np.abs(column))))
    feasibility_tolerance = tolerance * max(1.0, float(np.max(np.abs(right_hand_side))))
    eligible = (column > coefficient_tolerance) & (right_hand_side >= -feasibility_tolerance)
    ratios = np.full(right_hand_side.shape, np.inf)
    ratios[eligible] = np.maximum(right_hand_side[eligible], 0.0) / column[eligible]
    leaving = int(np.argmin(ratios))
    return (entering, None) if not np.isfinite(ratios[leaving]) else (entering, leaving)


def _pivot_tableau(
    tableau: FloatArray, leaving_row: int, entering_variable: int, tolerance: float
) -> FloatArray:
    """Apply one validated Gauss--Jordan pivot to every tableau row."""

    pivot = float(tableau[leaving_row, entering_variable])
    if not np.isfinite(pivot) or abs(pivot) <= tolerance:
        raise FloatingPointError("The selected simplex pivot is numerically zero.")
    result = tableau.copy()
    result[leaving_row] /= pivot
    for row in range(result.shape[0]):
        if row != leaving_row:
            result[row] -= result[row, entering_variable] * result[leaving_row]
    return result


def _solve_tableau(
    tableau: FloatArray,
    dimension: int,
    constraint_count: int,
    max_iterations: int,
    tolerance: float,
) -> _TableauSolve:
    """Pivot one tableau phase to optimality or explicit termination."""

    current = tableau.copy()
    pivots: list[_TableauPivot] = []
    while True:
        if constraint_count:
            basic, _ = _find_basic_variables(_basis_tableau(current, constraint_count), tolerance)
        else:
            basic = np.zeros(current.shape[1] - 1, dtype=np.bool_)
        nonbasic_objective = current[-1, :-1][~basic]
        if not np.any(nonbasic_objective > tolerance):
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.OPTIMAL,
                "An optimal simplex tableau was reached.",
            )
        if len(pivots) >= max_iterations:
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.MAX_ITERATIONS,
                "The maximum number of simplex pivots was reached.",
            )
        entering, leaving = _select_pivot(current, basic, constraint_count, tolerance)
        if leaving is None:
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.UNBOUNDED,
                "No leaving row exists for an improving direction.",
            )
        try:
            current = _pivot_tableau(current, leaving, entering, tolerance)
        except FloatingPointError as error:
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.NUMERICAL_ERROR,
                str(error),
            )
        post_basis, _ = _find_basic_variables(_basis_tableau(current, constraint_count), tolerance)
        values = _tableau_values(current, constraint_count, tolerance)
        pivots.append(
            _TableauPivot(
                tableau=current.copy(),
                design=values[:dimension].copy(),
                tableau_objective=float(current[-1, -1]),
                entering_variable=entering,
                leaving_row=leaving,
                basis=np.flatnonzero(post_basis).astype(np.int64),
            )
        )


def _tableau_values(tableau: FloatArray, constraint_count: int, tolerance: float) -> FloatArray:
    """Recover all basic variable values from constraint rows."""

    basis_tableau = _basis_tableau(tableau, constraint_count)
    basic, rows = _find_basic_variables(basis_tableau, tolerance)
    values = np.zeros(tableau.shape[1] - 1, dtype=np.float64)
    for column in np.flatnonzero(basic):
        values[column] = tableau[rows[column], -1]
    return values


def _remove_artificial_basis(
    tableau: FloatArray,
    artificial: BoolArray,
    constraint_count: int,
    tolerance: float,
) -> tuple[FloatArray, int, str | None]:
    """Pivot zero artificial basics out, deleting only genuinely redundant rows."""

    current = tableau.copy()
    artificial_columns = np.flatnonzero(artificial)
    real_columns = np.flatnonzero(~artificial)
    while True:
        basic, rows = _find_basic_variables(_basis_tableau(current, constraint_count), tolerance)
        basic_artificial = artificial_columns[basic[artificial_columns]]
        if basic_artificial.size == 0:
            return current, constraint_count, None
        artificial_column = int(basic_artificial[0])
        row = int(rows[artificial_column])
        if abs(current[row, -1]) > tolerance:
            return (
                current,
                constraint_count,
                "A positive artificial basic variable remained after Phase I.",
            )
        nonbasic_real = real_columns[~basic[real_columns]]
        pivot_candidates = nonbasic_real[np.abs(current[row, nonbasic_real]) > tolerance]
        if pivot_candidates.size:
            current = _pivot_tableau(current, row, int(pivot_candidates[0]), tolerance)
        elif np.all(np.abs(current[row, real_columns]) <= tolerance):
            current = np.delete(current, row, axis=0)
            constraint_count -= 1
        else:
            return (
                current,
                constraint_count,
                "An artificial basic variable could not be removed without losing the basis.",
            )


def _simplex_iterations(
    pivots: tuple[_TableauPivot, ...],
    *,
    phase: int,
    start_iteration: int,
    lower: FloatArray,
    linear: FloatArray,
    constant: float,
) -> list[SimplexIteration]:
    """Convert internal pivot snapshots to the shared optimization trace contract."""

    return [
        SimplexIteration(
            iteration=start_iteration + index,
            best_x=pivot.design + lower,
            best_fun=float(linear @ (pivot.design + lower) + constant),
            tableau=pivot.tableau,
            phase=phase,
            entering_variable=pivot.entering_variable,
            leaving_row=pivot.leaving_row,
            basis=pivot.basis,
            tableau_objective=pivot.tableau_objective,
        )
        for index, pivot in enumerate(pivots, start=1)
    ]


def _simplex_result(
    linear: FloatArray,
    constant: float,
    inequality_matrix: FloatArray,
    inequality_rhs: FloatArray,
    equality_matrix: FloatArray,
    equality_rhs: FloatArray,
    bounds: Bounds,
    tableau: FloatArray,
    constraint_count: int,
    slack_count: int,
    history: list[SimplexIteration],
    status: OptimizationStatus,
    message: str,
    phase_one_status: OptimizationStatus | None,
    phase_two_status: OptimizationStatus | None,
    tolerance: float,
) -> LinearProgrammingResult:
    """Extract, verify, and package a tableau solution."""

    values = _tableau_values(tableau, constraint_count, tolerance)
    candidate = values[: linear.size] + bounds.lower
    objective = float(linear @ candidate + constant)
    slack = values[linear.size : linear.size + slack_count]
    final_status = status
    final_message = message
    if status is OptimizationStatus.OPTIMAL:
        feasibility_message = _simplex_feasibility_message(
            candidate,
            inequality_matrix,
            inequality_rhs,
            equality_matrix,
            equality_rhs,
            bounds,
            tolerance,
        )
        if feasibility_message is not None:
            final_status = OptimizationStatus.NUMERICAL_ERROR
            final_message = feasibility_message

    def objective_callback(points: FloatArray) -> FloatArray:
        """Evaluate the quadratic objective for the solver.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.

        Returns
        -------
        ndarray of shape (n_samples,)
            Linear objective ``points @ linear + constant`` for every row.

        """
        return np.asarray(points @ linear + constant, dtype=np.float64)

    problem = OptimizationProblem(
        objective=objective_callback,
        initial_design=bounds.lower,
        bounds=bounds,
        name="dense_two_phase_simplex",
    )
    return LinearProgrammingResult(
        problem=problem,
        x=candidate,
        fun=objective,
        status=final_status,
        success=final_status is OptimizationStatus.OPTIMAL,
        message=final_message,
        n_iterations=len(history),
        counts=EvaluationCounts(subproblems=2 if phase_one_status is not None else 1),
        initial_x=bounds.lower.copy(),
        initial_fun=float(linear @ bounds.lower + constant),
        history=tuple(history),
        slack_values=slack.copy(),
        phase_one_status=phase_one_status,
        phase_two_status=phase_two_status,
    )


def _simplex_feasibility_message(
    candidate: FloatArray,
    inequality_matrix: FloatArray,
    inequality_rhs: FloatArray,
    equality_matrix: FloatArray,
    equality_rhs: FloatArray,
    bounds: Bounds,
    tolerance: float,
) -> str | None:
    """Return a scaled primal-residual failure message, if any."""

    if not np.all(np.isfinite(candidate)):
        return "The final simplex candidate contains nonfinite values."
    lower_tolerance = tolerance * (1.0 + np.abs(bounds.lower) + np.abs(candidate))
    if np.any(candidate < bounds.lower - lower_tolerance):
        return "The final simplex candidate violates a lower bound."
    finite_upper = np.isfinite(bounds.upper)
    upper_tolerance = tolerance * (
        1.0 + np.abs(bounds.upper[finite_upper]) + np.abs(candidate[finite_upper])
    )
    if np.any(candidate[finite_upper] > bounds.upper[finite_upper] + upper_tolerance):
        return "The final simplex candidate violates an upper bound."
    if inequality_matrix.size:
        residual = inequality_matrix @ candidate - inequality_rhs
        scale = tolerance * (
            1.0 + np.abs(inequality_rhs) + np.abs(inequality_matrix) @ np.abs(candidate)
        )
        if np.any(residual > scale):
            return "The final simplex candidate violates an inequality constraint."
    if equality_matrix.size:
        residual = np.abs(equality_matrix @ candidate - equality_rhs)
        scale = tolerance * (
            1.0 + np.abs(equality_rhs) + np.abs(equality_matrix) @ np.abs(candidate)
        )
        if np.any(residual > scale):
            return "The final simplex candidate violates an equality constraint."
    return None


def solve_quadratic_program(
    program: QuadraticProgram,
    initial_design: object,
    *,
    options: ActiveSetOptions | None = None,
) -> QuadraticProgrammingResult:
    """Solve a convex QP with a feasible-start active-set method.

    Parameters
    ----------
    program : QuadraticProgram
        Convex quadratic coefficients, affine constraints, and variable bounds.
    initial_design : object
        Initial design point or sample-major starting population.
    options : ActiveSetOptions | None
        Active-set iteration budget, feasibility/Lagrange tolerances, and
        tableau retention/printing controls; :class:`ActiveSetOptions` defaults
        are used when omitted.

    Returns
    -------
    QuadraticProgrammingResult
        Optimal design/objective, final multipliers and active inequalities,
        termination data, and tableau history when retained.

    """

    options = ActiveSetOptions() if options is None else options
    dimension = program.bounds.dimension
    program_inequality, program_inequality_rhs, equality_matrix, _ = _constraints(program)
    initial = np.asarray(initial_design, dtype=np.float64).reshape(-1)
    if initial.size != dimension:
        raise ValueError("initial_design has incompatible dimension.")
    initial = _repair_feasible_start(program, initial, options.tolerance)
    inequality_matrix = np.vstack(
        (
            program_inequality,
            np.eye(dimension),
            -np.eye(dimension),
        )
    )
    inequality_rhs = np.concatenate(
        (program_inequality_rhs, program.bounds.upper, -program.bounds.lower)
    )
    active = np.abs(inequality_matrix @ initial - inequality_rhs) <= options.tolerance
    current = initial.copy()
    history: list[IterationRecord] = []
    equality_multipliers = np.zeros(equality_matrix.shape[0])
    inequality_multipliers = np.zeros(inequality_matrix.shape[0])
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    hessian = program.quadratic + program.quadratic.T
    for iteration in range(1, options.max_iterations + 1):
        active_matrix = inequality_matrix[active]
        constraints = np.vstack((equality_matrix, active_matrix))
        gradient = hessian @ current + program.linear
        if constraints.size:
            kkt = np.block(
                [
                    [hessian, constraints.T],
                    [constraints, np.zeros((constraints.shape[0], constraints.shape[0]))],
                ]
            )
            rhs = np.concatenate((-gradient, np.zeros(constraints.shape[0])))
        else:
            kkt = hessian
            rhs = -gradient
        try:
            solution = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
        except np.linalg.LinAlgError as error:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = str(error)
            break
        direction = solution[:dimension]
        null_descent = np.linalg.norm(kkt @ solution - rhs) > options.tolerance * (
            1.0 + np.linalg.norm(rhs)
        )
        if null_descent:
            tangent = null_space(constraints) if constraints.size else np.eye(dimension)
            null_hessian = null_space(tangent.T @ hessian @ tangent)
            null_directions = tangent @ null_hessian
            direction = -(null_directions @ (null_directions.T @ gradient))
            if np.linalg.norm(direction) <= options.tolerance:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The active-set KKT system has an unresolved residual."
                break
        multipliers = solution[dimension:]
        equality_count = equality_matrix.shape[0]
        equality_multipliers = multipliers[:equality_count]
        inequality_multipliers[:] = 0.0
        inequality_multipliers[active] = multipliers[equality_count:]
        step_size = np.inf if null_descent else 1.0
        if np.linalg.norm(direction) <= options.tolerance:
            active_negative = active & (inequality_multipliers < -options.lagrange_tolerance)
            if np.any(active_negative):
                remove = int(np.argmin(inequality_multipliers))
                active[remove] = False
                step_size = 0.0
                next_point = current.copy()
            else:
                status = OptimizationStatus.OPTIMAL
                message = "Karush--Kuhn--Tucker conditions are satisfied."
                next_point = current.copy()
        else:
            inactive = ~active
            denominator = inequality_matrix[inactive] @ direction
            residual = inequality_rhs[inactive] - inequality_matrix[inactive] @ current
            ratios = np.full(denominator.shape, np.inf)
            blocking = denominator > options.tolerance
            ratios[blocking] = residual[blocking] / denominator[blocking]
            if ratios.size and np.min(ratios) < step_size:
                local_index = int(np.argmin(ratios))
                step_size = max(0.0, float(ratios[local_index]))
                inactive_indices = np.flatnonzero(inactive)
                active[int(inactive_indices[local_index])] = True
            if not np.isfinite(step_size):
                status = OptimizationStatus.UNBOUNDED
                message = "A feasible Hessian-null-space descent ray is unbounded."
                break
            next_point = current + step_size * direction
        objective = float(
            next_point @ program.quadratic @ next_point
            + program.linear @ next_point
            + program.constant
        )
        if options.save_tableau:
            history.append(
                IterationRecord(
                    iteration=iteration,
                    best_x=next_point.copy(),
                    best_fun=objective,
                )
            )
        if options.print_tableau:
            active_indices = np.flatnonzero(active).tolist()
            print(
                f"active-set iteration {iteration}: objective={objective:.12g}, "
                f"active={active_indices}"
            )
        current = next_point
        if status is OptimizationStatus.OPTIMAL:
            break
    final_fun = float(
        current @ program.quadratic @ current + program.linear @ current + program.constant
    )

    def objective_callback(points: FloatArray) -> FloatArray:
        """Evaluate the quadratic objective for the solver.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.

        Returns
        -------
        ndarray of shape (n_samples,)
            Quadratic objective value for every sample-major point.

        """
        return np.asarray(
            np.einsum("ij,jk,ik->i", points, program.quadratic, points)
            + points @ program.linear
            + program.constant,
            dtype=np.float64,
        )

    problem = OptimizationProblem(
        objective=objective_callback,
        initial_design=initial,
        bounds=program.bounds,
        name="quadratic_program",
    )
    return QuadraticProgrammingResult(
        problem=problem,
        x=current.copy(),
        fun=final_fun,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=message,
        n_iterations=iteration,
        counts=EvaluationCounts(),
        initial_x=initial.copy(),
        initial_fun=float(
            initial @ program.quadratic @ initial + program.linear @ initial + program.constant
        ),
        history=tuple(history),
        inequality_multipliers=inequality_multipliers,
        equality_multipliers=equality_multipliers,
        active_inequalities=active.copy(),
    )


def _repair_feasible_start(
    program: QuadraticProgram, initial: FloatArray, tolerance: float
) -> FloatArray:
    """Project an infeasible quadratic-program start toward linear feasibility."""
    inequality_matrix, inequality_rhs, equality_matrix, equality_rhs = _constraints(program)
    clipped = np.clip(initial, program.bounds.lower, program.bounds.upper)
    inequality_ok = not inequality_matrix.size or np.all(
        inequality_matrix @ clipped <= inequality_rhs + tolerance
    )
    equality_ok = not equality_matrix.size or np.all(
        np.abs(equality_matrix @ clipped - equality_rhs) <= tolerance
    )
    if inequality_ok and equality_ok:
        return clipped
    feasibility = linprog(
        np.zeros(program.bounds.dimension),
        A_ub=inequality_matrix if inequality_matrix.size else None,
        b_ub=inequality_rhs if inequality_rhs.size else None,
        A_eq=equality_matrix if equality_matrix.size else None,
        b_eq=equality_rhs if equality_rhs.size else None,
        bounds=list(zip(program.bounds.lower, program.bounds.upper, strict=True)),
        method="highs",
    )
    if not feasibility.success or feasibility.x is None:
        raise ValueError("quadratic program is infeasible; no feasible active-set start exists.")
    return np.asarray(feasibility.x, dtype=np.float64)


def _constraints(
    program: LinearProgram | QuadraticProgram,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return normalized constraint arrays established by the dataclass constructor."""

    inequality_matrix = program.inequality_matrix
    inequality_rhs = program.inequality_rhs
    equality_matrix = program.equality_matrix
    equality_rhs = program.equality_rhs
    if (
        inequality_matrix is None
        or inequality_rhs is None
        or equality_matrix is None
        or equality_rhs is None
    ):
        raise RuntimeError("program constraint arrays were not normalized.")
    return inequality_matrix, inequality_rhs, equality_matrix, equality_rhs
