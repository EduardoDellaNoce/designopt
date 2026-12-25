# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Estimate a front by solving scalar problems with different tradeoffs.

The payoff table contains the objective vector from minimizing each objective
in turn. Its column minima estimate the ideal point. The worst values among
its nondominated rows estimate the nadir point. A local minimum can bias either
estimate. Every transformation retains the original bounds and constraints.

The epsilon-constraint method minimizes one objective and limits the others
on a grid between these estimates. Chebyshev scalarization minimizes the
largest weighted deviation from the ideal. Achievement scalarization compares
deviations to aspiration levels and divides by the weights. Both use an
epigraph, an extra variable t that bounds every scaled deviation from above.
This keeps smooth objectives smooth at ties. A positive augmentation rewards
improvement even in objectives that do not attain the maximum.

An exact global minimum for epsilon constraints or positive-weight Chebyshev
is weakly Pareto optimal. No feasible design improves every objective strictly.
Positive weights and positive Chebyshev augmentation give proper Pareto
optimality because the possible tradeoff ratios are bounded. Numerical local
runs establish neither theorem. Only dominance among observed feasible rows
is tested. Normal boundary intersection can even generate dominated designs.

References
----------
Haimes, Lasdon and Wismer (1971), Steuer and Choo (1983), Wierzbicki (1980),
and Miettinen (1999), Nonlinear Multiobjective Optimization, chapters 3 and 4.

Examples
--------
>>> import numpy as np
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: np.column_stack((x[:, 0], 1 - x[:, 0])), [0.2], [0], [1])
>>> options = ScalarizedParetoFrontOptions(partitions=2)
>>> front = scalarized_pareto_front(problem, options=options)
>>> np.allclose(front.ideal, [0, 0], atol=1e-6)
True
>>> bool(np.any(np.isclose(front.pareto_designs[:, 0], 0.5)))
True
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.methods._local_run import _run_local, _validate_local_solver
from designoptpy.point.methods.multiobjective import (
    ideal_point,
    nadir_estimate,
    reference_directions,
)
from designoptpy.point.methods.pareto_search import _front_change, _objective_values
from designoptpy.point.problem import (
    DEFAULT_CONSTRAINT_TOLERANCE,
    Bounds,
    ConstraintValues,
    NonlinearConstraints,
    OptimizationProblem,
    _as_real_scalar,
    _normalize_real_fields,
)
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
    ParetoIteration,
    _retain_history,
)
from designoptpy.point.workflow_dispatch import SolverOptions


def _values(
    problem: OptimizationProblem, points: FloatArray, n_objectives: int | None
) -> FloatArray:
    """Check the objective width before broadcasting any scalarization parameters."""
    values = _objective_values(problem, points)
    if values.shape[1] < 2:
        raise ValueError("Scalarization requires at least two objective columns.")
    if n_objectives is not None and values.shape[1] != n_objectives:
        raise ValueError(f"Expected {n_objectives} objective columns.")
    return values


@dataclass(frozen=True, slots=True, eq=False)
class _ScalarObjective:
    """Select a payoff column or use the auxiliary coordinate."""

    problem: OptimizationProblem
    n_objectives: int | None
    primary: int | None = None
    maximize: bool = False
    augmentation: Callable[[FloatArray], FloatArray] | None = None

    def __call__(self, points: FloatArray) -> FloatArray:
        if self.primary is not None:
            return _values(self.problem, points, self.n_objectives)[:, self.primary]
        score = -points[:, -1] if self.maximize else points[:, -1]
        if self.augmentation is None:
            return score
        values = _values(self.problem, points[:, :-1], self.n_objectives)
        with np.errstate(over="ignore", invalid="ignore"):
            augmented = score + self.augmentation(values)
        if not np.all(np.isfinite(augmented)):
            raise ValueError("The augmented objective exceeds float64 range.")
        return augmented


@dataclass(frozen=True, slots=True, eq=False)
class _ExtraConstraints:
    """Append scalarization residuals to the original nonlinear groups."""

    problem: OptimizationProblem
    n_objectives: int | None
    residuals: Callable[[FloatArray, FloatArray], FloatArray]
    equality: bool = False

    def __call__(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        width = self.problem.bounds.dimension
        designs = points[:, :width]
        values = _values(self.problem, designs, self.n_objectives)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            extra = self.residuals(values, points[:, width:])
        if not np.all(np.isfinite(extra)):
            raise ValueError("Scalarization residuals exceed float64 range.")
        source = self.problem.constraints
        original = (
            ConstraintValues.empty(len(points)) if source is None else source.evaluate(designs)
        )
        if self.equality:
            return original.inequality, np.column_stack((original.equality, extra))
        return np.column_stack((original.inequality, extra)), original.equality

    def constraints(self) -> NonlinearConstraints:
        """Keep the original nonlinear tolerance on the combined groups."""
        source = self.problem.constraints
        tolerance = DEFAULT_CONSTRAINT_TOLERANCE if source is None else source.tolerance
        return NonlinearConstraints(combined=self, tolerance=tolerance)


def _epigraph_problem(
    problem: OptimizationProblem,
    *,
    residuals: Callable[[FloatArray, FloatArray], FloatArray],
    equality: bool = False,
    maximize: bool = False,
    augmentation: Callable[[FloatArray], FloatArray] | None = None,
    n_objectives: int | None = None,
) -> OptimizationProblem:
    """Append a free coordinate t and residuals computed from F(x) and the t column."""
    linear = problem.linear_constraints
    if linear is not None:
        assert linear.inequality_matrix is not None and linear.equality_matrix is not None
        linear = replace(
            linear,
            dimension=linear.dimension + 1,
            inequality_matrix=np.pad(linear.inequality_matrix, ((0, 0), (0, 1))),
            equality_matrix=np.pad(linear.equality_matrix, ((0, 0), (0, 1))),
        )
    return replace(
        problem,
        objective=_ScalarObjective(
            problem, n_objectives, maximize=maximize, augmentation=augmentation
        ),
        initial_design=np.column_stack(
            (problem.initial_design, np.zeros(len(problem.initial_design)))
        ),
        bounds=Bounds(
            np.append(problem.bounds.lower, -np.inf), np.append(problem.bounds.upper, np.inf)
        ),
        linear_constraints=linear,
        constraints=_ExtraConstraints(problem, n_objectives, residuals, equality).constraints(),
    )


@dataclass(frozen=True, slots=True, eq=False)
class _EpsilonLimits(ImmutableArrayRecord):
    primary: int
    epsilon: FloatArray

    def __call__(self, values: FloatArray, auxiliary: FloatArray) -> FloatArray:
        return np.delete(values, self.primary, axis=1) - self.epsilon


def epsilon_constraint_problem(
    problem: OptimizationProblem, epsilon: ArrayLike, *, primary: int = 0
) -> OptimizationProblem:
    """Minimize one objective subject to limits on all other objectives.

    Parameters
    ----------
    problem : OptimizationProblem
        Vector minimization problem with finite objectives.
    epsilon : array_like
        Finite upper limits in objective order, omitting the primary objective.
    primary : int, default=0
        Zero-based index of the objective to minimize.

    Returns
    -------
    OptimizationProblem
        Scalar problem with one extra nonlinear inequality per limit. The limits
        use the original nonlinear tolerance or its default.

    Raises
    ------
    TypeError, ValueError
        The limits are not a nonempty finite vector or the index is invalid.
        Evaluation checks that the objective count equals the number of limits plus one.
    """
    limits = as_float_array(epsilon, name="epsilon", ndim=1)
    if not limits.size or not np.all(np.isfinite(limits)):
        raise ValueError("epsilon must be a nonempty finite vector.")
    primary = validate_integer(primary, "primary", minimum=0)
    if primary > limits.size:
        raise ValueError("primary must be a valid objective index.")
    count = len(limits) + 1
    extra = _ExtraConstraints(problem, count, _EpsilonLimits(primary, limits))
    return replace(
        problem,
        objective=_ScalarObjective(problem, count, primary),
        constraints=extra.constraints(),
    )


@dataclass(frozen=True, slots=True, eq=False)
class _WeightedDeviation(ImmutableArrayRecord):
    reference: FloatArray
    weights: FloatArray
    augmentation: float
    achievement: bool

    def residuals(self, values: FloatArray, t: FloatArray) -> FloatArray:
        deviations = values - self.reference
        scaled = deviations / self.weights if self.achievement else deviations * self.weights
        return scaled - t

    def penalty(self, values: FloatArray) -> FloatArray:
        terms = (
            (values - self.reference) / self.weights if self.achievement else values * self.weights
        )
        return self.augmentation * np.sum(terms, axis=1)


def _weighted_problem(
    problem: OptimizationProblem,
    reference: ArrayLike,
    weights: ArrayLike,
    augmentation: float,
    *,
    achievement: bool,
) -> OptimizationProblem:
    name = "reference" if achievement else "ideal"
    target = as_float_array(reference, name=name, ndim=1)
    if target.size < 2 or not np.all(np.isfinite(target)):
        raise ValueError(f"{name} must hold at least two finite values.")
    factors = as_float_array(weights, name="weights", ndim=1)
    if factors.shape != target.shape or not np.all(np.isfinite(factors) & (factors > 0)):
        raise ValueError("weights must hold one positive finite value per objective.")
    rho = _as_real_scalar(augmentation, name="augmentation")
    if not np.isfinite(rho) or rho < 0:
        raise ValueError("augmentation must be finite and nonnegative.")
    model = _WeightedDeviation(target, factors, rho, achievement)
    return _epigraph_problem(
        problem,
        residuals=model.residuals,
        augmentation=model.penalty if rho else None,
        n_objectives=len(target),
    )


def chebyshev_problem(
    problem: OptimizationProblem,
    ideal: ArrayLike,
    weights: ArrayLike,
    *,
    augmentation: float = 1e-4,
) -> OptimizationProblem:
    """Minimize t plus a weighted sum under weighted upper bounds.

    Parameters
    ----------
    problem : OptimizationProblem
        Vector minimization problem with finite objectives.
    ideal : array_like
        Finite estimated minima, one per objective.
    weights : array_like
        Positive finite multipliers, one per objective.
    augmentation : float, default=1e-4
        Finite nonnegative multiplier of the weighted sum.

    Returns
    -------
    OptimizationProblem
        Minimize ``t + augmentation * sum(weights * F)`` subject to
        ``weights * (F - ideal) <= t``. The last coordinate t is free and starts at zero.

    Raises
    ------
    TypeError, ValueError
        A parameter has the wrong shape or domain. Evaluation checks the objective count.
    """
    return _weighted_problem(problem, ideal, weights, augmentation, achievement=False)


def achievement_problem(
    problem: OptimizationProblem,
    reference: ArrayLike,
    weights: ArrayLike,
    *,
    augmentation: float = 1e-4,
) -> OptimizationProblem:
    """Minimize the augmented achievement scalarizing function with an epigraph.

    Parameters
    ----------
    problem : OptimizationProblem
        Vector minimization problem with finite objectives.
    reference : array_like
        Finite aspiration levels, one per objective.
    weights : array_like
        Positive finite divisors, one per objective. Smaller values give more emphasis.
    augmentation : float, default=1e-4
        Finite nonnegative multiplier of the sum of scaled deviations.

    Returns
    -------
    OptimizationProblem
        For ``d = (F - reference) / weights``, minimize ``t + augmentation * sum(d)``
        subject to ``d <= t``. The last coordinate t is free and starts at zero.

    Raises
    ------
    TypeError, ValueError
        A parameter has the wrong shape or domain. Evaluation checks the objective count.
    """
    return _weighted_problem(problem, reference, weights, augmentation, achievement=True)


@dataclass(frozen=True, slots=True, eq=False)
class ScalarizedParetoFrontOptions(ImmutableArrayRecord):
    """Control the payoff table and the scalarization grid.

    Attributes
    ----------
    method : str, default="chebyshev"
        "epsilon-constraint", "chebyshev", "achievement" or "normal-boundary-intersection".
    local_solver : str, default="scipy-minimize"
        Registered local solver for all payoff and tradeoff problems.
    local_options : SolverOptions | None, default=None
        Options for each local run. None uses the solver defaults.
    partitions : int, default=8
        Positive number of intervals per epsilon axis or simplex edge.
        Tradeoff: a coarse grid costs fewer solves and can miss tradeoffs.
    primary : int, default=0
        Zero-based objective index for epsilon constraints.
    reference : FloatArray | None, default=None
        Finite aspiration levels for achievement scalarization, one per objective.
        None uses the estimated ideal.
    weight_floor : float, default=1e-6
        Positive lower limit below one for Chebyshev and achievement weights.
        Replaces small lattice coordinates before forming the scalarization.
    augmentation : float, default=1e-4
        Finite nonnegative multiplier in Chebyshev and achievement scalarization.
    max_iterations : int | None, default=None
        Nonnegative cap on local runs, including payoff runs. None uses the full grid.
    max_evaluations : int | None, default=None
        Nonnegative cap on original objective and nonlinear constraint rows.
        None leaves the problem budget unchanged.
    history_stride : int, default=1
        Keep the first, latest and every k-th iteration. At least one.
    history_limit : int | None, default=None
        Retain at most this many recent records. At least one. None has no limit.
    stop_callback : callable | None, default=None
        Takes a ScalarizedParetoIteration after each run. True stops the driver.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type or value.
    """

    method: str = "chebyshev"
    local_solver: str = "scipy-minimize"
    local_options: SolverOptions | None = None
    partitions: int = 8
    primary: int = 0
    reference: FloatArray | None = None
    weight_floor: float = 1e-6
    augmentation: float = 1e-4
    max_iterations: int | None = None
    max_evaluations: int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: Callable[[ScalarizedParetoIteration], bool] | None = None

    def __post_init__(self) -> None:
        """Validate grid choices before evaluating the model."""
        _normalize_real_fields(self)
        validate_integer(self.partitions, "partitions", minimum=1)
        validate_integer(self.primary, "primary", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if self.max_iterations is not None:
            validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        if not 0 < self.weight_floor < 1:
            raise ValueError("weight_floor must lie strictly between zero and one.")
        if not np.isfinite(self.augmentation) or self.augmentation < 0:
            raise ValueError("augmentation must be finite and nonnegative.")
        if self.reference is not None:
            target = as_float_array(self.reference, name="reference", ndim=1)
            if target.size < 2 or not np.all(np.isfinite(target)):
                raise ValueError("reference must hold at least two finite values.")
            object.__setattr__(self, "reference", target)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable or None.")
        methods = ("epsilon-constraint", "chebyshev", "achievement", "normal-boundary-intersection")
        object.__setattr__(self, "method", parse_choice(self.method, methods, name="method"))
        object.__setattr__(self, "local_solver", _validate_local_solver(self.local_solver))
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ScalarizedSubproblem(ImmutableArrayRecord):
    """Keep local evidence and the original observation for one scalar solve.

    Attributes
    ----------
    method : str
        "payoff" or the scalarization name.
    parameters : FloatArray
        One-hot payoff selector, epsilon limits, weights or simplex coordinates.
    result : OptimizationResult
        Local result, including status and costs in transformed callback rows.
    local_counts_complete : bool
        False if the original model budget interrupted a transformed callback.
        Local callback counts include the attempt. Internal work can be incomplete.
    objectives : FloatArray | None
        Original objective vector at the returned design. None without a complete
        observation of a feasible scalar solution.
    constraints : ConstraintValues | None
        Original constraint rows paired with the objectives. None without them.
    dominated_by_archive : bool
        True if an archive row dominates this feasible observation. False for
        duplicate rows and for runs without a feasible observation.
    gap : float | None
        Finite nonnegative scalar gap if the solver supplies one. None otherwise.
    """

    method: str
    parameters: FloatArray
    result: OptimizationResult
    local_counts_complete: bool
    objectives: FloatArray | None
    constraints: ConstraintValues | None
    dominated_by_archive: bool
    gap: float | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ScalarizedParetoIteration(ParetoIteration):
    """Record a local run and the archive after its observation.

    Attributes
    ----------
    method, parameters : str, FloatArray
        Scalarization and parameters as in :class:`ScalarizedSubproblem`.
    status : OptimizationStatus
        Stop reason of the local run.
    local_counts_complete : bool
        Whether all local runs so far have complete counts.
    """

    method: str
    parameters: FloatArray
    status: OptimizationStatus
    local_counts_complete: bool


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ScalarizedParetoFrontResult(MultiobjectiveOptimizationResult):
    """Return feasible tradeoffs and the evidence of every local run.

    A grid finished below both limits reports EVALUATIONS_COMPLETED even when local solves stalled.
    An exact tie with a limit reports that limit. The row limit takes precedence.
    A missing payoff row prevents the grid and gives INFEASIBLE if no feasible row
    was found, otherwise NUMERICAL_ERROR. The final population is the archive.

    Attributes
    ----------
    local_counts_complete : bool
        False if an interrupted run can omit derivatives or internal subproblems.
        Original model row and batch counts remain exact.
    payoff_table : FloatArray
        Square table in objective order. Missing rows contain NaN. Empty before
        the objective count is known.
    ideal, nadir : FloatArray | None
        Estimated lower and upper objective vectors. None for an incomplete table.
    subproblems : tuple[ScalarizedSubproblem, ...]
        All local runs, payoff first, including dominated and unsuccessful runs.
    archive_indices : IntArray
        Zero-based indices in ``subproblems`` in archive order. Repeated design
        and objective pairs keep their first observation.
    """

    local_counts_complete: bool
    payoff_table: FloatArray
    ideal: FloatArray | None
    nadir: FloatArray | None
    subproblems: tuple[ScalarizedSubproblem, ...]
    archive_indices: IntArray
    history: tuple[ScalarizedParetoIteration, ...]


def _with_model(local: OptimizationProblem, model: OptimizationProblem) -> OptimizationProblem:
    """Rebind a transformed problem to the original, uncounted model callbacks."""
    objective = local.objective
    assert isinstance(objective, _ScalarObjective)
    constraints = model.constraints
    if local.constraints is not None and isinstance(local.constraints.combined, _ExtraConstraints):
        constraints = replace(local.constraints.combined, problem=model).constraints()
    return replace(local, objective=replace(objective, problem=model), constraints=constraints)


def _restore_scalarized_callbacks(
    result: ScalarizedParetoFrontResult, problem: OptimizationProblem
) -> ScalarizedParetoFrontResult:
    """Remove the workflow loggers and counters inside retained scalarizations."""
    restored = []
    for row in result.subproblems:
        local = replace(row.result, problem=_with_model(row.result.problem, problem))
        restored.append(replace(row, result=local))
    return replace(result, subproblems=tuple(restored))


def _solve_subproblem(
    local: OptimizationProblem,
    caller_problem: OptimizationProblem,
    solver: str,
    options: SolverOptions | None,
) -> tuple[OptimizationResult, bool]:
    """Keep transformed attempts when the original model denies an inner batch."""
    # The shared accounting boundary rolls back a denied reservation. Here the
    # transformed callback already started before the original model refused it.
    objective_rows = constraint_rows = objective_batches = constraint_batches = 0

    def observe[T](
        callback: Callable[[FloatArray], T], objective: bool
    ) -> Callable[[FloatArray], T]:
        def evaluate(points: FloatArray) -> T:
            nonlocal objective_rows, constraint_rows, objective_batches, constraint_batches
            try:
                return callback(points)
            except EvaluationBudgetExceededError:
                if objective:
                    objective_rows += len(points)
                    objective_batches += 1
                else:
                    constraint_rows += len(points)
                    constraint_batches += 1
                raise

        return evaluate

    constraints = local.constraints
    if constraints is not None:
        constraints = replace(
            constraints,
            combined=None if constraints.combined is None else observe(constraints.combined, False),
            inequality=None
            if constraints.inequality is None
            else observe(constraints.inequality, False),
            equality=None if constraints.equality is None else observe(constraints.equality, False),
        )
    result = _run_local(
        replace(local, objective=observe(local.objective, True), constraints=constraints),
        local.initial_design,
        solver=solver,
        options=options,
        caller_problem=_with_model(local, caller_problem),
    ).result
    if not (objective_batches or constraint_batches):
        return result, True
    counts = result.counts
    counts = replace(
        counts,
        objective=counts.objective + objective_rows,
        objective_batches=None
        if counts.objective_batches is None
        else counts.objective_batches + objective_batches,
        constraints=counts.constraints + constraint_rows,
        constraint_batches=None
        if counts.constraint_batches is None
        else counts.constraint_batches + constraint_batches,
    )
    return replace(result, counts=counts), False


def _grid(
    problem: OptimizationProblem, payoff: FloatArray, options: ScalarizedParetoFrontOptions
) -> Iterator[tuple[str, FloatArray, OptimizationProblem]]:
    """Yield the payoff runs first. The caller fills each table row before advancing."""
    count = len(payoff)
    if not count:
        return
    for i, selector in enumerate(np.eye(count)):
        yield "payoff", selector, replace(problem, objective=_ScalarObjective(problem, count, i))
    if not np.all(np.isfinite(payoff)):
        return

    ideal = ideal_point(payoff)
    if options.method == "epsilon-constraint":
        lower = np.delete(ideal, options.primary)
        upper = np.delete(nadir_estimate(payoff), options.primary)
        fractions = np.linspace(0.0, 1.0, options.partitions + 1)
        axes = [
            (1 - fractions) * a + fractions * b if b > a else np.array([a])
            for a, b in zip(lower, upper, strict=True)
        ]
        for limits in product(*axes):
            epsilon = np.array(limits)
            yield (
                options.method,
                epsilon,
                epsilon_constraint_problem(problem, epsilon, primary=options.primary),
            )
        return

    for direction in reference_directions(count, options.partitions):
        if options.method == "normal-boundary-intersection":
            from designoptpy.point.methods.normal_boundary_intersection import (
                normal_boundary_intersection_problem,
            )

            yield (
                options.method,
                direction,
                normal_boundary_intersection_problem(problem, payoff, direction),
            )
            continue
        weights = np.maximum(direction, options.weight_floor)
        if options.method == "chebyshev":
            local = chebyshev_problem(problem, ideal, weights, augmentation=options.augmentation)
        else:
            reference = ideal if options.reference is None else options.reference
            local = achievement_problem(
                problem, reference, weights, augmentation=options.augmentation
            )
        yield options.method, weights, local


def _original_constraints(
    problem: OptimizationProblem, result: OptimizationResult, method: str, count: int
) -> ConstraintValues:
    """Keep the solver's witness when present. Remove only the appended residuals."""
    witness = getattr(result, "final_constraints", None)
    if not isinstance(witness, ConstraintValues):
        return problem.evaluate_constraints(result.point[: problem.bounds.dimension])
    if method == "payoff":
        return witness
    extra = count - 1 if method == "epsilon-constraint" else count
    equality = method == "normal-boundary-intersection"
    g = slice(None) if equality else slice(-extra)
    h = slice(-extra) if equality else slice(None)
    gt, ht = witness.inequality_tolerance, witness.equality_tolerance
    return ConstraintValues(
        witness.inequality[:, g],
        witness.equality[:, h],
        gt[g] if isinstance(gt, np.ndarray) else gt,
        ht[h] if isinstance(ht, np.ndarray) else ht,
    )


def _stack_constraints(rows: list[ConstraintValues]) -> ConstraintValues | None:
    """Preserve the per-source tolerances of each archived observation."""
    if not rows:
        return None
    return ConstraintValues(
        np.vstack([row.inequality for row in rows]),
        np.vstack([row.equality for row in rows]),
        rows[0].inequality_tolerance,
        rows[0].equality_tolerance,
    )


def scalarized_pareto_front(
    problem: OptimizationProblem,
    *,
    method: str | None = None,
    solver: str | None = None,
    options: ScalarizedParetoFrontOptions | None = None,
) -> ScalarizedParetoFrontResult:
    """Estimate nondominated tradeoffs from a payoff table and scalar subproblems.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one starting design and at least two finite minimized
        objectives. Callbacks must be deterministic and defined at every solver probe.
    method : str | None, default=None
        Override ``options.method``. None keeps the configured scalarization.
    solver : str | None, default=None
        Override ``options.local_solver``. The solver must support the transformed
        constraints and any unbounded auxiliary coordinate.
    options : ScalarizedParetoFrontOptions | None, default=None
        Grid and solver settings. None uses the defaults.

    Returns
    -------
    ScalarizedParetoFrontResult
        Archive and local evidence. Counts include the initial objective probe,
        objective rows inside constraints and the original observations after local runs.

    Raises
    ------
    TypeError, ValueError
        A solver, parameter, problem or callback does not meet its contract.
    """
    controls = ScalarizedParetoFrontOptions() if options is None else options
    if method is not None:
        controls = replace(controls, method=method)
    name = _validate_local_solver(
        controls.local_solver if solver is None else solver, controls.local_options
    )
    problem.require_continuous("scalarized_pareto_front")
    if len(problem.initial_design) != 1:
        raise ValueError("scalarized_pareto_front requires exactly one initial_design row.")
    capped = problem
    if controls.max_evaluations is not None:
        capped = with_row_cap(problem, controls.max_evaluations)
    result = _scalarized_pareto_front(capped, problem, name, controls)
    result = _check_grid_row_limit(result)
    return replace(result, problem=problem) if capped is not problem else result


def _check_grid_row_limit(result: ScalarizedParetoFrontResult) -> ScalarizedParetoFrontResult:
    """Check exact ties after counting original rows, including transformed constraints."""
    budget = result.problem.evaluation_budget
    if (
        budget is not None
        and result.counts.objective + result.counts.constraints == budget.total
        and result.status
        in (OptimizationStatus.EVALUATIONS_COMPLETED, OptimizationStatus.MAX_ITERATIONS)
    ):
        return replace(
            result,
            status=OptimizationStatus.MAX_EVALUATIONS,
            solver_status=OptimizationStatus.MAX_EVALUATIONS,
            message="The evaluation row limit was reached.",
        )
    return result


@account_evaluations
def _scalarized_pareto_front(
    problem: OptimizationProblem,
    caller_problem: OptimizationProblem,
    solver: str,
    options: ScalarizedParetoFrontOptions,
) -> ScalarizedParetoFrontResult:
    from designoptpy.point.methods.normal_boundary_intersection import _DegeneratePayoffError

    status = OptimizationStatus.EVALUATIONS_COMPLETED
    message = "Completed the payoff table and scalarization grid."
    history: list[ScalarizedParetoIteration] = []
    runs: list[ScalarizedSubproblem] = []
    indices: list[int] = []
    witnesses: list[ConstraintValues] = []
    dimension = problem.bounds.dimension
    designs = np.empty((0, dimension))
    count = 0
    if options.max_iterations == 0:
        status = OptimizationStatus.MAX_ITERATIONS
        message = "No local runs allowed."
    else:
        try:
            count = _values(problem, problem.initial_design, None).shape[1]
        except EvaluationBudgetExceededError:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "The budget denied the initial objective probe."
    if count and options.method == "epsilon-constraint" and options.primary >= count:
        raise ValueError("primary must be a valid objective index.")
    if (
        count
        and options.method == "achievement"
        and options.reference is not None
        and len(options.reference) != count
    ):
        raise ValueError("reference must hold one value per objective.")
    payoff = np.full((count, count), np.nan)
    objectives = np.empty((0, count))

    # Only the outer boundary knows the cost in original model rows. An evaluation
    # of t can cost no model row. One combined residual can call several callbacks.
    model = replace(problem, evaluation_budget=None)
    try:
        for method, parameters, local in _grid(model, payoff, options):
            if len(runs) == options.max_iterations:
                status = OptimizationStatus.MAX_ITERATIONS
                message = "Reached the local run limit."
                break
            result, complete_counts = _solve_subproblem(
                local, caller_problem, solver, options.local_options
            )
            if result.status == OptimizationStatus.MAX_EVALUATIONS:
                status = OptimizationStatus.MAX_EVALUATIONS
                message = "The evaluation budget interrupted a local run."

            # A local merit is insufficient to compare two scalarizations.
            point = result.point[:dimension]
            values = None
            constraints = None
            if result.feasible and np.isfinite(result.objective_value):
                try:
                    candidate = _values(problem, point[None, :], count)[0]
                    witness = _original_constraints(problem, result, method, count)
                    if witness.feasible()[0] and problem.domain_contains(point)[0]:
                        values, constraints = candidate, witness
                except EvaluationBudgetExceededError:
                    status = OptimizationStatus.MAX_EVALUATIONS
                    message = "The budget denied the original observation after a local run."
            gap = getattr(result, "gap", None)
            if gap is None:
                gap = getattr(result, "duality_gap", None)
            runs.append(
                ScalarizedSubproblem(
                    method=method,
                    parameters=parameters,
                    result=result,
                    local_counts_complete=complete_counts,
                    objectives=values,
                    constraints=constraints,
                    dominated_by_archive=False,
                    gap=gap if gap is not None and np.isfinite(gap) and gap >= 0 else None,
                )
            )

            # Archive rows already passed pairwise dominance. Only the new
            # observation can remove them. A duplicate keeps its first witness.
            previous = objectives
            if values is not None and constraints is not None:
                if method == "payoff":
                    payoff[len(runs) - 1] = values
                dominates = np.all(objectives <= values, axis=1) & np.any(
                    objectives < values, axis=1
                )
                duplicate = np.all(designs == point, axis=1) & np.all(objectives == values, axis=1)
                if not np.any(dominates | duplicate):
                    removed = np.all(values <= objectives, axis=1) & np.any(
                        values < objectives, axis=1
                    )
                    for position in np.flatnonzero(removed)[::-1]:
                        indices.pop(position)
                        witnesses.pop(position)
                    designs = np.vstack((designs[~removed], point))
                    objectives = np.vstack((objectives[~removed], values))
                    indices.append(len(runs) - 1)
                    witnesses.append(constraints)
            archive = _stack_constraints(witnesses)
            history.append(
                ScalarizedParetoIteration(
                    iteration=len(runs),
                    method=method,
                    parameters=parameters,
                    status=result.status,
                    local_counts_complete=complete_counts,
                    offspring=point[None, :] if values is not None else designs[:0],
                    offspring_objectives=values[None, :] if values is not None else objectives[:0],
                    population=designs,
                    population_objectives=objectives,
                    population_violations=(
                        archive.total_violation() if archive is not None else np.empty(0)
                    ),
                    nondominated=np.ones(len(indices), dtype=bool),
                    pareto_designs=designs,
                    pareto_objectives=objectives,
                    front_change=_front_change(previous, objectives),
                    stall_iterations=0,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "The stop callback ended the scalarization grid."
                break
            if status == OptimizationStatus.MAX_EVALUATIONS:
                break
            if len(runs) == count == options.max_iterations and np.all(np.isfinite(payoff)):
                status = OptimizationStatus.MAX_ITERATIONS
                message = "Reached the local run limit before generating the grid."
                break
    except _DegeneratePayoffError as error:
        status = OptimizationStatus.NUMERICAL_ERROR
        message = str(error)

    complete = bool(count and np.all(np.isfinite(payoff)))
    if not complete and status == OptimizationStatus.EVALUATIONS_COMPLETED:
        status = OptimizationStatus.NUMERICAL_ERROR if indices else OptimizationStatus.INFEASIBLE
        message = "The payoff runs did not supply a feasible observation for every objective."
    if status == OptimizationStatus.EVALUATIONS_COMPLETED and len(runs) == options.max_iterations:
        status = OptimizationStatus.MAX_ITERATIONS
        message = "The final subproblem used the last allowed local run."
    # Equal objectives cannot dominate each other. When a later point displaces
    # one observation, every duplicate of that observation is also dominated.
    retained = {tuple(row) for row in objectives}
    for i, row in enumerate(runs):
        if row.objectives is not None and tuple(row.objectives) not in retained:
            runs[i] = replace(row, dominated_by_archive=True)
    costs = [row.result.counts for row in runs]
    archive = _stack_constraints(witnesses)
    return ScalarizedParetoFrontResult(
        problem=problem,
        pareto_designs=designs,
        pareto_objectives=objectives,
        status=status,
        success=False,
        message=message,
        n_iterations=len(runs),
        history=tuple(history),
        counts=EvaluationCounts(
            gradient=None
            if any(c.gradient is None for c in costs)
            else sum(c.gradient or 0 for c in costs),
            hessian=None
            if any(c.hessian is None for c in costs)
            else sum(c.hessian or 0 for c in costs),
            hessian_vector_products=sum(c.hessian_vector_products for c in costs),
            subproblems=sum(1 + c.subproblems for c in costs),
        ),
        final_population=designs,
        final_population_objectives=objectives,
        final_population_constraints=archive,
        constraint_violation=None if archive is None else float(np.max(archive.violation(0.0))),
        qualification_available=bool(indices) or status != OptimizationStatus.MAX_EVALUATIONS,
        initial_feasible_design=problem.initial_design,
        local_counts_complete=all(run.local_counts_complete for run in runs),
        payoff_table=payoff,
        ideal=ideal_point(payoff) if complete else None,
        nadir=nadir_estimate(payoff) if complete else None,
        subproblems=tuple(runs),
        archive_indices=np.array(indices, dtype=np.int64),
    )
