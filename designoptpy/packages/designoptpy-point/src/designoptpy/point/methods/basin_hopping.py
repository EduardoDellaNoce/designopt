# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Basin hopping by Monte Carlo minimization.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

A basin consists of starts that lead a local solver to the same minimum.
Li and Scheraga (1987) combined local minimization with Metropolis sampling.
Wales and Doye (1997) viewed the resulting search as motion across a staircase.
Each stair has the value of the minimum reached from that basin. A move between
minima then depends on their difference in value, even across a high barrier.

The method first minimizes from the supplied design. Each hop adds an independent
uniform displacement to each coordinate of the current endpoint, clips to the
bounds and minimizes again. A fresh observation scores the endpoint under the
outer merit policy. With feasible-first selection, a smaller constraint excess
wins and a larger one loses. For equal excess or scalar-merit selection, the
Metropolis test accepts a nonincrease and accepts an increase d with probability
``exp(-d / T)`` at temperature T. A high acceptance rate increases the step size
to explore farther. A low rate decreases it.

The staircase model assumes repeatable evaluations and reliable local solves.
A truncated solve can still supply an endpoint. Its status and stationarity
evidence apply only to that solve. The best observed endpoint can differ from
the current one and gives no certificate of global optimality.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0]**2 - 1.0)**2, [-0.8], [-2.0], [2.0])
>>> result = basin_hopping(
...     problem, options=BasinHoppingOptions(max_iterations=3, step_size=2.0, rng=3))
>>> result.objective_value < 1e-10
True
>>> len(result.local_runs), result.success
(4, False)
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace
from sys import float_info

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._gradient import _single_initial_point
from designoptpy.point.methods._local_run import LocalRunRecord, _run_local, _validate_local_solver
from designoptpy.point.methods.population import _evaluate_batch, _selection_excess
from designoptpy.point.options import (
    ConstraintSelection,
    _validate_constraint_selection,
    _validate_rng,
)
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    ObjectiveEvaluation,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)
from designoptpy.point.workflow_dispatch import SolverOptions


@dataclass(frozen=True, slots=True, eq=False)
class BasinHoppingOptions(ImmutableArrayRecord):
    """Controls for :func:`basin_hopping`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    local_solver : str, default="limited-memory-bfgs"
        Registered scalar solver with ``local=True``.
    local_options : SolverOptions | None, default=None
        Options for each local solve, including its own merit policy and random seed.
        None selects the local solver defaults.
    max_iterations : int, default=100
        Maximum hops after the initial local solve, at least 0.
    max_evaluations : int, default=100000
        Maximum combined objective and nonlinear constraint rows, at least 0.
        Each local solve leaves room for one complete outer observation.
    step_size : float, default=0.5
        Positive finite initial half-width of the uniform step in each coordinate.
    temperature : float, default=1.0
        Finite and nonnegative, in merit units. Zero rejects all increases.
    target_acceptance_rate : float, default=0.5
        Target fraction of hops accepted per interval, strictly between 0 and 1.
    adaptation_interval : int, default=10
        Number of hops per adjustment, at least 1.
    step_factor : float, default=0.9
        Factor strictly between 0 and 1. Below target, multiply the step by this
        factor. Above target, divide by it. At target, keep the step.
    constraint_selection : {"feasible-first", "scalar-merit"}, default="feasible-first"
        Compare tolerance-adjusted constraint excess first or use merit alone.
        The local solver handles its own constraints.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Outer scalarization and merit terms. Merit terms require scalar-merit selection.
    rng : Generator | int | None, default=None
        NumPy generator or nonnegative seed for the hops. None uses system entropy.
    retain_evaluations : bool, default=False
        Keep outer merit decompositions in the history. This also runs penalty
        and barrier policies with zero penalty constant.
    history_stride : int, default=1
        Keep the first, latest and every such hop, at least 1.
    history_limit : int | None, default=None
        Keep this many recent records, at least 1. None keeps all retained records.
        Neither history setting drops local runs.
    stop_callback : StopCallback | None, default=None
        Called after each completed hop. True stops the outer search.

    Raises
    ------
    TypeError, ValueError
        A field violates its type, domain or combination rule.
    """

    local_solver: str = "limited-memory-bfgs"
    local_options: SolverOptions | None = None
    max_iterations: int = 100
    max_evaluations: int = 100_000
    step_size: float = 0.5
    temperature: float = 1.0
    target_acceptance_rate: float = 0.5
    adaptation_interval: int = 10
    step_factor: float = 0.9
    constraint_selection: ConstraintSelection = "feasible-first"
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    retain_evaluations: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check domains and local solver compatibility before any draws or evaluations."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.adaptation_interval, "adaptation_interval", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not math.isfinite(self.step_size) or self.step_size <= 0.0:
            raise ValueError("step_size must be finite and positive.")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError("temperature must be finite and nonnegative.")
        if not 0.0 < self.target_acceptance_rate < 1.0:
            raise ValueError("target_acceptance_rate must be strictly between 0 and 1.")
        if not 0.0 < self.step_factor < 1.0:
            raise ValueError("step_factor must be strictly between 0 and 1.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        _validate_rng(self.rng)
        object.__setattr__(
            self, "local_solver", _validate_local_solver(self.local_solver, self.local_options)
        )
        object.__setattr__(
            self,
            "constraint_selection",
            _validate_constraint_selection(self.constraint_selection, self.evaluation),
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BasinHoppingIteration(IterationRecord):
    """One hop and the current endpoint after the acceptance test.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    trial_objective_value : float
        Outer merit of the endpoint from ``local_runs[iteration]``.
        Positive infinity marks an unavailable score, including an invalid local endpoint.
    acceptance_probability : float
        Probability of accepting the trial, in [0, 1].
    accepted : bool
        True if the trial became the current endpoint.
    step_size : float
        Displacement half-width used for this hop.
    acceptance_rate : float
        Fraction accepted since the previous adjustment, including this hop.
    best_run_index : int | None
        Index of the best finite endpoint so far, or None without one.
    """

    trial_objective_value: float
    acceptance_probability: float
    accepted: bool
    step_size: float
    acceptance_rate: float
    best_run_index: int | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BasinHoppingResult(OptimizationResult):
    """Best observed basin and the evidence from each local solve.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The initial point is the endpoint of the first local solve. When the budget
    admits only one observation, the search scores the supplied start alone.
    Without a complete outer observation the start has NaN merit. An infinite
    merit or out-of-bounds endpoint from the initial local solve stops the search
    with NO_FINITE_CANDIDATE. Later such endpoints count as rejected hops.

    Attributes
    ----------
    local_runs : tuple[LocalRunRecord, ...]
        Initial local solve followed by each attempted hop, including incomplete runs.
        Each run counts as one subproblem in addition to its own subproblems.
    best_run_index : int | None
        Earliest local run with the best finite outer score. None without such a run.
    final_constraints : ConstraintValues | None
        Residuals from the returned outer observation, or None without an observation.
    """

    local_runs: tuple[LocalRunRecord, ...]
    best_run_index: int | None
    final_constraints: ConstraintValues | None
    history: tuple[BasinHoppingIteration, ...] = ()

    @property
    def best_run(self) -> LocalRunRecord | None:
        """Return the best local run with its own status, or None without a finite score."""
        return None if self.best_run_index is None else self.local_runs[self.best_run_index]


@dataclass(frozen=True, slots=True)
class _Endpoint:
    """One outer observation and its source in the local run sequence."""

    point: FloatArray
    value: float
    excess: float
    constraints: ConstraintValues | None
    evaluation: ObjectiveEvaluation | None
    run_index: int | None


def _acceptance_probability(current: _Endpoint, trial: _Endpoint, temperature: float) -> float:
    """Compare constraint excesses before the Metropolis test on finite merits."""
    if not math.isfinite(trial.value):
        return 0.0
    if not math.isfinite(current.value) or trial.excess < current.excess:
        return 1.0
    if trial.excess > current.excess:
        return 0.0
    if trial.value <= current.value:
        return 1.0
    if temperature == 0.0:
        return 0.0
    increase = trial.value - current.value
    if math.isfinite(increase):
        return math.exp(-increase / temperature)
    # Opposite signs can overflow the difference while its ratio still fits.
    return math.exp(current.value / temperature - trial.value / temperature)


def basin_hopping(
    problem: OptimizationProblem, *, options: BasinHoppingOptions | None = None
) -> BasinHoppingResult:
    """Search across basins by perturbing and locally minimizing one design at a time.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one initial design and one output row per input row.
        Bounds and constraints must meet the local solver requirements.
    options : BasinHoppingOptions | None
        None uses ``BasinHoppingOptions()``.

    Returns
    -------
    BasinHoppingResult
        Best outer observation, local evidence and retained hops. Only the local
        results can report convergence.

    Raises
    ------
    TypeError, ValueError
        The problem, local options or callback outputs violate their contracts.
    """
    controls = BasinHoppingOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    result = _hop(capped, options=controls, caller_problem=problem)
    return replace(result, problem=problem)


@account_evaluations
def _hop(
    problem: OptimizationProblem,
    *,
    options: BasinHoppingOptions,
    caller_problem: OptimizationProblem,
) -> BasinHoppingResult:
    """Run the local solves and outer comparisons within the same row budget."""
    start = _single_initial_point(problem)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    remaining = budget.total
    cost = 1 + (0 if problem.constraints is None else problem.constraints.callback_count)
    runs: list[LocalRunRecord] = []
    history: list[BasinHoppingIteration] = []
    step = options.step_size
    accepted_count = 0
    initial = current = best = _Endpoint(start, math.nan, math.inf, None, None, None)
    status = OptimizationStatus.MAX_ITERATIONS

    def observe(point: FloatArray, index: int | None) -> _Endpoint:
        """Score each endpoint with one outer policy even when local penalties differ."""
        nonlocal remaining
        values, constraints, records = _evaluate_batch(
            evaluator,
            point[None, :],
            skip_infeasible_objectives=False,
            retain_evaluations=options.retain_evaluations,
        )
        remaining -= cost
        return _Endpoint(
            point,
            float(values[0]),
            float(_selection_excess(constraints, options.constraint_selection)[0]),
            constraints,
            None if records is None else records[0],
            index if math.isfinite(values[0]) else None,
        )

    for iteration in range(options.max_iterations + 1):
        # The first local solve sets the current basin without a Metropolis test.
        if remaining < 2 * cost:
            status = OptimizationStatus.MAX_EVALUATIONS
            if iteration == 0 and remaining >= cost:
                try:
                    initial = best = observe(start, None)
                except EvaluationBudgetExceededError:
                    # A workflow can already have spent the remaining rows.
                    break
            break
        if iteration:
            displacement = step * generator.uniform(-1.0, 1.0, start.size)
            with np.errstate(over="ignore"):
                moved = np.clip(current.point + displacement, -float_info.max, float_info.max)
            start = problem.project(moved)[0]
        run = _run_local(
            with_row_cap(problem, remaining - cost),
            start,
            solver=options.local_solver,
            options=options.local_options,
            caller_problem=caller_problem,
        )
        runs.append(run)
        remaining -= run.counts.objective + run.counts.constraints
        local = run.result
        if math.isnan(local.objective_value):
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        if math.isfinite(local.objective_value) and problem.domain_contains(local.point)[0]:
            try:
                trial = observe(local.point, iteration)
            except EvaluationBudgetExceededError:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
        elif iteration == 0:
            status = OptimizationStatus.NO_FINITE_CANDIDATE
            break
        else:
            trial = _Endpoint(local.point, math.inf, math.inf, None, None, None)
        if iteration == 0:
            initial = current = best = trial
            continue

        probability = _acceptance_probability(current, trial, options.temperature)
        accepted = generator.random() < probability
        if accepted:
            current = trial
            accepted_count += 1
            if not math.isfinite(best.value) or (trial.excess, trial.value) < (
                best.excess,
                best.value,
            ):
                best = trial
        block_size = (iteration - 1) % options.adaptation_interval + 1
        rate = accepted_count / block_size
        history.append(
            BasinHoppingIteration(
                iteration=iteration,
                point=current.point,
                objective_value=current.value,
                evaluation=current.evaluation,
                trial_objective_value=trial.value,
                acceptance_probability=probability,
                accepted=accepted,
                step_size=step,
                acceptance_rate=rate,
                best_run_index=best.run_index,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break

        if block_size == options.adaptation_interval:
            if rate > options.target_acceptance_rate:
                step = min(float_info.max, step / options.step_factor)
            elif rate < options.target_acceptance_rate:
                step = max(math.ulp(0.0), step * options.step_factor)
            accepted_count = 0

    counts = [run.counts for run in runs]
    return BasinHoppingResult(
        problem=problem,
        point=best.point,
        objective_value=best.value,
        final_constraints=best.constraints,
        initial_point=initial.point,
        initial_objective_value=initial.value,
        initial_rng_state=initial_rng_state,
        status=status,
        success=False,
        message={
            OptimizationStatus.MAX_ITERATIONS: "Maximum number of hops reached.",
            OptimizationStatus.MAX_EVALUATIONS: "The row budget stopped basin hopping.",
            OptimizationStatus.STOPPED: "The callback stopped basin hopping.",
            OptimizationStatus.NO_FINITE_CANDIDATE: "No usable initial local endpoint.",
        }[status],
        counts=EvaluationCounts(
            gradient=None
            if any(c.gradient is None for c in counts)
            else sum(c.gradient or 0 for c in counts),
            hessian=None
            if any(c.hessian is None for c in counts)
            else sum(c.hessian or 0 for c in counts),
            hessian_vector_products=sum(c.hessian_vector_products for c in counts),
            subproblems=sum(1 + c.subproblems for c in counts),
        ),
        local_runs=tuple(runs),
        best_run_index=best.run_index,
        n_iterations=history[-1].iteration if history else 0,
        history=tuple(history),
    )
