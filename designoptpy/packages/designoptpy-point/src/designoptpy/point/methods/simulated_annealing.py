# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Simulated annealing in a finite box, with optional local search.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The search keeps the best observation separately from the current design.
An uphill move can escape a local minimum. At temperature T, the Metropolis rule
accepts a merit increase d with probability exp(-d/T). The Tsallis rule replaces
this probability with (1 + (a - 1) d/T)**(-1/(a - 1)), where a is the acceptance
index. A nonpositive base gives zero probability. The limit at a = 1 is Metropolis.
Finite downhill and equal moves always pass. An infinite merit never passes.

The visiting distribution proposes moves in fractions of the free bound widths.
Let r = T / T_initial. The Gaussian law has variance r/2 before step scaling.
The multivariate Cauchy law has scale r and makes more long jumps. Both belong
to the family of Tsallis and Stariolo (1996). For visiting index q, the density
in D free dimensions is proportional to

    (1 + (q - 1) ||step||**2 / r**(2/(3 - q)))**(-1/(q - 1) - (D - 1)/2).

This is a scaled multivariate Student distribution. A single random denominator
couples all components. Gaussian visits are its limit at q = 1. Cauchy visits
use q = 2. Repeated reflection keeps even long jumps inside the bounds.

Each block holds T fixed. Geometric cooling multiplies T by a constant.
For block k starting at one, Tsallis cooling sets r = (2**(q - 1) - 1) /
((k + 1)**(q - 1) - 1). Its logarithmic limit at q = 1 with Gaussian visits
gives classical annealing. At q = 2 with Cauchy visits it gives fast annealing,
with r = 1/k. Reannealing restarts cooling at the best design.

Constraints enter the search through the scalar merit. The returned design keeps
the residuals observed with that merit. A local search can use another merit,
so its endpoint receives a fresh outer evaluation. Neither a finite cooling
schedule nor local convergence proves global optimality.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 0.3)**2, [0.8], [0.0], [1.0])
>>> options = SimulatedAnnealingOptions(rng=7, max_iterations=80)
>>> result = simulated_annealing(problem, options=options)
>>> abs(result.point[0] - 0.3) < 0.01 and result.n_iterations == 80
True
>>> result.history[0].temperature
1.0
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace
from typing import Literal, NamedTuple

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._local_run import LocalRunRecord, _run_local, _validate_local_solver
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    ObjectiveEvaluation,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)
from designoptpy.point.workflow_dispatch import SolverOptions


@dataclass(frozen=True, slots=True, eq=False)
class SimulatedAnnealingOptions(ImmutableArrayRecord):
    """Controls for :func:`simulated_annealing`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    visiting : {"gaussian", "cauchy", "tsallis"}, default="gaussian"
        Distribution of trial steps before reflection at the bounds.
    schedule : {"logarithmic", "geometric", "tsallis"}, default="geometric"
        Cooling law within each cycle.
    initial_temperature : float, default=1.0
        Finite positive starting temperature in merit units. Use a typical uphill cost.
    step_scale : float, default=0.25
        Multiplier of the visiting step in bound widths, in (0, 1].
    visiting_q : float, default=2.62
        Index in (1, 3) for Tsallis visits and Tsallis cooling.
        Set 2 for inverse-time cooling. Values close to 3 risk overflow.
    acceptance_q : float, default=1.0
        Finite acceptance index. Use 1 for Metropolis. Values below 1 impose
        a cutoff on uphill moves. Values above 1 permit more uphill moves.
    cooling_rate : float, default=0.9
        Temperature multiplier in (0, 1) for geometric cooling.
        Tradeoff: faster cooling shortens a cycle but can trap the search.
    block_size : int, default=10
        Trials per temperature, at least 1.
    reanneal_ratio : float, default=1e-8
        End a cycle when the next relative temperature falls below this value in (0, 1).
        Its product with the initial temperature must be representably positive.
    max_reanneals : int, default=1
        Additional cycles in the schedule, at least 0.
    max_iterations : int, default=1000
        Maximum temperature blocks across all cycles, at least 0.
    max_evaluations : int, default=100000
        Maximum objective and nonlinear constraint rows, including local runs, at least 0.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Outer scalarization and merit terms. The default merit ignores constraints.
    local_solver : str | None, default=None
        Registered local solver for strictly improving trials, or None to skip local search.
        Each run needs room for a start and an outer evaluation of the endpoint.
    local_options : SolverOptions | None, default=None
        Options of ``local_solver``, or None for its defaults. Requires a local solver.
        Set a separate seed for a stochastic local solver.
    rng : Generator | int | None, default=None
        Generator for annealing, nonnegative seed, or None for system entropy.
    history_stride : int, default=1
        Keep the first, the latest and every such block, at least 1.
    history_limit : int | None, default=None
        Keep at most this many recent records, at least 1. None keeps all retained records.
    retain_evaluations : bool, default=False
        Keep the best merit decomposition in each block record.
        Tradeoff: more memory and merit-policy work, even at zero penalty.
    stop_callback : StopCallback | None, default=None
        Called after each complete block, before stop tests. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        A field has the wrong type or violates a domain or combination above.
    """

    visiting: Literal["gaussian", "cauchy", "tsallis"] = "gaussian"
    schedule: Literal["logarithmic", "geometric", "tsallis"] = "geometric"
    initial_temperature: float = 1.0
    step_scale: float = 0.25
    visiting_q: float = 2.62
    acceptance_q: float = 1.0
    cooling_rate: float = 0.9
    block_size: int = 10
    reanneal_ratio: float = 1e-8
    max_reanneals: int = 1
    max_iterations: int = 1000
    max_evaluations: int = 100_000
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    local_solver: str | None = None
    local_options: SolverOptions | None = None
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the cooling law, visiting distribution and run controls."""
        _normalize_real_fields(self)
        validate_integer(self.block_size, "block_size", minimum=1)
        validate_integer(self.max_reanneals, "max_reanneals", minimum=0)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not math.isfinite(self.initial_temperature) or self.initial_temperature <= 0.0:
            raise ValueError("initial_temperature must be finite and positive.")
        if not 0.0 < self.step_scale <= 1.0:
            raise ValueError("step_scale must lie in (0, 1].")
        if not 1.0 < self.visiting_q < 3.0:
            raise ValueError("visiting_q must lie in (1, 3).")
        if not math.isfinite(self.acceptance_q):
            raise ValueError("acceptance_q must be finite.")
        if not 0.0 < self.cooling_rate < 1.0:
            raise ValueError("cooling_rate must lie in (0, 1).")
        if not 0.0 < self.reanneal_ratio < 1.0:
            raise ValueError("reanneal_ratio must lie in (0, 1).")
        if self.reanneal_ratio * self.initial_temperature == 0.0:
            raise ValueError("reanneal_ratio times initial_temperature must be positive.")
        for name, choices in (
            ("visiting", ("gaussian", "cauchy", "tsallis")),
            ("schedule", ("logarithmic", "geometric", "tsallis")),
        ):
            object.__setattr__(self, name, parse_choice(getattr(self, name), choices, name=name))
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.local_solver is not None:
            name = _validate_local_solver(self.local_solver, self.local_options)
            object.__setattr__(self, "local_solver", name)
        elif self.local_options is not None:
            raise ValueError("local_options requires local_solver.")
        _validate_rng(self.rng)
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimulatedAnnealingIteration(IterationRecord):
    """One completed temperature block, with the best observation in ``point``.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    temperature : float
        Temperature of the block, in merit units.
    acceptance_rate : float
        Fraction of accepted trial moves, excluding local search.
    reannealed : bool
        True when this block started a new cycle after the first.
    current_point : FloatArray
        Last accepted design, shape (n_variables,).
    current_objective : float
        Outer merit of ``current_point``. An uphill move can leave it above the best merit.
    """

    temperature: float
    acceptance_rate: float
    reannealed: bool
    current_point: FloatArray
    current_objective: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimulatedAnnealingResult(ConstrainedOptimizationResult):
    """Best outer observation and the separate results of optional local searches.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    local_runs : tuple[LocalRunRecord, ...]
        Every local start, result and cost in order, even during an interrupted block.
        Counts include each local run as a subproblem, its own subproblems and derivative work.
    """

    local_runs: tuple[LocalRunRecord, ...]


class _Observation(NamedTuple):
    """Keep the design and evidence from one outer evaluation together."""

    point: FloatArray
    merit: float
    constraints: ConstraintValues | None
    evaluation: ObjectiveEvaluation | None


def _relative_temperature(block: int, options: SimulatedAnnealingOptions) -> float:
    """Return the temperature ratio for a one-based block within one cycle."""
    if options.schedule == "geometric":
        return options.cooling_rate ** (block - 1)
    if options.schedule == "logarithmic":
        return math.log(2.0) / math.log1p(block)
    if options.visiting_q == 2.0:
        return 1.0 / block
    # expm1 preserves the difference from one near the logarithmic limit.
    power = options.visiting_q - 1.0
    return math.expm1(power * math.log(2.0)) / math.expm1(power * math.log1p(block))


def _visit(
    dimension: int, ratio: float, options: SimulatedAnnealingOptions, rng: Generator
) -> FloatArray | None:
    """Draw a normalized displacement, or None if the scale is unrepresentable."""
    direction = rng.standard_normal(dimension)
    if options.visiting == "gaussian":
        scale = math.sqrt(ratio) / math.sqrt(2.0)
    else:
        q = 2.0 if options.visiting == "cauchy" else options.visiting_q
        degrees = (3.0 - q) / (q - 1.0)
        denominator = math.sqrt((q - 1.0) * rng.chisquare(degrees))
        if denominator == 0.0:
            return None
        scale = ratio ** (1.0 / (3.0 - q)) / denominator
    scale *= options.step_scale
    if scale == 0.0:
        return None
    return direction * scale


def _accept(
    merit: float, current: float, temperature: float, acceptance_q: float, rng: Generator
) -> bool:
    """Compare one uphill move to the acceptance law without exponentiating a large cost."""
    if not math.isfinite(merit):
        return False
    if merit <= current:
        return True
    increase = merit - current
    cost = increase / temperature
    if math.isinf(increase):
        # Opposite signs can overflow the difference before division by a large T.
        cost = merit / temperature - current / temperature
    power = acceptance_q - 1.0
    if power == 0.0:
        log_probability = -cost
    elif power * cost <= -1.0:
        return False
    elif math.isinf(power * cost):
        # A long-tailed acceptance law can give a visible probability even here.
        log_increase = math.log(increase)
        if math.isinf(increase):
            log_increase = math.log(merit / 2.0 - current / 2.0) + math.log(2.0)
        log_probability = -(math.log(power) + log_increase - math.log(temperature)) / power
    else:
        log_probability = -math.log1p(power * cost) / power
    return math.log1p(-rng.random()) < log_probability


def simulated_annealing(
    problem: OptimizationProblem, *, options: SimulatedAnnealingOptions | None = None
) -> SimulatedAnnealingResult:
    """Minimize a scalar merit by simulated annealing with optional local search.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous start in a finite box with finite widths. Each callback
        returns one output row per design. Constraints are optional.
    options : SimulatedAnnealingOptions | None
        None uses ``SimulatedAnnealingOptions()``.

    Returns
    -------
    SimulatedAnnealingResult
        Best outer observation, including improvements in an unfinished block.
        A denied start gives NaN merit. Only a schedule that ends before both limits
        gives EVALUATIONS_COMPLETED. No termination reports success.

    Raises
    ------
    TypeError, ValueError
        The problem, local solver or evaluation violates its contract.
    """
    controls = SimulatedAnnealingOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    result = _anneal(capped, options=controls, caller_problem=problem)
    return replace(result, problem=problem)


@account_evaluations
def _anneal(
    problem: OptimizationProblem,
    *,
    options: SimulatedAnnealingOptions,
    caller_problem: OptimizationProblem,
) -> SimulatedAnnealingResult:
    """Run the cooling cycles under one row budget, including local searches."""
    problem.require_continuous("simulated_annealing")
    if len(problem.initial_design) != 1:
        raise ValueError("simulated_annealing requires exactly one initial design.")
    with np.errstate(over="ignore"):
        width = problem.bounds.width
    if not np.all(np.isfinite(width)):
        raise ValueError("simulated_annealing requires finite bounds and widths.")
    free = width > 0.0
    dimension = int(np.count_nonzero(free))
    lower = problem.bounds.lower[free]
    span = width[free]
    start = problem.initial_design[0]
    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    remaining = budget.total
    cost = 1 if problem.constraints is None else 1 + problem.constraints.callback_count
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    rng = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(rng.bit_generator.state)
    history: list[SimulatedAnnealingIteration] = []
    runs: list[LocalRunRecord] = []

    def observe(point: FloatArray) -> _Observation:
        """Charge one outer design and keep its constraint witness."""
        nonlocal remaining
        if options.retain_evaluations:
            values, constraints, record = evaluator.values_constraints_and_records(point)
            evaluation = record(0)
        else:
            values, constraints = evaluator.values_and_constraints(point)
            evaluation = None
        remaining -= cost
        return _Observation(point, float(values[0]), constraints, evaluation)

    initial = _Observation(start, math.nan, None, None)
    if remaining >= cost:
        try:
            initial = observe(start)
        except EvaluationBudgetExceededError:
            # An enclosing workflow can already have spent rows on feasible-start recovery.
            remaining = 0
    best = current = initial
    status = OptimizationStatus.MAX_ITERATIONS
    if remaining == 0 or math.isnan(initial.merit):
        status = OptimizationStatus.MAX_EVALUATIONS
    block = 1
    reanneals = 0
    ratio = 1.0
    for iteration in range(1, options.max_iterations + 1):
        temperature = options.initial_temperature * ratio
        accepted = 0
        for _ in range(options.block_size):
            if remaining < cost:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            step = _visit(dimension, ratio, options, rng)
            if step is None:
                status = OptimizationStatus.NUMERICAL_ERROR
                break
            normalized = (current.point[free] - lower) / span
            # Reduce long jumps before adding the current coordinate to preserve its digits.
            folded = np.remainder(normalized + np.fmod(step, 2.0), 2.0)
            point = start.copy()
            point[free] = lower + span * np.minimum(folded, 2.0 - folded)
            point = np.clip(point, problem.bounds.lower, problem.bounds.upper)
            try:
                trial = observe(point)
            except EvaluationBudgetExceededError:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            if not _accept(trial.merit, current.merit, temperature, options.acceptance_q, rng):
                continue
            accepted += 1
            current = trial
            if current.merit >= best.merit:
                continue
            best = current
            if options.local_solver is None or remaining < 2 * cost:
                continue

            # Reserve one complete outer evaluation. The local merit can use other weights.
            run = _run_local(
                with_row_cap(problem, remaining - cost),
                best.point,
                solver=options.local_solver,
                options=options.local_options,
                caller_problem=caller_problem,
            )
            runs.append(run)
            remaining -= run.counts.objective + run.counts.constraints
            if (
                math.isnan(run.result.objective_value)
                or not problem.domain_contains(run.result.point)[0]
            ):
                continue
            try:
                endpoint = observe(run.result.point)
            except EvaluationBudgetExceededError:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            if endpoint.merit < best.merit:
                best = current = endpoint

        if status in (OptimizationStatus.MAX_EVALUATIONS, OptimizationStatus.NUMERICAL_ERROR):
            break
        history.append(
            SimulatedAnnealingIteration(
                iteration=iteration,
                point=best.point,
                objective_value=best.merit,
                evaluation=best.evaluation,
                current_point=current.point,
                current_objective=current.merit,
                temperature=temperature,
                acceptance_rate=accepted / options.block_size,
                reannealed=block == 1 and reanneals > 0,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if remaining == 0:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        if iteration == options.max_iterations:
            break
        block += 1
        ratio = _relative_temperature(block, options)
        if ratio < options.reanneal_ratio:
            if reanneals == options.max_reanneals:
                status = OptimizationStatus.EVALUATIONS_COMPLETED
                break
            reanneals += 1
            current = best
            block = 1
            ratio = 1.0

    messages = {
        OptimizationStatus.MAX_ITERATIONS: "The temperature block limit was reached.",
        OptimizationStatus.MAX_EVALUATIONS: "The evaluation budget denied another design.",
        OptimizationStatus.NUMERICAL_ERROR: "The visiting scale is not representable.",
        OptimizationStatus.STOPPED: "The stop callback requested termination.",
        OptimizationStatus.EVALUATIONS_COMPLETED: "The cooling schedule ended.",
    }
    counts = [run.counts for run in runs]
    return SimulatedAnnealingResult(
        problem=problem,
        point=best.point,
        objective_value=best.merit,
        status=status,
        success=False,
        message=messages[status],
        n_iterations=history[-1].iteration if history else 0,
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
        initial_point=start,
        initial_objective_value=initial.merit,
        initial_rng_state=initial_rng_state,
        final_constraints=best.constraints,
        history=tuple(history),
        local_runs=tuple(runs),
    )
