# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Covariance matrix adaptation evolution strategy (CMA-ES) in a finite box.

CMA-ES samples a population of designs from a Gaussian distribution, ranks them, and moves the
distribution toward the best ones. It compares designs only, so it needs no derivatives. In each
generation it samples m + sigma*C**(1/2)*z with the mean m, the step size sigma, the covariance C,
and standard normal vectors z. It recombines the best half of the ranked offspring into a new
mean with positive logarithmic weights. Then it adapts the distribution:

- An evolution path is a weighted sum of successive mean steps.
- Cumulative step-size adaptation (CSA) changes sigma from the length of a whitened evolution
  path. Whitening multiplies a step by C**(-1/2), which removes the current directional scaling.
- The rank-one update adds the outer product of a second evolution path to C. The rank-mu update
  adds the weighted outer products of the selected (mirrored) steps.
- The covariance eigenvalues are floored relative to the largest, so that whitening stays
  defined.

The learning rates follow from the number of free coordinates and the effective number of
parents. This variant has no negative (active) weights and no elitist
parent selection, which would keep earlier parents in the next selection pool. The incumbent
(best design so far) stays available when later populations are worse.

Separable CMA-ES (Ros and Hansen, 2008) learns only the diagonal of C. It samples each
coordinate independently and whitens each step by dividing by the coordinate standard
deviations. Squared path and step components give the diagonals of the outer products.
Fewer covariance parameters allow faster learning, but the distribution cannot rotate
to follow correlations between coordinates.

Bounds. The solver normalizes each free coordinate to [0, 1] and leaves fixed coordinates out of
the distribution. It mirrors each sampled coordinate at the box faces, as many times as
necessary. Mirroring changes the Gaussian distribution near the bounds, and with it the
invariance properties of the classical method.

Convergence requires both a small sampling scale and a small spread of the offspring values.
Neither test uses derivatives, so convergence proves neither a global minimum nor first-order
stationarity (no feasible direction of first-order objective decrease).

Restarts explore other regions after local convergence. Each restart samples a new mean
uniformly in the box and resets the covariance and evolution paths. The increasing population
strategy (IPOP, Auger and Hansen, 2005) doubles the population at each restart.
The bi-population strategy (BIPOP, Hansen, 2009, section 2.1) alternates between this
large-population regime and cheaper local searches. It chooses the small regime when that
regime has spent fewer callback rows since the first restart. A small run can spend up to
half the cumulative large-run rows. It draws independent uniform U and V in [0, 1] and uses
floor(L * (B / (2 * L))**(U**2)) offspring and initial sigma scaled by 10**(-2 * V).
Here L is the original population size and B is the latest large population size.
The incumbent and the overall row and generation limits span all runs.

Constraints. Under ``constraint_selection="feasible-first"``, the offspring are ranked by the
pair (largest tolerance-adjusted constraint excess, objective). A feasible offspring therefore
ranks before an infeasible one, and the incumbent is the best feasible design when one was
observed. No convergence is reported while an offspring is infeasible. Under ``"scalar-merit"``
the ranking reads the merit of ``evaluation``; with a zero penalty the search ignores the
constraints, and a penalty merit gives no feasibility guarantee. The incumbent keeps its
constraint witness (see :mod:`designoptpy.point.results`), and the final feasibility verdict
uses it.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: np.sum((points - 0.3)**2, axis=1),
...     initial_design=[0.8, 0.8], lower=[0.0, 0.0], upper=[1.0, 1.0])
>>> result = covariance_matrix_adaptation(problem,
...     options=CovarianceMatrixAdaptationOptions(rng=5))
>>> bool(result.objective_value < 1e-8)
True
>>> result.history[0].covariance.flags.writeable
False
>>> diagonal = covariance_matrix_adaptation(problem,
...     options=CovarianceMatrixAdaptationOptions(covariance="diagonal", rng=5))
>>> diagonal.history[0].starting_covariance
array([1., 1.])
>>> result = covariance_matrix_adaptation(problem,
...     options=CovarianceMatrixAdaptationOptions(restarts="ipop", max_restarts=1, rng=5))
>>> [run.population_size for run in result.restart_summaries]
[6, 12]
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods.population import (
    EvaluationRecords,
    _evaluate_batch,
    _fixed_domain_status,
    _ranks_before,
    _selection_excess,
)
from designoptpy.point.options import (
    ConstraintSelection,
    _validate_constraint_selection,
    _validate_rng,
    _validate_skip_infeasible_objectives,
)
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class CovarianceMatrixAdaptationOptions(ImmutableArrayRecord):
    """Options of :func:`covariance_matrix_adaptation`.

    Attributes
    ----------
    max_iterations : int, default=300
        Largest number of generations across all runs, at least 0.
    max_evaluations : int, default=100000
        Largest number of callback rows across all runs, at least 1. A design costs one objective
        row plus one row per nonlinear constraint callback. The initial design and the final
        feasibility check count too; linear constraints cost no row. A generation starts only when
        all its designs fit in the remaining rows.
    population_size : int | None, default=None
        Offspring per generation, at least 4. None uses ``4 + floor(3 * ln(d))`` for d
        free coordinates.
    initial_step_size : float, default=0.2
        Initial sigma in normalized coordinates, finite and positive.
    point_tolerance : float, default=1e-7
        Convergence tolerance of the sampling scale: sigma times the largest standard deviation of
        C, in normalized coordinates. Finite and at least 0.
    objective_tolerance : float, default=1e-10
        Convergence tolerance of the spread (largest minus smallest value) of the offspring of one
        generation. Finite and at least 0. Both tests must pass.
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th generation record, at least 1.
        ``stop_callback`` still receives every generation.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 1. None keeps all.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Objective scalarization and, under ``"scalar-merit"``, the constraint merit terms. A merit
        term under ``"feasible-first"`` raises ValueError, because that mode would not read it.
    rng : Generator | int | None, default=None
        Random generator for offspring and restarts. A NumPy Generator, a nonnegative integer
        seed, or None for operating-system entropy. The result records the initial state in
        ``initial_rng_state``.
    stop_callback : StopCallback | None, default=None
        Called after each generation, before the convergence test. A True return stops the run
        with STOPPED.
    constraint_selection : {"feasible-first", "scalar-merit"}, default="feasible-first"
        Ranking of the offspring, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`. The module docstring explains
        both modes. Tradeoff of the default: results on a directly constrained problem differ from a
        scalar ranking, and a run can use more evaluations, because objective agreement cannot stop
        an infeasible population.
    reuse_eigendecomposition : bool, default=False
        False decomposes the covariance again at the start of each generation. True reuses
        the floored eigenpairs that the previous covariance update computed, which saves one
        ``O(d**3)`` eigendecomposition per generation. Tradeoff: the offspring change at rounding
        level, so a seeded run can follow another path after many generations; the sampling
        distribution is the same.
    skip_infeasible_objectives : bool, default=False
        True evaluates the constraints of each generation first and the objective only at the
        feasible offspring. It requires ``"feasible-first"``, which reads the
        objective of an infeasible design only to break an exact excess tie. A skipped design has
        the value positive infinity (unavailable, not rejected); its positive
        ``population_constraint_excess`` marks it. Changed signals: two infeasible offspring with
        equal excess no longer compare objectives, so the parents, the search path, and the result
        can differ. The incumbent value and ``initial_objective_value`` are positive infinity while
        their design is infeasible. ``counts.objective`` counts only the evaluated rows, the
        callback order becomes constraints first, and ``max_evaluations`` still reserves the full
        cost of each design. Contract: a row-independent objective callback. In the mapped workflows
        the option adds model rows; keep it off there.
    retain_evaluations : bool, default=False
        True keeps the objective decomposition (``ObjectiveEvaluation``) of every evaluated design:
        ``population_evaluations`` and ``evaluation`` of each generation record, and
        ``initial_population_evaluations`` and ``final_evaluation`` of the result. A None entry
        marks a skipped objective. It changes no row count, random draw, design, or status.
        Tradeoff: the penalty and barrier policies run for every evaluated row, also with
        ``penalty_constant=0``, and memory grows with the evaluated rows.
    restarts : {"none", "ipop", "bipop"}, default="none"
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Restart policy after local convergence. The module explains the two strategies.
        Tradeoff: restarts can find a better basin and can use more evaluations.
    max_restarts : int, default=9
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Maximum number of additional runs, at least 0. Both BIPOP regimes count.
        Zero or ``restarts="none"`` gives a single run.
    covariance : {"full", "diagonal"}, default="full"
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Full covariance or one variance per free coordinate. The diagonal mode scales both
        covariance learning rates by ``(d + 2) / 3`` for d free coordinates. Their sum is
        capped at one. This mode requires ``reuse_eigendecomposition=False``.
        Tradeoff: diagonal sampling and adaptation cost O(d) per offspring. Ignoring
        correlations can require more evaluations or give a worse result within the budget.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    max_iterations: int = 300
    max_evaluations: int = 100_000
    population_size: int | None = None
    initial_step_size: float = 0.2
    point_tolerance: float = 1e-7
    objective_tolerance: float = 1e-10
    history_stride: int = 1
    history_limit: int | None = None
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    stop_callback: StopCallback | None = None
    constraint_selection: ConstraintSelection = "feasible-first"
    reuse_eigendecomposition: bool = False
    skip_infeasible_objectives: bool = False
    retain_evaluations: bool = False
    restarts: Literal["none", "ipop", "bipop"] = "none"
    max_restarts: int = 9
    covariance: Literal["full", "diagonal"] = "full"

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.max_restarts, "max_restarts", minimum=0)
        object.__setattr__(
            self,
            "restarts",
            parse_choice(self.restarts, ("none", "ipop", "bipop"), name="restarts"),
        )
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if self.population_size is not None:
            validate_integer(self.population_size, "population_size", minimum=4)
        if not np.isfinite(self.initial_step_size) or self.initial_step_size <= 0.0:
            raise ValueError("initial_step_size must be finite and positive.")
        for name in ("point_tolerance", "objective_tolerance"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if not isinstance(self.reuse_eigendecomposition, bool):
            raise TypeError("reuse_eigendecomposition must be a boolean.")
        object.__setattr__(
            self,
            "covariance",
            parse_choice(self.covariance, ("full", "diagonal"), name="covariance"),
        )
        if self.covariance == "diagonal" and self.reuse_eigendecomposition:
            raise ValueError("reuse_eigendecomposition requires covariance='full'.")
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        object.__setattr__(
            self,
            "constraint_selection",
            _validate_constraint_selection(self.constraint_selection, self.evaluation),
        )
        _validate_skip_infeasible_objectives(
            self.skip_infeasible_objectives, self.constraint_selection
        )
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CovarianceMatrixAdaptationIteration(PopulationIteration):
    """One CMA-ES generation: the offspring and the distribution before and after its update.

    ``population`` holds the evaluated offspring in physical coordinates, and ``point`` is the
    incumbent of the run. The means are in physical coordinates. The covariances, the evolution
    paths, and the step sizes are in the normalized coordinates of ``free_indices``.

    Attributes
    ----------
    free_indices : IntArray
        Coordinates that the distribution samples, shape (d,).
    starting_mean, mean : FloatArray
        Distribution mean that generated the offspring and the mean after the update, shape
        (n_variables,). A mean need not be an evaluated design.
    starting_covariance, covariance : FloatArray
        Covariance that generated the offspring and the floored covariance after the update.
        Full mode stores matrices of shape (d, d). Diagonal mode stores variance vectors of
        shape (d,) in the order of ``free_indices``.
    starting_step_size, step_size : float
        Sigma that generated the offspring and sigma after the update.
    covariance_path, step_size_path : FloatArray
        Evolution paths of the rank-one update and of the step-size adaptation after the update,
        shape (d,).
    selected_indices : IntArray
        Rows of ``population`` recombined into the new mean, best first, shape (n_parents,).
    recombination_weights : FloatArray
        Positive weights of the selected rows, summing to one, shape (n_parents,).
    """

    free_indices: IntArray
    starting_mean: FloatArray
    mean: FloatArray
    starting_covariance: FloatArray
    covariance: FloatArray
    starting_step_size: float
    step_size: float
    covariance_path: FloatArray
    step_size_path: FloatArray
    selected_indices: IntArray
    recombination_weights: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CovarianceMatrixAdaptationRun(ImmutableArrayRecord):
    """Local observations from one run of covariance matrix adaptation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    regime : {"initial", "large", "small"}
        The original run, a doubled population, or a small BIPOP population.
    population_size : int
        Planned offspring per generation.
    initial_step_size : float
        Initial sigma in normalized coordinates.
    status : OptimizationStatus
        Local stop reason before final qualification. MAX_EVALUATIONS includes the
        row limit of a small run.
    best_value : float
        Merit of the highest ranked design from this run only. Positive infinity
        means unavailable. The initial run includes the supplied starting design.
    evaluations : int
        Objective and nonlinear constraint rows spent during this run.
    n_iterations : int
        Completed generations in this run.
    """

    regime: Literal["initial", "large", "small"]
    population_size: int
    initial_step_size: float
    status: OptimizationStatus
    best_value: float
    evaluations: int
    n_iterations: int


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CovarianceMatrixAdaptationResult(PopulationOptimizationResult):
    """Incumbent and diagnostics across all runs of covariance matrix adaptation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    restart_summaries : tuple[CovarianceMatrixAdaptationRun, ...]
        Initial run and each restart in order, independent of history retention.
        Empty for a fixed domain or when the budget denies the initial design.
    """

    restart_summaries: tuple[CovarianceMatrixAdaptationRun, ...] = ()


def covariance_matrix_adaptation(
    problem: OptimizationProblem,
    *,
    options: CovarianceMatrixAdaptationOptions | None = None,
) -> CovarianceMatrixAdaptationResult:
    """Minimize a scalar objective in a finite box with CMA-ES.

    The module docstring explains the method and its limits.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial design, the first mean, in a box with finite bounds. Constraints are
        optional.
    options : CovarianceMatrixAdaptationOptions | None
        None uses ``CovarianceMatrixAdaptationOptions()``.

    Returns
    -------
    CovarianceMatrixAdaptationResult
        The incumbent, the counts, and the generation records. The initial population is the
        evaluated initial mean. The final population is the last evaluated offspring, or the initial
        mean when no generation ran. ``final_constraints`` holds the constraint witness of the
        incumbent, one row (zero columns without constraints). ``problem`` is the caller's problem.
        :class:`~designoptpy.point.OptimizationStatus` defines each status. Differences:

        - CONVERGED is the only success. It also stops a fixed domain, where every coordinate is
          fixed. The final check replaces it with INFEASIBLE for an infeasible incumbent.
        - MAX_ITERATIONS also reports exhaustion of an enabled restart limit.
          Local convergence remains in ``restart_summaries``.
        - NO_FINITE_CANDIDATE: every coordinate is fixed, and the only design has no finite merit,
          for example because a barrier rejects it.
        - MAX_EVALUATIONS: ``max_evaluations`` or the problem budget ended the run, with the best
          evaluated design. If no complete design fits, or the budget denies the initial design, the
          result holds the initial design with NaN objective values and ``final_constraints=None``.
        - NUMERICAL_ERROR: the sampled offspring or the step size left the float64 range.

    Raises
    ------
    ValueError
        The problem has integer variables, not exactly one initial design, or a nonfinite bound.
    """
    options = CovarianceMatrixAdaptationOptions() if options is None else options
    capped = with_row_cap(problem, options.max_evaluations)
    result = _bounded_covariance_matrix_adaptation(capped, options=options)
    # Return the caller's problem, as the accounting boundary does for its own copy.
    return replace(result, problem=problem) if result.problem is capped else result


@account_evaluations
def _bounded_covariance_matrix_adaptation(
    problem: OptimizationProblem, *, options: CovarianceMatrixAdaptationOptions
) -> CovarianceMatrixAdaptationResult:
    """Run the bounded CMA-ES search inside the accounting boundary.

    :func:`covariance_matrix_adaptation` documents the method. The accounting boundary counts the
    callback rows and qualifies the returned design.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose ``evaluation_budget`` already includes ``options.max_evaluations``.
    options : CovarianceMatrixAdaptationOptions
        Search controls.

    Returns
    -------
    CovarianceMatrixAdaptationResult
        Result described by :func:`covariance_matrix_adaptation`.
    """
    problem.require_continuous("covariance_matrix_adaptation")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("covariance_matrix_adaptation requires exactly one initial design.")
    lower, width = problem.bounds.lower, problem.bounds.width
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(width)):
        raise ValueError("covariance_matrix_adaptation requires finite bounds and widths.")
    free = np.flatnonzero(width > 0.0)
    dimension = len(free)
    initial_point = problem.initial_design[0].copy()
    # Convert the rng control once and keep the state before the first draw for replay.
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    # One design sends one objective row and one row to each nonlinear constraint callback.
    rows_per_design = 1 + (0 if problem.constraints is None else problem.constraints.callback_count)

    def remaining_designs() -> int:
        """Return how many more designs fit in ``max_evaluations``."""
        used = evaluator.objective_evaluations + evaluator.constraint_evaluations
        return (options.max_evaluations - used) // rows_per_design

    def evaluate(
        designs: FloatArray,
    ) -> tuple[FloatArray, ConstraintValues, EvaluationRecords | None]:
        """Evaluate a batch with the options of the run; see :func:`_evaluate_batch`."""
        return _evaluate_batch(
            evaluator,
            designs,
            skip_infeasible_objectives=options.skip_infeasible_objectives,
            retain_evaluations=options.retain_evaluations,
        )

    initial_values: FloatArray | None = None
    # The one-row batch of the initial mean gives its constraint witness directly.
    initial_witness: ConstraintValues | None = None
    initial_records: EvaluationRecords | None = None
    unevaluated_message = "max_evaluations admits no complete design evaluation."
    if remaining_designs() >= 1:
        try:
            initial_values, initial_witness, initial_records = evaluate(
                initial_point.reshape(1, -1)
            )
        except EvaluationBudgetExceededError as error:
            unevaluated_message = (
                f"Evaluation budget denied the initial {error.callback_kind} batch."
            )
    if initial_values is None or initial_witness is None:
        # No design has a value: the row cap admits none, or the problem budget denied it.
        unavailable = np.array([np.nan])
        return CovarianceMatrixAdaptationResult(
            problem=problem,
            point=initial_point,
            objective_value=float("nan"),
            status=OptimizationStatus.MAX_EVALUATIONS,
            success=False,
            message=unevaluated_message,
            n_iterations=0,
            counts=EvaluationCounts(
                objective=evaluator.objective_evaluations,
                constraints=evaluator.constraint_evaluations,
            ),
            initial_point=initial_point,
            initial_objective_value=float("nan"),
            initial_population=initial_point.reshape(1, -1),
            initial_population_objectives=unavailable,
            final_population=initial_point.reshape(1, -1),
            final_population_objectives=unavailable,
            initial_rng_state=initial_rng_state,
        )
    initial_value = float(initial_values[0])
    # The incumbent (best design so far) moves together with its value and its witness, the
    # constraint values observed in the same callback batch.
    best_point, best_value, best_witness = initial_point.copy(), initial_value, initial_witness
    best_excess = float(_selection_excess(best_witness, options.constraint_selection)[0])
    # With retain_evaluations, the incumbent also carries the record of its observation.
    best_record = None if initial_records is None else initial_records[0]
    initial_population = initial_point.reshape(1, -1)
    population, values = initial_population.copy(), initial_values.copy()
    history: list[CovarianceMatrixAdaptationIteration] = []
    summaries: list[CovarianceMatrixAdaptationRun] = []
    completed = 0
    if dimension == 0:
        # No generation can change the only design of a fixed domain. The other population
        # methods use the same rule: CONVERGED, or NO_FINITE_CANDIDATE when that design has no
        # finite merit, for example at a barrier that rejects it. A skipped objective (an
        # infeasible design) keeps CONVERGED, and the final check reports the design infeasible.
        fixed_status = _fixed_domain_status(
            problem,
            initial_value,
            objective_skipped=options.skip_infeasible_objectives and best_excess > 0.0,
        )
        if fixed_status is OptimizationStatus.NO_FINITE_CANDIDATE:
            status, message = (
                OptimizationStatus.NO_FINITE_CANDIDATE,
                "All coordinates are fixed, and the only design has no finite objective value.",
            )
        else:
            status, message = OptimizationStatus.CONVERGED, "All coordinates are fixed."
    else:
        diagonal = options.covariance == "diagonal"
        original_size = options.population_size or 4 + int(3 * np.log(dimension))
        large_size = original_size
        large_rows = small_rows = start_rows = 0
        restart_limit = 0 if options.restarts == "none" else options.max_restarts
        for restart in range(restart_limit + 1):
            # The initial run counts toward the global limits only. Ties favor IPOP.
            regime: Literal["initial", "large", "small"]
            initial_sigma = options.initial_step_size
            if restart == 0:
                regime = "initial"
                population_size = original_size
                run_value, run_excess = initial_value, best_excess
            else:
                run_value, run_excess = float("inf"), float("inf")
                if options.restarts == "bipop" and small_rows < large_rows:
                    regime = "small"
                    ratio = large_size / (2 * original_size)
                    population_size = int(original_size * ratio ** (generator.random() ** 2))
                    initial_sigma *= 10 ** (-2 * generator.random())
                else:
                    regime = "large"
                    large_size *= 2
                    population_size = large_size
                if remaining_designs() < population_size:
                    status = OptimizationStatus.MAX_EVALUATIONS
                    message = "No complete restart generation fits max_evaluations."
                    break
            parent_count = population_size // 2
            weights = np.log(parent_count + 0.5) - np.log(np.arange(1, parent_count + 1))
            weights /= np.sum(weights)
            effective_parents = 1.0 / np.sum(weights**2)
            covariance_cumulation = (4 + effective_parents / dimension) / (
                dimension + 4 + 2 * effective_parents / dimension
            )
            step_cumulation = (effective_parents + 2) / (dimension + effective_parents + 5)
            rank_one_rate = 2 / ((dimension + 1.3) ** 2 + effective_parents)
            rank_mu_rate = min(
                1 - rank_one_rate,
                2
                * (effective_parents - 2 + 1 / effective_parents)
                / ((dimension + 2) ** 2 + effective_parents),
            )
            if diagonal:
                # Large restart populations can saturate the total rate. Keep the ratio
                # of the two updates and a nonnegative weight on the previous variances.
                scale = min((dimension + 2) / 3, 1 / (rank_one_rate + rank_mu_rate))
                rank_one_rate *= scale
                rank_mu_rate = min(1 - rank_one_rate, rank_mu_rate * scale)
            damping = (
                1
                + step_cumulation
                + 2 * max(0.0, np.sqrt((effective_parents - 1) / (dimension + 1)) - 1)
            )
            expected_norm = np.sqrt(dimension) * (1 - 1 / (4 * dimension) + 1 / (21 * dimension**2))
            mean = (
                (initial_point[free] - lower[free]) / width[free]
                if restart == 0
                else generator.random(dimension)
            )
            covariance: FloatArray
            if diagonal:
                covariance = np.ones(dimension)
            else:
                covariance = np.eye(dimension)
                eigenvalues, eigenvectors = np.ones(dimension), np.eye(dimension)
            covariance_path = np.zeros(dimension)
            step_path = np.zeros(dimension)
            step_size = initial_sigma
            start_iteration = completed
            status, message = OptimizationStatus.MAX_ITERATIONS, "Maximum generations reached."
            small_limit_reached = False
            denied_rows: int | None = None
            for iteration in range(start_iteration + 1, options.max_iterations + 1):
                # A generation is ranked as a whole, so all its designs must fit max_evaluations.
                if remaining_designs() < population_size:
                    status, message = (
                        OptimizationStatus.MAX_EVALUATIONS,
                        "Full generation budget reached.",
                    )
                    break
                if regime == "small":
                    used = evaluator.objective_evaluations + evaluator.constraint_evaluations
                    if used - start_rows + population_size * rows_per_design > large_rows // 2:
                        status = OptimizationStatus.MAX_EVALUATIONS
                        message = "Small-population run reached its row limit."
                        small_limit_reached = True
                        break
                starting_mean = initial_point.copy()
                starting_mean[free] = lower[free] + mean * width[free]
                starting_covariance = covariance.copy()
                starting_step_size = step_size
                normal_draws = generator.standard_normal((population_size, dimension))
                if diagonal:
                    deviations = np.sqrt(covariance)
                    normalized_population = mean + step_size * (normal_draws * deviations)
                else:
                    if not options.reuse_eigendecomposition:
                        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                    # C**(1/2) = V sqrt(L) V' and C**(-1/2) = V L**(-1/2) V'.
                    root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
                    inverse_root = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
                    normalized_population = mean + step_size * (normal_draws @ root.T)
                if not np.all(np.isfinite(normalized_population)) or step_size == 0.0:
                    status, message = (
                        OptimizationStatus.NUMERICAL_ERROR,
                        "Step size underflowed."
                        if step_size == 0.0
                        else "Sampling scale overflowed.",
                    )
                    break
                normalized_population = 1 - np.abs(np.remainder(normalized_population, 2.0) - 1)
                offspring = np.tile(initial_point, (population_size, 1))
                offspring[:, free] = lower[free] + normalized_population * width[free]
                try:
                    offspring_values, offspring_constraints, offspring_records = evaluate(offspring)
                except EvaluationBudgetExceededError as error:
                    # Keep the last evaluated population; the denied generation has no values.
                    status = OptimizationStatus.MAX_EVALUATIONS
                    # The boundary can admit just part of the constraint callbacks.
                    denied_rows = sum(error.rows.values())
                    message = f"Evaluation budget denied a {error.callback_kind} batch."
                    break
                population, values = offspring, offspring_values
                excess = _selection_excess(offspring_constraints, options.constraint_selection)
                ordering = np.lexsort((values, excess))
                winner = int(ordering[0])
                if _ranks_before(values[winner], excess[winner], run_value, run_excess):
                    run_value, run_excess = float(values[winner]), float(excess[winner])
                if _ranks_before(values[winner], excess[winner], best_value, best_excess):
                    best_point, best_value = population[winner].copy(), float(values[winner])
                    best_excess = float(excess[winner])
                    best_witness = offspring_constraints.row(winner)
                    if offspring_records is not None:
                        best_record = offspring_records[winner]
                selected = ordering[:parent_count]
                selected_steps = (normalized_population[selected] - mean) / step_size
                mean_step = np.sum(weights[:, None] * selected_steps, axis=0)
                mean = np.sum(weights[:, None] * normalized_population[selected], axis=0)
                whitened_step = mean_step / deviations if diagonal else inverse_root @ mean_step
                step_path = (1 - step_cumulation) * step_path + np.sqrt(
                    step_cumulation * (2 - step_cumulation) * effective_parents
                ) * whitened_step
                corrected_path_norm = np.linalg.norm(step_path) / np.sqrt(
                    1 - (1 - step_cumulation) ** (2 * (iteration - start_iteration))
                )
                use_covariance_path = corrected_path_norm / expected_norm < 1.4 + 2 / (
                    dimension + 1
                )
                covariance_path = (1 - covariance_cumulation) * covariance_path
                if use_covariance_path:
                    covariance_path += (
                        np.sqrt(
                            covariance_cumulation * (2 - covariance_cumulation) * effective_parents
                        )
                        * mean_step
                    )
                old_covariance_weight = 1 - rank_one_rate - rank_mu_rate
                if not use_covariance_path:
                    old_covariance_weight += (
                        rank_one_rate * covariance_cumulation * (2 - covariance_cumulation)
                    )
                if diagonal:
                    covariance = (
                        old_covariance_weight * covariance
                        + rank_one_rate * covariance_path**2
                        + rank_mu_rate * np.sum(weights[:, None] * selected_steps**2, axis=0)
                    )
                    eigenvalues = covariance
                else:
                    rank_mu = np.zeros((dimension, dimension))
                    for weight, selected_step in zip(weights, selected_steps, strict=True):
                        rank_mu += weight * np.outer(selected_step, selected_step)
                    covariance = (
                        old_covariance_weight * covariance
                        + rank_one_rate * np.outer(covariance_path, covariance_path)
                        + rank_mu_rate * rank_mu
                    )
                    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
                # In diagonal mode the variances follow coordinate order, not magnitude.
                largest = float(np.max(eigenvalues) if diagonal else eigenvalues[-1])
                floor = max(largest, 1e-300) * 1e-14
                eigenvalues = np.maximum(eigenvalues, floor)
                covariance = (
                    eigenvalues if diagonal else (eigenvectors * eigenvalues) @ eigenvectors.T
                )
                exponent = (
                    step_cumulation / damping * (np.linalg.norm(step_path) / expected_norm - 1)
                )
                step_size *= float(np.exp(np.clip(exponent, -50.0, 50.0)))
                physical_mean = initial_point.copy()
                physical_mean[free] = lower[free] + mean * width[free]
                history.append(
                    CovarianceMatrixAdaptationIteration(
                        iteration=iteration,
                        point=best_point,
                        objective_value=best_value,
                        population=population,
                        population_objectives=values,
                        population_constraint_excess=excess,
                        evaluation=best_record,
                        population_evaluations=(
                            None if offspring_records is None else tuple(offspring_records)
                        ),
                        free_indices=free,
                        starting_mean=starting_mean,
                        mean=physical_mean,
                        starting_covariance=starting_covariance,
                        covariance=covariance,
                        starting_step_size=starting_step_size,
                        step_size=step_size,
                        covariance_path=covariance_path,
                        step_size_path=step_path,
                        selected_indices=selected,
                        recombination_weights=weights,
                    )
                )
                _retain_history(history, options.history_stride, options.history_limit)
                completed = iteration
                if options.stop_callback is not None and options.stop_callback(history[-1]):
                    status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                    break
                sampling_scale = step_size * np.sqrt(max(largest, floor))
                # The excess test runs first, so the spread never reads an unavailable value.
                if (
                    not np.any(excess > 0.0)
                    and sampling_scale <= options.point_tolerance
                    and np.isfinite(values[ordering[-1]])
                    and np.ptp(values) <= options.objective_tolerance
                ):
                    status, message = (
                        OptimizationStatus.CONVERGED,
                        "Sampling spread is within tolerance.",
                    )
                    break
                if not np.isfinite(step_size) or step_size <= np.finfo(float).tiny:
                    status, message = (
                        OptimizationStatus.NUMERICAL_ERROR,
                        "Step size lost numerical range.",
                    )
                    break
            end_rows = (
                evaluator.objective_evaluations + evaluator.constraint_evaluations
                if denied_rows is None
                else denied_rows
            )
            run_rows = end_rows - start_rows
            summaries.append(
                CovarianceMatrixAdaptationRun(
                    regime=regime,
                    population_size=population_size,
                    initial_step_size=initial_sigma,
                    status=status,
                    best_value=run_value,
                    evaluations=run_rows,
                    n_iterations=completed - start_iteration,
                )
            )
            if regime == "large":
                large_rows += run_rows
            elif regime == "small":
                small_rows += run_rows
            start_rows = end_rows

            # Only local stops can start another population. The global counters never reset.
            if not restart_limit or (
                status is not OptimizationStatus.CONVERGED and not small_limit_reached
            ):
                break
            if completed == options.max_iterations:
                status, message = OptimizationStatus.MAX_ITERATIONS, "Maximum generations reached."
                break
            if restart == restart_limit:
                status, message = OptimizationStatus.MAX_ITERATIONS, "Maximum restarts reached."
                break
    return CovarianceMatrixAdaptationResult(
        problem=problem,
        point=best_point,
        objective_value=best_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        restart_summaries=tuple(summaries),
        initial_population=initial_population,
        initial_population_objectives=initial_values,
        final_population=population,
        final_population_objectives=values,
        # The witness of the accepted observation of the incumbent qualifies it.
        final_constraints=best_witness,
        initial_rng_state=initial_rng_state,
        initial_population_evaluations=(
            None if initial_records is None else tuple(initial_records)
        ),
        final_evaluation=best_record,
    )
