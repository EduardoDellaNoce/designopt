# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Search a finite box with covariance matrix adaptation evolution strategy (CMA-ES).

The solver accepts one continuous initial design, finite bounds, and optional linear and
nonlinear constraints. It returns the best evaluated design, actual row counts, and retained
population/distribution records. It normalizes free coordinates to [0, 1] and removes fixed
coordinates from the sampling distribution. It mirrors each proposed coordinate repeatedly at
the box faces.

``max_evaluations`` caps the objective rows plus the nonlinear constraint callback rows; each
design costs ``1 + callback_count`` rows. A generation starts only when the entire population
fits the remaining rows: ``floor(remaining_rows / rows_per_design)`` designs. A batch that the
problem ``evaluation_budget`` denies also stops the run with MAX_EVALUATIONS instead of raising.
A denied initial evaluation returns the initial design with a NaN objective, and a denied
generation keeps the best evaluated design.

Convergence requires both a small normalized sampling scale and a small objective spread. These
checks do not certify stationarity or a global optimum. Stationarity requires no first-order
objective decrease in a feasible direction.

Constraints enter the ranking through ``options.constraint_selection``. The default
``"feasible-first"`` ranks each offspring by the pair (largest tolerance-adjusted constraint excess,
objective), so a feasible offspring ranks before an infeasible one, and the incumbent is the best
feasible design when one was observed. Convergence also requires a population without an infeasible
member. ``"scalar-merit"`` ranks by the merit of ``options.evaluation``: its penalty, barrier,
merit-weight, and multiplier terms. There ``penalty_constant=0`` adds no term, so the search itself
is unconstrained, and the penalty merit gives no feasibility guarantee.

Tradeoff of the default: results on a directly constrained problem differ from a scalar ranking,
and a run can use more evaluations, because objective agreement cannot stop an infeasible
population.

The incumbent keeps the constraint values observed in the same
callback batch as its accepted objective value (its constraint witness). The result returns this
witness in ``final_constraints``, and the accounting boundary classifies the incumbent with it.
Thus the final check needs no new callback row and stays inside ``max_evaluations``, and the
verdict never comes from another observation with equal coordinates. A converged infeasible
design reports INFEASIBLE.

The solver samples m + sigma*C**(1/2)*z from a Gaussian distribution and ranks its observed
objectives. It recombines the best half with positive logarithmic weights. Cumulative step-size
adaptation (CSA) uses whitened mean steps to update sigma. A second evolution path supplies the
rank-one covariance update. A rank-mu update adds covariance information from selected repaired
steps. Learning rates use the free dimension and effective parent count. The solver floors
covariance eigenvalues relative to the largest so whitening remains defined.

Mirroring changes the Gaussian distribution and classical CMA-ES
invariance near bounds. This variant has no active negative weights, automatic restarts, or elitist
parent selection. The reported best observation remains available even when later populations are
worse.

Whitening multiplies a step by the inverse covariance square root to remove its current directional
scaling. An evolution path is a weighted accumulation of successive mean steps. The rank-one update
uses one path outer product; the rank-mu update sums selected step outer products. Elitist parent
selection would keep earlier parents in the next selection pool.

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

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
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
    """Configure covariance matrix adaptation evolution strategy (CMA-ES) search and retention.

    The defaults are 300 generations, 100000 callback rows, and initial_step_size=0.2 in
    normalized coordinates. population_size=None uses 4 + floor(3*log(d)) for d free variables;
    explicit sizes require at least four. point_tolerance=1e-7 bounds sigma times the largest
    covariance standard deviation. objective_tolerance=1e-10 bounds offspring objective spread.
    Convergence requires both checks.

    max_evaluations counts the objective rows plus the nonlinear constraint callback rows,
    including the initial design and the final feasibility check; linear constraint rows cost no
    callback row. A design costs ``1 + problem.constraints.callback_count`` rows, and each
    generation must fit completely in the remaining rows.

    history_stride retains the first, latest, and stride-aligned generations. history_limit (None
    or positive) keeps only the most recent retained generations. stop_callback still receives
    every completed generation.

    rng is the random generator of the normal draws: a NumPy Generator, a nonnegative integer
    seed, or None for fresh operating-system entropy. The solver converts it with
    ``numpy.random.default_rng`` and records the state before the first draw in
    ``initial_rng_state`` of the result. constraint_selection selects the ranking, compared
    exactly: ``"feasible-first"`` (default) ranks by constraint excess and then the objective, and
    ``"scalar-merit"`` ranks by the merit of evaluation. evaluation configures objective
    scalarization, and under ``"scalar-merit"`` the constraint merit terms; a merit term under
    ``"feasible-first"`` raises ValueError, because that mode would not read it.
    These sampling-spread checks measure a contracted search distribution rather than checking
    whether any feasible first-order objective decrease remains.

    reuse_eigendecomposition (default False) selects how each generation finds the square root
    of the covariance. By default, the generation decomposes the covariance again. True reuses
    the floored eigenpairs that the covariance update of the previous generation computed (the
    unit eigenpairs of the identity in the first generation), which removes one ``O(d**3)``
    eigendecomposition per generation. Tradeoff: the sampled offspring change at rounding
    level, so a seeded run can follow another path after many generations; the sampling
    distribution is the same.

    skip_infeasible_objectives (default False) evaluates the constraints of each generation
    first and the objective only at the feasible offspring, the rows with zero excess. It
    requires ``constraint_selection="feasible-first"``, which reads the objective of an
    infeasible design only to break an exact excess tie. A skipped design has the objective
    value positive infinity (unavailable, not rejected); its positive
    ``population_constraint_excess`` marks it. Changed signals: two infeasible offspring with
    equal excess no longer compare objectives, so the selected parents, the search path, and
    the result can differ. The incumbent objective and ``initial_objective_value`` are positive
    infinity while their design is infeasible. ``counts.objective`` counts only the evaluated
    rows, the callback order becomes constraints first, and ``max_evaluations`` still reserves
    ``1 + problem.constraints.callback_count`` rows per design. Contract: a row-independent
    objective callback. In the mapped workflows the option adds model rows; keep it off there.

    retain_evaluations (default False) selects whether the records keep the objective
    decomposition (``ObjectiveEvaluation``) of the evaluated designs. True runs the penalty and
    barrier policies of ``evaluation`` for every evaluated row, also with
    ``penalty_constant=0``, and keeps one record per row: ``population_evaluations`` (the
    offspring) and ``evaluation`` (the incumbent) of each generation record, and
    ``initial_population_evaluations`` (the evaluated initial mean) and ``final_evaluation``
    (the returned design) of the result. A ``None`` entry marks an objective that
    ``skip_infeasible_objectives`` skipped. It changes no callback row count, no random draw, no
    design, and no status. Tradeoff: policy work and memory grow with the evaluated rows.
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

    def __post_init__(self) -> None:
        """Validate sampling controls and freeze the configuration before objective work.

        The method requires a positive initial scale and nonnegative spread tolerances.
        It validates row and generation budgets, callbacks, and the random generator control.
        These controls keep the sampling distribution and stopping comparisons defined.

        No explicit inputs. The initialized fields are documented on
        :class:`CovarianceMatrixAdaptationOptions`.

        Returns
        -------
        None
            The method validates and initializes this CovarianceMatrixAdaptationOptions instance in
            place. It returns no value.

        Raises
        ------
        TypeError, ValueError
            A sampling control has an unsupported type or value.
        """
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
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
    """Record one repaired population and the sampling distribution before and after its update.

    population contains evaluated physical designs, and point is the best observation over the
    complete run. starting_mean and mean use physical coordinates. Covariance matrices, evolution
    paths, and step sizes use normalized coordinates selected by free_indices. starting_covariance
    and starting_step_size generated this population; covariance and step_size define the next
    distribution. selected_indices and positive recombination_weights describe the update inputs.
    The distribution mean need not be an evaluated design.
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


def covariance_matrix_adaptation(
    problem: OptimizationProblem,
    *,
    options: CovarianceMatrixAdaptationOptions | None = None,
) -> PopulationOptimizationResult:
    """Minimize over a finite box with covariance matrix adaptation evolution strategy (CMA-ES).

    The function uses positive parent weights and repeatedly mirrored Gaussian offspring. It
    excludes fixed coordinates and accepts optional linear and nonlinear constraints. It returns
    the best evaluated design and read-only distribution/population records. The initial population
    contains only the evaluated initial mean. The final population is the last offspring batch or
    that initial row when no generation ran. Covariance and step-size adaptation model promising
    search directions from selected population displacements.

    Covariance describes directional spread and correlation in the sampled designs.
    Evolution paths accumulate successive mean changes to guide covariance and step-size updates.
    Mirroring reflects an outside coordinate back through a box face.

    Constraints act on the ranking through ``options.constraint_selection``: feasible first by
    default, or the merit terms of ``options.evaluation`` under ``"scalar-merit"``. The incumbent
    keeps the constraint values observed with its accepted objective value (its constraint
    witness). The accounting boundary classifies the returned design with that witness, not with
    another observation of equal coordinates. ``max_evaluations`` caps the objective rows plus the
    nonlinear constraint callback rows, the final feasibility check included. The solver therefore
    runs on a copy of ``problem`` whose ``evaluation_budget`` holds the smaller of
    ``max_evaluations`` and the problem budget
    (:func:`~designoptpy.point._accounting.with_row_cap`);
    the result returns the caller's ``problem``.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial mean in a finite box, with optional ``constraints`` and
        ``linear_constraints``.
    options : CovarianceMatrixAdaptationOptions | None
        Population, step-size, evaluation, and history controls.

    Returns
    -------
    PopulationOptimizationResult
        Best evaluated design (including the initial mean), actual evaluation
        counts, and read-only distribution/population history. The initial
        population is the single evaluated initial mean; the final population
        is the last evaluated offspring batch, or that same initial mean when
        no generation was evaluated. ``final_constraints`` holds the constraint
        witness of the returned design, one row (zero columns without constraints).
        When ``max_evaluations`` admits no complete design, or the problem
        ``evaluation_budget`` denies the initial evaluation, the result holds the
        initial design, NaN objective values, ``final_constraints=None``, and
        MAX_EVALUATIONS. A denied generation returns the best evaluated design
        with MAX_EVALUATIONS; the final population stays the last evaluated
        batch. ``feasible`` is the final verdict of the accounting boundary; a
        converged infeasible design reports INFEASIBLE.

        ``status`` names only the reason why the run stopped:

        - CONVERGED, the only success: the two-part spread test passed in a population
          without an infeasible member (or every coordinate is fixed), and the returned
          design is feasible.
        - NO_FINITE_CANDIDATE: every coordinate is fixed, and the only design has no finite
          merit, for example because a barrier of ``options.evaluation`` rejects it. The
          population methods use the same fixed-domain rule. ``success`` is False.
        - INFEASIBLE: the test passed, but the final check found the design infeasible.
        - MAX_ITERATIONS: ``max_iterations`` ended the run. An infeasible design keeps this
          status, with ``feasible`` False.
        - MAX_EVALUATIONS: ``max_evaluations`` or the problem budget ended the run.
        - STOPPED: ``stop_callback`` returned true, before the spread test of that generation.
        - NUMERICAL_ERROR: the sampled offspring or the step size left the floating-point
          range.

        A small sampling spread proves neither a global minimum nor first-order stationarity.
    """
    options = CovarianceMatrixAdaptationOptions() if options is None else options
    capped = with_row_cap(problem, options.max_evaluations)
    result = _bounded_covariance_matrix_adaptation(capped, options=options)
    # Return the caller's problem, as the accounting boundary does for its own copy.
    return replace(result, problem=problem) if result.problem is capped else result


@account_evaluations
def _bounded_covariance_matrix_adaptation(
    problem: OptimizationProblem, *, options: CovarianceMatrixAdaptationOptions
) -> PopulationOptimizationResult:
    """Run the bounded CMA-ES search inside the accounting boundary.

    :func:`covariance_matrix_adaptation` documents the method. This function holds its steps;
    the accounting boundary counts its callback rows and qualifies its returned design.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose ``evaluation_budget`` already includes ``options.max_evaluations``.
    options : CovarianceMatrixAdaptationOptions
        Population, step-size, evaluation, and history controls.

    Returns
    -------
    PopulationOptimizationResult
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
        """Return how many more designs fit in ``max_evaluations``.

        No explicit inputs. It reads the enclosing evaluation counters, total row limit, and rows
        required per design.

        Returns
        -------
        int
            ``floor((max_evaluations - used_rows) / rows_per_design)``, nonnegative, with the
            objective and constraint rows used so far.
        """
        used = evaluator.objective_evaluations + evaluator.constraint_evaluations
        return (options.max_evaluations - used) // rows_per_design

    def evaluate(
        designs: FloatArray,
    ) -> tuple[FloatArray, ConstraintValues, EvaluationRecords | None]:
        """Return the merits, the constraint values, and the optional records of a batch.

        With ``skip_infeasible_objectives`` the evaluator calls the constraints first and the
        objective only at the feasible rows; an infeasible row has the unavailable merit
        positive infinity. With ``retain_evaluations`` the same batches also give one
        decomposition record per row.

        Parameters
        ----------
        designs : FloatArray
            Design rows, shape (n_rows, n_variables).

        Returns
        -------
        tuple[FloatArray, ConstraintValues, EvaluationRecords | None]
            Merits, shape (n_rows,), the constraint values of the same rows, and their records
            (None at a skipped objective), or None without ``retain_evaluations``.
        """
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
        return PopulationOptimizationResult(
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
    status, message = OptimizationStatus.MAX_ITERATIONS, "Maximum generations reached."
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
        population_size = options.population_size or 4 + int(3 * np.log(dimension))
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
        damping = (
            1
            + step_cumulation
            + 2 * max(0.0, np.sqrt((effective_parents - 1) / (dimension + 1)) - 1)
        )
        expected_norm = np.sqrt(dimension) * (1 - 1 / (4 * dimension) + 1 / (21 * dimension**2))
        mean = (initial_point[free] - lower[free]) / width[free]
        covariance = np.eye(dimension)
        # Floored eigenpairs of the covariance; the unit pairs of the identity start the search.
        eigenvalues, eigenvectors = np.ones(dimension), np.eye(dimension)
        covariance_path = np.zeros(dimension)
        step_path = np.zeros(dimension)
        step_size = options.initial_step_size
        for iteration in range(1, options.max_iterations + 1):
            # A generation is ranked as a whole, so all its designs must fit max_evaluations.
            if remaining_designs() < population_size:
                status, message = (
                    OptimizationStatus.MAX_EVALUATIONS,
                    "Full generation budget reached.",
                )
                break
            if not options.reuse_eigendecomposition:
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            # C**(1/2) = V sqrt(L) V' and C**(-1/2) = V L**(-1/2) V' from the eigenpairs.
            root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
            inverse_root = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
            starting_mean = initial_point.copy()
            starting_mean[free] = lower[free] + mean * width[free]
            starting_covariance = covariance.copy()
            starting_step_size = step_size
            normal_draws = generator.standard_normal((population_size, dimension))
            normalized_population = mean + step_size * (normal_draws @ root.T)
            if not np.all(np.isfinite(normalized_population)):
                status, message = OptimizationStatus.NUMERICAL_ERROR, "Sampling scale overflowed."
                break
            normalized_population = 1 - np.abs(np.remainder(normalized_population, 2.0) - 1)
            offspring = np.tile(initial_point, (population_size, 1))
            offspring[:, free] = lower[free] + normalized_population * width[free]
            try:
                offspring_values, offspring_constraints, offspring_records = evaluate(offspring)
            except EvaluationBudgetExceededError as error:
                # Keep the last evaluated population; the denied generation has no values.
                status = OptimizationStatus.MAX_EVALUATIONS
                message = f"Evaluation budget denied a {error.callback_kind} batch."
                break
            population, values = offspring, offspring_values
            excess = _selection_excess(offspring_constraints, options.constraint_selection)
            ordering = np.lexsort((values, excess))
            if _ranks_before(values[ordering[0]], excess[ordering[0]], best_value, best_excess):
                best_point, best_value = population[ordering[0]].copy(), float(values[ordering[0]])
                best_excess = float(excess[ordering[0]])
                best_witness = offspring_constraints.row(int(ordering[0]))
                if offspring_records is not None:
                    best_record = offspring_records[int(ordering[0])]
            selected = ordering[:parent_count]
            selected_steps = (normalized_population[selected] - mean) / step_size
            mean_step = np.sum(weights[:, None] * selected_steps, axis=0)
            mean = np.sum(weights[:, None] * normalized_population[selected], axis=0)
            step_path = (1 - step_cumulation) * step_path + np.sqrt(
                step_cumulation * (2 - step_cumulation) * effective_parents
            ) * (inverse_root @ mean_step)
            corrected_path_norm = np.linalg.norm(step_path) / np.sqrt(
                1 - (1 - step_cumulation) ** (2 * iteration)
            )
            use_covariance_path = corrected_path_norm / expected_norm < 1.4 + 2 / (dimension + 1)
            covariance_path = (1 - covariance_cumulation) * covariance_path
            if use_covariance_path:
                covariance_path += (
                    np.sqrt(covariance_cumulation * (2 - covariance_cumulation) * effective_parents)
                    * mean_step
                )
            rank_mu = np.zeros((dimension, dimension))
            for weight, selected_step in zip(weights, selected_steps, strict=True):
                rank_mu += weight * np.outer(selected_step, selected_step)
            old_covariance_weight = 1 - rank_one_rate - rank_mu_rate
            if not use_covariance_path:
                old_covariance_weight += (
                    rank_one_rate * covariance_cumulation * (2 - covariance_cumulation)
                )
            covariance = (
                old_covariance_weight * covariance
                + rank_one_rate * np.outer(covariance_path, covariance_path)
                + rank_mu_rate * rank_mu
            )
            eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
            eigenvalues = np.maximum(eigenvalues, max(float(eigenvalues[-1]), 1e-300) * 1e-14)
            covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
            exponent = step_cumulation / damping * (np.linalg.norm(step_path) / expected_norm - 1)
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
            sampling_scale = step_size * np.sqrt(eigenvalues[-1])
            # The excess test runs first, so the spread never reads an unavailable value.
            if (
                not np.any(excess > 0.0)
                and sampling_scale <= options.point_tolerance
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
    return PopulationOptimizationResult(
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
