"""Search a bounded scalar objective with Gaussian-process Bayesian optimization.

Accept continuous design bounds, initial observations, and optional sampling,
training, and acquisition callbacks.
Return the best callback-feasible design, all observations, fitted surrogate,
counts, and retained acquisition records.
If no feasible observation exists, return the unconstrained observation minimum
with separate feasibility evidence.
Generate trial starts, optimize acquisition from each start, evaluate selected
candidates, and refit the surrogate.
Expected improvement (EI) is the default acquisition; probability of
improvement (PI) is available through ``acquisition_function=probability_of_improvement``.
Success and converged require a feasible objective-threshold result.
useful_completion separately identifies finite feasible results at a threshold,
completed budget, or no-new-design stop.

Fit an isotropic radial basis function (RBF) Gaussian process (GP) to scalar objectives. The
surrogate estimates a mean and uncertainty between observed designs. Acquisition uses these
estimates to balance predicted improvement and uncertain regions. The exploration offset subtracts
from the improvement target and halves after the first iteration by default. Dense matrix
calculations fit the GP. SciPy sequential least squares programming (SLSQP) is the default
acquisition optimizer. Direct constraint checks or surrogate constraint means restrict acquisition;
actual residuals qualify the incumbent (best candidate so far). Retain the selected observation
index and its original constraint residuals. Repeated coordinates remain distinct observations;
final qualification does not combine a recorded objective with a fresh constraint-only measurement.
Surrogate mean constraints do not provide a probabilistic feasibility guarantee. BayesianIteration
uses the pre-evaluation model for its scores and the refitted model for its retained surrogate.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designopt.point import bayesian_optimization, BayesianOptions
>>> result = bayesian_optimization(problem, options=BayesianOptions(
...     initial_evaluations=3, max_iterations=1, trial_batch_size=4,
...     rng=7,
... ))
>>> bool(result.objective_value <= 1.0 + 1e-12)
True
>>> acquisition_step = result.history[0]
>>> bool(np.all(problem.bounds.contains(acquisition_step.candidate_points)))
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.validation import validate_integer
from designopt.point._accounting import account_evaluations
from designopt.point.options import _validate_rng
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    OptimizationProblem,
    _as_real_scalar,
    _normalize_real_fields,
)
from designopt.point.results import (
    BayesianOptimizationResult,
    EvaluationCounts,
    IterationRecord,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class BayesianOptions(ImmutableArrayRecord):
    """Configure Gaussian-process Bayesian sampling, acquisition, and retained evidence.

    Default to ten initial rows, 30 acquisition iterations, 100 trial starts, and one newly
    evaluated candidate per iteration. Expected improvement uses initial_exploration=0.2 as an
    improvement-target offset. objective_threshold defaults to negative infinity; source constraints
    retain their own tolerances unless constraint_tolerance overrides them. Deduplicate observations
    by default, retain trial designs and surrogates, and keep every acquisition record. Default
    kernel_length_scale=1 and noise=1e-8 specify the Gaussian process (GP).
    fit_hyperparameters=False keeps these values fixed. use_surrogate_constraints=False evaluates
    constraints directly during acquisition optimization. Each acquisition and optional
    hyperparameter solve has a 100-iteration default solver budget. These budgets control
    surrogate-guided exploration rather than an optimality certificate. The objective GP and each
    surrogate constraint GP fix prior signal variance at one. Center each response column without
    normalizing its variance. With fixed kernel settings, rescaling responses rescales predicted
    means but leaves noise-free process (latent) deviations unchanged. The unit-amplitude covariance
    sets the uncertainty scale. Thus response units affect noise relative to that scale. They also
    affect the balance between improvement and uncertainty. Hyperparameter fitting adjusts length
    scale and noise, but does not fit signal variance.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    allow_repeated_evaluations : bool
        False deduplicates initial designs and excludes known acquisition
        candidates. True enables explicit noisy repeated evaluations.
    history_stride : int
        Retain the first and latest acquisition iterations, and every history_stride iterations.
        A positive integer.
    history_limit : int | None
        Optional nonnegative cap on retained acquisition records; zero stores no
        acquisition history while iteration counts and callbacks remain complete.
    retain_surrogates : bool
        Retain a refitted surrogate per recorded acquisition iteration.
    retain_trial_points : bool
        Retain trial and optimized candidate designs for acquisition plots.
    initial_evaluations : int
        Target initial observation count, including supplied designs;
        exact deduplication can reduce the evaluated count.
    trial_batch_size : int
        Number of candidate points drawn per iteration when maximizing the
        acquisition function. A positive integer.
    evaluate_from_batch : int
        Number of top-ranked candidates from each trial batch that are
        actually evaluated on the objective. A positive integer, at most ``trial_batch_size``.
    initial_exploration : float
        Offset subtracted from the built-in improvement target.
        Custom acquisition callbacks can use a different interpretation. Finite and nonnegative.
    objective_threshold : float
        Objective value at or below which the search stops early.
        Any value except NaN; negative infinity disables the early stop.
    constraint_tolerance : float | None
        Explicit global feasibility override. None honors each constraint
        source's tolerance, falling back to 1e-6 for unannotated residuals.
    rng : Generator | int | None
        Random generator of the initial and trial design samples: a NumPy Generator, a
        nonnegative integer seed, or None for fresh operating-system entropy.
    kernel_length_scale : float
        Initial length scale of the Gaussian-process kernel.
    noise : float
        Observation noise variance in squared response units, relative to a fixed
        prior signal variance of one. Add it to the kernel diagonal and response
        predictive variance.
    use_surrogate_constraints : bool
        If true, constrain acquisition with predicted constraint means.
        Otherwise, evaluate constraints directly. Actual residuals determine final
        feasibility. Predicted means do not establish a feasibility probability.
    fit_hyperparameters : bool
        Whether the kernel length scale and noise are refit by maximizing
        the marginal likelihood after each batch of evaluations.
    length_scale_bounds : tuple[float, float]
        Lower and upper bounds enforced on the kernel length scale during
        hyperparameter fitting.
    noise_bounds : tuple[float, float]
        Lower and upper bounds enforced on the observation noise during
        hyperparameter fitting.
    hyperparameter_max_iterations : int
        Maximum number of optimizer iterations used when fitting kernel
        hyperparameters. A positive integer.
    acquisition_max_iterations : int
        Maximum number of optimizer iterations used when maximizing the
        acquisition function. A positive integer.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. Return true to request termination.
    """

    allow_repeated_evaluations: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    retain_surrogates: bool = True
    retain_trial_points: bool = True
    max_iterations: int = 30
    initial_evaluations: int = 10
    trial_batch_size: int = 100
    evaluate_from_batch: int = 1
    initial_exploration: float = 0.2
    objective_threshold: float = -np.inf
    constraint_tolerance: float | None = None
    rng: Generator | int | None = None
    kernel_length_scale: float = 1.0
    noise: float = 1e-8
    use_surrogate_constraints: bool = False
    fit_hyperparameters: bool = False
    length_scale_bounds: tuple[float, float] = (1e-3, 1e3)
    noise_bounds: tuple[float, float] = (1e-12, 1.0)
    hyperparameter_max_iterations: int = 100
    acquisition_max_iterations: int = 100
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate acquisition budgets, fitting bounds, callbacks, and retention controls.

        Require positive fitting bounds because fitting uses logarithmic coordinates.
        Permit infinite objective thresholds and a zero history limit.
        Negative infinity disables threshold stopping.
        A zero history limit keeps callbacks and completed work without retained records.
        Freeze the validated arrays and configuration.

        Raises
        ------
        TypeError, ValueError
            A Bayesian control has an unsupported type, shape, or value.
        """
        _normalize_real_fields(self)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name in ("allow_repeated_evaluations", "retain_surrogates", "retain_trial_points"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.initial_evaluations, "initial_evaluations", minimum=1)
        validate_integer(self.trial_batch_size, "trial_batch_size", minimum=1)
        validate_integer(self.evaluate_from_batch, "evaluate_from_batch", minimum=1)
        validate_integer(
            self.hyperparameter_max_iterations, "hyperparameter_max_iterations", minimum=1
        )
        validate_integer(self.acquisition_max_iterations, "acquisition_max_iterations", minimum=1)
        if self.evaluate_from_batch > self.trial_batch_size:
            raise ValueError("evaluate_from_batch must not exceed trial_batch_size.")
        if self.initial_exploration < 0.0 or not np.isfinite(self.initial_exploration):
            raise ValueError("initial_exploration must be finite and nonnegative.")
        if np.isnan(self.objective_threshold):
            raise ValueError("objective_threshold must not be NaN.")
        if self.constraint_tolerance is not None and (
            self.constraint_tolerance < 0.0 or not np.isfinite(self.constraint_tolerance)
        ):
            raise ValueError("constraint_tolerance must be finite and nonnegative.")
        _validate_rng(self.rng)
        if self.kernel_length_scale <= 0.0 or not np.isfinite(self.kernel_length_scale):
            raise ValueError("kernel_length_scale must be finite and positive.")
        if self.noise < 0.0 or not np.isfinite(self.noise):
            raise ValueError("noise must be finite and nonnegative.")
        for name in ("length_scale_bounds", "noise_bounds"):
            values = as_float_array(getattr(self, name), name=name)
            if values.ndim != 1 or values.size != 2:
                raise ValueError(f"{name} must contain two bounds.")
            object.__setattr__(self, name, tuple(float(value) for value in values))
        if (
            len(self.length_scale_bounds) != 2
            or not np.all(np.isfinite(self.length_scale_bounds))
            or not 0.0 < self.length_scale_bounds[0] <= self.length_scale_bounds[1]
        ):
            raise ValueError("length_scale_bounds must be positive and ordered.")
        if (
            len(self.noise_bounds) != 2
            or not np.all(np.isfinite(self.noise_bounds))
            or not 0.0 < self.noise_bounds[0] <= self.noise_bounds[1]
        ):
            raise ValueError("noise_bounds must be positive and ordered.")
        if not isinstance(self.use_surrogate_constraints, bool) or not isinstance(
            self.fit_hyperparameters, bool
        ):
            raise TypeError("use_surrogate_constraints and fit_hyperparameters must be booleans.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BayesianIteration(IterationRecord):
    """Record one acquisition search, selected evaluation batch, and surrogate refit.

    Use previous_surrogate and previous_best_value for the stored acquisition scores. surrogate
    contains the model refitted after evaluated_points and evaluated_objectives are added.
    evaluation_offset counts all earlier observations independently of history retention.
    acquisition_uncertainty_kind identifies latent uncertainty for built-in improvement functions.
    Latent uncertainty excludes observation noise; an undeclared custom policy remains None. This
    separation preserves which model generated the acquisition decisions.

    Attributes
    ----------
    exploration : float
        Offset used in this acquisition cycle before any later update.
    trial_points : FloatArray
        Starting designs for acquisition optimization, shape (trial_batch_size, n_variables).
    candidate_points : FloatArray
        Bounded designs returned by acquisition optimization, one per trial start.
    predicted_improvement : FloatArray
        Acquisition scores at candidate_points, evaluated with the pre-evaluation model.
    evaluated_points : FloatArray
        Selected rows actually evaluated in this cycle; repeats are allowed when configured.
    evaluated_objectives : FloatArray
        Observed scalar objectives at this cycle's evaluated_points.
    surrogate : object | None
        Objective surrogate refitted after this iteration's evaluations, kept so
        the per-iteration progress view can be reconstructed from the trace.
    previous_surrogate, previous_best_value : object | None, float | None
        Pre-evaluation model and incumbent (best candidate so far) used for this acquisition.
        Missing evidence is unavailable and acquisition plotting requires it.
    evaluation_offset : int | None
        Number of actual evaluations before this cycle, independent of retention.
    acquisition_uncertainty_kind : {'latent', 'response'} | None
        Named uncertainty used by the built-in acquisitions (latent); None for
        custom acquisitions whose uncertainty policy is not declared here.
    """

    exploration: float
    trial_points: FloatArray
    candidate_points: FloatArray
    predicted_improvement: FloatArray
    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    surrogate: object | None = None
    previous_surrogate: object | None = None
    previous_best_value: float | None = None
    evaluation_offset: int | None = None
    acquisition_uncertainty_kind: Literal["latent", "response"] | None = "latent"


BayesianSampler = Callable[[Bounds, int, Generator, str], FloatArray]


AcquisitionFunction = Callable[[FloatArray, "GaussianProcess", float, float], FloatArray]


AcquisitionOptimizer = Callable[
    [
        Callable[[FloatArray], float],
        FloatArray,
        Bounds,
        Sequence[dict[str, object]],
    ],
    FloatArray,
]


ExplorationUpdate = Callable[[float, float, int], float]


ModelTrainer = Callable[[FloatArray, FloatArray, BayesianOptions], "GaussianProcess"]


@account_evaluations
def bayesian_optimization(
    problem: OptimizationProblem,
    *,
    options: BayesianOptions | None = None,
    sampling_function: BayesianSampler | None = None,
    acquisition_function: AcquisitionFunction | None = None,
    acquisition_optimizer: AcquisitionOptimizer | None = None,
    exploration_update: ExplorationUpdate | None = None,
    model_trainer: ModelTrainer | None = None,
) -> BayesianOptimizationResult:
    """Minimize a bounded scalar objective with a Gaussian process (GP) surrogate.

    Use the supplied BayesianOptions or their defaults with continuous finite design bounds.
    Preserve valid seeds, sample missing initial rows, and exclude exact repeats unless repeated
    evaluations are enabled. Optimize expected or probability of improvement from trial starts and
    evaluate the highest-ranked new candidates. Use SciPy sequential least squares programming
    (SLSQP) for acquisition optimization unless a callback replaces it. Return observations, the
    best callback-feasible candidate, fitted models, and acquisition history. If no observation is
    feasible, use the unconstrained observation minimum with separate failure evidence. Actual
    constraint residuals qualify feasible threshold success; surrogate predictions alone cannot
    certify it. Final feasibility uses the selected observation's original residuals. A repeated
    coordinate cannot replace that observation's objective or constraints.

    A surrogate is a predictive model fitted to objective observations. An acquisition function
    scores where to evaluate next using predicted improvement and uncertainty. Expected improvement
    averages possible improvement sizes; probability of improvement measures the chance of beating
    the target.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : BayesianOptions | None
        Initial-sample, iteration, candidate, exploration, and random-generator
        controls; :class:`BayesianOptions` defaults are used when omitted.
    sampling_function : BayesianSampler | None
        Optional ``(bounds, count, rng, phase) -> samples`` callback.
        phase is 'initial' or 'trial'. Return finite real in-box designs with
        shape ``(count, n_variables)``. A zero count does not call the sampler.
        If omitted, sample uniformly within bounds.
    acquisition_function : AcquisitionFunction | None
        Optional ``(points, model, current_best, exploration) -> scores`` callback.
        Accept one design vector or sample-major design rows. Return one finite
        nonnegative score per design. Larger scores receive higher selection priority.
        If omitted, use :func:`expected_improvement`. Pass
        ``acquisition_function=probability_of_improvement`` to use probability of improvement.
    acquisition_optimizer : AcquisitionOptimizer | None
        Optional ``(negative_acquisition, start, bounds, constraints) -> design``
        callback. start is a copy. Minimize the supplied scalar and return a finite
        real vector with shape ``(n_variables,)``. The method clips the design
        to bounds before scoring it. constraints is a tuple of SciPy dictionaries:
        inequalities require nonnegative values, and equalities require zero values.
        If omitted, use sequential least squares programming (SLSQP).
    exploration_update : ExplorationUpdate | None
        Optional callback returning the next nonnegative exploration offset from
        its initial value, current value, and one-based (first index is 1) iteration. By default the
        offset is halved after the first iteration.
    model_trainer : ModelTrainer | None
        Optional ``(copied_points, copied_values, options) -> GaussianProcess``
        callback. Points have shape ``(n_samples, n_variables)`` and scalar
        responses have shape ``(n_samples,)``. options is the BayesianOptions
        record. Require a GaussianProcess instance with its prediction interface.
        If omitted, use the built-in Gaussian-process (GP) fitter.

    Returns
    -------
    BayesianOptimizationResult
        Best callback-feasible design, or the observation minimum when none is feasible.
        Include observations, constraints, the fitted surrogate, status, and history.
    """

    options = BayesianOptions() if options is None else options
    problem.require_continuous("bayesian_optimization")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("Bayesian optimization requires finite bounds.")
    # Convert the rng control once and keep the state before the first draw for replay.
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    initial_count = problem.initial_design.shape[0]
    if initial_count > options.initial_evaluations:
        raise ValueError("initial designs cannot exceed initial_evaluations.")
    sampled = _bayesian_samples(
        problem.bounds,
        options.initial_evaluations - initial_count,
        generator,
        "initial",
        sampling_function,
    )
    points = np.vstack((problem.initial_design, sampled))
    if not options.allow_repeated_evaluations:
        points = np.unique(points, axis=0)
    initial_points = points.copy()
    objectives = _objective_values(problem, points)
    constraints = _constraint_values(problem, points)
    best_index, feasible_exists = _best_index(objectives, constraints, options.constraint_tolerance)
    best_point, best_objective_value = points[best_index].copy(), float(objectives[best_index])
    initial_point, initial_objective_value = best_point.copy(), best_objective_value
    model = _train_model(points, objectives, options, model_trainer)
    initial_model = model
    history: list[BayesianIteration] = []
    completed_iterations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    acquisition: AcquisitionFunction = acquisition_function or expected_improvement
    exploration = options.initial_exploration
    for iteration in range(1, options.max_iterations + 1):
        if feasible_exists and best_objective_value <= options.objective_threshold:
            status = OptimizationStatus.OBJECTIVE_THRESHOLD
            break
        if iteration > 1:
            exploration = (
                exploration / 2.0
                if exploration_update is None
                else _as_real_scalar(
                    exploration_update(options.initial_exploration, exploration, iteration),
                    name="exploration_update",
                )
            )
            if exploration < 0.0 or not np.isfinite(exploration):
                raise ValueError("exploration_update must return a finite nonnegative value.")
        trial_points = _bayesian_samples(
            problem.bounds,
            options.trial_batch_size,
            generator,
            "trial",
            sampling_function,
        )
        candidate_points = np.empty_like(trial_points)
        improvements = np.empty(options.trial_batch_size)
        bounds = list(zip(problem.bounds.lower, problem.bounds.upper, strict=True))
        constraint_models = _constraint_models(constraints, points, options, model_trainer)
        scipy_constraints: list[dict[str, object]] = []
        if problem.has_constraints:
            if options.use_surrogate_constraints:
                inequality_models, equality_models = constraint_models
                scipy_constraints.extend(
                    {
                        "type": "ineq",
                        "fun": lambda candidate_point, model=model: (
                            -float(model.predict(candidate_point).mean[0])
                        ),
                    }
                    for model in inequality_models
                )
                scipy_constraints.extend(
                    {
                        "type": "eq",
                        "fun": lambda candidate_point, model=model: float(
                            model.predict(candidate_point).mean[0]
                        ),
                    }
                    for model in equality_models
                )
            else:
                if constraints.inequality.shape[1]:
                    scipy_constraints.append(
                        {
                            "type": "ineq",
                            "fun": partial(
                                _direct_constraint,
                                constraints=problem.evaluate_constraints,
                                equality=False,
                            ),
                        }
                    )
                if constraints.equality.shape[1]:
                    scipy_constraints.append(
                        {
                            "type": "eq",
                            "fun": partial(
                                _direct_constraint,
                                constraints=problem.evaluate_constraints,
                                equality=True,
                            ),
                        }
                    )
        acquisition_objective = partial(
            _negative_custom_acquisition,
            acquisition=acquisition,
            model=model,
            current_best=best_objective_value,
            exploration=exploration,
        )

        for index, start in enumerate(trial_points):
            if acquisition_optimizer is None:
                result = minimize(
                    acquisition_objective,
                    start,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=scipy_constraints,
                    options={
                        "maxiter": options.acquisition_max_iterations,
                        "disp": False,
                    },
                )
                candidate = np.asarray(
                    result.x if result.x is not None else start, dtype=np.float64
                )
            else:
                candidate = as_float_array(
                    acquisition_optimizer(
                        acquisition_objective,
                        start.copy(),
                        problem.bounds,
                        tuple(scipy_constraints),
                    ),
                    name="acquisition_optimizer",
                )
                if candidate.shape != start.shape or not np.all(np.isfinite(candidate)):
                    raise ValueError("acquisition_optimizer must return one finite design vector.")
            candidate_points[index] = np.clip(candidate, problem.bounds.lower, problem.bounds.upper)
            improvements[index] = _as_real_scalar(
                acquisition(candidate_points[index], model, best_objective_value, exploration),
                name="acquisition_function",
            )
        if not np.all(np.isfinite(improvements)) or np.any(improvements < 0.0):
            raise ValueError(
                "acquisition_function must return finite nonnegative predicted improvement."
            )
        selected_points: list[FloatArray] = []
        for candidate_index in np.argsort(-improvements, kind="stable"):
            candidate = candidate_points[candidate_index]
            if not options.allow_repeated_evaluations:
                known = np.any(np.all(points == candidate, axis=1))
                duplicate = any(np.array_equal(candidate, previous) for previous in selected_points)
                if known or duplicate:
                    continue
            selected_points.append(candidate)
            if len(selected_points) == options.evaluate_from_batch:
                break
        if not selected_points:
            status = OptimizationStatus.NO_FEASIBLE_STEP
            break
        evaluate_points = np.asarray(selected_points)
        previous_model = model
        previous_best_value = best_objective_value
        evaluation_offset = points.shape[0]
        evaluate_objectives = _objective_values(problem, evaluate_points)
        evaluate_constraints = _constraint_values(problem, evaluate_points)
        points = np.vstack((points, evaluate_points))
        objectives = np.concatenate((objectives, evaluate_objectives))
        constraints = ConstraintValues(
            np.vstack((constraints.inequality, evaluate_constraints.inequality)),
            np.vstack((constraints.equality, evaluate_constraints.equality)),
            inequality_tolerance=constraints.inequality_tolerance,
            equality_tolerance=constraints.equality_tolerance,
        )
        model = _train_model(points, objectives, options, model_trainer)
        best_index, feasible_exists = _best_index(
            objectives, constraints, options.constraint_tolerance
        )
        best_point, best_objective_value = points[best_index].copy(), float(objectives[best_index])
        current_record = BayesianIteration(
            iteration=iteration,
            point=best_point.copy(),
            objective_value=best_objective_value,
            exploration=exploration,
            trial_points=trial_points
            if options.retain_trial_points
            else np.empty((0, problem.bounds.dimension)),
            candidate_points=candidate_points
            if options.retain_trial_points
            else np.empty((0, problem.bounds.dimension)),
            predicted_improvement=improvements,
            evaluated_points=evaluate_points,
            evaluated_objectives=evaluate_objectives,
            surrogate=model if options.retain_surrogates else None,
            previous_surrogate=previous_model if options.retain_surrogates else None,
            previous_best_value=previous_best_value,
            evaluation_offset=evaluation_offset,
            acquisition_uncertainty_kind="latent"
            if acquisition is expected_improvement or acquisition is probability_of_improvement
            else None,
        )
        completed_iterations = iteration
        history.append(current_record)
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(current_record):
            status = OptimizationStatus.STOPPED
            break
    if (
        status is OptimizationStatus.MAX_ITERATIONS
        and feasible_exists
        and best_objective_value <= options.objective_threshold
    ):
        status = OptimizationStatus.OBJECTIVE_THRESHOLD
    return BayesianOptimizationResult(
        problem=problem,
        point=best_point,
        objective_value=best_objective_value,
        status=status,
        success=status is OptimizationStatus.OBJECTIVE_THRESHOLD,
        useful_completion=(
            feasible_exists
            and np.isfinite(best_objective_value)
            and status
            in (
                OptimizationStatus.OBJECTIVE_THRESHOLD,
                OptimizationStatus.MAX_ITERATIONS,
                OptimizationStatus.NO_FEASIBLE_STEP,
            )
        ),
        message=(
            "Objective threshold reached."
            if status is OptimizationStatus.OBJECTIVE_THRESHOLD
            else (
                "Stopped by callback."
                if status is OptimizationStatus.STOPPED
                else (
                    "Acquisition returned no unevaluated design."
                    if status is OptimizationStatus.NO_FEASIBLE_STEP
                    else "Maximum iterations reached."
                )
            )
        ),
        n_iterations=completed_iterations,
        counts=EvaluationCounts(),
        initial_point=initial_point,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        evaluated_points=points,
        evaluated_objectives=objectives,
        evaluated_constraints=constraints,
        selected_observation_index=best_index,
        surrogate=model,
        initial_surrogate=initial_model,
        initial_points=initial_points,
        objective_threshold=options.objective_threshold,
        constraint_tolerance=options.constraint_tolerance,
        initial_rng_state=initial_rng_state,
    )


@dataclass(frozen=True, slots=True, eq=False)
class GaussianProcessPrediction(ImmutableArrayRecord):
    """Store aligned predictive means, standard deviations, and the uncertainty kind.

    Require finite one-dimensional arrays with equal shape and nonnegative deviations. Response
    uncertainty includes observation noise; latent uncertainty describes the underlying process. The
    named quantity prevents acquisition and plots from silently mixing these two variances.

    Attributes
    ----------
    mean : FloatArray
        Predictive mean at each query point.
    standard_deviation : FloatArray
        Predictive standard deviation at each query point.
    uncertainty_kind : {'response', 'latent'}
        Response includes observation noise; latent describes the process itself.
    """

    mean: FloatArray
    standard_deviation: FloatArray
    uncertainty_kind: Literal["response", "latent"] = "response"

    def __post_init__(self) -> None:
        """Validate and freeze aligned scalar prediction vectors.

        Require finite means, nonnegative finite deviations, and a response or latent uncertainty
        label. Reject inconsistent shapes before the predictions reach acquisition or plotting code.
        """
        mean = as_float_array(self.mean, name="mean")
        deviation = as_float_array(self.standard_deviation, name="standard_deviation")
        if (
            mean.ndim != 1
            or deviation.shape != mean.shape
            or not np.all(np.isfinite(mean))
            or not np.all(np.isfinite(deviation))
            or np.any(deviation < 0)
        ):
            raise ValueError("mean and standard_deviation must be aligned finite vectors")
        if self.uncertainty_kind not in {"response", "latent"}:
            raise ValueError("uncertainty_kind must be 'response' or 'latent'")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "standard_deviation", deviation)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class GaussianProcess(ImmutableArrayRecord):
    """Fit a read-only isotropic radial basis function (RBF) Gaussian process (GP).

    Require nonempty finite design rows with one scalar training value per row. Use positive
    length_scale and nonnegative noise, defaulting to 1 and 1e-8. Keep prior signal variance fixed
    at one in squared response units. Center values on their empirical mean without variance
    normalization. Factor the dense covariance with Cholesky decomposition. Scale the mean reduction
    and kernel distances before arithmetic that can overflow. Reject nonfinite centered values,
    factors, or fitted weights at construction. Noise adds observation variance to the training
    diagonal and response predictions. The isotropic kernel uses one length scale for every
    coordinate; caller variable scaling affects its meaning. Singular covariance can prevent
    construction when noise is insufficient.

    A Gaussian process is a probabilistic function model specified by mean and covariance.
    Isotropic means one distance scale is shared by all design coordinates.
    The RBF covariance is exp(-0.5 * squared scaled distance), without a signal-amplitude factor.
    With fixed length_scale and noise, rescaling training values rescales predicted means
    but leaves noise-free process (latent) deviations unchanged.
    Choose response units and noise together.
    Noise is measured against the fixed unit prior variance.
    Cholesky factorization writes a positive definite covariance as a triangular matrix times its
    transpose.

    Attributes
    ----------
    training_points : FloatArray
        Finite design-row matrix used by the fitted covariance.
    training_values : FloatArray
        One finite scalar observation for each stored design row.
    length_scale : float
        Positive shared kernel distance scale in the supplied design coordinates.
    noise : float
        Nonnegative observation-noise variance in squared response units. Added
        to the training kernel diagonal and to response predictive variance.

    Raises
    ------
    ValueError
        Training data or hyperparameters are invalid, or centered observations
        and fitted weights exceed the finite numerical range.
    numpy.linalg.LinAlgError
        The covariance is not positive definite at the supplied noise variance.
    """

    training_points: FloatArray
    training_values: FloatArray
    length_scale: float = 1.0
    noise: float = 1e-8
    _factor: tuple[FloatArray, bool] = field(init=False, repr=False)
    _alpha: FloatArray = field(init=False, repr=False)
    _mean: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Fit and freeze a covariance model for aligned finite training observations.

        Add observation noise to the covariance diagonal and factor the resulting matrix.
        Center responses before solving for prediction weights.
        These weights condition predictions on the observed response variation.
        Reject fitted values outside the finite numerical range.

        Raises
        ------
        ValueError
            Training data, hyperparameters, or fitted arithmetic are invalid.
        numpy.linalg.LinAlgError
            The covariance is not positive definite at the supplied noise variance.
        """
        _normalize_real_fields(self)
        points = as_float_array(self.training_points, name="training_points")
        values = as_float_array(self.training_values, name="training_values").reshape(-1)
        if points.ndim != 2 or points.shape[0] != values.size:
            raise ValueError("training_points and training_values are incompatible.")
        if points.size == 0 or not np.all(np.isfinite(points)) or not np.all(np.isfinite(values)):
            raise ValueError("training_points and training_values must be nonempty and finite.")
        if (
            not np.isfinite(self.length_scale)
            or not np.isfinite(self.noise)
            or self.length_scale <= 0.0
            or self.noise < 0.0
        ):
            raise ValueError("length_scale must be positive and noise nonnegative.")
        kernel = _rbf_kernel(points, points, self.length_scale)
        kernel.flat[:: kernel.shape[0] + 1] += self.noise
        factor = cho_factor(kernel, lower=True, check_finite=False)
        if not np.all(np.isfinite(factor[0])):
            raise ValueError(
                "GaussianProcess covariance factor exceeds the finite numerical range."
            )
        mean, centered = _center_training_values(values)
        with np.errstate(over="ignore", invalid="ignore"):
            alpha = cho_solve(factor, centered, check_finite=False)
        if not np.all(np.isfinite(alpha)):
            raise ValueError(
                "training_values produce fitted weights outside the finite numerical range."
            )
        object.__setattr__(self, "training_points", points)
        object.__setattr__(self, "training_values", values)
        object.__setattr__(self, "_factor", factor)
        object.__setattr__(self, "_mean", mean)
        object.__setattr__(self, "_alpha", alpha)
        ImmutableArrayRecord.__post_init__(self)

    def predict(
        self, points: ArrayLike, *, uncertainty_kind: Literal["response", "latent"] = "response"
    ) -> GaussianProcessPrediction:
        """Return posterior means and deviations for finite query design rows.

        Normalize a single vector to one query row and require the training variable width. Default
        uncertainty_kind='response' adds observation noise to latent posterior variance. For
        'latent', report the variance of the underlying process instead. Clip small negative
        calculated latent variances to zero before taking square roots. Cross-covariance and the
        fitted Cholesky solve condition predictions on the stored observations.

        Posterior predictions condition the model on the stored observations.
        Cross-covariance measures dependence between query and training designs.
        Cholesky factors permit solving the covariance system without explicitly inverting it.

        Parameters
        ----------
        points : array_like
            Design points with one sample per row to evaluate.
        uncertainty_kind : {'response', 'latent'}
            Response uncertainty includes observation noise variance. Latent
            uncertainty describes the underlying noise-free process.

        Returns
        -------
        GaussianProcessPrediction
            Predictive mean and standard deviation at each query point.
        """

        if uncertainty_kind not in {"response", "latent"}:
            raise ValueError("uncertainty_kind must be 'response' or 'latent'.")
        query = as_float_array(points, name="points")
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if (
            query.ndim != 2
            or query.shape[1] != self.training_points.shape[1]
            or not np.all(np.isfinite(query))
        ):
            raise ValueError("points must be finite with the training_points width.")
        cross = _rbf_kernel(self.training_points, query, self.length_scale)
        mean = self._mean + cross.T @ self._alpha
        solved = cho_solve(self._factor, cross, check_finite=False)
        variance = np.maximum(1.0 - np.sum(cross * solved, axis=0), 0.0)
        if uncertainty_kind == "response":
            variance = variance + self.noise
        return GaussianProcessPrediction(
            mean=np.asarray(mean, dtype=np.float64),
            standard_deviation=np.sqrt(variance),
            uncertainty_kind=uncertainty_kind,
        )

    def log_marginal_likelihood(self) -> float:
        """Return the centered training-data log marginal likelihood at fitted parameters.

        Use covariance fit, determinant, and Gaussian normalization terms.
        If covariance factorization is singular or fitted arithmetic exceeds the finite
        numerical range, return negative infinity.
        This likelihood scores how well the fitted kernel explains the observed scalar
        variation.

        Marginal likelihood is the observation probability density after accounting for
        uncertainty in the modeled function.
        Its logarithm combines fit quality with covariance size.

        Returns
        -------
        float
            Log marginal likelihood of the centered training targets. A
            singular covariance or unrepresentable fit produces ``-inf``.
        """

        return _log_marginal_likelihood(
            self.training_points,
            self.training_values,
            self.length_scale,
            self.noise,
        )

    @classmethod
    def fit(
        cls,
        training_points: ArrayLike,
        training_values: ArrayLike,
        *,
        length_scale: float = 1.0,
        noise: float = 1e-8,
        optimize_hyperparameters: bool = True,
        length_scale_bounds: tuple[float, float] = (1e-3, 1e3),
        noise_bounds: tuple[float, float] = (1e-12, 1.0),
        max_iterations: int = 100,
    ) -> GaussianProcess:
        """Construct a Gaussian process (GP) and optionally optimize its kernel parameters.

        Default to length_scale=1, noise=1e-8, and optimize_hyperparameters=True. The initial model
        must first satisfy construction and covariance-factorization requirements. When fitting is
        enabled, optimize positive parameters in logarithmic coordinates with bounded limited-memory
        Broyden-Fletcher-Goldfarb-Shanno (L-BFGS-B). Use the fitted model only if parameters are
        finite and its likelihood is no worse than the initial model. Otherwise, return the initial
        fit. Logarithmic coordinates preserve positive length scale and observation variance.

        Hyperparameters control the covariance model rather than individual response values.
        Marginal likelihood scores the observations under that model.
        L-BFGS-B is a bounded limited-memory method using gradient changes to approximate curvature.

        Parameters
        ----------
        training_points : array_like
            Training designs with one sample per row with shape ``(n_samples, n_variables)``.
        training_values : array_like
            Scalar response for each training design; flattened to
            ``(n_samples,)``.
        length_scale : float
            Positive initial radial-basis-kernel length scale.
        noise : float
            Nonnegative observation-noise variance applied to the training
            kernel diagonal and response predictions.
        optimize_hyperparameters : bool
            Whether to optimize length scale and noise by maximizing marginal
            likelihood. If false, the supplied values are retained.
        length_scale_bounds : tuple[float, float]
            Positive inclusive lower and upper bounds for the fitted length scale.
        noise_bounds : tuple[float, float]
            Positive inclusive lower and upper bounds for the fitted noise level.
        max_iterations : int
            Positive L-BFGS-B iteration limit for hyperparameter fitting.

        Returns
        -------
        GaussianProcess
            The fitted model instance.
        """

        initial = cls(
            as_float_array(training_points, name="training_points"),
            as_float_array(training_values, name="training_values"),
            length_scale,
            noise,
        )
        if not optimize_hyperparameters:
            return initial
        length_scale_bounds = _validate_hyperparameter_bounds(
            length_scale_bounds, "length_scale_bounds"
        )
        noise_bounds = _validate_hyperparameter_bounds(noise_bounds, "noise_bounds")
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        log_bounds = (
            (float(np.log(length_scale_bounds[0])), float(np.log(length_scale_bounds[1]))),
            (float(np.log(noise_bounds[0])), float(np.log(noise_bounds[1]))),
        )
        starting_parameters = np.log(
            np.array(
                [
                    np.clip(length_scale, *length_scale_bounds),
                    np.clip(max(noise, noise_bounds[0]), *noise_bounds),
                ]
            )
        )
        objective = partial(
            _negative_log_marginal_likelihood,
            training_points=initial.training_points,
            training_values=initial.training_values,
        )
        result = minimize(
            objective,
            starting_parameters,
            method="L-BFGS-B",
            bounds=log_bounds,
            options={"maxiter": max_iterations},
        )
        parameters = np.asarray(result.x, dtype=np.float64)
        if parameters.shape != (2,) or not np.all(np.isfinite(parameters)):
            return initial
        fitted_length_scale, fitted_noise = np.exp(parameters)
        fitted = cls(
            initial.training_points,
            initial.training_values,
            float(fitted_length_scale),
            float(fitted_noise),
        )
        return (
            fitted
            if fitted.log_marginal_likelihood() >= initial.log_marginal_likelihood()
            else initial
        )


def _rbf_kernel(left: FloatArray, right: FloatArray, length_scale: float) -> FloatArray:
    """Return an isotropic radial basis function (RBF) cross-covariance matrix.

    Divide coordinate differences by length_scale before squaring them.
    If subtraction overflows, divide the original coordinates before subtraction.
    Infinite dimensionless distances represent zero correlation; reject indeterminate values.
    Accumulate one coordinate at a time in two-dimensional distance storage.
    Evaluate exp(-0.5*dimensionless_distance_squared), without a coordinate-difference tensor.
    Nearby designs therefore have higher prior correlation.

    Parameters
    ----------
    left, right : FloatArray
        Validated finite design-row matrices with the same coordinate width.
    length_scale : float
        Validated finite positive distance scale in the supplied coordinate units.

    Returns
    -------
    FloatArray
        Dimensionless covariance matrix with shape (n_left, n_right).

    Raises
    ------
    ValueError
        Kernel arithmetic produces an indeterminate value outside the finite numerical range.
    """
    distance_squared = np.zeros((left.shape[0], right.shape[0]), dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for column in range(left.shape[1]):
            difference = left[:, [column]] - right[:, column]
            overflowed = np.isinf(difference)
            difference /= length_scale
            if np.any(overflowed):
                scaled_difference = (
                    left[:, [column]] / length_scale - right[:, column] / length_scale
                )
                difference[overflowed] = scaled_difference[overflowed]
            np.square(difference, out=difference)
            distance_squared += difference
        distance_squared *= -0.5
        np.exp(distance_squared, out=distance_squared)
    if not np.all(np.isfinite(distance_squared)):
        raise ValueError("GaussianProcess kernel exceeds the finite numerical range.")
    return distance_squared


def _center_training_values(values: FloatArray) -> tuple[float, FloatArray]:
    """Return an overflow-safe empirical mean and centered finite observations.

    Divide finite nonempty values by their largest magnitude before reducing their mean.
    Restore response units after the reduction. This avoids overflow when a finite
    constant response would overflow an unscaled sum.
    Subtract the mean and reject centered responses beyond the finite numerical range.

    Parameters
    ----------
    values : FloatArray
        Nonempty finite scalar observation vector.

    Returns
    -------
    tuple[float, FloatArray]
        Empirical mean and aligned centered observations in the original response units.

    Raises
    ------
    ValueError
        Centered observations cannot be represented as finite float64 values.
    """
    scale = float(np.max(np.abs(values)))
    mean = float(np.mean(values / scale) * scale) if scale > 0.0 else 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        centered = values - mean
    if not np.isfinite(mean) or not np.all(np.isfinite(centered)):
        raise ValueError("training_values cannot be centered within the finite numerical range.")
    return mean, centered


def _validate_hyperparameter_bounds(bounds: tuple[float, float], name: str) -> tuple[float, float]:
    """Return a finite positive ordered pair of kernel-parameter bounds.

    Require exactly two real values and allow equal endpoints.
    Positive bounds keep the later logarithmic optimization coordinates defined.

    Parameters
    ----------
    bounds : tuple[float, float]
        Candidate ``(lower, upper)`` bounds of a kernel parameter.
    name : str
        Option name used in the error message.

    Returns
    -------
    tuple[float, float]
        Bounds with ``0 < lower <= upper < inf``.

    Raises
    ------
    ValueError
        The value is not a pair of finite, positive, ordered real numbers.
    """

    values = as_float_array(bounds, name=name)
    if (
        values.ndim != 1
        or values.size != 2
        or not 0.0 < values[0] <= values[1]
        or not np.all(np.isfinite(values))
    ):
        raise ValueError(f"{name} must contain finite positive ordered values.")
    return float(values[0]), float(values[1])


def _log_marginal_likelihood(
    training_points: FloatArray,
    training_values: FloatArray,
    length_scale: float,
    noise: float,
) -> float:
    """Return the Gaussian-process (GP) log marginal likelihood of centered observations.

    Add noise to the radial basis covariance diagonal and use a Cholesky solve.
    Combine the quadratic fit term, log determinant, and Gaussian normalization.
    If factorization or finite fitting fails, return negative infinity so invalid covariance models
    cannot improve the fit.

    With centered values y, covariance ``K = k(X, X) + noise * I``, and its Cholesky factor L,
    the value is ``-0.5 * y @ inv(K) @ y - sum(log(diag(L))) - 0.5 * n * log(2 * pi)``. The
    middle term equals ``-0.5 * log(det(K))``.

    Parameters
    ----------
    training_points : FloatArray
        Finite training design rows, shape (n, n_variables).
    training_values : FloatArray
        Finite training values, shape (n,). The function centers them on their mean.
    length_scale : float
        Positive finite kernel length scale.
    noise : float
        Nonnegative finite observation variance added to the covariance diagonal.

    Returns
    -------
    float
        Finite log marginal likelihood, or negative infinity when the covariance is singular or
        the arithmetic leaves the float64 range.
    """

    try:
        kernel = _rbf_kernel(training_points, training_points, length_scale)
        kernel.flat[:: kernel.shape[0] + 1] += noise
        _, centered = _center_training_values(training_values)
        factor, lower = cho_factor(kernel, lower=True, check_finite=False)
        with np.errstate(over="ignore", invalid="ignore"):
            kernel_weights = cho_solve((factor, lower), centered, check_finite=False)
    except (np.linalg.LinAlgError, ValueError):
        return -np.inf
    if not np.all(np.isfinite(factor)) or not np.all(np.isfinite(kernel_weights)):
        return -np.inf
    log_determinant_term = float(np.sum(np.log(np.diag(factor))))
    with np.errstate(over="ignore", invalid="ignore"):
        likelihood = float(
            -0.5 * centered @ kernel_weights
            - log_determinant_term
            - 0.5 * training_values.size * np.log(2.0 * np.pi)
        )
    return likelihood if np.isfinite(likelihood) else -np.inf


def _negative_log_marginal_likelihood(
    log_parameters: FloatArray,
    *,
    training_points: FloatArray,
    training_values: FloatArray,
) -> float:
    """Return a minimization score for logarithmic Gaussian-process (GP) parameters.

    Exponentiate log_parameters to obtain positive length scale and noise. Negate a finite log
    marginal likelihood; otherwise, return the largest finite float64 value. This score lets a
    bounded optimizer reject singular parameter choices.

    Parameters
    ----------
    log_parameters : FloatArray
        Natural logarithms of the length scale and the noise variance, shape (2,).
    training_points : FloatArray
        Finite training design rows, shape (n, n_variables).
    training_values : FloatArray
        Finite training values, shape (n,).

    Returns
    -------
    float
        Finite score to minimize: the negative log marginal likelihood, or the largest finite
        float64 value for an invalid model.
    """

    length_scale, noise = np.exp(log_parameters)
    likelihood = _log_marginal_likelihood(
        training_points,
        training_values,
        float(length_scale),
        float(noise),
    )
    return -likelihood if np.isfinite(likelihood) else np.finfo(np.float64).max


def _standard_normal_cdf(z: FloatArray) -> FloatArray:
    """Return the standard normal cumulative distribution function, written Phi(z).

    Phi(z) is the probability that a standard normal variable (mean 0, variance 1) is at most
    ``z``. The improvement measures use it as the probability that the model value lies below
    the improvement target. SciPy ``scipy.special.ndtr`` evaluates it with full relative
    accuracy in both tails, so no cancellation from ``1 - Phi(-z)`` occurs.

    Parameters
    ----------
    z : FloatArray
        Real standardized values. Every real value is valid; infinities give 0 and 1.

    Returns
    -------
    FloatArray
        Probabilities in ``[0, 1]`` with the shape of ``z``.
    """
    return np.asarray(ndtr(z), dtype=np.float64)


def _standard_normal_pdf(z: FloatArray) -> FloatArray:
    """Return the standard normal probability density function, written phi(z).

    phi(z) = exp(-z**2 / 2) / sqrt(2 * pi) is the density of a standard normal variable at ``z``.
    Expected improvement uses it for the part of the average improvement that the model
    uncertainty adds. The closed form is exact; for ``|z|`` above about 38.6 the result
    underflows to zero, which is also the correct limit.

    Parameters
    ----------
    z : FloatArray
        Real standardized values.

    Returns
    -------
    FloatArray
        Nonnegative densities, at most ``1 / sqrt(2 * pi)``, with the shape of ``z``.
    """
    return np.asarray(np.exp(-0.5 * np.square(z)) / np.sqrt(2.0 * np.pi), dtype=np.float64)


def expected_improvement(
    points: ArrayLike,
    model: GaussianProcess,
    current_best: float,
    exploration: float = 0.0,
) -> FloatArray:
    """Return expected improvement (EI) for minimization at each query design.

    Request latent Gaussian-process uncertainty, which excludes observation noise. Define
    improvement as current_best minus predicted mean minus exploration. When deviation exceeds
    machine epsilon, use Gaussian cumulative-probability and density terms. Otherwise, return the
    positive part of zero-uncertainty improvement. For finite valid inputs, EI is nonnegative and
    uses objective-value units. The outer optimizer validates its nonnegative exploration policy;
    this helper converts real scalar inputs without that policy check.

    Expected improvement averages the positive improvement over the Gaussian predicted-value
    distribution. A zero-uncertainty prediction instead has one fixed possible value.

    Parameters
    ----------
    points : array_like
        Design points with one sample per row to evaluate.
    model : GaussianProcess
        Fitted surrogate model used to predict responses.
    current_best : float
        Best observed scalar objective value, the improvement reference. With a finite value
        and finite ``exploration``, scores are finite unless ``current_best - mean -
        exploration`` overflows. A NaN input propagates to NaN scores.
    exploration : float
        Real scalar improvement-target offset, default zero; the outer optimizer requires it
        nonnegative.

    Returns
    -------
    FloatArray
        Nonnegative expected improvement for each query row, shape
        ``(n_points,)``, in objective-value units.
    """

    current_best = _as_real_scalar(current_best, name="current_best")
    exploration = _as_real_scalar(exploration, name="exploration")
    prediction = model.predict(points, uncertainty_kind="latent")
    improvement = current_best - prediction.mean - exploration
    standard_deviation = prediction.standard_deviation
    result = np.maximum(improvement, 0.0)
    nonzero = standard_deviation > np.finfo(np.float64).eps
    z = np.zeros_like(improvement)
    z[nonzero] = improvement[nonzero] / standard_deviation[nonzero]
    # EI = I * Phi(I / s) + s * phi(I / s), with improvement I and deviation s.
    result[nonzero] = improvement[nonzero] * _standard_normal_cdf(z[nonzero]) + standard_deviation[
        nonzero
    ] * _standard_normal_pdf(z[nonzero])
    return result


def probability_of_improvement(
    points: ArrayLike,
    model: GaussianProcess,
    current_best: float,
    exploration: float = 0.0,
) -> FloatArray:
    """Return minimization probability of improvement (PI) for each query design.

    Request latent Gaussian-process uncertainty and subtract exploration from the improvement
    target. For resolved nonzero deviation, use the Gaussian probability of beating that target.
    Otherwise, return one for strictly positive zero-uncertainty improvement and zero for no
    improvement. For finite valid inputs, results lie in [0, 1]. The outer optimizer validates its
    exploration policy; this helper only converts its scalar inputs.

    The probability integrates predicted values below the improvement target.
    With zero uncertainty, the prediction either beats that target or does not.

    Parameters
    ----------
    points : array_like
        Design points with one sample per row to evaluate.
    model : GaussianProcess
        Fitted surrogate model used to predict responses.
    current_best : float
        Best observed scalar objective value, the improvement reference. With a finite value
        and finite ``exploration``, scores lie in ``[0, 1]``; an overflowed improvement maps to
        zero or one. A NaN input can propagate to NaN scores.
    exploration : float
        Real scalar improvement-target offset, default zero; the outer optimizer requires it
        nonnegative.

    Returns
    -------
    FloatArray
        Improvement probability for each query row, shape ``(n_points,)``,
        with values in ``[0, 1]``.
    """

    current_best = _as_real_scalar(current_best, name="current_best")
    exploration = _as_real_scalar(exploration, name="exploration")
    prediction = model.predict(points, uncertainty_kind="latent")
    improvement = current_best - prediction.mean - exploration
    result = (improvement > 0.0).astype(np.float64)
    nonzero = prediction.standard_deviation > np.finfo(np.float64).eps
    # PI = Phi(I / s): the probability that the model value lies below the improvement target.
    result[nonzero] = _standard_normal_cdf(
        improvement[nonzero] / prediction.standard_deviation[nonzero]
    )
    return result


def _objective_values(problem: OptimizationProblem, points: FloatArray) -> FloatArray:
    """Return one finite scalar objective per design row.

    Evaluate problem.objective, flatten its real result, and require the supplied row count. This
    Bayesian model uses scalar responses rather than automatic multiobjective aggregation.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose objective callback is evaluated.
    points : FloatArray
        Design rows, shape (n_samples, n_variables).

    Returns
    -------
    FloatArray
        Finite objective values, shape (n_samples,).

    Raises
    ------
    ValueError
        The output does not hold one finite value per row.
    """
    values = as_float_array(problem.objective(points), name="objective").reshape(-1)
    if values.size != points.shape[0] or not np.all(np.isfinite(values)):
        raise ValueError("Bayesian objective must return one finite scalar per point.")
    return values


def _constraint_values(problem: OptimizationProblem, points: FloatArray) -> ConstraintValues:
    """Return evaluated residual rows or empty constraint families for the sample count.

    Evaluate the linear rows and the nonlinear callbacks of the problem; without constraint
    sources, return empty families with ``points.shape[0]`` rows.
    Each residual column keeps the feasibility tolerance of its source.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose constraint sources are evaluated.
    points : FloatArray
        Design rows, shape (n_samples, n_variables).

    Returns
    -------
    ConstraintValues
        Inequality and equality residuals with n_samples rows and per-column tolerances.
    """
    return problem.evaluate_constraints(points)


def _best_index(
    objectives: FloatArray, constraints: ConstraintValues, tolerance: float | None
) -> tuple[int, bool]:
    """Return the lowest objective index and whether any feasible observation exists.

    If at least one row is feasible, compare only feasible rows.
    Otherwise, compare all objective values without ranking constraint violation.
    This fallback identifies a candidate while retaining the absence of feasible
    evidence. Ties select the first row.

    Parameters
    ----------
    objectives : FloatArray
        Finite objective values, shape (n_observations,).
    constraints : ConstraintValues
        Residuals of the same observations, with n_observations rows.
    tolerance : float | None
        Nonnegative feasibility tolerance for every column, or None to use the tolerance of
        each constraint source.

    Returns
    -------
    index : int
        Row of the lowest objective among the feasible rows, or among all rows when none is
        feasible.
    any_feasible : bool
        True when at least one row is feasible. False marks the index as an infeasible
        fallback.
    """
    feasible = constraints.feasible(tolerance)
    valid = feasible if np.any(feasible) else np.ones(objectives.size, dtype=bool)
    indices = np.flatnonzero(valid)
    return int(indices[np.argmin(objectives[valid])]), bool(np.any(feasible))


def _constraint_models(
    constraints: ConstraintValues,
    points: FloatArray,
    options: BayesianOptions,
    model_trainer: ModelTrainer | None,
) -> tuple[tuple[GaussianProcess, ...], tuple[GaussianProcess, ...]]:
    """Return one fitted Gaussian-process model per constraint column when enabled.

    If use_surrogate_constraints is false, return two empty tuples. Otherwise, fit inequality and
    equality columns separately using the shared training policy. Their predicted means restrict
    acquisition but do not guarantee actual feasibility.

    Parameters
    ----------
    constraints : ConstraintValues
        Observed residuals, one row per row of ``points``.
    points : FloatArray
        Observed design rows, shape (n_observations, n_variables).
    options : BayesianOptions
        Surrogate switch and Gaussian-process settings.
    model_trainer : ModelTrainer | None
        Caller-supplied fitting callback, or None for the built-in fit.

    Returns
    -------
    tuple[tuple[GaussianProcess, ...], tuple[GaussianProcess, ...]]
        One model per inequality column and one per equality column, or two empty tuples.
    """
    if not options.use_surrogate_constraints:
        return (), ()
    inequality = tuple(
        _train_model(points, constraints.inequality[:, index], options, model_trainer)
        for index in range(constraints.inequality.shape[1])
    )
    equality = tuple(
        _train_model(points, constraints.equality[:, index], options, model_trainer)
        for index in range(constraints.equality.shape[1])
    )
    return inequality, equality


def _fit_model(points: FloatArray, values: FloatArray, options: BayesianOptions) -> GaussianProcess:
    """Fit one Gaussian-process model under the shared Bayesian settings.

    Pass kernel defaults, optional hyperparameter fitting, positive bounds, and
    solver budget to GaussianProcess.fit.
    The same policy applies to objective and surrogate-constraint columns.

    Parameters
    ----------
    points : FloatArray
        Finite training design rows, shape (n, n_variables).
    values : FloatArray
        Finite training values, shape (n,).
    options : BayesianOptions
        Kernel length scale, noise, fitting switch, parameter bounds, and iteration budget.

    Returns
    -------
    GaussianProcess
        Fitted model.
    """

    return GaussianProcess.fit(
        points,
        values,
        length_scale=options.kernel_length_scale,
        noise=options.noise,
        optimize_hyperparameters=options.fit_hyperparameters,
        length_scale_bounds=options.length_scale_bounds,
        noise_bounds=options.noise_bounds,
        max_iterations=options.hyperparameter_max_iterations,
    )


def _train_model(
    points: FloatArray,
    values: FloatArray,
    options: BayesianOptions,
    model_trainer: ModelTrainer | None,
) -> GaussianProcess:
    """Return a built-in or caller-supplied fitted GaussianProcess instance.

    If model_trainer is supplied, pass copies of points and values with BayesianOptions. Otherwise,
    call the built-in fitting policy. Require a GaussianProcess result so acquisition can use the
    expected prediction interface.

    Parameters
    ----------
    points : FloatArray
        Finite training design rows, shape (n, n_variables).
    values : FloatArray
        Finite training values, shape (n,).
    options : BayesianOptions
        Settings passed to the built-in fit or to ``model_trainer``.
    model_trainer : ModelTrainer | None
        Caller-supplied fitting callback, or None.

    Returns
    -------
    GaussianProcess
        Fitted model.

    Raises
    ------
    TypeError
        ``model_trainer`` returns another type.
    """

    model = (
        _fit_model(points, values, options)
        if model_trainer is None
        else model_trainer(points.copy(), values.copy(), options)
    )
    if not isinstance(model, GaussianProcess):
        raise TypeError("model_trainer must return a GaussianProcess.")
    return model


def _bayesian_samples(
    bounds: Bounds,
    count: int,
    generator: Generator,
    phase: str,
    sampling_function: BayesianSampler | None,
) -> FloatArray:
    """Return the requested finite bounded initial or trial design rows.

    For count=0, return a zero-row matrix without invoking a sampler.
    Otherwise, use bounded uniform sampling or the supplied callback with bounds,
    count, generator, and phase.
    Validate exact shape and in-box coordinates before any model callback evaluates
    those designs.

    Parameters
    ----------
    bounds : Bounds
        Finite design bounds.
    count : int
        Nonnegative number of rows to return.
    generator : Generator
        Random generator of the default uniform draws, also passed to a custom sampler.
    phase : str
        Sampling phase passed to a custom sampler: ``"initial"`` or ``"trial"``.
    sampling_function : BayesianSampler | None
        Custom sampler, or None for uniform sampling inside the bounds.

    Returns
    -------
    FloatArray
        Finite design rows inside the bounds, shape (count, n_variables).

    Raises
    ------
    ValueError
        The sampler returns another shape, a non-finite value, or a row outside the bounds.
    """

    if count == 0:
        return np.empty((0, bounds.dimension), dtype=np.float64)
    samples = (
        generator.uniform(bounds.lower, bounds.upper, size=(count, bounds.dimension))
        if sampling_function is None
        else as_float_array(
            sampling_function(bounds, count, generator, phase), name="sampling_function"
        )
    )
    if samples.shape != (count, bounds.dimension) or not np.all(np.isfinite(samples)):
        raise ValueError(
            "sampling_function must return the requested number of finite bounded points."
        )
    if not np.all(bounds.contains(samples)):
        raise ValueError("sampling_function returned points outside the design bounds.")
    return samples


def _direct_constraint(
    point: FloatArray,
    *,
    constraints: Callable[[object], ConstraintValues],
    equality: bool,
) -> FloatArray:
    """Adapt one design's residuals to SciPy dictionary-constraint signs.

    Return equality residuals unchanged and negate inequalities.
    The toolbox uses c<=0, while SciPy expects nonnegative inequality values.
    ``constraints`` evaluates every constraint source of the problem.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    constraints : Callable[[object], ConstraintValues]
        Evaluator of all constraint sources.
    equality : bool
        True returns equality residuals; False returns negated inequality residuals.

    Returns
    -------
    FloatArray
        Residual vector in the SciPy sign convention: zero for satisfied equalities and
        nonnegative for satisfied inequalities. Source tolerances do not apply here.
    """

    values = constraints(point)
    return values.equality.reshape(-1) if equality else -values.inequality.reshape(-1)


def _negative_custom_acquisition(
    point: FloatArray,
    *,
    acquisition: AcquisitionFunction,
    model: GaussianProcess,
    current_best: float,
    exploration: float,
) -> float:
    """Return the negative scalar acquisition at one design.

    Pass point, model, current_best, and exploration to the selected acquisition callback. The sign
    change converts acquisition maximization to the solver's minimization convention.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    acquisition : AcquisitionFunction
        Custom acquisition callback; larger values are better.
    model : GaussianProcess
        Model fitted before this acquisition.
    current_best : float
        Objective of the incumbent (best candidate so far): the lowest feasible observed
        objective, or the lowest observed objective when no observation is feasible.
    exploration : float
        Exploration offset of this iteration.

    Returns
    -------
    float
        Negative acquisition value.

    Raises
    ------
    TypeError, ValueError
        The callback does not return one real scalar.
    """

    return -_as_real_scalar(
        acquisition(point, model, current_best, exploration), name="acquisition_function"
    )
