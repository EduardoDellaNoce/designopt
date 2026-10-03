"""Gaussian-process Bayesian optimization with inspectable acquisition steps.

Fit an isotropic RBF Gaussian process to evaluated scalar objectives. At each
iteration generate trial starts, optimize an acquisition function from them,
evaluate selected candidates, and refit the model. Expected improvement is the
default acquisition. The exploration offset controls the improvement target
and decreases after the first iteration unless an update callback is supplied.

The GP, acquisition functions, options, records, and outer loop live in this
module. Dense linear algebra fits the GP; SciPy SLSQP is the default acquisition
optimizer. Objective and constraint callbacks are evaluated directly, with
feasibility considered when choosing the incumbent. Success and convergence
require a feasible objective-threshold certificate; useful_completion separately
identifies a finite feasible result at a threshold or completed search budget.

BayesianIteration records trial starts, acquisition candidates and scores, and
the newly evaluated data. Acquisition scores use the model before these
evaluations; the retained surrogate is the refitted model after them.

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
...     generator=np.random.default_rng(7),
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

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

import numpy as np
from numpy.random import Generator, default_rng
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point._accounting import account_evaluations
from designopt.point.options import _validate_integer
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    FloatArray,
    NonlinearConstraints,
    OptimizationProblem,
    _as_real_array,
    _as_real_scalar,
    _normalize_real_fields,
)
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class BayesianOptions(ImmutableArrayRecord):
    """Compact Gaussian-process Bayesian optimization controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    allow_repeated_evaluations : bool
        False deduplicates initial designs and excludes known acquisition
        candidates. True enables explicit noisy repeated evaluations.
    history_stride : int
        Retain first, latest, and each stride-th acquisition iteration.
    history_limit : int | None
        Optional nonnegative cap on retained acquisition records; zero stores no
        acquisition history while iteration counts and callbacks remain complete.
    retain_surrogates : bool
        Retain a refitted surrogate per recorded acquisition iteration.
    retain_trial_points : bool
        Retain trial and optimized candidate designs for acquisition plots.
    initial_evaluations : int
        Number of design points sampled to initialize the Gaussian-process
        surrogate before the acquisition loop begins.
    trial_batch_size : int
        Number of candidate points drawn per iteration when maximizing the
        acquisition function.
    evaluate_from_batch : int
        Number of top-ranked candidates from each trial batch that are
        actually evaluated on the objective.
    initial_exploration : float
        Exploration weight in the acquisition function (e.g. upper-confidence
        bound), balancing predicted mean against predictive uncertainty.
    objective_threshold : float
        Objective value at or below which the search stops early.
    constraint_tolerance : float | None
        Explicit global feasibility override. None honors each constraint
        source's tolerance, falling back to 1e-6 for unannotated residuals.
    generator : Generator | None
        NumPy Generator controlling stochastic operations; integer seeds are not accepted.
    kernel_length_scale : float
        Initial length scale of the Gaussian-process kernel.
    noise : float
        Observation noise variance added to the Gaussian-process kernel
        diagonal for numerical stability.
    use_surrogate_constraints : bool
        Whether constraints are also modeled by Gaussian-process surrogates
        and their predicted means constrain acquisition, rather than evaluated
        directly. This is not a probabilistic feasibility guarantee; actual
        residuals determine final incumbent feasibility.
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
        hyperparameters.
    acquisition_max_iterations : int
        Maximum number of optimizer iterations used when maximizing the
        acquisition function.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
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
    generator: Generator | None = None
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
        _normalize_real_fields(self)
        _validate_integer(self.history_stride, "history_stride", 1)
        if self.history_limit is not None:
            _validate_integer(self.history_limit, "history_limit", 0)
        for name in ("allow_repeated_evaluations", "retain_surrogates", "retain_trial_points"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.initial_evaluations, "initial_evaluations", 1)
        _validate_integer(self.trial_batch_size, "trial_batch_size", 1)
        _validate_integer(self.evaluate_from_batch, "evaluate_from_batch", 1)
        _validate_integer(
            self.hyperparameter_max_iterations,
            "hyperparameter_max_iterations",
            1,
        )
        _validate_integer(
            self.acquisition_max_iterations,
            "acquisition_max_iterations",
            1,
        )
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
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be a numpy.random.Generator when supplied.")
        if self.kernel_length_scale <= 0.0 or not np.isfinite(self.kernel_length_scale):
            raise ValueError("kernel_length_scale must be finite and positive.")
        if self.noise < 0.0 or not np.isfinite(self.noise):
            raise ValueError("noise must be finite and nonnegative.")
        for name in ("length_scale_bounds", "noise_bounds"):
            values = _as_real_array(getattr(self, name), name=name)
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
    """One Bayesian acquisition, evaluation, and surrogate-refit cycle.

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
        Unique selected candidates actually evaluated in this cycle.
    evaluated_objectives : FloatArray
        Observed scalar objectives at this cycle's evaluated_points.
    surrogate : object | None
        Objective surrogate refitted after this iteration's evaluations, kept so
        the per-iteration progress view can be reconstructed from the trace.
    previous_surrogate, previous_best_value : object | None, float | None
        Pre-evaluation model and incumbent used for this acquisition. Missing
        evidence is unavailable and acquisition plotting requires it.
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


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BayesianOptimizationResult(OptimizationResult):
    """Final Bayesian training data and fitted objective surrogate.

    Attributes
    ----------
    useful_completion : bool
        Finite feasible incumbent from threshold, iteration-limit or no-new-design
        completion. This can be true when success is false at a budget limit.
    success : bool
        Whether a feasible objective threshold was reached and certified.
    converged : bool
        Whether the same feasible objective-threshold certificate was reached.
    evaluated_points : FloatArray
        Accumulated evaluated designs, shape (n_evaluated, n_variables).
    evaluated_objectives : FloatArray
        Observed scalar objectives aligned with all evaluated_points.
    evaluated_constraints : ConstraintValues
        Constraint residuals aligned with all evaluated_points.
    surrogate : object
        Objective surrogate refitted using all accumulated observations.
    initial_surrogate : object | None
        Objective surrogate fitted to the initial design of experiments, before
        the first acquisition iteration.
    initial_points : FloatArray | None
        Initial DOE points, shape (n_initial, n_variables), independent of
        history thinning. None means legacy evidence is unavailable.
    """

    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    evaluated_constraints: ConstraintValues
    surrogate: object
    initial_surrogate: object | None = None
    initial_points: FloatArray | None = None
    useful_completion: bool = False

    @property
    def converged(self) -> bool:
        """A successful feasible objective-threshold certificate was reached."""
        return self.success and self.status is OptimizationStatus.OBJECTIVE_THRESHOLD


BayesianSampler = Callable[[Bounds, int, Generator, str], FloatArray]


AcquisitionFunction = Callable[[object, "GaussianProcess", float, float], FloatArray]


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
    use_probability_of_improvement: bool = False,
    sampling_function: BayesianSampler | None = None,
    acquisition_function: AcquisitionFunction | None = None,
    acquisition_optimizer: AcquisitionOptimizer | None = None,
    exploration_update: ExplorationUpdate | None = None,
    model_trainer: ModelTrainer | None = None,
) -> BayesianOptimizationResult:
    """Minimize an expensive bounded objective using a compact GP surrogate.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : BayesianOptions | None
        Initial-sample, iteration, candidate, exploration, and random-generator
        controls; :class:`BayesianOptions` defaults are used when omitted.
    use_probability_of_improvement : bool
        Select probability of improvement instead of expected improvement when
        ``acquisition_function`` is omitted.
    sampling_function : BayesianSampler | None
        Callback used to generate candidate design points.
    acquisition_function : AcquisitionFunction | None
        Optional acquisition callback evaluated as ``(points, model,
        current_best, exploration)``. The selected built-in improvement measure
        is used when omitted.
    acquisition_optimizer : AcquisitionOptimizer | None
        Optional callback that minimizes the negative acquisition from a trial
        start under the supplied bounds and SciPy-style constraints. SLSQP is
        used when omitted.
    exploration_update : ExplorationUpdate | None
        Optional callback returning the next nonnegative exploration offset from
        its initial value, current value, and one-based iteration. By default the
        offset is halved after the first iteration.
    model_trainer : ModelTrainer | None
        Optional callback fitting a :class:`GaussianProcess` from points, scalar
        responses, and the Bayesian options. The built-in GP fitter is used when
        omitted.

    Returns
    -------
    BayesianOptimizationResult
        Best feasible design and objective, all evaluated points/objectives/
        constraints, fitted surrogate, termination data, and iteration trace.

    """

    options = BayesianOptions() if options is None else options
    problem.require_continuous("bayesian_optimization")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("Bayesian optimization requires finite bounds.")
    generator = default_rng() if options.generator is None else options.generator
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
    acquisition: AcquisitionFunction = acquisition_function or (
        probability_of_improvement if use_probability_of_improvement else expected_improvement
    )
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
        if problem.constraints is not None:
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
                                constraints=problem.constraints,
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
                                constraints=problem.constraints,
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
                candidate = _as_real_array(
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
    if (
        status is OptimizationStatus.MAX_ITERATIONS
        and not feasible_exists
        and problem.constraints is not None
    ):
        status = OptimizationStatus.INFEASIBLE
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
                    "No feasible point was found; returning the unconstrained sample minimum."
                    if status is OptimizationStatus.INFEASIBLE
                    else (
                        "Acquisition returned no unevaluated design."
                        if status is OptimizationStatus.NO_FEASIBLE_STEP
                        else "Maximum iterations reached."
                    )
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
        surrogate=model,
        initial_surrogate=initial_model,
        initial_points=initial_points,
    )


@dataclass(frozen=True, slots=True, eq=False)
class GaussianProcessPrediction(ImmutableArrayRecord):
    """Predictive mean and standard deviation.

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
        """Validate finite aligned scalar predictions and their uncertainty quantity."""
        mean = _as_real_array(self.mean, name="mean")
        deviation = _as_real_array(self.standard_deviation, name="standard_deviation")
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
    """An immutable fitted isotropic RBF regressor with empirical target mean.

    Attributes
    ----------
    training_points : FloatArray
        Stored training points.
    training_values : FloatArray
        Stored training values.
    length_scale : float
        Stored length scale.
    noise : float
        Nonnegative observation-noise variance in squared response units. Added
        to the training kernel diagonal and to response predictive variance.
    """

    training_points: FloatArray
    training_values: FloatArray
    length_scale: float = 1.0
    noise: float = 1e-8
    _factor: tuple[FloatArray, bool] = field(init=False, repr=False)
    _alpha: FloatArray = field(init=False, repr=False)
    _mean: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _normalize_real_fields(self)
        points = _as_real_array(self.training_points, name="training_points")
        values = _as_real_array(self.training_values, name="training_values").reshape(-1)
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
        object.__setattr__(self, "training_points", points)
        object.__setattr__(self, "training_values", values)
        kernel = _rbf_kernel(points, points, self.length_scale)
        kernel.flat[:: kernel.shape[0] + 1] += self.noise
        factor = cho_factor(kernel, lower=True, check_finite=False)
        mean = float(np.mean(values))
        object.__setattr__(self, "_factor", factor)
        object.__setattr__(self, "_mean", mean)
        object.__setattr__(self, "_alpha", cho_solve(factor, values - mean, check_finite=False))
        ImmutableArrayRecord.__post_init__(self)

    def predict(
        self, points: object, *, uncertainty_kind: Literal["response", "latent"] = "response"
    ) -> GaussianProcessPrediction:
        """Predict the posterior mean and standard deviation.

        Parameters
        ----------
        points : object
            Sample-major design points to evaluate.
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
        query = _as_real_array(points, name="points")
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
        """Return the centered-data log marginal likelihood of the fitted parameters.

        Returns
        -------
        float
            Log marginal likelihood of the centered training targets. A
            singular covariance produces ``-inf``.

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
        training_points: object,
        training_values: object,
        *,
        length_scale: float = 1.0,
        noise: float = 1e-8,
        optimize_hyperparameters: bool = True,
        length_scale_bounds: tuple[float, float] = (1e-3, 1e3),
        noise_bounds: tuple[float, float] = (1e-12, 1.0),
        max_iterations: int = 100,
    ) -> GaussianProcess:
        """Fit a GP, optionally maximizing likelihood over positive log-parameters.

        Parameters
        ----------
        training_points : object
            Sample-major training designs with shape ``(n_samples, n_variables)``.
        training_values : object
            Scalar response for each training design; flattened to
            ``(n_samples,)``.
        length_scale : float
            Positive initial RBF-kernel length scale.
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
            _as_real_array(training_points, name="training_points"),
            _as_real_array(training_values, name="training_values"),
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
    """Evaluate isotropic covariance without a samples-by-samples-by-dimension tensor."""
    distance_squared = cdist(left, right, metric="sqeuclidean")
    return np.asarray(np.exp(-0.5 * distance_squared / (length_scale**2)), dtype=np.float64)


def _validate_hyperparameter_bounds(bounds: tuple[float, float], name: str) -> tuple[float, float]:
    """Validate positive ordered hyperparameter bounds."""

    values = _as_real_array(bounds, name=name)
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
    """Evaluate centered-data GP log marginal likelihood."""

    kernel = _rbf_kernel(training_points, training_points, length_scale)
    kernel.flat[:: kernel.shape[0] + 1] += noise
    centered = training_values - np.mean(training_values)
    try:
        factor, lower = cho_factor(kernel, lower=True, check_finite=False)
        kernel_weights = cho_solve((factor, lower), centered, check_finite=False)
    except np.linalg.LinAlgError:
        return -np.inf
    log_determinant_term = float(np.sum(np.log(np.diag(factor))))
    return float(
        -0.5 * centered @ kernel_weights
        - log_determinant_term
        - 0.5 * training_values.size * np.log(2.0 * np.pi)
    )


def _negative_log_marginal_likelihood(
    log_parameters: FloatArray,
    *,
    training_points: FloatArray,
    training_values: FloatArray,
) -> float:
    """Log-space minimization adapter for positive GP hyperparameters."""

    length_scale, noise = np.exp(log_parameters)
    likelihood = _log_marginal_likelihood(
        training_points,
        training_values,
        float(length_scale),
        float(noise),
    )
    return -likelihood if np.isfinite(likelihood) else np.finfo(np.float64).max


def expected_improvement(
    points: object,
    model: GaussianProcess,
    current_best: float,
    exploration: float = 0.0,
) -> FloatArray:
    """Expected improvement for a minimization problem.

    Parameters
    ----------
    points : object
        Sample-major design points to evaluate.
    model : GaussianProcess
        Fitted surrogate model used to predict responses.
    current_best : float
        Best observed scalar objective value.
    exploration : float
        Nonnegative acquisition exploration offset.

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
    result[nonzero] = improvement[nonzero] * norm.cdf(z[nonzero]) + standard_deviation[
        nonzero
    ] * norm.pdf(z[nonzero])
    return result


def probability_of_improvement(
    points: object,
    model: GaussianProcess,
    current_best: float,
    exploration: float = 0.0,
) -> FloatArray:
    """Probability of improvement for a minimization problem.

    Parameters
    ----------
    points : object
        Sample-major design points to evaluate.
    model : GaussianProcess
        Fitted surrogate model used to predict responses.
    current_best : float
        Best observed scalar objective value.
    exploration : float
        Nonnegative acquisition exploration offset.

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
    result[nonzero] = norm.cdf(improvement[nonzero] / prediction.standard_deviation[nonzero])
    return result


def _objective_values(problem: OptimizationProblem, points: FloatArray) -> FloatArray:
    """Evaluate objectives and normalize the result to sample-major form."""
    values = _as_real_array(problem.objective(points), name="objective").reshape(-1)
    if values.size != points.shape[0] or not np.all(np.isfinite(values)):
        raise ValueError("Bayesian objective must return one finite scalar per point.")
    return values


def _constraint_values(problem: OptimizationProblem, points: FloatArray) -> ConstraintValues:
    """Evaluate all constraints and concatenate their sample-major columns."""
    return (
        ConstraintValues.empty(points.shape[0])
        if problem.constraints is None
        else problem.constraints.evaluate(points)
    )


def _best_index(
    objectives: FloatArray, constraints: ConstraintValues, tolerance: float | None
) -> tuple[int, bool]:
    """Select the best feasible sample, or least-violating sample if needed."""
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
    """Fit one Gaussian-process model per scalar constraint response."""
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
    """Fit one objective or constraint model under the shared Bayesian policy."""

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
    """Fit and validate an injected or built-in Gaussian-process trainer."""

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
    """Generate and validate one initial or trial Bayesian sample batch."""

    if count == 0:
        return np.empty((0, bounds.dimension), dtype=np.float64)
    samples = (
        generator.uniform(bounds.lower, bounds.upper, size=(count, bounds.dimension))
        if sampling_function is None
        else _as_real_array(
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
    constraints: NonlinearConstraints,
    equality: bool,
) -> FloatArray:
    """Adapt residual conventions to SciPy's dictionary constraint API."""

    values = constraints.evaluate(point)
    return values.equality.reshape(-1) if equality else -values.inequality.reshape(-1)


def _negative_custom_acquisition(
    point: FloatArray,
    *,
    acquisition: AcquisitionFunction,
    model: GaussianProcess,
    current_best: float,
    exploration: float,
) -> float:
    """Adapt an injected positive acquisition to minimization convention."""

    return -_as_real_scalar(
        acquisition(point, model, current_best, exploration), name="acquisition_function"
    )
