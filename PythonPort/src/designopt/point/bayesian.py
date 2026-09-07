"""Compact Gaussian-process Bayesian optimization and acquisition functions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from numpy.random import Generator, default_rng
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point._accounting import account_evaluations
from designopt.point.options import BayesianOptions
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    FloatArray,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.results import (
    BayesianIteration,
    BayesianOptimizationResult,
    EvaluationCounts,
    OptimizationStatus,
)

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


@dataclass(frozen=True, slots=True)
class GaussianProcessPrediction(ImmutableArrayRecord):
    """Predictive mean and standard deviation.

    Attributes
    ----------
    mean : FloatArray
        Predictive mean at each query point.
    standard_deviation : FloatArray
        Predictive standard deviation at each query point.
    """

    mean: FloatArray
    standard_deviation: FloatArray


@dataclass(frozen=True, slots=True)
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
        Stored noise.
    """

    training_points: FloatArray
    training_values: FloatArray
    length_scale: float = 1.0
    noise: float = 1e-8
    _factor: tuple[FloatArray, bool] = field(init=False, repr=False)
    _alpha: FloatArray = field(init=False, repr=False)
    _mean: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        points = np.asarray(self.training_points, dtype=np.float64)
        values = np.asarray(self.training_values, dtype=np.float64).reshape(-1)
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

    def predict(self, points: object) -> GaussianProcessPrediction:
        """Predict the posterior mean and standard deviation.

        Parameters
        ----------
        points : object
            Sample-major design points to evaluate.

        Returns
        -------
        GaussianProcessPrediction
            Predictive mean and standard deviation at each query point.

        """

        query = np.asarray(points, dtype=np.float64)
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
        return GaussianProcessPrediction(
            mean=np.asarray(mean, dtype=np.float64),
            standard_deviation=np.sqrt(variance),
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
            Nonnegative diagonal covariance regularization applied to the
            training kernel.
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
            np.asarray(training_points, dtype=np.float64),
            np.asarray(training_values, dtype=np.float64),
            length_scale,
            noise,
        )
        if not optimize_hyperparameters:
            return initial
        _validate_hyperparameter_bounds(length_scale_bounds, "length_scale_bounds")
        _validate_hyperparameter_bounds(noise_bounds, "noise_bounds")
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


def _validate_hyperparameter_bounds(bounds: tuple[float, float], name: str) -> None:
    """Validate positive ordered hyperparameter bounds."""

    if len(bounds) != 2 or not 0.0 < bounds[0] <= bounds[1] or not np.all(np.isfinite(bounds)):
        raise ValueError(f"{name} must contain finite positive ordered values.")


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
        alpha = cho_solve((factor, lower), centered, check_finite=False)
    except np.linalg.LinAlgError:
        return -np.inf
    log_determinant_term = float(np.sum(np.log(np.diag(factor))))
    return float(
        -0.5 * centered @ alpha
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

    prediction = model.predict(points)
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

    prediction = model.predict(points)
    improvement = current_best - prediction.mean - exploration
    result = (improvement > 0.0).astype(np.float64)
    nonzero = prediction.standard_deviation > np.finfo(np.float64).eps
    result[nonzero] = norm.cdf(improvement[nonzero] / prediction.standard_deviation[nonzero])
    return result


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
    objectives = _objective_values(problem, points)
    constraints = _constraint_values(problem, points)
    objective_count = points.shape[0]
    constraint_count = points.shape[0] if problem.constraints is not None else 0
    best_index, feasible_exists = _best_index(objectives, constraints, options.constraint_tolerance)
    best_x, best_fun = points[best_index].copy(), float(objectives[best_index])
    initial_x, initial_fun = best_x.copy(), best_fun
    model = _train_model(points, objectives, options, model_trainer)
    initial_model = model
    history: list[BayesianIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    acquisition: AcquisitionFunction = acquisition_function or (
        probability_of_improvement if use_probability_of_improvement else expected_improvement
    )
    exploration = options.initial_exploration
    for iteration in range(1, options.max_iterations + 1):
        if feasible_exists and best_fun <= options.objective_threshold:
            status = OptimizationStatus.OBJECTIVE_THRESHOLD
            break
        if iteration > 1:
            exploration = (
                exploration / 2.0
                if exploration_update is None
                else float(exploration_update(options.initial_exploration, exploration, iteration))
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
                        "fun": lambda x, model=model: -float(model.predict(x).mean[0]),
                    }
                    for model in inequality_models
                )
                scipy_constraints.extend(
                    {
                        "type": "eq",
                        "fun": lambda x, model=model: float(model.predict(x).mean[0]),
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
            current_best=best_fun,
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
                candidate = np.asarray(
                    acquisition_optimizer(
                        acquisition_objective,
                        start.copy(),
                        problem.bounds,
                        tuple(scipy_constraints),
                    ),
                    dtype=np.float64,
                )
                if candidate.shape != start.shape or not np.all(np.isfinite(candidate)):
                    raise ValueError("acquisition_optimizer must return one finite design vector.")
            candidate_points[index] = np.clip(candidate, problem.bounds.lower, problem.bounds.upper)
            improvements[index] = float(
                acquisition(candidate_points[index], model, best_fun, exploration)[0]
            )
        selected = np.argsort(improvements)[-options.evaluate_from_batch :]
        evaluate_points = np.unique(candidate_points[selected], axis=0)
        evaluate_objectives = _objective_values(problem, evaluate_points)
        evaluate_constraints = _constraint_values(problem, evaluate_points)
        objective_count += evaluate_points.shape[0]
        constraint_count += evaluate_points.shape[0] if problem.constraints is not None else 0
        points = np.vstack((points, evaluate_points))
        objectives = np.concatenate((objectives, evaluate_objectives))
        constraints = ConstraintValues(
            np.vstack((constraints.inequality, evaluate_constraints.inequality)),
            np.vstack((constraints.equality, evaluate_constraints.equality)),
        )
        model = _train_model(points, objectives, options, model_trainer)
        best_index, feasible_exists = _best_index(
            objectives, constraints, options.constraint_tolerance
        )
        best_x, best_fun = points[best_index].copy(), float(objectives[best_index])
        history.append(
            BayesianIteration(
                iteration=iteration,
                best_x=best_x.copy(),
                best_fun=best_fun,
                exploration=exploration,
                trial_points=trial_points,
                candidate_points=candidate_points,
                predicted_improvement=improvements,
                evaluated_points=evaluate_points,
                evaluated_objectives=evaluate_objectives,
                surrogate=model,
            )
        )
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
    if (
        status is OptimizationStatus.MAX_ITERATIONS
        and feasible_exists
        and best_fun <= options.objective_threshold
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
        x=best_x,
        fun=best_fun,
        status=status,
        success=(
            status is OptimizationStatus.OBJECTIVE_THRESHOLD
            or (
                status is not OptimizationStatus.STOPPED
                and problem.constraints is None
                and np.isfinite(best_fun)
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
                    else "Maximum iterations reached."
                )
            )
        ),
        n_iterations=len(history),
        counts=EvaluationCounts(objective=objective_count, constraints=constraint_count),
        initial_x=initial_x,
        initial_fun=initial_fun,
        history=tuple(history),
        evaluated_points=points,
        evaluated_objectives=objectives,
        evaluated_constraints=constraints,
        surrogate=model,
        initial_surrogate=initial_model,
    )


def _objective_values(problem: OptimizationProblem, points: FloatArray) -> FloatArray:
    """Evaluate objectives and normalize the result to sample-major form."""
    values = np.asarray(problem.objective(points), dtype=np.float64).reshape(-1)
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
    objectives: FloatArray, constraints: ConstraintValues, tolerance: float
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
        else np.asarray(sampling_function(bounds, count, generator, phase), dtype=np.float64)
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

    return -float(acquisition(point, model, current_best, exploration)[0])
