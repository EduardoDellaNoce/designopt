"""Check Gaussian process models, acquisition functions, and Bayesian optimization results.

A Gaussian process (GP) gives a predictive mean and standard deviation for each query design.
Literal two-point posteriors and Gaussian integrals give analytic prediction and acquisition values.
The selected result keeps one complete observation: objective and residuals from the same row.
Success requires a feasible threshold certificate. Budget completion alone is not convergence.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point import (
    GaussianProcessPrediction,
    expected_improvement,
    probability_of_improvement,
)
from designopt.point.methods.bayesian_optimization import (
    BayesianOptions,
    GaussianProcess,
    bayesian_optimization,
)
from designopt.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.results import IterationRecord, OptimizationStatus


def _observation_stream(
    values: list[float], later_value: float
) -> Callable[[FloatArray], FloatArray]:
    """Return successive noisy measurements for each actual evaluated row.

    Use a local cursor and repeat later_value after the supplied observations.
    Coordinate equality does not imply observation equality for this stream.
    """
    offset = 0

    def evaluate(points: FloatArray) -> FloatArray:
        """Return the next supplied measurement for every requested design row."""
        nonlocal offset
        result = np.array(
            [
                values[index] if index < len(values) else later_value
                for index in range(offset, offset + len(points))
            ],
            dtype=float,
        )
        offset += len(points)
        return result

    return evaluate


def test_compact_gaussian_process_and_acquisitions() -> None:
    """The Gaussian process (GP) interpolates stored data within numerical tolerance.
    Acquisition scores match literal Gaussian reference values.

    Prediction means and variances determine these next-evaluation scores.
    Positive variance represents uncertainty. Zero variance represents a fixed predicted value.
    """

    points = np.array([[-1.0], [0.0], [1.0]])
    values = points[:, 0] ** 2
    model = GaussianProcess(points, values, length_scale=0.5, noise=1e-10)
    prediction = model.predict(points)
    assert_allclose(prediction.mean, values, atol=1e-7)

    class ControlledPrediction:
        """Use supplied query coordinates as controlled acquisition prediction moments."""

        def predict(
            self, points: np.ndarray, *, uncertainty_kind: str = "response"
        ) -> GaussianProcessPrediction:
            """Use each query row as a supplied mean and standard deviation."""
            return GaussianProcessPrediction(points[:, 0], points[:, 1])

    queries = np.array([[-1.0, 1.0], [-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    controlled = ControlledPrediction()
    # For unit Gaussian uncertainty and improvement one, expected improvement is EI = Phi(1) +
    # phi(1).
    assert_allclose(
        expected_improvement(queries, controlled, current_best=0.0),
        [1.0833154705876864, 1.0, 0.0, 0.0],
        atol=1e-12,
    )
    assert_allclose(
        probability_of_improvement(queries, controlled, current_best=0.0),
        [0.8413447460685429, 1.0, 0.0, 0.0],
        atol=1e-12,
    )


def test_gp_response_default_and_acquisition_latent_quantity() -> None:
    """Public noisy-response variance and latent expected improvement (EI) use distinct declared
    quantities.

    Response variance includes observation noise. Expected improvement uses latent function
    variance.
    """
    model = GaussianProcess(np.array([[0.0]]), np.array([0.0]), noise=1.0)
    response = model.predict([[0.0]])
    latent = model.predict([[0.0]], uncertainty_kind="latent")
    np.testing.assert_allclose(response.standard_deviation**2, [1.5], atol=1e-12)
    np.testing.assert_allclose(latent.standard_deviation**2, [0.5], atol=1e-12)
    assert response.uncertainty_kind == "response"
    assert latent.uncertainty_kind == "latent"
    np.testing.assert_allclose(
        expected_improvement([[0.0]], model, 0.0, 0.0), [1 / (2 * np.sqrt(np.pi))], atol=1e-12
    )


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_gaussian_process_equivalent_coordinate_units_preserve_predictions(scale: float) -> None:
    """A dimensionless separation of one gives the same two-point posterior in every unit system."""
    points = scale * np.array([[0.0], [1.0]])
    model = GaussianProcess(points, np.array([0.0, 1.0]), length_scale=scale, noise=0.1)
    prediction = model.predict(points)
    np.testing.assert_allclose(
        prediction.mean, [0.1013234175215082, 0.8986765824784918], atol=1e-12
    )
    correlation = np.exp(-0.5)
    determinant = 1.21 - correlation**2
    latent_variance = 1.0 - (1.1 * (1.0 + correlation**2) - 2.0 * correlation**2) / determinant
    np.testing.assert_allclose(prediction.standard_deviation**2, latent_variance + 0.1, atol=1e-12)
    expected_likelihood = (
        -0.25 / (1.1 - correlation) - 0.5 * np.log(determinant) - np.log(2.0 * np.pi)
    )
    assert model.log_marginal_likelihood() == pytest.approx(expected_likelihood, abs=1e-12)


@pytest.mark.parametrize("length_scale", [1e-308, 1e308])
def test_gaussian_process_handles_overflowing_coordinate_differences(length_scale: float) -> None:
    """Opposite finite extrema have finite predictions even if their raw difference overflows."""
    points = np.array([[-1e308], [1e308]])
    model = GaussianProcess(points, np.array([0.0, 1.0]), length_scale=length_scale, noise=0.1)
    correlation = 0.0 if length_scale < 1.0 else np.exp(-2.0)
    decrease = 0.5 * (1.0 - correlation) / (1.1 - correlation)
    np.testing.assert_allclose(
        model.predict(points).mean, [0.5 - decrease, 0.5 + decrease], atol=1e-12
    )


def test_gaussian_process_constant_large_response_has_finite_mean_and_likelihood() -> None:
    """Constant 1e308 observations center to zero and predict their literal empirical mean."""
    model = GaussianProcess(np.array([[0.0], [1.0]]), np.array([1e308, 1e308]), noise=0.1)
    prediction = model.predict([[0.0], [0.5], [2.0]])
    np.testing.assert_allclose(prediction.mean, [1e308] * 3, rtol=1e-14, atol=0.0)
    assert np.all(np.isfinite(prediction.standard_deviation))
    expected_likelihood = -0.5 * np.log(1.21 - np.exp(-1.0)) - np.log(2.0 * np.pi)
    assert model.log_marginal_likelihood() == pytest.approx(expected_likelihood, abs=1e-12)
    fitted = GaussianProcess.fit([[0.0], [1.0]], [1e308, 1e308], noise=0.1, max_iterations=2)
    np.testing.assert_allclose(fitted.predict([[0.5]]).mean, [1e308], rtol=1e-14, atol=0.0)


def test_gaussian_process_rejects_unrepresentable_centered_targets_at_construction() -> None:
    """Unrepresentable centered observations receive an actionable numerical range error."""
    with pytest.raises(ValueError, match=r"training_values.*numerical range"):
        GaussianProcess(np.array([[0.0], [1.0], [2.0]]), np.array([-1.7e308, 1.7e308, 1.7e308]))


def test_gaussian_process_rejects_unrepresentable_fitted_weights_at_construction() -> None:
    """Duplicate designs with opposite 1e308 responses require weights beyond the finite range.

    Observation noise 0.1 makes the covariance invertible. The centered difference
    mode has weights of magnitude 1e309, which float64 cannot represent.
    """
    with pytest.raises(ValueError, match=r"training_values.*fitted weights"):
        GaussianProcess(np.array([[0.0], [0.0]]), np.array([-1e308, 1e308]), noise=0.1)


def test_gp_rejects_nonfinite_configuration_and_bad_queries() -> None:
    """Invalid public Gaussian process (GP) inputs fail before numerical factorization."""
    with pytest.raises(ValueError, match="length_scale"):
        GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]), length_scale=np.nan)
    model = GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="points"):
        model.predict([[0.0, 1.0]])
    prediction = model.predict([[0.0], [1.0]])
    np.testing.assert_allclose(prediction.mean, [0.0, 1.0], atol=1e-6)


def test_gaussian_process_hyperparameter_fit_improves_likelihood() -> None:
    """Log-space fitting keeps parameters positive and improves a poor fixed model.

    Logarithmic parameter coordinates enforce positivity during likelihood optimization.
    """

    points = np.linspace(-2.0, 2.0, 15).reshape(-1, 1)
    values = np.sin(2.5 * points[:, 0])
    fixed = GaussianProcess(points, values, length_scale=50.0, noise=0.5)
    fitted = GaussianProcess.fit(
        points,
        values,
        length_scale=50.0,
        noise=0.5,
        length_scale_bounds=(0.05, 100.0),
        noise_bounds=(1e-10, 1.0),
        max_iterations=100,
    )
    assert fitted.length_scale > 0.0
    assert fitted.noise > 0.0
    assert fitted.log_marginal_likelihood() > fixed.log_marginal_likelihood()


def test_bayesian_optimizer_expands_training_data_and_returns_surrogate() -> None:
    """Record Bayesian acquisition trials and refit the final Gaussian process (GP)."""

    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.2) ** 2,
        initial_design=np.array([[-0.8]]),
        lower=np.array([-1.0]),
        upper=np.array([1.0]),
    )
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(
            max_iterations=2,
            initial_evaluations=3,
            trial_batch_size=5,
            evaluate_from_batch=1,
            rng=default_rng(50),
        ),
    )
    assert result.evaluated_points.shape[0] == 5
    assert result.n_iterations == 2
    assert result.surrogate.predict(np.array([[0.0]])).mean.shape == (1,)
    assert_allclose(
        result.evaluated_objectives,
        (result.evaluated_points[:, 0] - 0.2) ** 2,
        atol=1e-12,
    )
    assert_allclose(result.surrogate.training_points, result.evaluated_points, atol=1e-12)
    assert_allclose(result.surrogate.training_values, result.evaluated_objectives, atol=1e-12)
    assert_allclose(
        result.surrogate.predict(result.evaluated_points).mean,
        result.evaluated_objectives,
        atol=2e-5,
    )


def test_bayesian_optimizer_can_fit_surrogate_hyperparameters() -> None:
    """Bayesian options drive likelihood fitting for every objective-model refit."""

    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sin(3.0 * points[:, 0]) + points[:, 0] ** 2,
        initial_design=np.array([[-0.8]]),
        lower=np.array([-1.0]),
        upper=np.array([1.0]),
    )
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(
            max_iterations=1,
            initial_evaluations=5,
            trial_batch_size=4,
            rng=default_rng(55),
            kernel_length_scale=50.0,
            noise=0.5,
            fit_hyperparameters=True,
            length_scale_bounds=(0.05, 100.0),
            noise_bounds=(1e-10, 1.0),
        ),
    )
    fixed = GaussianProcess(
        result.evaluated_points,
        result.evaluated_objectives,
        length_scale=50.0,
        noise=0.5,
    )
    assert result.surrogate.log_marginal_likelihood() > (fixed.log_marginal_likelihood() + 1e-3)
    assert 0.05 <= result.surrogate.length_scale <= 100.0
    assert 1e-10 <= result.surrogate.noise <= 1.0


def _seeded_bayesian_result() -> object:
    """Run the selected solver-to-drawing routine integration test case."""

    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum((points - 0.25) ** 2, axis=1),
        np.array([[0.0]]),
        np.array([-1.0]),
        np.array([1.0]),
    )
    return bayesian_optimization(
        problem,
        options=BayesianOptions(
            max_iterations=2,
            initial_evaluations=4,
            trial_batch_size=3,
            rng=np.random.default_rng(31),
        ),
    )


def test_iteration_records_retain_their_refit_surrogates() -> None:
    """Every iteration and the initial design keep a usable surrogate."""

    result = _seeded_bayesian_result()
    assert result.initial_surrogate is not None
    assert all(item.surrogate is not None for item in result.history)
    grid = np.linspace(-1.0, 1.0, 5).reshape(-1, 1)
    assert result.history[0].surrogate.predict(grid).mean.size == 5
    initial_count = len(result.evaluated_points) - sum(
        len(item.evaluated_points) for item in result.history
    )
    cumulative = initial_count
    for record in result.history:
        cumulative += len(record.evaluated_points)
        surrogate = record.surrogate
        np.testing.assert_allclose(surrogate.training_points, result.evaluated_points[:cumulative])
        np.testing.assert_allclose(
            surrogate.training_values, result.evaluated_objectives[:cumulative]
        )
        predicted = surrogate.predict(record.evaluated_points).mean
        np.testing.assert_allclose(predicted, record.evaluated_objectives, atol=1e-5, rtol=1e-5)


def test_bayesian_callbacks_update_exploration_and_report_infeasibility() -> None:
    """Controlled callbacks retain phases, exploration values and infeasible outcomes."""

    phases: list[str] = []
    updates: list[tuple[float, float, int]] = []

    def sampler(
        _bounds: object,
        count: int,
        _generator: object,
        phase: str,
    ) -> np.ndarray:
        phases.append(phase)
        return np.linspace(-0.5, 0.5, count).reshape(-1, 1)

    def acquisition_optimizer(
        _objective: object,
        start: np.ndarray,
        _bounds: object,
        _constraints: object,
    ) -> np.ndarray:
        return start

    def exploration_update(initial: float, current: float, iteration: int) -> float:
        updates.append((initial, current, iteration))
        return current / 2.0

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.0]),
        np.array([-1.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(
            combined=lambda points: (
                np.ones((points.shape[0], 1)),
                np.zeros((points.shape[0], 1)),
            )
        ),
    )
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(
            max_iterations=2,
            initial_evaluations=2,
            trial_batch_size=2,
            evaluate_from_batch=1,
            allow_repeated_evaluations=True,
            rng=default_rng(12),
        ),
        sampling_function=sampler,
        acquisition_optimizer=acquisition_optimizer,
        exploration_update=exploration_update,
    )
    assert {"initial", "trial"}.issubset(phases)
    assert_allclose([record.exploration for record in result.history], [0.2, 0.1], atol=1e-9)
    assert result.status == OptimizationStatus.MAX_ITERATIONS
    assert result.n_iterations == 2


def test_bayesian_zero_iterations_keep_empty_history() -> None:
    """A zero outer iteration budget retains no completed generation records."""

    no_iterations = bayesian_optimization(
        OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([0.0]),
            np.array([-1.0]),
            np.array([1.0]),
        ),
        options=BayesianOptions(
            max_iterations=0,
            initial_evaluations=1,
            trial_batch_size=1,
        ),
    )
    assert no_iterations.history == ()
    assert no_iterations.n_iterations == 0


@pytest.mark.parametrize("repeat,expected_rows", [(False, 1), (True, 3)])
def test_bayesian_known_designs_are_not_repeated_unless_noisy_mode_is_explicit(
    repeat: bool, expected_rows: int
) -> None:
    """Repeated acquisition optima do not spend extra default training work."""
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5]], Bounds([0.0], [1.0]))
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(
            initial_evaluations=1,
            trial_batch_size=2,
            max_iterations=2,
            allow_repeated_evaluations=repeat,
        ),
        acquisition_optimizer=lambda objective, start, bounds, constraints: np.array([0.5]),
    )
    assert result.counts.objective == expected_rows
    assert len(result.evaluated_points) == expected_rows
    if repeat:
        assert all(np.all(record.predicted_improvement >= 0.0) for record in result.history)
    else:
        assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
        assert not result.converged


def test_bayesian_budget_completion_is_feasible_with_or_without_harmless_constraints() -> None:
    """A feasible zero-generation result can be useful while its iteration budget prevents
    convergence.
    """
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.0]], Bounds([-1.0], [1.0]))
    free = bayesian_optimization(
        problem, options=BayesianOptions(initial_evaluations=1, max_iterations=0)
    )
    constrained = bayesian_optimization(
        replace(problem, constraints=NonlinearConstraints(inequality=lambda x: -np.ones(len(x)))),
        options=BayesianOptions(initial_evaluations=1, max_iterations=0),
    )
    assert not free.success and not constrained.success
    assert free.useful_completion and constrained.useful_completion
    assert free.feasible and constrained.feasible
    assert not free.converged and not constrained.converged
    assert free.budget_exhausted and constrained.budget_exhausted


@pytest.mark.parametrize("stop_early", [False, True])
def test_bayesian_zero_history_keeps_actual_work_and_current_callback_records(
    stop_early: bool,
) -> None:
    """No-history mode preserves evaluated rows, completed cycles and stop decisions."""
    objective_rows = 0
    constraint_rows = 0
    observed_iterations: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Count real objective rows and return a known quadratic value."""
        nonlocal objective_rows
        objective_rows += len(points)
        return points[:, 0] ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count directly evaluated rows on a harmless inequality."""
        nonlocal constraint_rows
        constraint_rows += len(points)
        return -np.ones(len(points))

    def equality(points: FloatArray) -> FloatArray:
        """Count the separate equality callback on an identically feasible residual."""
        nonlocal constraint_rows
        constraint_rows += len(points)
        return np.zeros(len(points))

    def callback(record: IterationRecord) -> bool:
        """Observe each public current record even when no record is retained."""
        observed_iterations.append(record.iteration)
        assert record.objective_value == pytest.approx(0.16, abs=1e-9)
        np.testing.assert_allclose(record.point, [0.4], atol=1e-9)
        return stop_early

    result = bayesian_optimization(
        OptimizationProblem(
            objective,
            [[0.8]],
            Bounds([0.0], [1.0]),
            NonlinearConstraints(inequality=inequality, equality=equality),
        ),
        options=BayesianOptions(
            initial_evaluations=1,
            max_iterations=2,
            trial_batch_size=1,
            history_limit=0,
            allow_repeated_evaluations=True,
            stop_callback=callback,
        ),
        sampling_function=lambda bounds, count, generator, phase: np.full((count, 1), 0.4),
        acquisition_optimizer=lambda objective, start, bounds, constraints: start,
    )
    expected_iterations = 1 if stop_early else 2
    assert not result.history
    assert result.n_iterations == expected_iterations
    assert observed_iterations == list(range(1, expected_iterations + 1))
    assert result.counts.objective == objective_rows == expected_iterations + 1
    assert result.counts.constraints == constraint_rows
    assert result.feasible
    assert not result.success and not result.converged
    assert result.useful_completion is (not stop_early)
    assert result.status is (
        OptimizationStatus.STOPPED if stop_early else OptimizationStatus.MAX_ITERATIONS
    )


@pytest.mark.parametrize("constraint_residual,expected", [(-1.0, True), (5e-7, False)])
def test_bayesian_success_requires_a_final_feasible_threshold_certificate(
    constraint_residual: float,
    expected: bool,
) -> None:
    """Initial threshold attainment survives only the configured final feasibility check.

    Without best-feasible selection, the solver-run status equals the returned-design status.
    """
    result = bayesian_optimization(
        OptimizationProblem(
            lambda x: x[:, 0] ** 2,
            [[0.0]],
            Bounds([-1.0], [1.0]),
            NonlinearConstraints(
                inequality=lambda x: np.full(len(x), constraint_residual), tolerance=1e-10
            ),
        ),
        options=BayesianOptions(
            initial_evaluations=1, max_iterations=0, objective_threshold=0.0, history_limit=0
        ),
    )
    assert result.success is expected
    assert result.converged is expected
    assert result.useful_completion is expected
    assert result.feasible is expected
    assert result.n_iterations == 0
    assert result.counts.objective == 1
    assert result.status is (
        OptimizationStatus.OBJECTIVE_THRESHOLD if expected else OptimizationStatus.MAX_ITERATIONS
    )
    assert result.solver_status is result.status


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("threshold,successful", [(3.0, True), (0.5, False)])
@pytest.mark.parametrize("budgeted", [False, True])
def test_duplicate_coordinates_retain_the_selected_feasible_observation(
    reverse: bool, threshold: float, successful: bool, budgeted: bool
) -> None:
    """Select objective one with its feasible residual in either observation order.

    A later constraint-only measurement would reject the same coordinate.
    Final qualification must therefore use the selected row's original evidence.
    """
    objectives = [2.0, 1.0] if reverse else [1.0, 2.0]
    inequalities = [1.0, -1.0] if reverse else [-1.0, 1.0]
    problem = OptimizationProblem(
        _observation_stream(objectives, 100.0),
        [[0.0], [0.0]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=_observation_stream(inequalities, 1.0)),
        evaluation_budget=EvaluationBudget(objective=2, constraints=2) if budgeted else None,
    )
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(
            initial_evaluations=2,
            max_iterations=0,
            allow_repeated_evaluations=True,
            objective_threshold=threshold,
            history_limit=0,
        ),
    )
    np.testing.assert_allclose(result.point, [0.0], atol=1e-12)
    assert result.objective_value == pytest.approx(1.0, abs=1e-12)
    assert result.feasible
    assert result.success is successful
    assert result.converged is successful
    assert result.useful_completion
    assert result.status is (
        OptimizationStatus.OBJECTIVE_THRESHOLD if successful else OptimizationStatus.MAX_ITERATIONS
    )
    assert result.selected_observation_index == (1 if reverse else 0)
    np.testing.assert_allclose(result.selected_constraints.inequality, [[-1.0]], atol=1e-12)
    assert result.counts.objective == 2
    assert result.counts.constraints == 2


@pytest.mark.parametrize("history_limit", [None, 0])
def test_noisy_acquisition_repeat_preserves_an_earlier_feasible_incumbent(
    history_limit: int | None,
) -> None:
    """An infeasible later observation cannot replace an earlier feasible record.

    History retention changes saved acquisition records, not observation selection.
    """
    result = bayesian_optimization(
        OptimizationProblem(
            _observation_stream([1.0, 2.0], 100.0),
            [[0.0]],
            Bounds([-1.0], [1.0]),
            NonlinearConstraints(inequality=_observation_stream([-1.0, 1.0], 1.0)),
        ),
        options=BayesianOptions(
            initial_evaluations=1,
            max_iterations=1,
            trial_batch_size=1,
            allow_repeated_evaluations=True,
            history_limit=history_limit,
        ),
        sampling_function=lambda bounds, count, generator, phase: np.zeros((count, 1)),
        acquisition_optimizer=lambda objective, start, bounds, constraints: start,
    )
    assert result.objective_value == pytest.approx(1.0, abs=1e-12)
    assert result.feasible and result.useful_completion
    assert not result.success
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.selected_observation_index == 0
    np.testing.assert_allclose(result.selected_constraints.inequality, [[-1.0]], atol=1e-12)
    assert result.counts.objective == 2
    assert result.counts.constraints == 2
    assert result.n_iterations == 1


def test_infeasible_observation_is_not_certified_by_a_later_measurement() -> None:
    """Preserve infeasible evidence when a hypothetical later observation would pass.

    Feasibility belongs to the recorded objective and constraint observation.
    A constraint-only later measurement cannot certify its historical objective.
    """
    result = bayesian_optimization(
        OptimizationProblem(
            _observation_stream([1.0, 2.0], 100.0),
            [[0.0], [0.0]],
            Bounds([-1.0], [1.0]),
            NonlinearConstraints(inequality=_observation_stream([1.0, 2.0], -1.0)),
        ),
        options=BayesianOptions(
            initial_evaluations=2,
            max_iterations=0,
            allow_repeated_evaluations=True,
            objective_threshold=3.0,
        ),
    )
    assert result.objective_value == pytest.approx(1.0, abs=1e-12)
    assert not result.feasible
    assert not result.success and not result.useful_completion
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    np.testing.assert_allclose(result.selected_constraints.inequality, [[1.0]], atol=1e-12)


@pytest.mark.parametrize("override", [None, 1e-6])
def test_selected_observation_preserves_source_tolerance_or_explicit_override(
    override: float | None,
) -> None:
    """A configured global tolerance applies to selection and final qualification.

    Without an override, a residual of 5e-7 fails its source tolerance of 1e-10.
    With an explicit 1e-6 override, the same recorded observation is feasible.
    """
    result = bayesian_optimization(
        OptimizationProblem(
            lambda points: points[:, 0] ** 2,
            [[0.0]],
            Bounds([-1.0], [1.0]),
            NonlinearConstraints(
                inequality=lambda points: np.full(len(points), 5e-7), tolerance=1e-10
            ),
        ),
        options=BayesianOptions(
            initial_evaluations=1,
            max_iterations=0,
            objective_threshold=0.0,
            constraint_tolerance=override,
        ),
    )
    expected = override is not None
    assert result.feasible is expected
    assert result.success is expected
    assert result.useful_completion is expected


def test_duplicate_observations_keep_combined_equality_evidence() -> None:
    """Select the feasible equality row even when the infeasible row has lower objective.

    Equal coordinates do not permit swapping equality residuals between observations.
    """
    residuals = _observation_stream([0.0, 1.0], 1.0)

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return no inequalities and one noisy equality for every observation."""
        return np.empty((len(points), 0)), residuals(points)

    result = bayesian_optimization(
        OptimizationProblem(
            _observation_stream([2.0, 1.0], 100.0),
            [[0.0], [0.0]],
            Bounds([-1.0], [1.0]),
            NonlinearConstraints(combined=combined),
        ),
        options=BayesianOptions(
            initial_evaluations=2,
            max_iterations=0,
            allow_repeated_evaluations=True,
            objective_threshold=3.0,
        ),
    )
    assert result.objective_value == pytest.approx(2.0, abs=1e-12)
    assert result.feasible and result.success
    assert result.selected_constraints.inequality.shape == (1, 0)
    np.testing.assert_allclose(result.selected_constraints.equality, [[0.0]], atol=1e-12)
