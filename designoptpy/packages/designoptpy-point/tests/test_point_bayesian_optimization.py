# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Gaussian process (GP) models, acquisition functions, and Bayesian optimization results.

Success needs a feasible threshold certificate; feasible means the constraints are satisfied.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import NoReturn, cast

import numpy as np
import pytest
from numpy.random import Generator, default_rng
from numpy.testing import assert_allclose
from point_bayesian_feasibility_fixtures import (
    NearestNeighborModel,
    fixture_options,
    forbidden_interval_problem,
    keep_start,
    modeled_feasibility_run,
    two_trial_batches,
)

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    GaussianProcessPrediction,
    expected_improvement,
    probability_of_improvement,
)
from designoptpy.point.methods import bayesian_optimization as bayesian_module
from designoptpy.point.methods.bayesian_optimization import (
    BayesianFitContext,
    BayesianOptions,
    BayesianResponse,
    GaussianProcess,
    bayesian_optimization,
    fit_bayesian_model,
)
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import (
    BayesianOptimizationResult,
    IterationRecord,
    OptimizationStatus,
)


def _observation_stream(
    values: list[float], later_value: float
) -> Callable[[FloatArray], FloatArray]:
    """Return a stateful objective that gives the next measurement for each evaluated row."""
    offset = 0

    def evaluate(points: FloatArray) -> FloatArray:
        """Return the next measurement for each requested row, whatever its coordinates."""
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
    """The GP interpolates its data; acquisitions keep Gaussian values, even at tiny deviations."""

    points = np.array([[-1.0], [0.0], [1.0]])
    values = points[:, 0] ** 2
    model = GaussianProcess(points, values, length_scale=0.5, noise=1e-10)
    prediction = model.predict(points)
    assert_allclose(prediction.mean, values, atol=1e-7)

    class ControlledPrediction:
        """Use the query columns as the predicted mean and standard deviation."""

        def predict(
            self, points: FloatArray, *, uncertainty_kind: str = "response"
        ) -> GaussianProcessPrediction:
            """Return column 0 as the mean and column 1 as the standard deviation."""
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
    # Every positive deviation uses the Gaussian formulas, even far below machine epsilon:
    # zero improvement gives EI = s * phi(0) and PI = Phi(0) = 1/2.
    tiny = np.array([[0.0, 1e-20]])
    assert_allclose(
        expected_improvement(tiny, controlled, current_best=0.0),
        [1e-20 / np.sqrt(2.0 * np.pi)],
        rtol=1e-12,
        atol=0.0,
    )
    assert_allclose(probability_of_improvement(tiny, controlled, current_best=0.0), [0.5])


def _subnormal_normal_cdf(z: FloatArray) -> FloatArray:
    """Return Phi(z) from ``math.erfc``, which keeps subnormal far-tail values."""
    values = np.asarray(z, dtype=np.float64)
    flat = [0.5 * math.erfc(-float(value) / math.sqrt(2.0)) for value in values.ravel()]
    return np.asarray(flat, dtype=np.float64).reshape(values.shape)


def test_expected_improvement_is_never_negative_in_the_far_lower_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expected improvement stays nonnegative where its two subnormal Gaussian terms cancel."""
    # SciPy ``ndtr`` returns zero in this tail, so the sum stays nonnegative even without the clamp.
    # The injected probability keeps subnormal values: the unclamped sum is -1.24e-322 at z = -38.4.
    monkeypatch.setattr(bayesian_module, "_standard_normal_cdf", _subnormal_normal_cdf)

    class StoredPrediction:
        """Return the query columns as the predicted mean and standard deviation."""

        def predict(
            self, points: FloatArray, *, uncertainty_kind: str = "response"
        ) -> GaussianProcessPrediction:
            """Return column 0 as the mean and column 1 as the standard deviation."""
            return GaussianProcessPrediction(points[:, 0], points[:, 1])

    cancelling = expected_improvement(np.array([[38.4, 1.0]]), StoredPrediction(), current_best=0.0)
    assert cancelling[0] == 0.0
    # At 40 deviations, the density alone vanishes but the scaled integral does not.
    gain = expected_improvement(np.array([[4e307, 1e306]]), StoredPrediction(), current_best=0.0)
    assert_allclose(gain, [9.128344722912972e-46], rtol=1e-10, atol=0)
    # The unscaled difference overflows, but the shortfall is only two deviations.
    gain = expected_improvement(
        np.array([[1.7e308, 1.7e308]]), StoredPrediction(), current_best=-1.7e308
    )
    assert_allclose(gain, [1.443419444861043e306], rtol=1e-12)
    # Dividing the final gain by four before rounding would lose both subnormal units.
    gain = expected_improvement(
        np.array([[1.7e308, 6.33265040044701e306]]), StoredPrediction(), current_best=-1.7e308
    )
    assert gain[0] == 1e-323
    # Each row holds the mean -z * s and the deviation s, so its improvement is z * s for best 0.
    z = np.linspace(-37.0, -38.7, 171)
    for deviation in (1e-3, 1.0, 1e3):
        queries = np.column_stack([-z * deviation, np.full(z.shape, deviation)])
        scores = expected_improvement(queries, StoredPrediction(), current_best=0.0)
        assert np.all(scores >= 0.0), scores[scores < 0.0]


def test_analytic_expected_improvement_gradient_is_zero_when_gain_rounds_to_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The search uses a zero gradient where the expected gain rounds to zero."""
    # The acquisition gradient is internal to the search.
    from designoptpy.point.methods.bayesian_optimization import (
        _negative_acquisition_and_gradient,
    )

    monkeypatch.setattr(bayesian_module, "_standard_normal_cdf", _subnormal_normal_cdf)

    class StoredLatentPrediction:
        """Return one stored latent mean, deviation, and their gradients."""

        def _latent_prediction_and_gradient(
            self, point: FloatArray
        ) -> tuple[float, float, FloatArray, FloatArray]:
            """Return the mean 38.4, the deviation 1, and gradients ``[1e308]`` and ``[0]``."""
            return 38.4, 1.0, np.array([1e308]), np.array([0.0])

    # The expected gain at z = -38.4 is below half the smallest positive float.
    value, gradient = _negative_acquisition_and_gradient(
        np.array([0.0]),
        acquisition=expected_improvement,
        model=cast(GaussianProcess, StoredLatentPrediction()),
        current_best=0.0,
        exploration=0.0,
    )
    assert value == 0.0
    assert np.array_equal(gradient, [0.0])


def test_large_response_preserves_the_expected_gain_gradient() -> None:
    """A small tail probability can still give a measurable derivative."""
    model = GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1e150]))
    offset = 9.015508289653964e150
    value, gradient = bayesian_module._negative_acquisition_and_gradient(
        np.array([0.5]),
        acquisition=expected_improvement,
        model=model,
        current_best=0.0,
        exploration=offset,
    )
    step = 1e-6
    gains = expected_improvement(np.array([[0.5 - step], [0.5 + step]]), model, 0.0, offset)
    assert value < 0.0
    assert_allclose(gradient, [(gains[0] - gains[1]) / (2 * step)], rtol=1e-6, atol=0)


def test_gp_response_default_and_acquisition_latent_quantity() -> None:
    """Public predictions include observation noise; expected improvement uses latent variance."""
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


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_gaussian_process_predictions_do_not_depend_on_coordinate_or_response_units(
    scale: float,
) -> None:
    """A standardized two-point GP posterior is the same in every coordinate and response unit."""
    points = scale * np.array([[0.0], [1.0]])
    values = scale * np.array([0.0, 1.0])
    model = GaussianProcess(points, values, length_scale=1.0, noise=0.1)
    prediction = model.predict(points)
    # The designs standardize to -/+1/sqrt(2), a distance sqrt(2), so the unit length scale gives
    # the correlation exp(-1). By symmetry the generalized least-squares (GLS) constant is the mean.
    correlation = np.exp(-1.0)
    decrease = 0.5 * (1.0 - correlation) / (1.1 - correlation)
    np.testing.assert_allclose(
        prediction.mean / scale, [0.5 - decrease, 0.5 + decrease], atol=1e-12
    )
    determinant = 1.21 - correlation**2
    latent_variance = 1.0 - (1.1 * (1.0 + correlation**2) - 2.0 * correlation**2) / determinant
    # The response standard deviation is 1/sqrt(2), so the variance scale is scale**2 / 2.
    np.testing.assert_allclose(
        prediction.standard_deviation**2 / scale**2, 0.5 * (latent_variance + 0.1), atol=1e-12
    )
    standardized_likelihood = (
        -0.5 / (1.1 - correlation) - 0.5 * np.log(determinant) - np.log(2.0 * np.pi)
    )
    # Rescaling the responses by ``scale`` shifts the log likelihood by -2 * log(scale).
    assert model.log_marginal_likelihood() == pytest.approx(
        standardized_likelihood - 2.0 * np.log(scale / np.sqrt(2.0)), abs=1e-9
    )


def test_gaussian_process_keeps_a_near_constant_coordinate_in_design_units() -> None:
    """A coordinate whose deviation is below sqrt(eps) stays in design units (input scale 1)."""
    model = GaussianProcess.fit(
        np.array([[0.0], [2e-9]]),
        np.array([0.0, 1.0]),
        length_scale=1.0,
        signal_variance=1.0,
        noise=0.01,
        optimize_hyperparameters=False,
    )
    prediction = model.predict([[1e-9]])
    # The designs are 2e-9 apart, so every correlation rounds to one and the midpoint deviation is
    # std_y * sqrt(noise + 1 - 2 / (2 + noise)). Unit-spread scaling would give 0.254575 instead.
    np.testing.assert_allclose(prediction.standard_deviation, [0.08653070084689402], rtol=1e-12)


def test_gaussian_process_constant_mean_is_the_generalized_least_squares_coefficient() -> None:
    """With a fixed covariance, the constant mean is the GLS coefficient, not the sample mean."""
    points = np.array([[0.0], [1.0], [3.0]])
    values = np.array([1.0, 2.0, 5.0])
    model = GaussianProcess(points, values, length_scale=1.0, signal_variance=1.0, noise=0.01)
    standardized = (points[:, 0] - np.mean(points)) / np.std(points, ddof=1)
    covariance = np.exp(-0.5 * np.subtract.outer(standardized, standardized) ** 2)
    covariance += 0.01 * np.eye(3)
    weights = np.linalg.solve(covariance, np.ones(3))
    coefficient = float(weights @ values / np.sum(weights))
    assert model.constant_mean == pytest.approx(coefficient, abs=1e-12)
    assert coefficient != pytest.approx(np.mean(values), abs=1e-3)
    # Far from every design the correlation is zero, so the prediction is the GLS coefficient.
    np.testing.assert_allclose(model.predict([[1e3]]).mean, [coefficient], atol=1e-12)


@pytest.mark.parametrize(
    ("points", "values", "message"),
    [
        ([[0.0], [1.0], [2.0]], [-1.7e308, 1.7e308, 1.7e308], r"training_values.*numerical range"),
        ([[-1e308], [1e308]], [0.0, 1.0], r"training_points.*numerical range"),
    ],
)
def test_gaussian_process_rejects_data_outside_the_float64_range(
    points: list[list[float]], values: list[float], message: str
) -> None:
    """Training data whose mean or standard deviation overflows raise a named range error."""
    with pytest.raises(ValueError, match=message):
        GaussianProcess(np.array(points), np.array(values))


def test_gp_rejects_nonfinite_configuration_and_bad_queries() -> None:
    """Invalid GP length scales and query widths fail before numerical factorization."""
    with pytest.raises(ValueError, match="length_scale"):
        GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]), length_scale=np.nan)
    model = GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="points"):
        model.predict([[0.0, 1.0]])
    prediction = model.predict([[0.0], [1.0]])
    np.testing.assert_allclose(prediction.mean, [0.0, 1.0], atol=1e-6)


def test_gaussian_process_hyperparameter_fit_improves_likelihood() -> None:
    """Log-space fitting keeps the hyperparameters positive and improves a poor fixed model."""

    points = np.linspace(-2.0, 2.0, 15).reshape(-1, 1)
    values = np.sin(2.5 * points[:, 0])
    fixed = GaussianProcess(points, values, length_scale=50.0, noise=0.5)
    fitted = GaussianProcess.fit(
        points,
        values,
        length_scale=50.0,
        noise=0.5,
        max_iterations=100,
    )
    assert fitted.length_scale > 0.0
    assert fitted.signal_variance > 0.0
    # The default noise floor is max(1e-3, 0.01 * std(y)).
    assert fitted.noise_standard_deviation >= 0.01 * np.std(values, ddof=1) * (1.0 - 1e-9)
    assert fitted.log_marginal_likelihood() > fixed.log_marginal_likelihood()


def test_gaussian_process_noise_lower_bound_applies_in_response_units() -> None:
    """The default noise floor stays the absolute 1e-3 for a response in small units."""
    points = np.linspace(-2.0, 2.0, 15).reshape(-1, 1)
    values = 1e-6 * np.sin(2.5 * points[:, 0])
    # The response varies by about 1e-6, so 0.01 * std(y) is far below the absolute floor 1e-3.
    floored = GaussianProcess.fit(points, values)
    assert floored.noise_standard_deviation >= 1e-3 * (1.0 - 1e-9)
    # The data-based noise start also has the floor 1e-3, so the free fit starts from explicit
    # near-interpolating settings.
    free = GaussianProcess.fit(
        points,
        values,
        length_scale=1.0,
        signal_variance=1.0,
        noise=1e-8,
        noise_standard_deviation_lower_bound=1e-12,
    )
    assert free.noise_standard_deviation < 0.1 * np.std(values, ddof=1)


def test_gaussian_process_default_fixed_settings_are_the_documented_start() -> None:
    """Without fitting, a GP uses the documented data-based start values."""
    rng = default_rng(0)
    points = rng.random((12, 2)) * np.array([10.0, 0.1])
    values = 50.0 * np.sin(points[:, 0]) + 3.0
    model = GaussianProcess.fit(points, values, optimize_hyperparameters=False)
    deviation = np.std(values, ddof=1) / np.sqrt(2.0)
    # Each standardized column has standard deviation 1, so the start length scale is 1. The signal
    # and noise deviations start at std(y) / sqrt(2), so both standardized variances are 0.5.
    assert model.length_scale == pytest.approx(1.0, rel=1e-12)
    assert model.signal_variance == pytest.approx(0.5, rel=1e-12)
    assert model.noise == pytest.approx(0.5, rel=1e-12)
    assert model.signal_standard_deviation == pytest.approx(deviation, rel=1e-12)
    assert model.noise_standard_deviation == pytest.approx(deviation, rel=1e-12)


def test_gaussian_process_constant_response_uses_the_signal_floor() -> None:
    """A constant response lowers the signal deviation to its floor 1e-6, not a variance floor."""
    fitted = GaussianProcess.fit(np.array([[0.0], [1.0], [2.0]]), np.full(3, 5.0))
    assert 1e-6 * (1.0 - 1e-9) <= fitted.signal_standard_deviation < 1e-5
    # Zero residuals make the likelihood rise as the variances fall to the floors 1e-6 and 1e-3.
    # The far deviation is sqrt(1e-12 + 1e-6); the log likelihood is -1.5 * log(1e-6 * 2 * pi).
    # A signal-variance floor of 1e-6 would give 0.00141421 and 17.2733 instead.
    far = fitted.predict([[1e3]])
    assert far.standard_deviation[0] == pytest.approx(1e-3, rel=1e-3)
    assert fitted.log_marginal_likelihood() == pytest.approx(17.9664, abs=2e-3)


def test_bayesian_optimizer_expands_training_data_and_returns_surrogate() -> None:
    """Each iteration appends its measured rows, and the final GP is fitted to all of them."""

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
    # Three initial observations plus two one-row acquisitions give five training rows.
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
    assert result.training_sample_count == 5
    # The fitted noise is at least 1 percent of the response spread, so the posterior mean
    # follows the observations closely but does not interpolate them exactly.
    assert_allclose(
        result.surrogate.predict(result.evaluated_points).mean,
        result.evaluated_objectives,
        atol=0.05 * np.ptp(result.evaluated_objectives),
    )


def test_bayesian_optimizer_can_fit_surrogate_hyperparameters() -> None:
    """Fitted hyperparameters improve the final surrogate likelihood over a poor fixed model."""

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
        ),
    )
    fixed = GaussianProcess(
        result.evaluated_points,
        result.evaluated_objectives,
        length_scale=50.0,
        noise=0.5,
    )
    assert result.surrogate.log_marginal_likelihood() > (fixed.log_marginal_likelihood() + 1e-3)
    assert result.surrogate.length_scale >= 1e-6
    floor = max(1e-3, 0.01 * np.std(result.evaluated_objectives, ddof=1))
    assert result.surrogate.noise_standard_deviation >= floor * (1.0 - 1e-9)


def _seeded_bayesian_result() -> BayesianOptimizationResult:
    """Return a seeded two-iteration result for ``(x - 0.25)**2`` on ``[-1, 1]``."""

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
    """Each record keeps a surrogate fitted to the observations available through that record."""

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
        assert record.training_sample_count == cumulative
        predicted = surrogate.predict(record.evaluated_points).mean
        spread = np.ptp(result.evaluated_objectives[:cumulative])
        np.testing.assert_allclose(predicted, record.evaluated_objectives, atol=0.05 * spread)


def test_bayesian_callbacks_update_exploration_and_report_infeasibility() -> None:
    """Callbacks set each record's exploration; an infeasible run ends with MAX_ITERATIONS."""

    phases: list[str] = []
    updates: list[tuple[float, float, int]] = []

    def sampler(
        _bounds: Bounds,
        count: int,
        _generator: Generator,
        phase: str,
    ) -> FloatArray:
        """Record the sampling phase and return a grid on ``[-0.5, 0.5]``."""
        phases.append(phase)
        return np.linspace(-0.5, 0.5, count).reshape(-1, 1)

    def acquisition_optimizer(
        _objective: Callable[[FloatArray], float],
        start: FloatArray,
        _bounds: Bounds,
        _constraints: Sequence[dict[str, object]],
    ) -> FloatArray:
        """Return the acquisition start unchanged."""
        return start

    def exploration_update(initial: float, current: float, iteration: int) -> float:
        """Record the arguments and halve the current exploration."""
        updates.append((initial, current, iteration))
        return current / 2.0

    # The inequality residual 1 makes every design infeasible.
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
    """A zero iteration budget keeps the initial observations and an empty history."""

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
    """Known designs are not evaluated again unless repeated evaluations are enabled."""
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
        # Without repeats, the first acquisition returns only the known 0.5. That iteration did real
        # acquisition work, so it counts and keeps a record with two candidates and no evaluation.
        assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
        assert not result.converged
        assert result.n_iterations == 1
        assert len(result.history) == 1
        record = result.history[0]
        assert record.evaluated_points.shape == (0, 1)
        assert_allclose(record.candidate_points, [[0.5], [0.5]], atol=0.0)
        assert record.predicted_improvement.shape == (2,)


def test_bayesian_budget_completion_is_feasible_with_or_without_harmless_constraints() -> None:
    """Budget completion with zero iterations is feasible and useful but not converged."""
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
    """Without retained history, counts, callbacks, and stop decisions follow the actual work."""
    objective_rows = 0
    constraint_rows = 0
    observed_iterations: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Count objective rows and return ``x**2``."""
        nonlocal objective_rows
        objective_rows += len(points)
        return points[:, 0] ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count rows of a satisfied inequality."""
        nonlocal constraint_rows
        constraint_rows += len(points)
        return -np.ones(len(points))

    def equality(points: FloatArray) -> FloatArray:
        """Count rows of a satisfied equality."""
        nonlocal constraint_rows
        constraint_rows += len(points)
        return np.zeros(len(points))

    def callback(record: IterationRecord) -> bool:
        """Check the current record at ``x = 0.4`` and return ``stop_early``."""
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


def test_bayesian_stop_request_is_no_success_after_a_fresh_threshold_observation() -> None:
    """A stop request keeps STOPPED, also when the fresh final observation meets the threshold."""
    # The initial objective 0.36 is above the threshold 0.1. The callback stops after the first
    # acquisition evaluates x = 0.4 with the objective 0.04, which meets the threshold.
    result = bayesian_optimization(
        OptimizationProblem.from_bounds(
            objective=lambda points: (points[:, 0] - 0.2) ** 2,
            initial_design=np.array([[0.8]]),
            lower=np.array([0.0]),
            upper=np.array([1.0]),
        ),
        options=BayesianOptions(
            initial_evaluations=1,
            max_iterations=3,
            trial_batch_size=1,
            objective_threshold=0.1,
            reevaluate_final_candidate=True,
            stop_callback=lambda record: True,
        ),
        sampling_function=lambda bounds, count, generator, phase: np.full((count, 1), 0.4),
        acquisition_optimizer=lambda objective, start, bounds, constraints: start,
    )
    assert result.status is OptimizationStatus.STOPPED
    assert result.solver_status is OptimizationStatus.STOPPED
    assert not result.success
    assert result.n_iterations == 1
    assert result.objective_value == pytest.approx(0.04)


@pytest.mark.parametrize("constraint_residual,expected", [(-1.0, True), (5e-7, False)])
def test_bayesian_success_requires_a_final_feasible_threshold_certificate(
    constraint_residual: float,
    expected: bool,
) -> None:
    """Threshold success needs the initial observation to pass the final feasibility check."""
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
    # Without best-feasible selection, the solver-run status equals the returned-design status.
    assert result.solver_status is result.status


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("threshold,successful", [(3.0, True), (0.5, False)])
@pytest.mark.parametrize("budgeted", [False, True])
def test_duplicate_coordinates_retain_the_selected_feasible_observation(
    reverse: bool, threshold: float, successful: bool, budgeted: bool
) -> None:
    """With duplicate coordinates, the selected objective keeps its own feasible residuals."""
    objectives = [2.0, 1.0] if reverse else [1.0, 2.0]
    inequalities = [1.0, -1.0] if reverse else [-1.0, 1.0]
    # A later constraint-only measurement would reject the same coordinate, so final
    # qualification must use the residuals recorded with the selected objective.
    problem = OptimizationProblem(
        _observation_stream(objectives, 100.0),
        [[0.0], [0.0]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=_observation_stream(inequalities, 1.0)),
        evaluation_budget=EvaluationBudget(total=4) if budgeted else None,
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
    """An infeasible noisy repeat cannot replace an earlier feasible incumbent."""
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
    """A later passing residual does not certify an earlier infeasible observation."""
    result = bayesian_optimization(
        OptimizationProblem(
            _observation_stream([1.0, 2.0], 100.0),
            [[0.0], [0.0]],
            Bounds([-1.0], [1.0]),
            # Later constraint-only measurements pass; they must not certify the recorded objective.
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
    """A global tolerance override applies to both selection and final qualification."""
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
    # The residual 5e-7 fails the source tolerance 1e-10 but passes the override 1e-6.
    expected = override is not None
    assert result.feasible is expected
    assert result.success is expected
    assert result.useful_completion is expected


def test_duplicate_observations_keep_combined_equality_evidence() -> None:
    """Duplicate observations keep their own equality evidence; the feasible row is selected."""
    residuals = _observation_stream([0.0, 1.0], 1.0)

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return no inequalities and the next equality residual for each row."""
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


def test_observation_only_run_fits_no_model() -> None:
    """A run that needs no model fits none, so singular repeated data cannot make it fail."""

    def failing_trainer(
        points: FloatArray,
        values: FloatArray,
        options: BayesianOptions,
        context: BayesianFitContext,
    ) -> NoReturn:
        """Fail the test when the solver fits a model that no step needs."""
        raise AssertionError("the solver must not fit a model for an observation-only run")

    result = bayesian_optimization(
        OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5], [0.5]], Bounds([0.0], [1.0])),
        options=BayesianOptions(
            initial_evaluations=2,
            max_iterations=0,
            allow_repeated_evaluations=True,
            retain_surrogates=False,
        ),
        model_trainer=failing_trainer,  # type: ignore[arg-type]
    )
    assert result.surrogate is None
    assert result.initial_surrogate is None
    assert result.training_sample_count is None
    assert len(result.evaluated_points) == 2


def test_training_window_fits_the_newest_observations_with_a_structural_model() -> None:
    """``max_training_samples`` trains on the newest rows; selection still uses every row."""
    received: list[FloatArray] = []

    # A model with only ``predict`` meets the structural SurrogateModel contract.
    class ConstantModel:
        """Predict zero means and unit deviations."""

        def predict(
            self, points: FloatArray, *, uncertainty_kind: str = "response"
        ) -> GaussianProcessPrediction:
            """Return zero means and unit deviations, one per query row."""
            query = np.atleast_2d(np.asarray(points, dtype=float))
            return GaussianProcessPrediction(
                np.zeros(query.shape[0]), np.ones(query.shape[0]), uncertainty_kind=uncertainty_kind
            )

    def trainer(
        points: FloatArray,
        values: FloatArray,
        options: BayesianOptions,
        context: BayesianFitContext,
    ) -> ConstantModel:
        """Record the training rows and return the structural model."""
        received.append(points.copy())
        return ConstantModel()

    result = bayesian_optimization(
        OptimizationProblem(lambda x: (x[:, 0] - 0.3) ** 2, [[0.9]], Bounds([0.0], [1.0])),
        options=BayesianOptions(
            initial_evaluations=3,
            max_iterations=2,
            trial_batch_size=2,
            max_training_samples=2,
            rng=6,
        ),
        model_trainer=trainer,
    )
    assert received
    assert all(rows.shape[0] <= 2 for rows in received)
    np.testing.assert_allclose(received[-1], result.evaluated_points[-2:])
    assert result.training_sample_count == 2
    assert all(record.training_sample_count == 2 for record in result.history)
    best = int(np.argmin(result.evaluated_objectives))
    assert result.selected_observation_index == best


@pytest.mark.parametrize(
    ("fresh_objective", "fresh_residual", "budget", "expected_status", "expected_feasible"),
    [
        (1.0, -1.0, None, OptimizationStatus.OBJECTIVE_THRESHOLD, True),
        (2.0, -1.0, None, OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED, True),
        (1.0, 1.0, None, OptimizationStatus.FINAL_FEASIBILITY_FAILED, False),
        (1.0, -1.0, 2, OptimizationStatus.MAX_EVALUATIONS, None),
    ],
)
def test_fresh_final_observation_confirms_or_withdraws_threshold_success(
    fresh_objective: float,
    fresh_residual: float,
    budget: int | None,
    expected_status: OptimizationStatus,
    expected_feasible: bool | None,
) -> None:
    """A fresh final observation confirms or withdraws threshold success within the budget."""
    # The first observation (objective 1, feasible) meets the threshold 1.5. A total budget of
    # two rows denies the fresh observation, so the feasibility of the result is unavailable.
    problem = OptimizationProblem(
        _observation_stream([1.0, fresh_objective], 100.0),
        [[0.0]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=_observation_stream([-1.0, fresh_residual], 1.0)),
        evaluation_budget=None if budget is None else EvaluationBudget(total=budget),
    )
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(
            initial_evaluations=1,
            max_iterations=0,
            objective_threshold=1.5,
            reevaluate_final_candidate=True,
        ),
    )
    assert result.status is expected_status
    assert result.feasible is expected_feasible
    assert result.success is (expected_status is OptimizationStatus.OBJECTIVE_THRESHOLD)
    # The fresh observation qualifies the returned design; solver_status keeps the loop stop.
    assert result.solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD
    if budget is None:
        assert result.final_reevaluated is True
        assert result.selected_observation_index == 1
        assert result.objective_value == pytest.approx(fresh_objective, abs=1e-12)
        assert result.counts.objective == 2
    else:
        assert result.final_reevaluated is False
        assert result.selected_observation_index == 0
        assert result.counts.objective == 1


@pytest.mark.parametrize("acquisition", [expected_improvement, probability_of_improvement])
def test_analytic_acquisition_gradient_matches_central_differences(
    acquisition: Callable[..., FloatArray],
) -> None:
    """The analytic acquisition gradient matches central differences through all scaling."""
    # No public output exposes the acquisition gradient, so the test calls the private helper.
    from designoptpy.point.methods.bayesian_optimization import (
        _negative_acquisition_and_gradient,
    )

    rng = default_rng(0)
    # Spreads far from one make a missing standardization factor change the gradient greatly.
    spread = np.array([1.0, 10.0, 0.1])
    points = rng.uniform(-1.0, 1.0, (12, 3)) * spread
    values = 50.0 * (np.sum((points / spread) ** 2, axis=1) + np.sin(points[:, 0]))
    model = GaussianProcess.fit(points, values)
    current_best = float(np.min(values))
    for point in rng.uniform(-1.0, 1.0, (8, 3)) * spread:
        value, gradient = _negative_acquisition_and_gradient(
            point, acquisition=acquisition, model=model, current_best=current_best, exploration=1.0
        )
        # Both paths use the same prediction operations, so the values are exactly equal.
        assert value == -float(acquisition(point, model, current_best, 1.0)[0])
        # A step of 1e-6 of each spread keeps the difference error far below the tolerance 1e-5.
        steps = 1e-6 * spread
        central = np.array(
            [
                (
                    float(acquisition(point - step, model, current_best, 1.0)[0])
                    - float(acquisition(point + step, model, current_best, 1.0)[0])
                )
                / (2.0 * steps[index])
                for index, step in enumerate(np.diag(steps))
            ]
        )
        assert_allclose(gradient, central, rtol=1e-5, atol=1e-9 * np.max(np.abs(central)))


def test_analytic_acquisition_gradient_requires_the_built_in_gaussian_process_path() -> None:
    """The analytic gradient rejects a custom acquisition, optimizer, or non-GP model."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), [[0.5]], [-1.0], [1.0]
    )
    options = BayesianOptions(
        initial_evaluations=3,
        max_iterations=1,
        trial_batch_size=2,
        rng=1,
        acquisition_gradient="analytic",
    )
    # The acquisition and optimizer checks run before any evaluation.
    with pytest.raises(ValueError, match="built-in acquisition"):
        bayesian_optimization(
            problem,
            options=options,
            acquisition_function=lambda points, model, best, exploration: np.ones(
                np.atleast_2d(points).shape[0]
            ),
        )
    with pytest.raises(ValueError, match="built-in SLSQP"):
        bayesian_optimization(
            problem,
            options=options,
            acquisition_optimizer=lambda objective, start, bounds, constraints: start,
        )

    # The model check runs when the first acquisition needs the model.
    class ShiftedModel:
        """Wrap a GaussianProcess without being one."""

        def __init__(self, model: GaussianProcess) -> None:
            """Store the wrapped model."""
            self.model = model

        def predict(
            self, points: FloatArray, *, uncertainty_kind: str = "response"
        ) -> GaussianProcessPrediction:
            """Return the predictions of the wrapped model."""
            return self.model.predict(points, uncertainty_kind=uncertainty_kind)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="GaussianProcess model"):
        bayesian_optimization(
            problem,
            options=options,
            model_trainer=lambda points, values, _options, _context: ShiftedModel(
                GaussianProcess.fit(points, values)
            ),
        )


def test_analytic_likelihood_gradient_reaches_the_finite_difference_fit() -> None:
    """The analytic likelihood gradient reaches a stationary point and the default fit."""
    rng = default_rng(1)
    points = rng.uniform(0.0, 1.0, (25, 3))
    values = np.sin(4.0 * points[:, 0]) + points[:, 1]
    analytic = GaussianProcess.fit(points, values, likelihood_gradient="analytic")

    def log_likelihood(log_settings: FloatArray) -> float:
        """Return the public log likelihood at the given log covariance settings."""
        length_scale, signal_variance, noise = np.exp(log_settings)
        model = GaussianProcess(points, values, length_scale, signal_variance, noise)
        return model.log_marginal_likelihood()

    # All three fitted settings are interior here, so the likelihood slope is zero at the fit.
    # A wrong analytic gradient stops the search elsewhere. The finite-difference fit has slope
    # 3.6e-4, so the bound 1e-4 also shows that the analytic search is the more accurate one.
    fitted = np.log([analytic.length_scale, analytic.signal_variance, analytic.noise])
    steps = np.eye(3) * 1e-5
    slope = [(log_likelihood(fitted + s) - log_likelihood(fitted - s)) / 2e-5 for s in steps]
    assert_allclose(slope, 0.0, atol=1e-4)
    # Both searches start at the same data-based settings, so they reach the same local maximum.
    default = GaussianProcess.fit(points, values)
    assert analytic.log_marginal_likelihood() == pytest.approx(
        default.log_marginal_likelihood(), rel=1e-6
    )


def test_direct_acquisition_constraints_evaluate_only_the_requested_group() -> None:
    """Each acquisition constraint request runs only the callback of its own residual group."""

    def inequality(points: FloatArray) -> FloatArray:
        """Return the half-plane residual ``x0 + x1 - 1`` of each row, shape (n_rows, 1)."""
        return (points[:, 0] + points[:, 1] - 1.0).reshape(-1, 1)

    def equality(points: FloatArray) -> FloatArray:
        """Return the line residual ``x0 - 0.5 * x1`` of each row, shape (n_rows, 1)."""
        return (points[:, 0] - 0.5 * points[:, 1]).reshape(-1, 1)

    results = [
        bayesian_optimization(
            OptimizationProblem.from_bounds(
                lambda points: np.sum((points - 0.7) ** 2, axis=1),
                np.zeros((0, 2)),
                [-1.0, -1.0],
                [1.0, 1.0],
                constraints=constraints,
            ),
            options=BayesianOptions(
                initial_evaluations=4, max_iterations=2, trial_batch_size=5, rng=0
            ),
        )
        for constraints in (
            NonlinearConstraints(inequality=inequality, equality=equality),
            NonlinearConstraints(combined=lambda points: (inequality(points), equality(points))),
        )
    ]
    # Equal residuals make both seeded runs follow the same SLSQP path and group requests.
    separate, combined = results
    assert_allclose(separate.point, combined.point, rtol=0.0, atol=0.0)
    # Each evaluated design runs both separate callbacks (two rows) but the combined one once.
    acquisition_rows = [
        result.counts.constraints - callbacks * result.counts.objective
        for result, callbacks in ((separate, 2), (combined, 1))
    ]
    assert acquisition_rows[0] == acquisition_rows[1] > 0


def test_modeled_feasibility_seeks_feasibility_then_weights_the_acquisition() -> None:
    """Modeled feasibility first maximizes the probability of feasibility (PF), then EI times PF."""
    constraint_rows: list[int] = []
    result = modeled_feasibility_run(constraint_rows)
    # Both initial designs violate 0.04 - (x - 0.5)**2 <= 0 with the residual 0.0375. The
    # nearest-neighbor model gives PF = Phi(-0.0375 / d) for the starts 0.1, 0.3, and 0.95.
    # Iteration 1 evaluates the feasible 0.95; iteration 2 scores EI times PF and evaluates 0.2.
    # Reference vector: G346-feasibility-weighted-loop.json.
    first, second = result.history
    assert first.acquisition_kind == "feasibility"
    assert first.predicted_feasibility is not None
    np.testing.assert_array_equal(first.predicted_improvement, first.predicted_feasibility)
    assert_allclose(first.predicted_feasibility, [0.45733782, 0.40129367, 0.46265388], rtol=1e-7)
    np.testing.assert_array_equal(first.evaluated_points, [[0.95]])
    assert second.acquisition_kind == "feasibility_weighted"
    assert second.exploration == 0.1
    assert second.predicted_feasibility is not None
    assert second.previous_best_value is not None
    improvement = expected_improvement(
        second.candidate_points,
        cast(bayesian_module.SurrogateModel, second.previous_surrogate),
        second.previous_best_value,
        second.exploration,
    )
    assert_allclose(
        second.predicted_improvement, improvement * second.predicted_feasibility, rtol=1e-12
    )
    assert_allclose(second.predicted_improvement, [0.06940853, 0.04922587, 0.00789763], rtol=1e-6)
    np.testing.assert_array_equal(second.evaluated_points, [[0.2]])
    assert result.objective_value == pytest.approx(0.09)
    # The search queries no constraint: two initial rows plus one row per evaluated design.
    assert sum(constraint_rows) == 2 + 2
    # Five fits: the initial objective, one constraint fit per iteration, one refit per batch.
    assert (result.model_fits, result.acquisition_rows) == (5, 6)
    for record in (first, second):
        assert record.previous_feasibility_model is not None
        np.testing.assert_array_equal(
            record.previous_feasibility_model.probability(record.candidate_points),
            record.predicted_feasibility,
        )


def test_model_fit_and_acquisition_row_budgets_stop_with_their_statuses() -> None:
    """The fit and row budgets stop the run with their own statuses and keep truthful records."""
    fits: list[int] = []

    def trainer(
        points: FloatArray,
        values: FloatArray,
        options: BayesianOptions,
        context: BayesianFitContext,
    ) -> object:
        """Record one fit and return the nearest-neighbor model."""
        fits.append(points.shape[0])
        return NearestNeighborModel(points, values)

    common = {
        "sampling_function": two_trial_batches(),
        "acquisition_optimizer": keep_start,
        "model_trainer": trainer,
    }
    fit_limited = bayesian_optimization(
        forbidden_interval_problem(constrained=False),
        options=fixture_options(max_model_fits=2, max_iterations=3),
        **common,  # type: ignore[arg-type]
    )
    # Two fits: the initial fit and the refit after batch 1. Iteration 2 runs with the current
    # model, but its refit is denied, so it keeps no new model.
    assert fit_limited.status == "max_model_fits"
    assert fit_limited.n_iterations == 2
    assert fit_limited.history[1].surrogate is None
    assert fit_limited.surrogate is None
    assert fit_limited.model_fits == len(fits) == 2
    assert not fit_limited.useful_completion
    common["sampling_function"] = two_trial_batches()
    row_limited = bayesian_optimization(
        forbidden_interval_problem(constrained=False),
        options=fixture_options(max_acquisition_rows=4, max_iterations=3),
        **common,  # type: ignore[arg-type]
    )
    # Each candidate costs one scoring row. Iteration 1 uses three rows. Iteration 2 scores one
    # candidate, its second request is denied, and it keeps no record.
    assert row_limited.status == "max_acquisition_rows"
    assert row_limited.n_iterations == 1
    assert len(row_limited.history) == 1
    assert row_limited.acquisition_rows == 4
    assert not row_limited.useful_completion


def test_warm_started_fit_starts_at_the_previous_fitted_values() -> None:
    """A warm-started refit starts its likelihood search at the previous fitted values."""
    runs = {
        warm: bayesian_optimization(
            forbidden_interval_problem(constrained=False),
            options=fixture_options(max_iterations=1, warm_start_hyperparameters=warm),
            sampling_function=two_trial_batches(),
            acquisition_optimizer=keep_start,
        )
        for warm in (True, False)
    }
    for warm, result in runs.items():
        initial = cast(GaussianProcess, result.initial_surrogate)
        final = cast(GaussianProcess, result.surrogate)
        start = (
            {
                "length_scale": initial.length_scale,
                "signal_variance": initial.signal_variance,
                "noise": initial.noise,
            }
            if warm
            else {}
        )
        # The refit must equal a direct fit that starts at the initial model's settings (warm) or at
        # the default start.
        expected = GaussianProcess.fit(
            result.evaluated_points, result.evaluated_objectives, **start
        )
        assert final.length_scale == expected.length_scale
        assert final.signal_variance == expected.signal_variance
        assert final.noise == expected.noise


def test_trainer_that_calls_the_public_fit_reproduces_the_builtin_warm_start() -> None:
    """A trainer calling ``fit_bayesian_model`` with its previous model equals the built-in fit."""
    runs = [
        bayesian_optimization(
            forbidden_interval_problem(),
            options=fixture_options(modeled_feasibility=True, warm_start_hyperparameters=True),
            sampling_function=two_trial_batches(),
            acquisition_optimizer=keep_start,
            model_trainer=trainer,
        )
        for trainer in (
            None,
            lambda points, values, options, context: fit_bayesian_model(
                points, values, options, previous=context.previous
            ),
        )
    ]
    # The built-in fit calls ``fit_bayesian_model`` with the previous model of the same response,
    # which the trainer receives in ``context.previous``.
    built_in, trained = runs
    np.testing.assert_array_equal(built_in.evaluated_points, trained.evaluated_points)
    assert built_in.model_fits == trained.model_fits == 5
    assert built_in.history == trained.history
    for built_in_record, trained_record in zip(built_in.history, trained.history, strict=True):
        assert built_in_record.previous_feasibility_model is not None
        assert trained_record.previous_feasibility_model is not None
        pairs = [
            (built_in_record.surrogate, trained_record.surrogate),
            *zip(
                built_in_record.previous_feasibility_model.inequality_models,
                trained_record.previous_feasibility_model.inequality_models,
                strict=True,
            ),
        ]
        for built_in_model, trained_model in pairs:
            first = cast(GaussianProcess, built_in_model)
            second = cast(GaussianProcess, trained_model)
            assert first.length_scale == second.length_scale
            assert first.signal_variance == second.signal_variance
            assert first.noise == second.noise


@pytest.mark.parametrize("warm", [True, False])
def test_trainer_receives_the_response_and_its_previous_model(warm: bool) -> None:
    """Each trainer call names its response and, with warm starts, gets its previous model."""
    calls: list[tuple[BayesianResponse, bayesian_module.SurrogateModel | None, object]] = []

    def trainer(
        points: FloatArray,
        values: FloatArray,
        options: BayesianOptions,
        context: BayesianFitContext,
    ) -> NearestNeighborModel:
        """Record the call context and return a new nearest-neighbor model."""
        model = NearestNeighborModel(points, values)
        calls.append((context.response, context.previous, model))
        return model

    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.5) ** 2,
        initial_design=[[0.45], [0.55]],
        lower=[0.0],
        upper=[1.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: 0.04 - (points[:, :1] - 0.5) ** 2,
            equality=lambda points: points[:, :1] - 0.2,
        ),
    )
    bayesian_optimization(
        problem,
        options=fixture_options(use_surrogate_constraints=True, warm_start_hyperparameters=warm),
        sampling_function=two_trial_batches(),
        acquisition_optimizer=keep_start,
        model_trainer=trainer,
    )
    objective = BayesianResponse("objective")
    inequality = BayesianResponse("inequality", 0)
    equality = BayesianResponse("equality", 0)
    # The run fits the objective, then per iteration the inequality and equality columns, and
    # refits the objective after each batch.
    assert [response for response, _, _ in calls] == [
        objective,
        inequality,
        equality,
        objective,
        inequality,
        equality,
        objective,
    ]
    # With warm starts, each later fit gets the model of the previous fit of the same response.
    last_model: dict[BayesianResponse, object] = {}
    for response, previous, model in calls:
        assert previous is (last_model.get(response) if warm else None)
        last_model[response] = model


def test_bayesian_feasibility_options_reject_unused_or_conflicting_inputs() -> None:
    """Conflicting or unused modeled-feasibility inputs raise before any model callback."""
    for changes, message in (
        ({"warm_start_hyperparameters": True, "fit_hyperparameters": False}, "requires fit"),
        ({"modeled_feasibility": True, "use_surrogate_constraints": True}, "exclusive"),
        ({"modeled_feasibility": True, "acquisition_gradient": "analytic"}, "does not support"),
        ({"max_model_fits": 0}, "max_model_fits"),
        ({"max_acquisition_rows": 0}, "max_acquisition_rows"),
    ):
        with pytest.raises(ValueError, match=message):
            BayesianOptions(**changes)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="modeled_feasibility must be a boolean"):
        BayesianOptions(modeled_feasibility=1)  # type: ignore[arg-type]

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        """Fail when a callback runs before an input error."""
        raise AssertionError("no callback may run")

    guarded = OptimizationProblem.from_bounds(
        objective=forbidden, initial_design=[[0.5]], lower=[0.0], upper=[1.0]
    )
    with pytest.raises(ValueError, match="requires inequality constraints"):
        bayesian_optimization(guarded, options=BayesianOptions(modeled_feasibility=True))
    with_equality = OptimizationProblem.from_bounds(
        objective=forbidden,
        initial_design=[[0.5]],
        lower=[0.0],
        upper=[1.0],
        constraints=NonlinearConstraints(inequality=forbidden, equality=forbidden),
    )
    with pytest.raises(ValueError, match="inequality constraints only"):
        bayesian_optimization(with_equality, options=BayesianOptions(modeled_feasibility=True))
    # A combined callback reveals its equality column only after the initial evaluation, so it
    # raises then, before the first model fit.
    combined = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0],
        initial_design=[[0.25], [0.75]],
        lower=[0.0],
        upper=[1.0],
        constraints=NonlinearConstraints(
            combined=lambda points: (points[:, :1] - 0.5, points[:, :1] - 0.25)
        ),
    )
    with pytest.raises(ValueError, match="inequality constraints only"):
        bayesian_optimization(
            combined,
            options=BayesianOptions(modeled_feasibility=True, initial_evaluations=2),
            model_trainer=forbidden,
        )
