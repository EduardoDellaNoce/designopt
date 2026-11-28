# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Gaussian process models, acquisition functions, and Bayesian optimization results.

A Gaussian process (GP) gives a predictive mean and standard deviation for each query design.
Literal two-point posteriors and Gaussian integrals give analytic prediction and acquisition values.
The selected result keeps one complete observation: objective and residuals from the same row.
Success requires a feasible threshold certificate. Budget completion alone is not convergence.

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Return successive noisy measurements for each actual evaluated row.

    Parameters
    ----------
    values : list[float]
        Finite measurement sequence returned once per actual evaluated row.
    later_value : float
        Measurement returned after the finite supplied observation stream is exhausted.

    Returns
    -------
    Callable[[FloatArray], FloatArray]
        Stateful callback returning successive measurements, then the configured fallback
        value.

    Notes
    -----
    The callback keeps a local cursor and repeats ``later_value`` after the supplied
    observations. Coordinate equality does not imply observation equality for this stream.
    """
    offset = 0

    def evaluate(points: FloatArray) -> FloatArray:
        """Return the next supplied measurement for every requested design row.

        Parameters
        ----------
        points : FloatArray
            Design matrix whose row count selects the number of observations. Coordinate
            values and width do not affect the stream.

        Returns
        -------
        FloatArray
            Length-n_samples vector of successive measurements. Use later_value after
            exhausting the captured values list.

        Notes
        -----
        Advance the captured cursor by the number of actual requested rows. Repeated coordinates
        intentionally need not share a value.
        """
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

    Regression: Acquisition formulas must preserve Gaussian and zero-uncertainty limits, including
    tiny positive deviations.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Prediction means and variances determine these next-evaluation scores. Positive variance
    represents uncertainty. Zero variance represents a fixed predicted value.
    """

    points = np.array([[-1.0], [0.0], [1.0]])
    values = points[:, 0] ** 2
    model = GaussianProcess(points, values, length_scale=0.5, noise=1e-10)
    prediction = model.predict(points)
    assert_allclose(prediction.mean, values, atol=1e-7)

    class ControlledPrediction:
        """Use supplied query coordinates as controlled acquisition prediction moments."""

        def predict(
            self, points: FloatArray, *, uncertainty_kind: str = "response"
        ) -> GaussianProcessPrediction:
            """Use each query row as a supplied mean and standard deviation.

            Parameters
            ----------
            points : FloatArray
                Real two-column query matrix containing a mean and nonnegative standard
                deviation in each row.
            uncertainty_kind : str, optional
                Requested predictive quantity; ignored by this controlled callback.

            Returns
            -------
            GaussianProcessPrediction
                One predictive mean and standard deviation per query row, using the stated
                controlled moments and the default response uncertainty label.

            Notes
            -----
            Query rows contain mean and nonnegative deviation, including zero deviation. The
            uncertainty-kind argument is accepted but intentionally does not alter these controlled
            moments.
            """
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
    """Return Phi(z) from ``math.erfc``, which keeps subnormal far-tail values.

    The installed SciPy ``ndtr`` returns zero below about ``z = -37.7``. This helper keeps the
    subnormal values there, so the far-tail tests can reach the cancellation of the two
    expected-improvement terms that another cumulative probability can produce.

    Parameters
    ----------
    z : FloatArray
        Real standardized values.

    Returns
    -------
    FloatArray
        Probabilities in ``[0, 1]`` with the shape of ``z``.
    """
    values = np.asarray(z, dtype=np.float64)
    flat = [0.5 * math.erfc(-float(value) / math.sqrt(2.0)) for value in values.ravel()]
    return np.asarray(flat, dtype=np.float64).reshape(values.shape)


def test_expected_improvement_is_never_negative_in_the_far_lower_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expected improvement (EI) stays nonnegative where its two Gaussian terms cancel.

    Regression: for a standardized improvement ``z`` below about -37, the terms
    ``I * Phi(z)`` and ``s * phi(z)`` are subnormal and almost cancel. A negative rounded sum
    (``-1.24e-322`` at ``z = -38.4`` with a subnormal cumulative probability) made
    ``bayesian_optimization`` stop with an evaluation error and the Bayesian frame views reject
    their grid.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces the cumulative probability of the module for this test only.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The rows hold the predicted mean ``-z * s`` and the deviation ``s`` for ``current_best = 0``,
    so each row has the improvement ``z * s``. SciPy ``ndtr`` returns zero below about
    ``z = -37.7``, so with SciPy the sum stays nonnegative also without the clamp. The test
    therefore injects a cumulative probability that keeps subnormal tail values
    (:func:`_subnormal_normal_cdf`); with it the unclamped sum is ``-1.24e-322`` at
    ``z = -38.4``, and the clamped score is exactly zero. The sweep covers the cancellation range
    of ``z`` from -37 to -38.7 for three deviations ``s``.
    """
    monkeypatch.setattr(bayesian_module, "_standard_normal_cdf", _subnormal_normal_cdf)

    class StoredPrediction:
        """Return the query columns as the predicted mean and standard deviation."""

        def predict(
            self, points: FloatArray, *, uncertainty_kind: str = "response"
        ) -> GaussianProcessPrediction:
            """Return column 0 as the mean and column 1 as the standard deviation.

            Parameters
            ----------
            points : FloatArray
                Real two-column query matrix: a mean and a positive standard deviation per row.
            uncertainty_kind : str, optional
                Requested predictive quantity; ignored by this stored prediction.

            Returns
            -------
            GaussianProcessPrediction
                One mean and one standard deviation per query row.
            """
            return GaussianProcessPrediction(points[:, 0], points[:, 1])

    cancelling = expected_improvement(np.array([[38.4, 1.0]]), StoredPrediction(), current_best=0.0)
    assert cancelling[0] == 0.0
    z = np.linspace(-37.0, -38.7, 171)
    for deviation in (1e-3, 1.0, 1e3):
        queries = np.column_stack([-z * deviation, np.full(z.shape, deviation)])
        scores = expected_improvement(queries, StoredPrediction(), current_best=0.0)
        assert np.all(scores >= 0.0), scores[scores < 0.0]


def test_analytic_expected_improvement_gradient_is_zero_where_the_clamp_acts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The analytic EI gradient is zero where the zero clamp sets the value.

    Regression: the clamp made the analytic value zero in the far lower tail, but the gradient
    kept the formula ``Phi(z) * dI/dx``, a nonzero slope (``6.9e-15`` for a mean gradient of
    ``1e308``) on a value that is zero near the design.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces the cumulative probability of the module for this test only.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The stored latent prediction gives the mean 38.4, the deviation 1, and the mean gradient
    ``1e308`` for ``current_best = 0``, so ``z = -38.4``. With the subnormal-preserving
    cumulative probability of :func:`_subnormal_normal_cdf`, the raw sum is negative there and
    at the neighboring means, so the clamped value and its gradient are both zero.
    """
    from designoptpy.point.methods.bayesian_optimization import (
        _negative_acquisition_and_gradient,
    )

    monkeypatch.setattr(bayesian_module, "_standard_normal_cdf", _subnormal_normal_cdf)

    class StoredLatentPrediction:
        """Return one stored latent mean, deviation, and their gradients."""

        def _latent_prediction_and_gradient(
            self, point: FloatArray
        ) -> tuple[float, float, FloatArray, FloatArray]:
            """Return the mean 38.4, the deviation 1, and gradients ``[1e308]`` and ``[0]``.

            Parameters
            ----------
            point : FloatArray
                Design vector; ignored by this stored prediction.

            Returns
            -------
            tuple[float, float, FloatArray, FloatArray]
                Mean, deviation, mean gradient, and deviation gradient.
            """
            return 38.4, 1.0, np.array([1e308]), np.array([0.0])

    value, gradient = _negative_acquisition_and_gradient(
        np.array([0.0]),
        acquisition=expected_improvement,
        model=cast(GaussianProcess, StoredLatentPrediction()),
        current_best=0.0,
        exploration=0.0,
    )
    assert value == 0.0
    assert np.array_equal(gradient, [0.0])


def test_gp_response_default_and_acquisition_latent_quantity() -> None:
    """Public noisy-response variance and latent expected improvement (EI) use distinct
    declared quantities.

    Regression: Acquisitions must use latent uncertainty while public predictions retain observation
    noise.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_gaussian_process_predictions_do_not_depend_on_coordinate_or_response_units(
    scale: float,
) -> None:
    """Standardized data give the same literal two-point posterior in every unit system.

    Regression: Standardization must preserve physical predictions and the likelihood's response-
    unit correction.

    Parameters
    ----------
    scale : float
        Positive common multiplier of the training coordinates and response values.
        Cases: ``1e-06``, ``1.0``, ``1000000.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The two designs standardize to -1/sqrt(2) and 1/sqrt(2), a distance sqrt(2), so the unit
    length scale gives the correlation exp(-1). The responses standardize to -/+1/sqrt(2),
    and by symmetry the generalized least-squares (GLS) constant is their mean. Rescaling
    the responses by ``scale`` rescales the mean offset and the deviation by ``scale`` and
    shifts the log likelihood by ``-2 * log(scale)``.
    """
    points = scale * np.array([[0.0], [1.0]])
    values = scale * np.array([0.0, 1.0])
    model = GaussianProcess(points, values, length_scale=1.0, noise=0.1)
    prediction = model.predict(points)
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
    assert model.log_marginal_likelihood() == pytest.approx(
        standardized_likelihood - 2.0 * np.log(scale / np.sqrt(2.0)), abs=1e-9
    )


def test_gaussian_process_keeps_a_near_constant_coordinate_in_design_units() -> None:
    """A coordinate whose deviation is below sqrt(eps) stays unscaled.

    Regression: Near-constant coordinates must follow the declared design-unit standardization
    threshold.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The designs 0 and 2e-9 have the sample standard deviation 1.41e-9, below ``sqrt(eps)``
    (about 1.49e-8). The standardization rule keeps such a coordinate in design units: input
    scale 1. The unit length scale then sees designs 2e-9 apart, so
    every correlation rounds to one, and the midpoint latent variance is ``1 - 2 / (2 +
    noise)``. With ``std_y = 1 / sqrt(2)``, the response deviation is ``std_y * sqrt(noise +
    1 - 2 / (2 + noise)) = 0.0865307``. Dividing the coordinate by its own deviation would
    stretch it to unit spread and give 0.254575 instead.
    """
    model = GaussianProcess.fit(
        np.array([[0.0], [2e-9]]),
        np.array([0.0, 1.0]),
        length_scale=1.0,
        signal_variance=1.0,
        noise=0.01,
        optimize_hyperparameters=False,
    )
    prediction = model.predict([[1e-9]])
    np.testing.assert_allclose(prediction.standard_deviation, [0.08653070084689402], rtol=1e-12)


def test_gaussian_process_constant_mean_is_the_generalized_least_squares_coefficient() -> None:
    """With a fixed covariance, the constant mean is the GLS coefficient of the raw responses.

    Regression: The Gaussian-process constant mean must use covariance weighting rather than the
    sample mean.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The GLS coefficient ``(1' K^-1 y) / (1' K^-1 1)`` does not change when the covariance is
    scaled, so response standardization adds no hidden intercept. Far from every design the
    correlation is zero, and the prediction equals that coefficient, not the sample mean.
    """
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
    """Data whose mean or standard deviation overflows raise an owned range error.

    Regression: Overflowing standardization statistics must raise actionable range errors.

    Parameters
    ----------
    points : list[list[float]]
        One-coordinate training rows, with extreme finite values in the input-range case.
    values : list[float]
        One response per training row, with extreme finite values in the response-range case.
    message : str
        Expected diagnostic expression naming the overflowing training-data array. Cases:
        ``'training_values.*numerical range'``, ``'training_points.*numerical range'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Standardization uses plain mean and standard-deviation formulas; data outside ordinary
    engineering magnitudes receive an actionable error instead of rescue arithmetic.
    """
    with pytest.raises(ValueError, match=message):
        GaussianProcess(np.array(points), np.array(values))


def test_gp_rejects_nonfinite_configuration_and_bad_queries() -> None:
    """Invalid public Gaussian process (GP) inputs fail before numerical factorization.

    Regression: Invalid kernel controls and query widths must fail before corrupting predictions.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A positive finite length scale defines the covariance; prediction rows must match the
    fitted design width.
    """
    with pytest.raises(ValueError, match="length_scale"):
        GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]), length_scale=np.nan)
    model = GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="points"):
        model.predict([[0.0, 1.0]])
    prediction = model.predict([[0.0], [1.0]])
    np.testing.assert_allclose(prediction.mean, [0.0, 1.0], atol=1e-6)


def test_gaussian_process_hyperparameter_fit_improves_likelihood() -> None:
    """Log-space fitting keeps parameters positive and improves a poor fixed model.

    Regression: Hyperparameter fitting must retain positive parameters and improve the starting
    likelihood.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Logarithmic parameter coordinates enforce positivity during likelihood optimization. The
    fitted noise standard deviation respects the default lower bound max(1e-3, 0.01 *
    std(y)).
    """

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
    assert fitted.noise_standard_deviation >= 0.01 * np.std(values, ddof=1) * (1.0 - 1e-9)
    assert fitted.log_marginal_likelihood() > fixed.log_marginal_likelihood()


def test_gaussian_process_noise_lower_bound_applies_in_response_units() -> None:
    """The default noise floor is the absolute 1e-3 for a small-unit response.

    Regression: Noise floors must apply in response units rather than standardized units.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A response that varies by about 1e-6 has ``0.01 * std(y)`` far below 1e-3. The fitted
    noise standard deviation therefore stays at least 1e-3 in response units. A smaller
    explicit bound lets the noise follow the response scale. The data-based noise start
    ``max(1e-3, std(y) / sqrt(2))`` also has the absolute part 1e-3, so the free fit starts
    from explicit near-interpolating settings instead.
    """
    points = np.linspace(-2.0, 2.0, 15).reshape(-1, 1)
    values = 1e-6 * np.sin(2.5 * points[:, 0])
    floored = GaussianProcess.fit(points, values)
    assert floored.noise_standard_deviation >= 1e-3 * (1.0 - 1e-9)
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
    """Without fitting, the default settings are the documented data-based start values.

    Regression: Fixed Gaussian-process defaults must preserve the declared data-based starting
    scales.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The twelve designs have coordinates of very different spreads, so standardization
    rescales both. Each standardized column then has the sample standard deviation 1, so the
    start length scale ``max(1e-3, mean(std(u_j)))`` is 1. The signal and noise standard
    deviations both start at ``std(y) / sqrt(2)``. In standardized units, divided by
    ``std(y)`` and squared, the signal and noise variances are therefore both 0.5.
    """
    rng = default_rng(0)
    points = rng.random((12, 2)) * np.array([10.0, 0.1])
    values = 50.0 * np.sin(points[:, 0]) + 3.0
    model = GaussianProcess.fit(points, values, optimize_hyperparameters=False)
    deviation = np.std(values, ddof=1) / np.sqrt(2.0)
    assert model.length_scale == pytest.approx(1.0, rel=1e-12)
    assert model.signal_variance == pytest.approx(0.5, rel=1e-12)
    assert model.noise == pytest.approx(0.5, rel=1e-12)
    assert model.signal_standard_deviation == pytest.approx(deviation, rel=1e-12)
    assert model.noise_standard_deviation == pytest.approx(deviation, rel=1e-12)


def test_gaussian_process_constant_response_uses_the_signal_floor() -> None:
    """A constant response lowers the signal deviation to the kernel floor 1e-6.

    Regression: Constant-response fitting must use a signal-deviation floor rather than a larger
    variance floor.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Three equal responses leave zero residuals, so the likelihood rises as the signal and
    noise variances fall. The fit bounds the signal standard deviation below by 1e-6 in
    response units, and the noise standard deviation stops at its floor 1e-3. The far response
    deviation is then ``sqrt(1e-12 + 1e-6) = 0.00100000``. With zero residuals and the
    covariance about ``1e-6 * I`` for three rows, the log likelihood is about
    ``-1.5 * log(1e-6) - 1.5 * log(2 * pi) = 17.9664``. A hard signal-variance floor of 1e-6
    would give 0.00141421 and 17.2733 instead.
    """
    fitted = GaussianProcess.fit(np.array([[0.0], [1.0], [2.0]]), np.full(3, 5.0))
    assert 1e-6 * (1.0 - 1e-9) <= fitted.signal_standard_deviation < 1e-5
    far = fitted.predict([[1e3]])
    assert far.standard_deviation[0] == pytest.approx(1e-3, rel=1e-3)
    assert fitted.log_marginal_likelihood() == pytest.approx(17.9664, abs=2e-3)


def test_bayesian_optimizer_expands_training_data_and_returns_surrogate() -> None:
    """Record Bayesian acquisition trials and refit the final Gaussian process (GP).

    Regression: Bayesian iterations must append measured rows and return a surrogate fitted to the
    completed data.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Three initial observations plus two one-row acquisitions give five training rows with
    their literal quadratic objectives.
    """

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
    assert result.training_sample_count == 5
    # The fitted noise is at least 1 percent of the response spread, so the posterior mean
    # follows the observations closely but does not interpolate them exactly.
    assert_allclose(
        result.surrogate.predict(result.evaluated_points).mean,
        result.evaluated_objectives,
        atol=0.05 * np.ptp(result.evaluated_objectives),
    )


def test_bayesian_optimizer_can_fit_surrogate_hyperparameters() -> None:
    """Bayesian options produce a fitted final objective surrogate with improved likelihood.

    Regression: Bayesian fit options must improve the final surrogate over the configured poor
    fixed model.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The final fitted likelihood must exceed the poor fixed model while its noise remains
    above the response-unit floor.
    """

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
    """Return a seeded two-iteration Bayesian result for a scalar shifted-square objective.

    No explicit inputs.

    Returns
    -------
    BayesianOptimizationResult
        Seeded scalar result with measured rows, two acquisition records, and their fitted
        objective surrogates.

    Notes
    -----
    The objective (x - 0.25)**2 is evaluated on [-1, 1] from initial design zero.

    Four initial observations and two acquisition iterations fit a scalar shifted-square
    model using a local seeded generator.
    """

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
    """Every iteration and the initial design keep a usable surrogate.

    Regression: Retained iteration surrogates must describe their own cumulative observation
    prefixes.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each refit uses observations available through that record, rather than data from a
    later acquisition.
    """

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
    """Controlled callbacks retain phases, exploration values and infeasible outcomes.

    Regression: Bayesian extension callbacks must retain phase payloads and updated exploration
    values.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The update halves exploration from 0.2 to 0.1; budget completion remains MAX_ITERATIONS
    despite infeasible observations.
    """

    phases: list[str] = []
    updates: list[tuple[float, float, int]] = []

    def sampler(
        _bounds: Bounds,
        count: int,
        _generator: Generator,
        phase: str,
    ) -> FloatArray:
        """Record the Bayesian sampling phase and return a fixed scalar grid.

        Parameters
        ----------
        _bounds : Bounds
            Required design bounds callback argument; unused by this controlled callback.
        count : int
            Requested number of sample or velocity rows to return.
        _generator : Generator
            Required random number generator argument; this deterministic callback does not draw
            from it.
        phase : str
            Sampling phase label, initial or trial, retained in the local call log.

        Returns
        -------
        FloatArray
            Numerical result ``np.linspace(-0.5, 0.5, count).reshape(-1, 1)``.

        Notes
        -----
        The count controls a grid from -0.5 to 0.5; the generator and supplied bounds are
        unused.
        """
        phases.append(phase)
        return np.linspace(-0.5, 0.5, count).reshape(-1, 1)

    def acquisition_optimizer(
        _objective: Callable[[FloatArray], float],
        start: FloatArray,
        _bounds: Bounds,
        _constraints: Sequence[dict[str, object]],
    ) -> FloatArray:
        """Return the supplied acquisition start unchanged.

        Parameters
        ----------
        _objective : Callable[[FloatArray], float]
            Required scalar acquisition callback; the controlled optimizer does not evaluate it.
        start : FloatArray
            Finite acquisition starting vector returned unchanged.
        _bounds : Bounds
            Required design bounds callback argument; unused by this controlled callback.
        _constraints : Sequence[dict[str, object]]
            Sequence of acquisition constraint dictionaries required by the callback
            interface; unused by this fixture.

        Returns
        -------
        FloatArray
            Numerical result ``start``.

        Notes
        -----
        This controlled optimizer performs no merit or constraint queries and exposes repeat-
        handling behavior.
        """
        return start

    def exploration_update(initial: float, current: float, iteration: int) -> float:
        """Record exploration-update arguments and halve the current exploration value.

        Parameters
        ----------
        initial : float
            Initial exploration coefficient supplied by the Bayesian method.
        current : float
            Current finite exploration coefficient to halve.
        iteration : int
            One-based completed Bayesian iteration number supplied to the exploration update.

        Returns
        -------
        float
            Half the current exploration coefficient, with the arguments also appended to the
            local log.

        Notes
        -----
        The deterministic update makes successive record values 0.2 and 0.1 observable.
        """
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
    """A zero outer iteration budget retains no completed generation records.

    Regression: A zero Bayesian iteration cap must not invent completed acquisition records.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Initial observations can exist without an outer acquisition iteration.
    """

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
    """Repeated acquisition optima do not spend extra default training work.

    Regression: Known acquisition designs must not consume repeated objective work unless explicitly
    enabled.

    Parameters
    ----------
    repeat : bool
        Allow repeated evaluation of known acquisition designs when true. Cases: ``False``,
        ``True``.
    expected_rows : int
        Expected total number of actually evaluated objective rows for the repeat policy.
        Cases: ``1``, ``3``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Without repeats, the first acquisition returns only the known design 0.5. That iteration
    did real acquisition work. It therefore counts in ``n_iterations`` and keeps a record
    with its two candidates and no evaluated point.
    """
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
        assert result.n_iterations == 1
        assert len(result.history) == 1
        record = result.history[0]
        assert record.evaluated_points.shape == (0, 1)
        assert_allclose(record.candidate_points, [[0.5], [0.5]], atol=0.0)
        assert record.predicted_improvement.shape == (2,)


def test_bayesian_budget_completion_is_feasible_with_or_without_harmless_constraints() -> None:
    """A feasible zero-generation result can be useful while its iteration budget prevents
    convergence.

    Regression: Feasible Bayesian budget completion must not be reported as convergence.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A zero iteration cap permits initial observation and qualification, but supplies no
    convergence criterion or objective threshold certificate.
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
    """No-history mode preserves evaluated rows, completed cycles and stop decisions.

    Regression: Disabling Bayesian history must not lose actual work counts or current callback
    records.

    Parameters
    ----------
    stop_early : bool
        Request termination from the first iteration callback when true. Cases: ``False``,
        ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Callback delivery and completed iteration counts follow executed work, independently of
    retained history length.
    """
    objective_rows = 0
    constraint_rows = 0
    observed_iterations: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Count real objective rows and return a known quadratic value.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``points[:, 0] ** 2``.

        Notes
        -----
        The scalar domain is [0, 1]. Squaring gives objective 0.16 at the controlled acquisition
        point 0.4 while the local counter records every row.
        """
        nonlocal objective_rows
        objective_rows += len(points)
        return points[:, 0] ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count directly evaluated rows on a harmless inequality.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``-np.ones(len(points))``.

        Notes
        -----
        Residual -1 satisfies every submitted scalar row. Each actual inequality callback
        contributes its sample count to the local constraint total.
        """
        nonlocal constraint_rows
        constraint_rows += len(points)
        return -np.ones(len(points))

    def equality(points: FloatArray) -> FloatArray:
        """Count the separate equality callback on an identically feasible residual.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``np.zeros(len(points))``.

        Notes
        -----
        Residual zero satisfies every submitted scalar row. This separate callback contributes
        its own row count to the same constraint-work total.
        """
        nonlocal constraint_rows
        constraint_rows += len(points)
        return np.zeros(len(points))

    def callback(record: IterationRecord) -> bool:
        """Observe each public current record even when no record is retained.

        Parameters
        ----------
        record : IterationRecord
            Current completed iteration record delivered to the stop callback.

        Returns
        -------
        bool
            The captured stop_early policy after recording the current iteration.

        Notes
        -----
        The controlled incumbent is x = 0.4 with value 0.16. The captured stop_early flag
        controls termination independently of saved history.
        """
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
    """A stop request keeps STOPPED, also when the fresh final observation meets the threshold.

    Regression: A fresh threshold certificate must not overwrite an explicit callback stop.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The initial objective 0.36 at x=0.8 is above the threshold 0.1. The first acquisition
    evaluates x=0.4 with objective 0.04, and the callback stops the run there. The fresh
    final observation of x=0.4 also meets the threshold, but a stop request claims no
    success. The status stays STOPPED.
    """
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
    """Initial threshold attainment survives only the configured final feasibility check.

    Regression: Threshold attainment must not certify a design that fails final feasibility.

    Parameters
    ----------
    constraint_residual : float
        Constant inequality residual used for final threshold qualification. Cases:
        ``-1.0``, ``5e-07``.
    expected : bool
        Independent expected result supplied by the parametrized case. Cases: ``True``,
        ``False``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Without best-feasible selection, the solver-run status equals the returned-design
    status.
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

    Regression: Duplicate coordinates must not mix an objective with another observation's
    residuals.

    Parameters
    ----------
    reverse : bool
        Reverse the order of the two noisy objective and residual observations. Cases:
        ``False``, ``True``.
    threshold : float
        Objective threshold compared with the selected complete observation. Cases: ``3.0``,
        ``0.5``.
    successful : bool
        Whether the selected feasible objective satisfies this case's threshold. Cases:
        ``True``, ``False``.
    budgeted : bool
        Restrict total work to the initial objective and constraint observations when true.
        Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A later constraint-only measurement would reject the same coordinate. Final
    qualification must therefore use the selected row's original evidence.
    """
    objectives = [2.0, 1.0] if reverse else [1.0, 2.0]
    inequalities = [1.0, -1.0] if reverse else [-1.0, 1.0]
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
    """An infeasible later observation cannot replace an earlier feasible record.

    Regression: A noisy repeated design must not replace an earlier feasible observation with an
    infeasible one.

    Parameters
    ----------
    history_limit : int | None
        Retained-record cap for this case; None keeps all records and zero keeps none.
        Cases: ``None``, ``0``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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

    Regression: A later passing residual must not certify an earlier infeasible objective
    observation.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Feasibility belongs to the recorded objective and constraint observation. A constraint-
    only later measurement cannot certify its historical objective.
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

    Regression: Observation selection and final qualification must use the same tolerance policy.

    Parameters
    ----------
    override : float | None
        Optional global feasibility tolerance; None keeps the source's own tolerance. Cases:
        ``None``, ``1e-06``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Without an override, a residual of 5e-7 fails its source tolerance of 1e-10. With an
    explicit 1e-6 override, the same recorded observation is feasible.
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

    Regression: Duplicate-coordinate selection must preserve combined equality evidence.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Equal coordinates do not permit swapping equality residuals between observations.
    """
    residuals = _observation_stream([0.0, 1.0], 1.0)

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return no inequalities and one noisy equality for every observation.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Numerical result ``(np.empty((len(points), 0)), residuals(points))``.

        Notes
        -----
        The captured equality stream changes by observation rather than coordinate. The absent
        inequality group remains aligned with all requested rows.
        """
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
    """A run that needs no model does not fit one, so singular data cannot make it fail.

    Regression: Observation-only runs must not fit an unused surrogate.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Without acquisition iterations and without retained models, the solver skips the fit.
    The trainer here raises if the solver calls it. The result then keeps no model.
    """

    def failing_trainer(
        points: FloatArray,
        values: FloatArray,
        options: BayesianOptions,
        context: BayesianFitContext,
    ) -> NoReturn:
        """Fail the test when the solver fits a model that no step needs.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.
        values : FloatArray
            Numerical values consumed by the callback or supplied by the parametrized case.
        options : BayesianOptions
            Bayesian fitting options; this forbidden trainer raises without using them.
        context : BayesianFitContext
            Response and previous model of the fit; unused.

        Returns
        -------
        NoReturn
            Does not return. Raises AssertionError if this forbidden callback is invoked.

        Notes
        -----
        No acquisition or retained surrogate needs a fit. Raising exposes any unnecessary
        trainer call without depending on a particular singular-data failure.
        """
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
    """``max_training_samples`` passes only the newest rows to the model trainer.

    Regression: Training windows must use newest observations without restricting incumbent
    selection.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The trainer returns an object that is not a GaussianProcess but has ``predict``, the
    structural SurrogateModel contract. Incumbent selection still uses every observation.
    """
    received: list[FloatArray] = []

    class ConstantModel:
        """Predict a constant mean and a unit latent deviation."""

        def predict(
            self, points: FloatArray, *, uncertainty_kind: str = "response"
        ) -> GaussianProcessPrediction:
            """Return zero means and unit deviations aligned with the query rows.

            Parameters
            ----------
            points : FloatArray
                Finite design vector or sample-major matrix. Only the normalized row
                count affects this constant prediction.
            uncertainty_kind : str, optional
                Requested response or latent uncertainty label, copied to the prediction.

            Returns
            -------
            GaussianProcessPrediction
                One predictive mean and standard deviation per query row, using the stated
                controlled moments.

            Notes
            -----
            Both one-vector and sample-major queries normalize to rows. The returned uncertainty
            label follows the caller's requested response or latent quantity.
            """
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
        """Record the training rows and return the structural model.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.
        values : FloatArray
            Training objective values aligned with points; ignored by the constant model.
        options : BayesianOptions
            Bayesian fitting options supplied by the solver; ignored by this trainer.
        context : BayesianFitContext
            Response and previous model of the fit; ignored by this trainer.

        Returns
        -------
        ConstantModel
            Structural surrogate exposing constant-mean prediction for the training-window test.

        Notes
        -----
        Copy each training batch into the local log. The constant structural model isolates row-
        window selection from Gaussian-process fitting behavior.
        """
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
    """``reevaluate_final_candidate`` returns a fresh observation of the selected design.

    Regression: Fresh final observations must withdraw failed threshold or feasibility claims and
    respect evaluation budgets.

    Parameters
    ----------
    fresh_objective : float
        Objective returned by the fresh final observation. Cases: ``1.0``, ``2.0``.
    fresh_residual : float
        Inequality residual returned by the same fresh final observation. Cases: ``-1.0``,
        ``1.0``.
    budget : int | None
        Optional total row budget; two permits only the initial complete observation. Cases:
        ``None``, ``2``.
    expected_status : OptimizationStatus
        Qualification status expected after the final observation or denied budget request.
    expected_feasible : bool | None
        Expected feasibility; None marks unavailable final qualification. Cases: ``True``,
        ``False``, ``None``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The first observation (objective 1, feasible) reaches the threshold 1.5. The fresh noisy
    observation confirms success, withdraws it with FINAL_OBJECTIVE_THRESHOLD_FAILED
    (objective above the threshold), or withdraws it with FINAL_FEASIBILITY_FAILED (violated
    constraint). A budget that denies the fresh
    observation keeps the selected observation with unavailable feasibility.
    """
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
    if budget is None:
        assert result.final_reevaluated is True
        assert result.selected_observation_index == 1
        assert result.objective_value == pytest.approx(fresh_objective, abs=1e-12)
        assert result.counts.objective == 2
    else:
        assert result.final_reevaluated is False
        assert result.solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD
        assert result.selected_observation_index == 0
        assert result.counts.objective == 1


@pytest.mark.parametrize("acquisition", [expected_improvement, probability_of_improvement])
def test_analytic_acquisition_gradient_matches_central_differences(
    acquisition: Callable[..., FloatArray],
) -> None:
    """The analytic acquisition gradient agrees with central differences of the acquisition.

    Regression: The exact gradient must include the input standardization and the response
    scaling, so that ``acquisition_gradient='analytic'`` follows the true acquisition slope.

    Parameters
    ----------
    acquisition : Callable[..., FloatArray]
        Built-in expected improvement or probability of improvement.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The coordinates have the spreads 1, 10, and 0.1, and the responses have a spread far from
    one, so a missing chain-rule factor of either standardization changes the gradient by a
    large factor. Central differences with a step of ``1e-6`` of each coordinate spread have a
    relative error far below the tolerance ``1e-5`` on this smooth model. The value must equal
    the default scalar acquisition exactly, because both use the same prediction operations.
    """
    from designoptpy.point.methods.bayesian_optimization import (
        _negative_acquisition_and_gradient,
    )

    rng = default_rng(0)
    spread = np.array([1.0, 10.0, 0.1])
    points = rng.uniform(-1.0, 1.0, (12, 3)) * spread
    values = 50.0 * (np.sum((points / spread) ** 2, axis=1) + np.sin(points[:, 0]))
    model = GaussianProcess.fit(points, values)
    current_best = float(np.min(values))
    for point in rng.uniform(-1.0, 1.0, (8, 3)) * spread:
        value, gradient = _negative_acquisition_and_gradient(
            point, acquisition=acquisition, model=model, current_best=current_best, exploration=1.0
        )
        assert value == -float(acquisition(point, model, current_best, 1.0)[0])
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
    """The analytic acquisition gradient rejects paths whose gradient it cannot know.

    Regression: ``acquisition_gradient='analytic'`` must not silently use an exact gradient
    for a custom acquisition, a custom optimizer, or a model that is not a GaussianProcess.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The checks of the acquisition and the optimizer run before any evaluation. The model
    check runs when the first acquisition needs the model.
    """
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

    class ShiftedModel:
        """Wrap a GaussianProcess without being one."""

        def __init__(self, model: GaussianProcess) -> None:
            """Store the wrapped model.

            Parameters
            ----------
            model : GaussianProcess
                Fitted model whose predictions this wrapper returns.
            """
            self.model = model

        def predict(
            self, points: FloatArray, *, uncertainty_kind: str = "response"
        ) -> GaussianProcessPrediction:
            """Return the predictions of the wrapped model.

            Parameters
            ----------
            points : FloatArray
                Design vector or sample-major design rows.
            uncertainty_kind : str, optional
                ``"response"`` or ``"latent"``.

            Returns
            -------
            GaussianProcessPrediction
                Predictions of the wrapped model.
            """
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
    """The analytic likelihood gradient is exact and gives the same maximum-likelihood fit.

    Regression: ``likelihood_gradient='analytic'`` must follow the true slope of the profile
    likelihood, so that the fit reaches the maximum that the default search finds.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The profile likelihood is smooth in the logarithmic settings. Central differences with the
    step ``1e-6`` then agree with the exact gradient to about ``1e-8`` relative. Both searches
    start at the same data-based settings on the same data, so they reach the same local maximum
    within the optimizer tolerance.
    """
    from designoptpy.point.methods.bayesian_optimization import (
        _negative_profile_log_likelihood,
        _negative_profile_log_likelihood_and_gradient,
        _squared_distances,
    )

    rng = default_rng(1)
    points = rng.uniform(0.0, 1.0, (25, 3))
    values = np.sin(4.0 * points[:, 0]) + points[:, 1]
    standardized_points = (points - points.mean(axis=0)) / points.std(axis=0, ddof=1)
    standardized_values = (values - values.mean()) / values.std(ddof=1)
    squared_distances = _squared_distances(standardized_points)
    for log_parameters in ([0.0, 0.0, -3.0], [-0.5, 0.4, -6.0], [0.7, -0.3, -1.0]):
        theta = np.array(log_parameters)
        value, gradient = _negative_profile_log_likelihood_and_gradient(
            theta, squared_distances=squared_distances, standardized_values=standardized_values
        )
        reference = _negative_profile_log_likelihood(
            theta, standardized_points=standardized_points, standardized_values=standardized_values
        )
        assert value == pytest.approx(reference, rel=1e-12)
        central = np.array(
            [
                (
                    _negative_profile_log_likelihood(
                        theta + step,
                        standardized_points=standardized_points,
                        standardized_values=standardized_values,
                    )
                    - _negative_profile_log_likelihood(
                        theta - step,
                        standardized_points=standardized_points,
                        standardized_values=standardized_values,
                    )
                )
                / 2e-6
                for step in np.eye(3) * 1e-6
            ]
        )
        assert_allclose(gradient, central, rtol=1e-6, atol=1e-6)
    default = GaussianProcess.fit(points, values)
    analytic = GaussianProcess.fit(points, values, likelihood_gradient="analytic")
    assert analytic.log_marginal_likelihood() == pytest.approx(
        default.log_marginal_likelihood(), rel=1e-6
    )


def test_direct_acquisition_constraints_evaluate_only_the_requested_group() -> None:
    """Separate constraint callbacks cost the rows of one combined callback in the acquisition.

    Regression: each SciPy constraint dictionary of the direct acquisition search must run only
    the callback of its own residual group, so a separate inequality callback does not run
    again for an equality request at the same point.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Both problems have the same residuals, so the seeded runs follow the same SLSQP path and
    make the same group requests. A combined callback runs once per request and counts one
    row. Two separate callbacks also count one row per request when each request runs only its
    own group; evaluating both groups for each request would double the count. An evaluated
    design runs every callback once, so its rows are removed before the comparison.
    """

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
    separate, combined = results
    assert_allclose(separate.point, combined.point, rtol=0.0, atol=0.0)
    # Each evaluated design runs both separate callbacks (two rows) but the combined one once.
    acquisition_rows = [
        result.counts.constraints - callbacks * result.counts.objective
        for result, callbacks in ((separate, 2), (combined, 1))
    ]
    assert acquisition_rows[0] == acquisition_rows[1] > 0


def test_modeled_feasibility_seeks_feasibility_then_weights_the_acquisition() -> None:
    """Modeled feasibility seeks feasibility first, then weights expected improvement by PF.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both initial designs violate ``0.04 - (x - 0.5)^2 <= 0`` with the residual ``0.0375``. The
    nearest-neighbor model predicts that residual with the deviation of the distance, so the
    first iteration scores ``PF = Phi(-0.0375 / d)``: ``[0.45734, 0.40129, 0.46265]`` for the
    starts ``0.1``, ``0.3``, and ``0.95``. It evaluates ``0.95``, which is feasible with the
    objective ``0.2025``. The second iteration has a feasible incumbent, so it scores expected
    improvement times PF, about ``[0.069409, 0.049226, 0.0078976]``, and evaluates ``0.2`` with
    the objective ``0.09``. The acquisition search queries no constraint, so the constraint
    rows are the two initial rows and one row per evaluated design. The fit count is five (the
    initial objective fit, one constraint fit per iteration, one objective refit per batch), and
    the row count is six. The test fixture is the reference vector
    ``G346-feasibility-weighted-loop.json``.

    Regression: the probability is missing, multiplies an EI without a feasible incumbent, the
    search queries the constraints, or the record keeps another feasibility model than the
    search used.
    """
    constraint_rows: list[int] = []
    result = modeled_feasibility_run(constraint_rows)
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
    assert sum(constraint_rows) == 2 + 2
    assert (result.model_fits, result.acquisition_rows) == (5, 6)
    for record in (first, second):
        assert record.previous_feasibility_model is not None
        np.testing.assert_array_equal(
            record.previous_feasibility_model.probability(record.candidate_points),
            record.predicted_feasibility,
        )


def test_model_fit_and_acquisition_row_budgets_stop_with_their_statuses() -> None:
    """The fit and row budgets stop the run with their own statuses and keep truthful records.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Without constraints, each iteration needs at most the objective fit. With two fits, the
    initial fit and the refit after batch 1 use the budget; iteration 2 runs with the current
    model, and its refit is denied, so its record keeps no new model and the result keeps
    none. The fixture optimizer calls no acquisition, so each candidate costs one scoring row.
    With four rows, iteration 1 uses three rows; iteration 2 starts with one row left, scores
    its first candidate, and the second request is denied, so iteration 2 keeps no record.

    Regression: a budget ignored, a misattributed status, or a stale model reported as current.
    """
    fits: list[int] = []

    def trainer(
        points: FloatArray,
        values: FloatArray,
        options: BayesianOptions,
        context: BayesianFitContext,
    ) -> object:
        """Record one fit and return the nearest-neighbor model.

        Parameters
        ----------
        points : FloatArray
            Training designs.
        values : FloatArray
            Training values.
        options : BayesianOptions
            Options of the run; unused.
        context : BayesianFitContext
            Response and previous model of the fit; unused.

        Returns
        -------
        object
            The fitted nearest-neighbor model.
        """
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
    assert row_limited.status == "max_acquisition_rows"
    assert row_limited.n_iterations == 1
    assert len(row_limited.history) == 1
    assert row_limited.acquisition_rows == 4
    assert not row_limited.useful_completion


def test_warm_started_fit_starts_at_the_previous_fitted_values() -> None:
    """A warm-started refit starts its likelihood search at the previous fitted values.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One iteration with retained models fits the initial model and refits after the batch.
    With warm starts, the refit equals a direct fit of the three observations that starts at
    the hyperparameters of the initial model; without them, it equals the default fit.

    Regression: the warm start is ignored, or it applies without the option.
    """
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
        expected = GaussianProcess.fit(
            result.evaluated_points, result.evaluated_objectives, **start
        )
        assert final.length_scale == expected.length_scale
        assert final.signal_variance == expected.signal_variance
        assert final.noise == expected.noise


def test_trainer_that_calls_the_public_fit_reproduces_the_builtin_warm_start() -> None:
    """A trainer that calls ``fit_bayesian_model`` with its previous model is the built-in fit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both runs use warm starts, modeled feasibility, and the same fixed trial starts, so each run
    fits the objective and the inequality column several times. The built-in fit calls
    ``fit_bayesian_model`` with the previous model of the same response. The trainer receives
    that model in ``context.previous`` and makes the same call, so every fitted model, every
    record, and every observation are equal.

    Regression: the trainer path loses the warm start, or the public fit differs from the
    built-in fit.
    """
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
    """Each trainer call names its response and, with warm starts, gets its previous model.

    Parameters
    ----------
    warm : bool
        Value of ``warm_start_hyperparameters``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Surrogate constraints fit one model per inequality and per equality column. The run fits
    the objective, then in each of the two iterations the inequality and the equality column,
    and refits the objective after each batch. With warm starts, the first fit of each
    response gets None, and each later fit gets the object that the trainer returned at the
    previous fit of the same response. Without warm starts, every fit gets None.

    Regression: a wrong column identity, a previous model of another response, or a previous
    model without the option.
    """
    calls: list[tuple[BayesianResponse, bayesian_module.SurrogateModel | None, object]] = []

    def trainer(
        points: FloatArray,
        values: FloatArray,
        options: BayesianOptions,
        context: BayesianFitContext,
    ) -> NearestNeighborModel:
        """Record the context of the call and return a new nearest-neighbor model.

        Parameters
        ----------
        points : FloatArray
            Training designs.
        values : FloatArray
            Training values of the response.
        options : BayesianOptions
            Options of the run; unused.
        context : BayesianFitContext
            Response and previous model of this fit.

        Returns
        -------
        NearestNeighborModel
            New model, recorded with the context.
        """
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
    assert [response for response, _, _ in calls] == [
        objective,
        inequality,
        equality,
        objective,
        inequality,
        equality,
        objective,
    ]
    last_model: dict[BayesianResponse, object] = {}
    for response, previous, model in calls:
        assert previous is (last_model.get(response) if warm else None)
        last_model[response] = model


def test_bayesian_feasibility_options_reject_unused_or_conflicting_inputs() -> None:
    """Conflicting or unused modeled-feasibility inputs raise before any model callback.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The option checks need no problem. The problem checks use the constraint sources: a problem
    without constraints and one with an equality callback raise before any callback runs. A
    combined callback reveals its equality column only after the initial evaluation, so it
    raises then, before the first model fit.

    Regression: a conflicting option is accepted, or an unsupported problem reaches a callback.
    """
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
        """Fail when a callback runs before an input error.

        Parameters
        ----------
        *args : object
            Callback arguments.
        **kwargs : object
            Callback keywords.

        Returns
        -------
        NoReturn
            Does not return.

        Raises
        ------
        AssertionError
            Always.
        """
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
