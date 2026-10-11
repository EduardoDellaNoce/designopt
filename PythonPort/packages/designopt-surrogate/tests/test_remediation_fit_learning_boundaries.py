"""Test surrogate fitting, learning budgets, uncertainty, and boundary interpolation.

Formula-based fields and injected callbacks isolate numeric behavior from optimizer variation.
Validate inputs before expensive work and preserve earlier fitted state after rejected refits.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from numpy.testing import assert_allclose

from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.active_learning import (
    gaussian_misclassification_acquisition,
    gaussian_misclassification_probability,
    train_active,
    train_bayesian_uncertainty,
)
from designopt.surrogate.boundary_plotting import plot_surrogate_boundary
from designopt.surrogate.cascade_models import CascadeForwardSurrogate
from designopt.surrogate.classification import ClassificationPrediction, train_svm_active
from designopt.surrogate.classifier_plotting import _marching_tetrahedra
from designopt.surrogate.gaussian_process import GaussianProcessSurrogate
from designopt.surrogate.linear_models import LinearSurrogate
from designopt.surrogate.model_protocols import Prediction
from designopt.surrogate.nonlinear_models import NonlinearSurrogate
from designopt.surrogate.plotting import plot_top_down_iteration_progress
from designopt.surrogate.sampling import (
    sample_limit_line_search,
    sample_limit_optimal_acquisition,
)
from designopt.surrogate.top_down import (
    CandidateMode,
    CandidateRequest,
    CandidateSelection,
    ExplorationCandidateStrategy,
    train_top_down,
    train_top_down_mapping,
)
from designopt.surrogate.validation import cross_validate


def fixed_gp(**options: object) -> GaussianProcessSurrogate:
    """Create a Gaussian process (GP) test model with fixed covariance settings."""
    return GaussianProcessSurrogate(optimize_hyperparameters=False, **options)


def test_response_variance_adds_modeled_noise_to_latent_variance() -> None:
    """Response variance exceeds latent variance by the observation-noise variance of 0.25.

    Latent uncertainty describes the underlying modeled response.
    Response uncertainty also includes observation noise.
    Independent observation noise adds its variance to latent variance.
    At the single observation, the manual latent posterior variance is 1 - 1 / 1.25 = 0.2.
    """
    model = fixed_gp(basis="zero", standardize=False, length_scale=1.0, noise=0.25).fit(
        np.array([[0.0]]), np.array([[0.0]])
    )
    response = model.predict(np.array([[0.0], [1.0]]))
    latent = model.predict(np.array([[0.0], [1.0]]), uncertainty_kind="latent")
    assert response.uncertainty_kind == "response"
    assert latent.uncertainty_kind == "latent"
    assert_allclose(response.mean, [[0.0], [0.0]], atol=1e-12)
    assert_allclose(response.standard_deviation**2 - latent.standard_deviation**2, 0.25, atol=1e-12)
    assert_allclose(latent.standard_deviation[0] ** 2, 0.2, atol=1e-12)


@pytest.mark.parametrize(
    "name,value", [("kernel", "missing"), ("basis", "missing"), ("noise", -1.0)]
)
def test_invalid_pending_gp_configuration_preserves_prior_fit(name: str, value: object) -> None:
    """Rejected configuration never changes the already fitted predictions."""
    model = fixed_gp().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    before = model.predict(np.array([[0.25], [0.75]]))
    setattr(model, name, value)
    with pytest.raises(ValueError, match=name):
        model.fit(np.array([[0.0], [1.0]]), np.array([[8.0], [9.0]]))
    assert_allclose(model.predict(np.array([[0.25], [0.75]])).mean, before.mean, atol=1e-12)


def test_invalid_pending_cascade_configuration_preserves_prior_fit() -> None:
    """Activation validation runs before a cascade refit can commit."""
    model = CascadeForwardSurrogate(hidden_layer_sizes=(2,), activation="identity").fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0], [3.0], [5.0]])
    )
    before = model.predict(np.array([[0.5]])).mean
    model.activation = "missing"
    with pytest.raises(ValueError, match="activation"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[8.0], [9.0]]))
    assert_allclose(model.predict(np.array([[0.5]])).mean, before, atol=1e-12)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: fixed_gp(basis="linear"),
        lambda: CascadeForwardSurrogate(hidden_layer_sizes=(2,), activation="identity"),
    ],
)
def test_standardization_retains_affine_variation_in_tiny_coordinate_units(factory: object) -> None:
    """A nonconstant feature remains informative after changing its units."""
    x = np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
    y = 1.0 + 2.0 * x
    model = factory().fit(x * 1e-20, y)
    assert_allclose(
        model.predict(np.array([[-0.25], [0.75]]) * 1e-20).mean, [[0.5], [2.5]], atol=1e-4
    )


@pytest.mark.parametrize("scale", [1e-30, 1.0, 1e30])
def test_positive_matrix_weight_scale_preserves_affine_predictions(scale: float) -> None:
    """Any finite positive weight scale describes the same least-squares fit."""
    x = np.array([[0.0], [1.0], [2.0]])
    model = LinearSurrogate().fit(x, 1.25 + 2 * x, sample_weights=scale * np.eye(3))
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[2.25]], atol=1e-12)


@pytest.mark.parametrize("matrix", [False, True])
def test_weighted_update_keeps_raw_observations_and_weights_associated(matrix: bool) -> None:
    """Filtering an invalid new row cannot shift the next observation's weight."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    weights = np.array([1.0, 1.0, 0.0, 2.0])
    model.update(
        np.array([[np.nan], [2.0]]),
        np.array([[9.0], [4.0]]),
        sample_weights=np.diag(weights) if matrix else weights,
    )
    # The retained weighted linear fit has intercept -4/11 and slope 23/11.
    assert_allclose(
        model.predict(np.array([[0.5], [1.5]])).mean,
        [[15.0 / 22.0], [61.0 / 22.0]],
        atol=1e-12,
    )
    assert_allclose(model.design_samples, [[0.0], [1.0], [2.0]], atol=1e-12)
    assert_allclose(model.measures, [[0.0], [1.0], [4.0]], atol=1e-12)


def test_malformed_gp_callback_does_not_become_a_different_model() -> None:
    """Fallback handles numerical failure without concealing callback defects."""
    model = fixed_gp(kernel=lambda left, right, length: np.ones((1, 1)))
    with pytest.raises(ValueError, match="kernel"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))


def test_cross_validation_uses_model_or_caller_predictor_count() -> None:
    """Linear adjusted R-squared agrees with its formula-based one-predictor value."""
    x = np.arange(8.0)[:, None]
    result = cross_validate(LinearSurrogate, x, x * x, n_folds=[1, 1, 1, 1, 2, 2, 2, 2])
    assert_allclose(
        [fold.adjusted_r_squared[0] for fold in result.fold_metrics],
        [-40.26530612244898, -2.320197044334975],
        atol=1e-10,
    )
    explicit = cross_validate(
        LinearSurrogate, x, x * x, n_folds=[1, 1, 1, 1, 2, 2, 2, 2], n_predictors=0
    )
    assert_allclose(
        explicit.fold_metrics[0].adjusted_r_squared, explicit.fold_metrics[0].r_squared, atol=1e-12
    )


def test_point_exploration_selects_the_requested_response_region() -> None:
    """Distance-based exploration selects .1 inside [0,.4], rather than .9."""
    model = LinearSurrogate().fit(np.array([[0.0], [0.2]]), np.array([[0.0], [0.2]]))
    request = CandidateRequest(
        model,
        Box([0.0], [1.0]),
        np.array([0.0]),
        np.array([0.4]),
        1,
        CandidateMode.EXPLORATION,
        np.random.default_rng(0),
        0,
        0.0,
        0.4,
    )
    strategy = ExplorationCandidateStrategy(
        sampler=lambda box, count, rng: np.array([[0.1], [0.9]]), number_candidates=2
    )
    assert_allclose(strategy(request).designs, [[0.1]], atol=1e-12)


@pytest.mark.parametrize(
    "acquisition", [gaussian_misclassification_acquisition, gaussian_misclassification_probability]
)
def test_gaussian_acquisition_rejects_unavailable_uncertainty(acquisition: object) -> None:
    """A missing uncertainty capability cannot masquerade as zero acquisition.

    Acquisition is a score used to choose the next expensive evaluation.
    """
    with pytest.raises(ValueError, match="uncertainty"):
        acquisition(Prediction(np.array([[0.1]])), np.array([-np.inf]), np.array([0.4]))


def test_basic_active_learning_rejects_invalid_bounds_before_evaluation() -> None:
    """Malformed sampling bounds fail before the expensive evaluator is called."""

    def fail_evaluation(x: np.ndarray) -> np.ndarray:
        raise AssertionError("invalid bounds reached the evaluator")

    with pytest.raises(ValueError, match="bounds"):
        train_active(
            LinearSurrogate,
            fail_evaluation,
            np.array([[0.5]]),
            lower_bounds=np.array([np.nan]),
            upper_bounds=np.array([1.0]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([0.0]),
            iterations=0,
        )


@pytest.mark.parametrize("route", ["top", "mapping", "bayesian"])
def test_expensive_evaluation_budget_caps_initialization_at_three(route: str) -> None:
    """Initialization and later rounds together never evaluate a fourth row."""
    evaluated: list[np.ndarray] = []

    def measure(x: np.ndarray) -> np.ndarray:
        evaluated.append(x.copy())
        return x[:, :1]

    if route == "top":
        result = train_top_down(
            LinearSurrogate,
            measure,
            np.linspace(0, 1, 10)[:, None],
            Box([0.0], [1.0]),
            iterations=3,
            max_evaluations=3,
        )
    elif route == "mapping":
        result = train_top_down_mapping(
            measure,
            np.array([0.0]),
            np.array([1.0]),
            model_factory=LinearSurrogate,
            iterations=3,
            max_evaluations=3,
            logging_level="off",
        )
    else:
        result = train_bayesian_uncertainty(
            measure,
            Box([0.0], [1.0]),
            model_factory=fixed_gp,
            iterations=3,
            max_evaluations=3,
            logging_level="off",
        )
    assert sum(batch.shape[0] for batch in evaluated) == 3
    assert result.evaluated_rows == 3
    assert result.stop_reason == "evaluation_budget"


@pytest.mark.parametrize("repeat", [False, True])
def test_bayesian_resume_charges_only_actual_new_or_opted_in_noisy_rows(repeat: bool) -> None:
    """Resume data is uncharged and default repeated proposals consume no work."""
    model = fixed_gp().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    evaluated: list[np.ndarray] = []

    def measure(x: np.ndarray) -> np.ndarray:
        evaluated.append(x.copy())
        return x[:, :1]

    result = train_bayesian_uncertainty(
        measure,
        Box([0.0], [1.0]),
        initial_model=model,
        iterations=5,
        max_evaluations=3,
        batch_size=1,
        sampling_function=lambda box, count, rng: np.zeros((count, 1)),
        optimizer=lambda acquisition, box, starts, rng: starts,
        allow_repeated_evaluations=repeat,
        logging_level="off",
    )
    assert sum(batch.shape[0] for batch in evaluated) == (3 if repeat else 0)
    assert result.evaluated_rows == (3 if repeat else 0)
    assert result.stop_reason == ("evaluation_budget" if repeat else "no_novel_designs")


@dataclass
class AffineField:
    """Formula-based field for plotting interpolation independent of model fitting.

    A weighted coordinate sum plus a constant is an affine field. Its known roots give
    analytic references calculated directly from that formula.
    """

    design_samples: np.ndarray
    scale: float = 1.0

    def predict(self, x: np.ndarray) -> Prediction:
        """Return the first coordinate scaled in response units."""
        return Prediction(self.scale * x[:, :1])


@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e200])
def test_affine_boundary_root_is_independent_of_response_scale(scale: float) -> None:
    """Off-grid roots remain at x=0 despite sign-product underflow or overflow."""
    axes = Figure().subplots()
    artists = plot_surrogate_boundary(
        axes, AffineField(np.array([[-1.0], [1.0]]), scale), 0.0, interpolation_points=4
    )
    assert_allclose(artists[0].get_xdata(), [0.0], atol=1e-12)


def test_scaled_three_dimensional_intersections_stay_on_the_analytic_plane() -> None:
    """Tiny residuals cannot manufacture vertices at same-sign edge endpoints."""
    grids = np.meshgrid([-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], indexing="ij")
    triangles = _marching_tetrahedra(*grids, 1e-200 * grids[0], 0.0)
    assert triangles
    assert_allclose(np.asarray(triangles)[..., 0], 0.0, atol=1e-12)


@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("route", ["bayesian", "mapping", "svm"])
def test_noisy_initialization_explicitly_preserves_repeated_observations(
    route: str, repeat: bool
) -> None:
    """Only explicit noisy-repeat initialization evaluates all three identical rows."""
    evaluated: list[np.ndarray] = []

    def measure(x: np.ndarray) -> np.ndarray:
        evaluated.append(x.copy())
        return x[:, :1]

    def sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Produce repeated initialization observations deliberately."""
        return np.full((count, 1), 0.5)

    common = dict(
        iterations=0,
        number_initial_evaluations=3,
        initial_sampling_function=sampler,
        allow_repeated_evaluations=repeat,
        max_evaluations=3,
        logging_level="off",
    )
    if route == "bayesian":
        result = train_bayesian_uncertainty(
            measure, Box([0.0], [1.0]), model_factory=fixed_gp, **common
        )
    elif route == "mapping":
        result = train_top_down_mapping(
            measure, np.array([0.0]), np.array([1.0]), model_factory=LinearSurrogate, **common
        )
    else:
        result = train_svm_active(
            measure, Box([0.0], [1.0]), classifier_trainer=classifier_fixture, **common
        )
    expected = 3 if repeat else 1
    assert result.evaluated_rows == expected
    assert sum(rows.shape[0] for rows in evaluated) == expected


@dataclass
class ClassifierFixture:
    """Controlled classifier model with a known boundary at one half.

    This controlled model supplies reusable test inputs, called a fixture.
    """

    design_samples: np.ndarray
    labels: np.ndarray

    def predict(self, designs: np.ndarray) -> ClassificationPrediction:
        """Return the formula-based signed boundary distance and its label."""
        distance = designs[:, 0] - 0.5
        return ClassificationPrediction(distance >= 0, distance)


def classifier_fixture(
    designs: np.ndarray, labels: np.ndarray, two_options: object, one_options: object
) -> ClassifierFixture:
    """Fit the controlled classification model with a reproducible boundary."""
    return ClassifierFixture(designs.copy(), labels.copy())


def test_svm_resume_selects_novel_ranked_rows_before_batch_truncation() -> None:
    """Verify known best-scoring designs are removed before truncating the new-candidate batch."""
    initial = ClassifierFixture(np.array([[0.5]]), np.array([True]))
    evaluated: list[np.ndarray] = []

    def measure(x: np.ndarray) -> np.ndarray:
        evaluated.append(x.copy())
        return x[:, :1]

    result = train_svm_active(
        measure,
        Box([0.0], [1.0]),
        initial_model=initial,
        classifier_trainer=classifier_fixture,
        candidate_count=3,
        sampling_function=lambda box, count, rng: np.array([[0.5], [0.6], [0.7]]),
        number_new_samples_per_iteration=2,
        iterations=3,
        max_evaluations=1,
        logging_level="off",
    )
    assert_allclose(evaluated[0], [[0.6]], atol=1e-12)
    assert result.evaluated_rows == 1
    assert result.stop_reason == "evaluation_budget"


def test_svm_retry_pool_respects_the_sample_policy_without_repeating_evaluations() -> None:
    """A duplicate retry stays within its row cap and leaves known rows unevaluated."""
    initial = ClassifierFixture(np.array([[0.5]]), np.array([True]))

    def sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        if count > 2:
            raise AssertionError("oversized retry reached sampler")
        return np.full((count, 1), 0.5)

    def measure(x: np.ndarray) -> np.ndarray:
        raise AssertionError("duplicate rows reached evaluator")

    result = train_svm_active(
        measure,
        Box([0.0], [1.0]),
        initial_model=initial,
        classifier_trainer=classifier_fixture,
        candidate_count=2,
        sampling_function=sampler,
        duplicate_retry_multiplier=3,
        resource_policy=ResourceBudgetPolicy(maximum_samples=2),
        iterations=1,
        logging_level="off",
    )
    assert result.evaluated_rows == 0
    assert result.iterations[0].used_duplicate_retry
    assert result.iterations[0].evaluated_designs.shape == (0, 1)


def test_gp_model_selection_rejects_fit_product_over_budget() -> None:
    """Discrete search bounds the full kernel/basis/fold fit product.

    A kernel calculates covariance or similarity between designs.
    """
    model = fixed_gp(
        kernel_candidates=("matern32", "matern52"),
        basis_candidates=("zero", "constant"),
        model_selection_folds=3,
        maximum_model_selection_fits=5,
    )
    with pytest.raises(ValueError, match="maximum_model_selection_fits"):
        model.fit(np.arange(6.0)[:, None], np.arange(6.0)[:, None])


@pytest.mark.parametrize("name", ["kernel", "basis"])
def test_invalid_nontext_configuration_never_triggers_fallback(name: str) -> None:
    """Invalid family types are configuration diagnostics at the fit boundary."""
    model = fixed_gp().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    before = model.predict(np.array([[0.4]])).mean
    setattr(model, name, 17)
    with pytest.raises(ValueError, match=name):
        model.fit(np.array([[0.0], [1.0]]), np.array([[2.0], [3.0]]))
    assert_allclose(model.predict(np.array([[0.4]])).mean, before, atol=1e-12)


def test_bayesian_rejects_complex_sampler_output_before_evaluation() -> None:
    """A collaborator cannot silently lose imaginary design coordinates."""

    def measure(x: np.ndarray) -> np.ndarray:
        raise AssertionError("invalid designs reached evaluator")

    with pytest.raises(ValueError, match="real numeric"):
        train_bayesian_uncertainty(
            measure,
            Box([0.0], [1.0]),
            model_factory=fixed_gp,
            initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.5 + 0.1j),
            iterations=0,
            logging_level="off",
        )


@pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 1)])
def test_boundary_fixed_slice_accepts_vector_orientations(shape: tuple[int, ...]) -> None:
    """Fixed coordinate vector orientations all identify the same slice root."""

    class SumField:
        """Sum-of-coordinates field used for a manually calculated sliced root."""

        design_samples = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])

        def predict(self, x: np.ndarray) -> Prediction:
            """Return the sum with one response per design."""
            return Prediction(np.sum(x, axis=1)[:, None])

    axes = Figure().subplots()
    artists = plot_surrogate_boundary(
        axes,
        SumField(),
        0.75,
        fixed_variables=np.array([np.nan, 0.1, 0.2]).reshape(shape),
        interpolation_points=4,
    )
    assert_allclose(artists[0].get_xdata(), [0.45], atol=1e-12)


@pytest.mark.parametrize("matrix", [False, True])
def test_invalid_weights_cannot_be_hidden_by_a_discarded_observation(matrix: bool) -> None:
    """All supplied weights are validated before invalid observation rows are removed."""
    weights = np.array([1.0, np.nan, 1.0])
    if matrix:
        weights = np.diag(weights)
    with pytest.raises(ValueError, match="sample_weights"):
        LinearSurrogate().fit(
            np.array([[0.0], [np.nan], [1.0]]),
            np.array([[0.0], [2.0], [1.0]]),
            sample_weights=weights,
        )


def test_nonfinite_or_complex_custom_nonlinear_response_is_a_contract_error() -> None:
    """Invalid response values must raise an error instead of fitting an affine fallback.

    An affine response is a weighted sum of coordinates plus a constant.
    """
    model = NonlinearSurrogate(
        model_function=lambda beta, x: x[:, 0] + 1j, initial_parameters=np.array([0.0])
    )
    with pytest.raises(ValueError, match="model_function"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))


def test_unknown_cv_predictor_count_keeps_adjusted_metric_unavailable() -> None:
    """R-squared remains available while unknown adjusted degrees are explicit NaN."""

    class UnknownCountLinear(LinearSurrogate):
        """Fitted linear test model that reports an unavailable predictor count."""

        @property
        def n_predictors(self) -> None:
            """Report that the caller has not established the count."""
            return None

    x = np.arange(8.0)[:, None]
    result = cross_validate(UnknownCountLinear, x, x * x, n_folds=[1, 1, 1, 1, 2, 2, 2, 2])
    assert np.isnan(result.fold_metrics[0].adjusted_r_squared).all()
    assert np.isfinite(result.fold_metrics[0].r_squared).all()


@pytest.mark.parametrize(
    "domain,expected", [("training", [0.2, 0.8]), ("design_space", [0.0, 1.0])]
)
def test_two_dimensional_progress_contour_uses_the_explicit_plot_domain(
    domain: str, expected: list[float]
) -> None:
    """The displayed plane extent reflects training bounds or the full box."""
    training = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]])
    result = train_top_down(
        LinearSurrogate,
        lambda x: x[:, :1],
        training,
        Box([0.0, 0.0], [1.0, 1.0]),
        lower_limits=np.array([0.5]),
        upper_limits=np.array([0.6]),
        iterations=1,
        save_models=True,
        limit_strategy=lambda request: CandidateSelection(np.array([[0.4, 0.4]]), np.array([0.0])),
    )
    figures = plot_top_down_iteration_progress(result, plot_domain=domain, interpolation_points=5)
    try:
        contours = [
            artist
            for axis in figures[0].axes
            for artist in axis.collections
            if isinstance(artist, QuadContourSet)
        ]
        assert contours
        vertices = np.concatenate(
            [path.vertices for contour in contours for path in contour.get_paths()]
        )
        assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], expected, atol=1e-10)
    finally:
        for figure in figures:
            plt.close(figure)


def test_boundary_failure_preserves_existing_artists_on_borrowed_axes() -> None:
    """An invalid artist option cannot destroy the caller's plotted data.

    An artist is a Matplotlib plot object, such as a line, contour, or surface.
    """
    figure = Figure()
    axes = figure.subplots()
    sentinel = axes.plot([0.0, 1.0], [1.0, 0.0])[0]
    with pytest.raises(AttributeError):
        plot_surrogate_boundary(
            axes,
            AffineField(np.array([[-1.0], [1.0]])),
            0.0,
            interpolation_points=4,
            invalid_artist_option=1,
        )
    assert sentinel.axes is axes
    assert_allclose(sentinel.get_ydata(), [1.0, 0.0], atol=1e-12)


def test_boundary_grid_budget_fails_before_modifying_borrowed_axes() -> None:
    """Bounded allocation leaves preexisting caller data available."""
    axes = Figure().subplots()
    sentinel = axes.plot([0.0, 1.0], [1.0, 0.0])[0]
    with pytest.raises(OverflowError, match="maximum_samples"):
        plot_surrogate_boundary(
            axes,
            AffineField(np.array([[-1.0], [1.0]])),
            0.0,
            interpolation_points=5,
            resource_policy=ResourceBudgetPolicy(maximum_samples=4),
        )
    assert sentinel.axes is axes


def test_invalid_weighted_update_preserves_the_prior_linear_predictions() -> None:
    """A rejected raw combined-weight data never changes the existing fit."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    with pytest.raises(ValueError, match="sample_weights"):
        model.update(
            np.array([[2.0]]), np.array([[5.0]]), sample_weights=np.array([1.0, -1.0, 1.0])
        )
    assert_allclose(model.predict(np.array([[0.5], [1.5]])).mean, [[2.0], [4.0]], atol=1e-12)


def test_basic_learning_fit_budget_stops_before_a_new_expensive_round() -> None:
    """One allowed initial fit leaves the configured rounds unstarted."""
    evaluated: list[np.ndarray] = []

    def measure(x: np.ndarray) -> np.ndarray:
        evaluated.append(x.copy())
        return x[:, :1]

    result = train_active(
        LinearSurrogate,
        measure,
        np.array([[0.0], [1.0]]),
        lower_bounds=np.array([0.0]),
        upper_bounds=np.array([1.0]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([0.5]),
        iterations=3,
        maximum_model_fits=1,
    )
    assert result.model_fits == 1
    assert result.stop_reason == "fit_budget"
    assert sum(rows.shape[0] for rows in evaluated) == 2


def test_custom_nonlinear_callback_exceptions_preserve_prior_fit_and_propagate() -> None:
    """An arbitrary collaborator RuntimeError cannot be labeled numerical fallback."""
    model = NonlinearSurrogate().fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0], [3.0], [5.0]])
    )
    before = model.predict(np.array([[0.5]])).mean

    def invalid_callback(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
        raise RuntimeError("callback failure")

    model.model_function = invalid_callback
    model.initial_parameters = np.array([0.0])
    with pytest.raises(RuntimeError, match="callback"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    assert_allclose(model.predict(np.array([[0.5]])).mean, before, atol=1e-10)


def test_selected_output_acquisition_retains_named_latent_uncertainty() -> None:
    """Selecting one Gaussian process (GP) output preserves the quantity required by acquisition.

    Acquisition is a score used to choose the next expensive evaluation.
    """
    model = fixed_gp(
        basis="zero",
        standardize=False,
        length_scale=1.0,
        noise=0.25,
        uncertainty_kind="latent",
    ).fit(np.array([[0.0]]), np.array([[0.0, 0.0]]))
    scores: list[float] = []

    def optimizer(
        acquisition: Callable[[np.ndarray], np.ndarray],
        box: Box,
        start: np.ndarray,
        constraint: Callable[[np.ndarray], np.ndarray] | None,
        rng: np.random.Generator,
        **options: object,
    ) -> tuple[np.ndarray, float]:
        score = float(acquisition(start[None, :])[0])
        scores.append(score)
        return start.copy(), -score

    selected = sample_limit_optimal_acquisition(
        model,
        Box([0.0], [1.0]),
        1,
        0.0,
        1.0,
        2.0,
        sampling_function=lambda box, count, rng: np.zeros((count, 1)),
        batch_trial_size=1,
        acquisition_options={"uncertainty_kind": "latent"},
        optimizer=optimizer,
    )
    assert_allclose(selected, [[0.0]], atol=1e-12)
    assert_allclose(scores, [0.8944271909999159], atol=1e-12)


def test_acquisition_rejects_nontext_named_uncertainty_option() -> None:
    """Raw forwarded options are validated before comparing metadata."""
    prediction = Prediction(np.array([[0.0]]), np.array([[0.5]]), "latent")
    with pytest.raises(ValueError, match="uncertainty_kind"):
        gaussian_misclassification_acquisition(
            prediction,
            np.array([0.0]),
            np.array([1.0]),
            uncertainty_kind=np.array(["latent", "response"]),
        )


def test_optimal_candidate_start_budget_rejects_before_sampling() -> None:
    """A declared oversized start pool cannot reach an injected sampler."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))

    def forbidden_sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        raise AssertionError("oversized starts must be rejected before sampling")

    with pytest.raises(OverflowError, match="maximum_samples"):
        sample_limit_optimal_acquisition(
            model,
            Box([0.0], [1.0]),
            0,
            0.25,
            0.75,
            1.0,
            batch_trial_size=ResourceBudgetPolicy().maximum_samples + 1,
            sampling_function=forbidden_sampler,
        )


def test_line_sampler_rejects_complex_direction_before_casting() -> None:
    """Discarding imaginary direction coordinates cannot conceal invalid input."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    with pytest.raises(ValueError, match="direction_sampling_function"):
        sample_limit_line_search(
            model,
            Box([0.0], [1.0]),
            0,
            0.25,
            0.75,
            1,
            direction_sampling_function=lambda count, dimension, rng: np.full(
                (count, dimension), 1.0 + 1.0j
            ),
        )


def test_line_direction_scale_preserves_boundary_coordinates() -> None:
    """Finite extreme direction magnitudes retain the same normalized rays."""
    model = LinearSurrogate().fit(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[0.0], [1.0]]))

    def candidate(scale: float) -> np.ndarray:
        return sample_limit_line_search(
            model,
            Box([0.0, 0.0], [1.0, 1.0]),
            0,
            0.25,
            0.75,
            1,
            vector_norm=1.0,
            initial_point_selector=lambda available, count, rng: np.zeros(count, dtype=int),
            direction_sampling_function=lambda count, dimension, rng: np.full(
                (count, dimension), scale
            ),
            rng=np.random.default_rng(3),
        )

    assert_allclose(candidate(1e308), candidate(1.0), atol=1e-8)
