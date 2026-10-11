"""Test surrogate validation and plotting failure handling.

Controlled callbacks expose malformed results, classification risk, and repeated candidates.
Observe returned predictions, evaluated rows, and figure cleanup after failures.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import logging
from collections.abc import Callable

import numpy as np
import pytest
from _surrogate_plot_assertions import assert_surface_projects_to_polygon
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.testing import assert_allclose

from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate import (
    GaussianProcessSurrogate,
    LinearSurrogate,
    NonlinearSurrogate,
    Prediction,
    select_prediction,
)
from designopt.surrogate.active_learning import (
    gaussian_misclassification_probability,
)
from designopt.surrogate.boundary_plotting import plot_surrogate_boundary
from designopt.surrogate.classification import train_svm_active, train_svm_classifier
from designopt.surrogate.classifier_plotting import (
    plot_classifier_decision_boundary_2d,
    plot_classifier_decision_boundary_3d,
)
from designopt.surrogate.plotting import plot_surrogate_sections
from designopt.surrogate.sampling import (
    sample_exploration_optimal_acquisition,
    sample_limit_optimal_acquisition,
)
from designopt.surrogate.top_down import CandidateSelection, train_top_down
from designopt.surrogate.validation import find_uncertainty_score


def test_top_down_rejects_custom_outside_candidates_before_evaluation() -> None:
    """Invalid extension output cannot reach the costly mapping callback."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))

    def forbidden(_: object) -> None:
        pytest.fail("invalid proposed design was evaluated")

    with pytest.raises(ValueError, match="candidate strategy"):
        train_top_down(
            LinearSurrogate,
            forbidden,
            np.empty((0, 1)),
            Box([0], [1]),
            initial_model=model,
            iterations=1,
            limit_strategy=lambda _: CandidateSelection(np.array([[2.0]]), np.array([1.0])),
        )


@pytest.mark.parametrize(
    "mean,lower,upper", [(0.0, -np.inf, 0.0), (0.0, 0.0, 0.0), (0.5, 0.0, 1.0), (2.0, 0.0, 1.0)]
)
def test_deterministic_gaussian_classification_has_zero_risk(
    mean: float, lower: float, upper: float
) -> None:
    """A deterministic (reproducible for the same inputs) value is classified correctly even on an
    inclusive boundary.
    """
    probability = gaussian_misclassification_probability(
        Prediction(np.array([[mean]]), np.zeros((1, 1))), np.array([lower]), np.array([upper])
    )
    assert_allclose(probability, [0], atol=1e-12)


def test_mixed_gaussian_uncertainty_ignores_deterministic_boundary_channel() -> None:
    """One stochastic centered output determines risk beside an exact boundary."""
    prediction = Prediction(np.array([[0.0, 0.0]]), np.array([[0.0, 1.0]]))
    assert_allclose(
        gaussian_misclassification_probability(
            prediction, np.array([-np.inf, -np.inf]), np.array([0.0, 0.0])
        ),
        [0.5],
        atol=1e-12,
    )


def test_off_logging_does_not_emit_progress() -> None:
    """All off messages are suppressed regardless of logger severity."""
    records = []

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.Logger("quiet", level=logging.DEBUG)
    logger.addHandler(Handler())
    model = train_svm_classifier(np.array([[0.0], [1.0]]), np.array([False, True]))
    train_svm_active(
        lambda x: x,
        Box([0], [1]),
        initial_model=model,
        iterations=0,
        logging_level="off",
        logger=logger,
    )
    assert not records


@pytest.mark.parametrize("option", [{"method": "typo"}, {"ftol": -1}, {"loss": "typo"}])
def test_nonlinear_option_errors_never_become_fallbacks(option: object) -> None:
    """Malformed optimizer configuration fails before fitting a replacement family."""
    with pytest.raises(ValueError, match="least_squares_options"):
        NonlinearSurrogate(least_squares_options=option).fit(
            np.array([[0.0], [1.0]]), np.array([0.0, 1.0])
        )


@pytest.mark.parametrize("response", [lambda beta, x: beta[0], lambda beta, x: np.array([beta[0]])])
def test_nonlinear_training_rejects_broadcast_responses(
    response: Callable[..., np.ndarray],
) -> None:
    """A model response must carry one value per training row."""
    with pytest.raises(ValueError, match="model_function"):
        NonlinearSurrogate(model_function=response, initial_parameters=np.array([1.0])).fit(
            np.array([[0.0], [1.0]]), np.array([0.0, 1.0])
        )


@pytest.mark.parametrize("labels", [[0, np.nan, 1], [-1, 1, 1], [0, 2, 1]])
def test_svm_training_rejects_missing_and_nonbinary_labels(labels: object) -> None:
    """Unknown labels cannot silently become true-class observations."""
    with pytest.raises(ValueError, match="labels"):
        train_svm_classifier(np.array([[0.0], [0.5], [1.0]]), np.asarray(labels))


def test_resumed_multioutput_svm_broadcasts_scalar_limits_without_copying_model() -> None:
    """Resuming accepts the same scalar limits and need not copy a live classifier."""
    fitted = train_svm_classifier(np.array([[0.0], [1.0]]), np.array([True, False]))

    class LiveClassifier:
        design_samples = fitted.design_samples
        labels = fitted.labels

        def predict(self, designs: np.ndarray) -> object:
            return fitted.predict(designs)

        def __deepcopy__(self, memo: object) -> object:
            raise TypeError("live resources")

    result = train_svm_active(
        lambda x: np.column_stack((x[:, 0], x[:, 0] ** 2)),
        Box([0], [1]),
        upper_limits=0.75,
        initial_model=LiveClassifier(),
        iterations=1,
        candidate_count=3,
        sampling_function=lambda box, count, rng: np.linspace(0.2, 0.8, count)[:, None],
        retain_candidates=False,
        logging_level="off",
    )
    assert result.iterations[0].performance.shape[1] == 2
    assert result.iterations[0].model_before_update is None
    assert result.iterations[0].candidate_designs.size == 0


def test_real_classifier_training_composes_with_boundary_plotting() -> None:
    """Fit square-corner labels and render their separating line at x = 0.5.

    The symmetric training data place the linear support-vector machine (SVM)
    boundary halfway between the two x coordinates.
    """
    samples = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    classifier = train_svm_classifier(
        samples, samples[:, 0] > 0.5, two_class_options={"kernel": "linear"}
    )
    np.testing.assert_array_equal(classifier.predict(samples).labels, [False, False, True, True])
    figure = Figure()
    FigureCanvasAgg(figure)
    try:
        axis = figure.subplots()
        handles = plot_classifier_decision_boundary_2d(axis, classifier, samples, resolution=8)
        assert handles and all(handle.axes is axis for handle in handles)
        vertices = np.concatenate(
            [path.vertices for handle in handles for path in handle.get_paths()]
        )
        assert vertices.size
        assert_allclose(vertices[:, 0], 0.5, atol=1e-10)
        assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], [0.0, 1.0], atol=1e-10)
        assert classifier.support_vectors_.shape[1] == 2
        assert classifier.support_vectors_.size
        assert all(tuple(row) in {tuple(x) for x in samples} for row in classifier.support_vectors_)
    finally:
        figure.clear()
        plt.close(figure)


def test_surrogate_boundary_returns_usable_contour_and_interpolated_root() -> None:
    """Returned boundaries can be styled and exact one-dimensional roots occur once."""
    model = LinearSurrogate().fit(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([0.0, 1.0, 1.0])
    )
    figure = Figure()
    try:
        axis = figure.subplots()
        handles = plot_surrogate_boundary(axis, model, 0.5, interpolation_points=8)
        assert handles and handles[0].axes is axis
        assert any(path.vertices.size for path in handles[0].get_paths())
        one = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
        line = plot_surrogate_boundary(axis, one, 0.5, interpolation_points=3)[0]
        assert_allclose(line.get_xdata(), [0.5], atol=1e-12)
    finally:
        figure.clear()


@pytest.mark.parametrize("origin,scale", [(0.0, 1.0), (1e6, 1.0), (0.0, 1e-8)])
def test_three_dimensional_boundaries_survive_translation_and_scaling(
    origin: float, scale: float
) -> None:
    """Preserve the location and full extent of translated and scaled affine planes.

    The zero score occurs at normalized x = 0.5. Two camera projections
    compare the drawn surface with that analytic plane without fixing triangulation.

    Parameters
    ----------
    origin : float
        Translation applied to every coordinate.
    scale : float
        Positive common scale applied to the unit cube.
    """
    samples = origin + scale * np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    corners = origin + scale * np.array(
        [[0.5, 0.0, 0.0], [0.5, 0.0, 1.0], [0.5, 1.0, 0.0], [0.5, 1.0, 1.0]]
    )

    class Plane:
        """Expose the analytic score for the normalized x = 0.5 plane."""

        def decision_function(self, points: np.ndarray) -> np.ndarray:
            """Return signed distance along the normalized x coordinate."""
            return (points[:, 0] - origin) / scale - 0.5

    figure = Figure()
    FigureCanvasAgg(figure)
    try:
        axis = figure.add_subplot(projection="3d")
        surface = plot_classifier_decision_boundary_3d(axis, Plane(), samples, resolution=4)
        assert surface.axes is axis
        assert_surface_projects_to_polygon(surface, corners)
    finally:
        figure.clear()
        plt.close(figure)


@pytest.mark.parametrize(
    "sampler", [sample_limit_optimal_acquisition, sample_exploration_optimal_acquisition]
)
@pytest.mark.parametrize("point,value", [(np.array([2.0]), 0.0), (np.array([0.5]), np.nan)])
def test_optimal_sampler_rejects_invalid_optimizer_output(
    sampler: Callable[..., np.ndarray], point: object, value: object
) -> None:
    """Low-level acquisitions cannot return outside designs or NaN or infinite objectives."""
    model = GaussianProcessSurrogate(optimize_hyperparameters=False).fit(
        np.array([[0.0], [1.0]]), np.array([0.0, 1.0])
    )
    with pytest.raises(ValueError, match="optimizer"):
        sampler(
            model,
            Box([0], [1]),
            0,
            0.0,
            1.0,
            1.0,
            batch_trial_size=1,
            optimizer=lambda *args, **kwargs: (point, value),
        )


def test_top_down_rejects_nan_cadence() -> None:
    """NaN cannot silently disable a selection cadence.

    Cadence is the interval between the indicated kinds of training rounds.
    """
    with pytest.raises(ValueError, match="cadence"):
        train_top_down(
            LinearSurrogate,
            lambda x: x,
            np.array([[0.0], [1.0]]),
            Box([0], [1]),
            individual_limit_cadence=np.nan,
        )


@pytest.mark.parametrize("index", [0.9, True, np.inf])
def test_prediction_selection_rejects_noninteger_indices(index: object) -> None:
    """Output selection does not truncate user indices."""
    with pytest.raises(ValueError, match="measure_index"):
        select_prediction(Prediction(np.array([[1.0, 2.0]])), index)


def test_fitted_configuration_survives_pending_changes_and_failed_refit() -> None:
    """A pending intercept or Gaussian process (GP) basis/kernel change cannot corrupt prior
    predictions.

    A kernel calculates covariance or similarity between designs.
    """
    x = np.array([[0.0], [0.5], [1.0]])
    linear = LinearSurrogate().fit(x, x + 1)
    baseline = linear.predict(x).mean.copy()
    linear.include_intercept = False
    with pytest.raises(ValueError):
        linear.fit(np.empty((0, 1)), np.empty((0, 1)))
    assert_allclose(linear.predict(x).mean, baseline, atol=1e-12)
    gp = GaussianProcessSurrogate(kernel="rational_quadratic", optimize_hyperparameters=False).fit(
        x, x * x
    )
    baseline = gp.predict(x).mean.copy()
    gp.basis = "linear"
    gp.rational_quadratic_alpha = 15
    with pytest.raises(ValueError):
        gp.fit(np.empty((0, 1)), np.empty((0, 1)))
    assert_allclose(gp.predict(x).mean, baseline, atol=1e-12)


def test_uncertainty_validation_finds_error_island_without_monotonicity() -> None:
    """A bounded complete small pool detects a disconnected classification error."""
    x = np.array([[0.0], [1.0]])
    model = LinearSurrogate().fit(x, x)

    def evaluator(points: np.ndarray) -> object:
        return np.where((points[:, 0] > 0.7) & (points[:, 0] < 0.8), 0.0, points[:, 0])[:, None]

    result = find_uncertainty_score(
        evaluator,
        model,
        -np.inf,
        0.5,
        number_candidate_samples=5,
        maximum_evaluations=5,
        sampling_function=lambda box, count, rng: np.linspace(0, 1, count)[:, None],
    )
    assert_allclose(result.threshold, 0.5, atol=1e-12)
    assert np.isfinite(result.evaluated_score).all()


def test_top_down_can_skip_repeated_evaluations_and_report_them() -> None:
    """Exact duplicate proposals can be skipped explicitly without evaluator calls."""
    x = np.array([[0.0], [1.0]])
    model = LinearSurrogate().fit(x, x)

    def forbidden(points: np.ndarray) -> None:
        pytest.fail("repeat was evaluated")

    result = train_top_down(
        LinearSurrogate,
        forbidden,
        x,
        Box([0], [1]),
        initial_model=model,
        iterations=1,
        allow_repeated_evaluations=False,
        limit_strategy=lambda _: CandidateSelection(np.array([[1.0]]), np.array([0.0])),
    )
    assert result.iterations[0].skipped_repeated_evaluations == 1
    assert result.iterations[0].selected_designs.size == 0


def test_plotting_budget_and_failed_predictions_do_not_leak_figures() -> None:
    """Grid budgets reject before prediction, and failed plots created by the component close their
    figures.
    """
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    figure = Figure()
    try:
        with pytest.raises(OverflowError, match="maximum_samples"):
            plot_surrogate_boundary(
                figure.subplots(),
                model,
                0.5,
                interpolation_points=8,
                resource_policy=ResourceBudgetPolicy(maximum_samples=1),
            )
    finally:
        figure.clear()

    class Broken:
        design_samples = model.design_samples
        measures = model.measures

        def predict(self, designs: np.ndarray) -> object:
            raise ValueError("prediction failure")

    before = set(plt.get_fignums())
    try:
        with pytest.raises(ValueError, match="prediction"):
            plot_surrogate_sections(Broken())
        assert set(plt.get_fignums()) == before
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
