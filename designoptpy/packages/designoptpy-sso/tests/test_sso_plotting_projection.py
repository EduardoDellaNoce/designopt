# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test selective design-space projections: sampling, deficit labels, batching, and plots."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, Never

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from designoptpy.core import DeficitScoringPolicy, DesignEvaluation, MappingResult
from designoptpy.core.geometry import Box
from designoptpy.core.plotting.style import INFEASIBLE_RING_COLOR, NEUTRAL_COLOR
from designoptpy.sso.models import ProjectionEvaluation
from designoptpy.sso.plotting import (
    SelectiveProjectionPlotResult,
    evaluate_selective_projection,
    plot_projection,
    plot_selective_projection,
)
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession


@pytest.mark.parametrize("physical_required", [False, True])
@pytest.mark.parametrize("retain_full_evidence", [False, True])
def test_projection_legend_names_the_complete_valid_design_rule(
    physical_required: bool, retain_full_evidence: bool
) -> None:
    """The legend says valid design with physical requirements, and good design without them."""
    evaluator = ProjectionEvaluator() if physical_required else BatchEvaluator()
    box = Box([-1.0, -1.0], [1.0, 1.0])
    (projection,) = evaluate_selective_projection(
        evaluator,
        box,
        box,
        number_samples=2,
        sampling_method=lambda box, count, rng: np.zeros((count, box.dimension)),
        retain_full_evidence=retain_full_evidence,
    )
    figure, axes = plt.subplots()
    try:
        plot_projection(axes, projection)
        labels = axes.get_legend_handles_labels()[1]
        assert ("valid design" if physical_required else "good design") in labels
    finally:
        plt.close(figure)


class ProjectionEvaluator:
    """Return two performance requirements and one physical requirement."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return the first two coordinates as performance deficits, the first as physical."""

        return DesignEvaluation(samples[:, :2], samples[:, :1])


class ProjectionMapping:
    """Return measures so the plotting interface must apply supplied limits."""

    def response(self, samples: np.ndarray) -> MappingResult:
        """Return the first coordinate as the performance and physical measure."""

        return MappingResult(samples[:, :1], samples[:, :1], None)


class BatchEvaluator:
    """Evaluate a unit-circle performance deficit."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return the deficit sum(x**2) - 1 and no physical requirements."""

        return DesignEvaluation(
            np.sum(samples**2, axis=1, keepdims=True) - 1.0,
            np.empty((samples.shape[0], 0)),
        )


def _analytic(samples: np.ndarray) -> DesignEvaluation:
    """Return the deficit x0 - 0.5 and the affine raw measure 2*x0 + 3 as metadata."""
    raw = 2 * samples[:, :1] + 3
    return DesignEvaluation(
        samples[:, :1] - 0.5, np.empty((len(samples), 0)), {"performance_measure": raw}
    )


def test_cross_pair_batches_keep_the_projection_evidence_with_fewer_calls() -> None:
    """Cross-pair batches give the per-pair samples, labels, and scores in fewer model calls."""

    class Model:
        """Count calls and return a sphere deficit and a linear physical deficit."""

        def __init__(self) -> None:
            """Start the call counter at zero."""
            self.calls = 0

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return sum(x**2) - 0.5 and x0 - 0.4 for each row."""
            self.calls += 1
            return DesignEvaluation(
                np.sum(samples**2, axis=1, keepdims=True) - 0.5, samples[:, :1] - 0.4
            )

    # The worst-violation marker draws no random numbers, so both modes sample the same rows.
    results = {}
    calls = {}
    for batch in (False, True):
        model = Model()
        results[batch] = evaluate_selective_projection(
            model,
            Box(-0.5 * np.ones(3), 0.5 * np.ones(3)),
            Box(-np.ones(3), np.ones(3)),
            number_samples=40,
            maximum_evaluation_batch_size=100,
            rng=5,
            batch_across_pairs=batch,
        )
        calls[batch] = model.calls
    # Three pairs of 40 rows: 120 rows fill two 100-row batches, against one call per pair.
    assert calls == {False: 3, True: 2}
    for single, batched in zip(results[False], results[True], strict=True):
        assert batched.dimensions == single.dimensions
        np.testing.assert_array_equal(batched.samples, single.samples)
        np.testing.assert_array_equal(batched.score, single.score)
        np.testing.assert_array_equal(batched.is_good, single.is_good)
        np.testing.assert_array_equal(batched.is_feasible, single.is_feasible)
        np.testing.assert_array_equal(batched.requirement_violated, single.requirement_violated)


@pytest.mark.parametrize("dimension", [3, 4])
def test_cross_pair_batches_retain_the_combined_metadata_once(dimension: int) -> None:
    """Cross-pair batches keep each row of the combined metadata once, not once per pair."""
    box = Box(np.zeros(dimension), np.ones(dimension))
    projections = evaluate_selective_projection(
        _analytic, box, box, number_samples=4, rng=3, batch_across_pairs=True
    )
    sources = {
        id(source): source
        for source in (
            projection.evaluation_metadata["source_evaluation_metadata"]
            for projection in projections
        )
    }
    # Each evaluated design has one performance_measure row in the distinct snapshots.
    retained_rows = sum(len(source.metadata["performance_measure"]) for source in sources.values())
    assert retained_rows == 4 * len(projections)
    for projection in projections:
        np.testing.assert_array_equal(
            projection.performance_measure, 2 * projection.samples[:, :1] + 3
        )


def test_cross_pair_batches_keep_the_rows_of_a_sampler_that_reuses_its_buffer() -> None:
    """Cross-pair batches keep the rows of each pair when a sampler reuses its output buffer."""
    buffer = np.empty((4, 3))
    values = iter((0.3, 0.4, 0.5))

    def sampler(bounds: Box, number: int, rng: np.random.Generator) -> np.ndarray:
        """Fill the one buffer with the next value and return it."""
        buffer[:] = next(values)
        return buffer

    box = Box(np.zeros(3), np.ones(3))
    projections = evaluate_selective_projection(
        lambda samples: DesignEvaluation(samples[:, :1] - 0.45, np.empty((len(samples), 0))),
        box,
        box,
        number_samples=4,
        rng=1,
        sampling_method=sampler,
        batch_across_pairs=True,
    )
    # The deficit x0 - 0.45 makes only the pairs sampled at 0.3 and 0.4 good.
    for projection, value in zip(projections, (0.3, 0.4, 0.5), strict=True):
        np.testing.assert_array_equal(projection.samples, np.full((4, 3), value))
        np.testing.assert_array_equal(projection.is_good, np.full(4, value < 0.45))


def test_cross_pair_batches_score_each_pair_with_its_own_rows() -> None:
    """A scorer receives the rows of one pair only, so cross-pair batches keep its scores."""

    def violated(samples: np.ndarray) -> DesignEvaluation:
        """Return a violation of 1 and no physical requirements for each row."""
        return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    def share_of_rows(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Return each violation divided by the sum of the violations of the received rows."""
        del weights
        return deficits[:, 0] / deficits[:, 0].sum()

    box = Box(np.zeros(3), np.ones(3))
    for batch in (False, True):
        projections = evaluate_selective_projection(
            violated,
            box,
            box,
            number_samples=2,
            rng=1,
            performance_scoring=DeficitScoringPolicy(score_bad=share_of_rows),
            batch_across_pairs=batch,
        )
        assert len(projections) == 3
        for projection in projections:
            # Each row violates by 1, so two rows per pair give each row the share 0.5.
            np.testing.assert_array_equal(projection.score, [0.5, 0.5])


@pytest.mark.parametrize("batch_across_pairs", [False, True])
@pytest.mark.parametrize("dimension, desired_pairs", [(3, ()), (1, None)])
def test_empty_pair_selection_returns_no_projections(
    batch_across_pairs: bool, dimension: int, desired_pairs: tuple[tuple[int, int], ...] | None
) -> None:
    """An empty pair selection returns an empty tuple in both batching modes."""
    box = Box(np.zeros(dimension), np.ones(dimension))
    assert (
        evaluate_selective_projection(
            BatchEvaluator(),
            box,
            box,
            desired_pairs=desired_pairs,
            batch_across_pairs=batch_across_pairs,
        )
        == ()
    )


def test_invalid_projection_layout_fails_before_evaluation() -> None:
    """An invalid plot layout raises before any model evaluation."""

    def evaluate(samples: np.ndarray) -> Never:
        """Fail if an invalid layout reaches the model."""
        raise AssertionError("evaluator should not run")

    with pytest.raises(ValueError, match="plot_grid"):
        plot_selective_projection(
            evaluate, Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), plot_grid=(0, 1)
        )
    with pytest.raises(ValueError, match="axes"):
        plot_selective_projection(evaluate, Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), axes=[])


def test_invalid_projection_scoring_policy_rejects_before_evaluator_work() -> None:
    """A malformed scoring policy raises before any model evaluation."""

    class Evaluator:
        """Fail on any evaluation."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Fail if an invalid scoring policy reaches the model."""
            raise AssertionError("unexpected evaluation")

    with pytest.raises(TypeError, match="performance_scoring"):
        evaluate_selective_projection(
            Evaluator(), Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), performance_scoring={}
        )


def test_selective_projection_rejects_sampling_options_without_a_sampler() -> None:
    """Sampling options without a sampler raise instead of being ignored."""

    def evaluate(samples: np.ndarray) -> Never:
        """Fail if a sample reaches the model."""
        raise AssertionError("evaluator should not run")

    box = Box([0, 0], [1, 1])
    # The uniform default draw takes no keywords, so the option would change nothing.
    with pytest.raises(ValueError, match="sampling_options requires sampling_method"):
        evaluate_selective_projection(evaluate, box, box, sampling_options={"value": 0.2}, rng=0)


def test_projection_rejects_complex_sampler_output_without_discarding_imaginary_data() -> None:
    """Complex sampler output raises instead of losing its imaginary part."""

    class Evaluator:
        """Fail on any evaluation."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Fail if complex samples reach the model."""
            raise AssertionError("unexpected evaluation")

    def sampler(box: Box, number_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Return a complex sample matrix."""
        return np.full((number_samples, box.dimension), 0.5 + 0j)

    with pytest.raises(ValueError, match="real"):
        evaluate_selective_projection(
            Evaluator(),
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            sampling_method=sampler,
            number_samples=2,
        )


def test_custom_sampler_and_active_status_control_projection_labels() -> None:
    """A custom sampler and the performance mask set the labels; physical checks stay mandatory."""

    def sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
        *,
        value: float,
    ) -> np.ndarray:
        """Return count three-variable rows with the constant coordinate value."""
        del rng
        assert box.dimension == 3
        return np.full((count, 3), value)

    (projection,) = evaluate_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 2),),
        number_samples=5,
        sampling_method=sampler,
        sampling_options={"value": 0.2},
        performance_active=np.array([False, True]),
        marker_colors_criterion="worst",
        rng=np.random.default_rng(2),
    )

    # Every sample is 0.2: the physical deficit 0.2 is a violation,
    # and only the second performance column (deficit 0.2) is active.
    np.testing.assert_allclose(projection.samples, 0.2, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(projection.is_good, False)
    np.testing.assert_array_equal(projection.is_feasible, False)
    np.testing.assert_array_equal(projection.requirement_violated, 2)


def test_positive_physical_deficit_always_gives_an_infeasible_row() -> None:
    """A positive physical deficit makes a row infeasible when no performance column is active."""

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return a performance violation of 1 and a physical violation of 0.5."""
        count = len(samples)
        return DesignEvaluation(np.ones((count, 1)), np.full((count, 1), 0.5))

    box = Box([0, 0], [1, 1])
    (projection,) = evaluate_selective_projection(
        evaluate, box, box, number_samples=2, performance_active=[False]
    )
    np.testing.assert_array_equal(projection.is_good, True)
    np.testing.assert_array_equal(projection.is_feasible, False)
    np.testing.assert_array_equal(projection.model_rejected, False)
    np.testing.assert_allclose(projection.physical_feasibility_deficit, 0.5, atol=1e-12)


def test_projection_sampler_receives_the_generator_as_third_positional_argument() -> None:
    """A custom sampler receives the box, the row count, and the generator as positional inputs."""

    def sampler(box: Box, count: int, rng: np.random.Generator, /) -> np.ndarray:
        """Draw count uniform designs from the box with the positional generator."""
        return box.lower + rng.uniform(size=(count, box.dimension)) * (box.upper - box.lower)

    (projection,) = evaluate_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 2),),
        number_samples=6,
        sampling_method=sampler,
        rng=np.random.default_rng(4),
    )
    assert projection.samples.shape == (6, 3)
    assert np.all(np.abs(projection.samples[:, [0, 2]]) <= 1.0)
    assert np.all(np.abs(projection.samples[:, 1]) <= 0.25)


def test_selective_projection_preserves_controlled_points() -> None:
    """A selective projection plot draws the sampled points at their coordinates."""

    result = plot_selective_projection(
        BatchEvaluator(),
        Box(-np.full(2, 0.25), np.full(2, 0.25)),
        Box(-np.ones(2), np.ones(2)),
        desired_pairs=((0, 1),),
        number_samples=2,
        sampling_method=lambda box, count, rng, **options: np.array([[-0.2, -0.2], [0.2, 0.2]]),
        rng=np.random.default_rng(6),
    )
    projection_figure, projections = result.figure, result.projections
    assert len(projections) == 1
    np.testing.assert_allclose(projections[0].samples, [[-0.2, -0.2], [0.2, 0.2]], atol=1e-12)
    offsets = np.concatenate(
        [
            np.asarray(artist.get_offsets())
            for axes in projection_figure.axes
            for artist in axes.collections
            if hasattr(artist, "get_offsets") and artist.get_offsets().size
        ]
    )
    expected = np.array([[-0.2, -0.2], [0.2, 0.2]])
    matches = np.all(
        np.isclose(offsets[:, None, :], expected[None, :, :], rtol=0, atol=1e-12), axis=2
    )
    assert np.all(matches.any(axis=0))
    assert np.all(matches.any(axis=1))
    plt.close(projection_figure)


def test_bottom_up_mapping_requires_and_applies_measure_limits() -> None:
    """A mapping input requires measure limits and applies them to each requirement group."""

    solution = Box(np.full(2, -0.25), np.full(2, 0.25))
    design = Box(-np.ones(2), np.ones(2))
    with np.testing.assert_raises_regex(ValueError, "performance measure limits"):
        evaluate_selective_projection(
            ProjectionMapping(),
            solution,
            design,
            desired_pairs=((0, 1),),
            number_samples=4,
        )

    (projection,) = evaluate_selective_projection(
        ProjectionMapping(),
        solution,
        design,
        desired_pairs=((0, 1),),
        number_samples=2,
        sampling_method=lambda box, count, rng, **options: np.array([[0.25, 0.0], [0.75, 0.0]]),
        performance_measure_lower_limit=-np.inf,
        performance_measure_upper_limit=0.5,
        physical_feasibility_lower_limit=0.0,
        physical_feasibility_upper_limit=1.0,
    )
    np.testing.assert_array_equal(projection.is_good, [True, False])
    np.testing.assert_array_equal(projection.is_feasible, True)
    np.testing.assert_allclose(projection.performance_measure, [[0.25], [0.75]], atol=1e-12)
    np.testing.assert_allclose(
        projection.physical_feasibility_measure, [[0.25], [0.75]], atol=1e-12
    )
    np.testing.assert_allclose(projection.performance_deficit, [[-0.5], [0.5]], atol=1e-12)
    np.testing.assert_allclose(
        projection.physical_feasibility_deficit, [[-0.25], [-0.25]], atol=1e-12
    )
    assert projection.performance_deficit is not None
    assert projection.physical_feasibility_deficit is not None
    assert projection.performance_active is not None
    for array in (
        projection.samples,
        projection.performance_measure,
        projection.performance_deficit,
        projection.performance_active,
    ):
        assert array is not None
        assert not array.flags.writeable


def test_projection_scores_obey_inactive_requirement_masks() -> None:
    """An inactive violated requirement gives a good row with a nonpositive score."""

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return a performance violation of 1 and no physical requirements."""
        return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    (projection,) = evaluate_selective_projection(
        evaluate,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=2,
        performance_active=[False],
    )
    assert np.all(projection.is_good)
    assert np.all(projection.score <= 0)


@pytest.mark.parametrize(
    "performance,physical,mask,expected",
    [
        ([[-3, -12]], [[-5, -20]], [True, False], -3.0),
        ([[0, -12]], [[-5, -20]], [True, False], 0.0),
        ([[-3, -12]], [[-5, -20]], [False, False], -1.0),
    ],
)
def test_projection_masks_preserve_active_margins_and_raw_deficits(
    performance: list[list[float]], physical: list[list[float]], mask: list[bool], expected: float
) -> None:
    """Inactive performance requirements are neutral in the score, and the raw deficits stay."""

    class Evaluator:
        """Return the parameterized deficit rows for every sample."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Repeat the parameterized performance and physical rows for each sample."""
            return DesignEvaluation(
                np.repeat(performance, len(samples), axis=0),
                np.repeat(physical, len(samples), axis=0),
            )

    (projection,) = evaluate_selective_projection(
        Evaluator(),
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=2,
        performance_active=mask,
    )
    np.testing.assert_allclose(projection.score, [expected, expected], atol=1e-12)
    assert np.all(projection.is_good) and np.all(projection.is_feasible)
    np.testing.assert_allclose(
        projection.performance_deficit, np.repeat(performance, 2, axis=0), atol=1e-12
    )
    np.testing.assert_allclose(
        projection.physical_feasibility_deficit, np.repeat(physical, 2, axis=0), atol=1e-12
    )


def test_projection_scoring_policy_changes_score_and_preserves_violation_identity() -> None:
    """A custom scoring policy changes the score but not the violated-requirement labels."""

    class Evaluator:
        """Supply one violated requirement and one disabled requirement column."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the performance deficits [2, 100] per row and no physical requirements."""
            return DesignEvaluation(
                np.tile([2.0, 100.0], (len(samples), 1)), np.empty((len(samples), 0))
            )

    (projection,) = evaluate_selective_projection(
        Evaluator(),
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=2,
        performance_active=[True, False],
        performance_scoring=DeficitScoringPolicy(deficit_weight=3),
    )
    np.testing.assert_allclose(projection.score, [6, 6], atol=1e-12)
    assert not np.any(projection.is_good)
    assert np.all(projection.requirement_violated == 1)


@pytest.mark.parametrize("size", [0, 1])
def test_projection_empty_and_fully_disabled_channels_keep_neutral_score(size: int) -> None:
    """Absent or fully disabled performance requirements give the neutral good score -1."""

    class Evaluator:
        """Expose zero or one disabled performance violation and no physical requirement."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return size performance columns of 9 and no physical requirements."""
            return DesignEvaluation(np.full((len(samples), size), 9.0), np.empty((len(samples), 0)))

    (projection,) = evaluate_selective_projection(
        Evaluator(),
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=2,
        performance_active=np.zeros(size, dtype=bool),
    )
    np.testing.assert_allclose(projection.score, [-1, -1], atol=1e-12)
    assert np.all(projection.is_good) and np.all(projection.is_feasible)


@pytest.mark.parametrize("retain_full_evidence", [False, True])
@pytest.mark.parametrize("marker_colors_criterion", ["worst", "random"])
def test_inactive_requirements_preserve_explicit_model_rejection(
    retain_full_evidence: bool, marker_colors_criterion: Literal["worst", "random"]
) -> None:
    """Inactive performance masks keep explicit model rejection in both deficit groups."""

    class Evaluator:
        """Return independent performance and physical rejection in controlled rows."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return performance [inf, -1, 2] and physical [-1, inf, 2] for three rows."""
            return DesignEvaluation([[np.inf], [-1.0], [2.0]], [[-1.0], [np.inf], [2.0]])

    box = Box([0, 0], [1, 1])
    points = np.array([[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]])
    (projection,) = evaluate_selective_projection(
        Evaluator(),
        box,
        box,
        number_samples=3,
        sampling_method=lambda *args, **kwargs: points,
        performance_active=[False],
        retain_full_evidence=retain_full_evidence,
        marker_colors_criterion=marker_colors_criterion,
    )
    np.testing.assert_array_equal(projection.is_good, [False, True, True])
    # Row three keeps its finite physical violation 2: physical feasibility has no mask.
    np.testing.assert_array_equal(projection.is_feasible, [True, False, False])
    np.testing.assert_array_equal(projection.model_rejected, [True, True, False])
    np.testing.assert_array_equal(projection.requirement_violated, [0, 0, 0])
    assert np.isposinf(projection.score[0])
    np.testing.assert_allclose(projection.score[1:], [-1, -1], atol=1e-12)

    figure = Figure()
    try:
        axes = figure.subplots()
        artists = plot_projection(axes, projection)
        rendered = np.concatenate([np.asarray(artist.get_offsets()) for artist in artists])
        # Tolerant row matching allows a different artist grouping or rendering order.
        matches = np.all(
            np.isclose(rendered[:, None, :], points[None, :, :], rtol=0, atol=1e-12), axis=2
        )
        assert matches.any(axis=0).all()
        assert matches.any(axis=1).all()
    finally:
        figure.clear()


def test_rejected_physical_prediction_has_no_ordinary_requirement_category() -> None:
    """A physical +inf rejection makes the row infeasible and adds no violation index."""

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return a satisfied performance deficit and a rejected physical prediction."""
        count = len(samples)
        return DesignEvaluation(-np.ones((count, 1)), np.full((count, 1), np.inf))

    box = Box([0, 0], [1, 1])
    (projection,) = evaluate_selective_projection(evaluate, box, box, number_samples=2)
    assert np.all(projection.model_rejected)
    assert np.all(projection.is_good)
    assert not np.any(projection.is_feasible)
    assert np.all(projection.requirement_violated == 0)
    np.testing.assert_allclose(projection.score, [-1, -1], atol=1e-12)


@pytest.mark.parametrize("retain_full_evidence", [False, True])
def test_projection_draws_model_rejection_as_its_own_category(
    retain_full_evidence: bool,
) -> None:
    """The plot draws model rejection apart from the red rings of physical infeasibility."""
    points = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Return good, performance-bad, physically infeasible, and model-rejected rows."""
        return DesignEvaluation([[-1.0], [1.0], [-1.0], [np.inf]], [[-1.0], [-1.0], [1.0], [-1.0]])

    box = Box([0, 0], [1, 1])
    (projection,) = evaluate_selective_projection(
        evaluator,
        box,
        box,
        number_samples=4,
        sampling_method=lambda *args, **kwargs: points,
        retain_full_evidence=retain_full_evidence,
    )
    np.testing.assert_array_equal(projection.is_good, [True, False, True, False])
    np.testing.assert_array_equal(projection.is_feasible, [True, True, False, True])
    np.testing.assert_array_equal(projection.model_rejected, [False, False, False, True])
    np.testing.assert_array_equal(projection.requirement_violated, [0, 1, 0, 0])

    figure = Figure()
    try:
        artists = plot_projection(figure.subplots(), projection)
        row_groups: list[tuple[np.ndarray, np.ndarray]] = []
        for artist in artists:
            offsets = np.asarray(artist.get_offsets())
            matches = np.all(
                np.isclose(offsets[:, None, :], points[None, :, :], rtol=0, atol=1e-12), axis=2
            )
            assert matches.any(axis=1).all()
            # An open ring carries its color on the edge, a filled marker on the face.
            colors = artist.get_facecolors()
            row_groups.append(
                (matches.any(axis=0), colors if len(colors) else artist.get_edgecolors())
            )
        # The rejected row satisfies its physical requirement, so it gets the rejection color,
        # not the red rings of physical infeasibility.
        expected_groups = {
            "infeasible": ([False, False, True, False], to_rgba(INFEASIBLE_RING_COLOR)),
            "rejected": ([False, False, False, True], to_rgba(NEUTRAL_COLOR)),
        }
        for membership_expected, color in expected_groups.values():
            matching = [
                colors
                for membership, colors in row_groups
                if np.array_equal(membership, membership_expected)
            ]
            assert len(matching) == 1
            np.testing.assert_allclose(matching[0], [color], rtol=0, atol=1e-12)
        for expected in ([True, False, False, False], [False, True, False, False]):
            assert any(np.array_equal(membership, expected) for membership, _ in row_groups)
    finally:
        figure.clear()


class _RejectingEvaluator:
    """Return one performance column and reject two regions with +inf."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return x - 0.5, or +inf when x < 0.1 or y > 0.8, and the physical deficit y - 0.9."""
        ordinary = samples[:, :1] - 0.5
        ordinary[(samples[:, 0] < 0.1) | (samples[:, 1] > 0.8)] = np.inf
        return DesignEvaluation(ordinary, samples[:, 1:2] - 0.9)


def _controlled_rows(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return the first count of four rows: good, violation, and two rejected rows."""
    del box, rng
    return np.array([[0.3, 0.5], [0.7, 0.5], [0.05, 0.5], [0.3, 0.85]])[:count]


@pytest.mark.parametrize("route", ["plotting", "xray"])
def test_controlled_projection_rows_receive_the_documented_rejection_labels(route: str) -> None:
    """The general projection and the X-Ray session give the same rejection labels."""
    solution, design = Box([0.25, 0.25], [0.75, 0.75]), Box([0.0, 0.0], [1.0, 1.0])
    if route == "plotting":
        (projection,) = evaluate_selective_projection(
            _RejectingEvaluator(),
            solution,
            design,
            number_samples=4,
            sampling_method=_controlled_rows,
        )
    else:
        domain = XRayDomain(
            _RejectingEvaluator(),
            (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
            (QuantityOfInterest("q", upper=1),),
            number_samples_per_plot=4,
            sampling_method=_controlled_rows,
        )
        (projection,) = (
            XRaySession(domain).compute_projections(rng=np.random.default_rng(5)).projections
        )
    np.testing.assert_allclose(
        projection.samples, [[0.3, 0.5], [0.7, 0.5], [0.05, 0.5], [0.3, 0.85]], atol=1e-12
    )
    # Rows: good, ordinary violation, explicit rejection (x < 0.1), out-of-range (y > 0.8).
    np.testing.assert_array_equal(projection.model_rejected, [False, False, True, True])
    np.testing.assert_array_equal(projection.requirement_violated, [0, 1, 0, 0])
    np.testing.assert_array_equal(projection.is_good, [True, False, False, False])


def test_projection_plot_exposes_requirement_colors_intervals_and_navigation() -> None:
    """A projection plot applies requirement colors, interval and label options, and navigation."""

    (projection,) = evaluate_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(2, -0.25), np.full(2, 0.25)),
        Box(-np.ones(2), np.ones(2)),
        desired_pairs=((0, 1),),
        number_samples=3,
        sampling_method=lambda box, count, rng, **options: np.array(
            [[0.5, -0.5], [-0.5, 0.5], [-0.5, -0.5]]
        ),
        rng=np.random.default_rng(3),
    )
    figure, axes = plt.subplots()
    artists = plot_projection(
        axes,
        projection,
        axes_labels=("first", "second"),
        requirement_colors=("red", "blue"),
        interval_options={"alpha": 0.4},
        axis_label_options={"fontsize": 9},
        fix_navigation=True,
    )

    assert artists
    assert axes.get_xlabel() == "first"
    assert axes.get_ylabel() == "second"
    assert not axes.get_navigate()
    assert axes.xaxis.label.get_fontsize() == pytest.approx(9, abs=1e-12)
    assert axes.yaxis.label.get_fontsize() == pytest.approx(9, abs=1e-12)
    point_colors = {}
    for collection in axes.collections:
        # A filled mark carries its color on the face, an open mark on the edge.
        colors = collection.get_facecolors()
        if not len(colors):
            colors = collection.get_edgecolors()
        if hasattr(collection, "get_offsets") and len(colors):
            for index, point in enumerate(collection.get_offsets()):
                point_colors[tuple(point)] = colors[0 if len(colors) == 1 else index]
    np.testing.assert_allclose(point_colors[(0.5, -0.5)], to_rgba("red"), atol=1e-12)
    np.testing.assert_allclose(point_colors[(-0.5, 0.5)], to_rgba("blue"), atol=1e-12)
    attached = (*axes.lines, *axes.patches, *axes.collections)
    assert all(artist in attached for artist in artists)
    assert any(artist.get_alpha() == pytest.approx(0.4, abs=1e-12) for artist in attached)
    plt.close(figure)


def test_selective_projection_preserves_shared_axes_labels_from_options() -> None:
    """Axis labels given in projection_options replace the generic labels."""

    result = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 1), (0, 2)),
        number_samples=5,
        rng=np.random.default_rng(4),
        projection_options={"axes_labels": ("shared x", "shared y")},
    )
    figure, projections = result.figure, result.projections
    axes = figure.axes
    assert len(projections) == 2
    for subplot in axes:
        assert subplot.get_xlabel() == "shared x"
        assert subplot.get_ylabel() == "shared y"
    plt.close(figure)


def test_selective_projection_slices_per_pair_axes_labels() -> None:
    """Each variable pair gets the axis labels of its own variables."""

    result = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 1), (0, 2)),
        number_samples=5,
        rng=np.random.default_rng(5),
        axes_labels=("var 0", "var 1", "var 2"),
        columns=2,
    )
    figure, projections = result.figure, result.projections
    assert len(projections) == 2
    first_axes, second_axes = figure.axes[0], figure.axes[1]
    assert first_axes.get_xlabel() == "var 0"
    assert first_axes.get_ylabel() == "var 1"
    assert second_axes.get_xlabel() == "var 0"
    assert second_axes.get_ylabel() == "var 2"
    plt.close(figure)


def test_selective_projection_defaults_to_generic_labels_when_unset() -> None:
    """Without caller labels, each plot gets distinct one-based x_i axis labels."""

    result = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(2, -0.25), np.full(2, 0.25)),
        Box(-np.ones(2), np.ones(2)),
        desired_pairs=((0, 1),),
        number_samples=5,
        rng=np.random.default_rng(6),
    )
    figure, projections = result.figure, result.projections
    assert len(projections) == 1
    (subplot,) = figure.axes
    assert subplot.has_data()
    # One-based variable names, as in the other DesignOptPy figures: x_1 and x_2.
    assert "1" in subplot.get_xlabel()
    assert "2" in subplot.get_ylabel()
    assert subplot.get_xlabel() != subplot.get_ylabel()
    plt.close(figure)


def test_selective_projection_reuses_axes_and_returns_provenance() -> None:
    """A selective projection plot reuses caller axes and returns the initial generator state."""

    figure, axes = plt.subplots(1, 2)
    generator = np.random.default_rng(23)
    initial_state = generator.bit_generator.state
    result = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 1), (0, 2)),
        number_samples=5,
        rng=generator,
        axes=axes,
        plot_grid=(1, 2),
    )

    assert isinstance(result, SelectiveProjectionPlotResult)
    assert result.figure is figure
    assert result.axes == tuple(axes)
    assert result.initial_rng_state == initial_state
    assert result.plot_options["plot_grid"] == (1, 2)
    plt.close(figure)


def test_selective_projection_legend_names_the_good_class_without_good_samples() -> None:
    """The figure legend names the good designs, with their configured label, without any."""

    def all_bad(samples: np.ndarray) -> DesignEvaluation:
        """Return the deficit 1 at every sample and no physical requirements."""
        return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    for projection_options, label in (
        (None, "good design"),
        ({"valid_options": {"label": "acceptable design"}}, "acceptable design"),
    ):
        result = plot_selective_projection(
            all_bad,
            Box(np.full(3, -0.25), np.full(3, 0.25)),
            Box(-np.ones(3), np.ones(3)),
            number_samples=5,
            rng=3,
            projection_options=projection_options,
        )
        try:
            texts = [text.get_text() for legend in result.figure.legends for text in legend.texts]
            assert texts[0] == label
        finally:
            plt.close(result.figure)


def test_selective_projection_note_counts_the_samples_inside_the_box() -> None:
    """A note counts, per panel, the samples inside the box and the bad samples among them."""

    def bad_right(samples: np.ndarray) -> DesignEvaluation:
        """Return a deficit equal to the first coordinate: bad where it is positive."""
        return DesignEvaluation(samples[:, :1].copy(), np.empty((len(samples), 0)))

    box = Box(np.full(3, -0.5), np.full(3, 0.5))
    result = plot_selective_projection(
        bad_right, box, Box(-np.ones(3), np.ones(3)), number_samples=40, rng=5
    )
    try:
        inside, bad = [], []
        for projection in result.projections:
            x, y = projection.dimensions
            shown = projection.samples[:, [x, y]]
            held = np.all((shown >= -0.5) & (shown <= 0.5), axis=1)
            inside.append(str(np.count_nonzero(held)))
            bad.append(str(np.count_nonzero(held & ~projection.is_good)))
        lines = [
            line
            for legend in result.figure.legends
            for text in legend.texts
            for line in text.get_text().split("\n")
        ]
        expected = (
            f"samples inside the solution box, by panel: {', '.join(inside)}; "
            f"bad among them: {', '.join(bad)}"
        )
        assert expected in lines
    finally:
        plt.close(result.figure)


def test_selective_projection_provenance_replays_cross_pair_batches() -> None:
    """The returned generator state and options repeat a batched random-marker plot."""

    def violated_twice(samples: np.ndarray) -> DesignEvaluation:
        """Return a violation of 1 for two requirements and no physical requirements."""
        return DesignEvaluation(np.ones((len(samples), 2)), np.empty((len(samples), 0)))

    # Every row violates both requirements, so the random criterion draws a marker per row.
    box = Box(np.zeros(3), np.ones(3))
    result = plot_selective_projection(
        violated_twice,
        box,
        box,
        number_samples=5,
        rng=7,
        marker_colors_criterion="random",
        batch_across_pairs=True,
    )
    try:
        generator = np.random.default_rng()
        generator.bit_generator.state = {
            key: dict(value) if isinstance(value, Mapping) else value
            for key, value in result.initial_rng_state.items()
        }
        replayed = evaluate_selective_projection(
            violated_twice, box, box, rng=generator, **result.evaluation_options
        )
    finally:
        plt.close(result.figure)
    assert len(replayed) == 3
    for original, again in zip(result.projections, replayed, strict=True):
        np.testing.assert_array_equal(again.samples, original.samples)
        np.testing.assert_array_equal(again.requirement_violated, original.requirement_violated)


def test_random_markers_leave_the_projection_samples_unchanged() -> None:
    """Random markers keep the samples and do not depend on batch_across_pairs."""

    def violated_twice(samples: np.ndarray) -> DesignEvaluation:
        """Return a violation of 1 for two requirements and no physical requirements."""
        return DesignEvaluation(np.ones((len(samples), 2)), np.empty((len(samples), 0)))

    # Every row violates both requirements: the random criterion draws one marker per row,
    # and the worst criterion draws none. The marker stream does not advance the sampler.
    box = Box(np.zeros(3), np.ones(3))
    worst = evaluate_selective_projection(violated_twice, box, box, number_samples=5, rng=7)
    per_pair, batched = (
        evaluate_selective_projection(
            violated_twice,
            box,
            box,
            number_samples=5,
            rng=7,
            marker_colors_criterion="random",
            batch_across_pairs=batch,
        )
        for batch in (False, True)
    )
    assert len(worst) == len(per_pair) == len(batched) == 3
    for reference, random_pair, batched_pair in zip(worst, per_pair, batched, strict=True):
        np.testing.assert_array_equal(random_pair.samples, reference.samples)
        np.testing.assert_array_equal(batched_pair.samples, reference.samples)
        np.testing.assert_array_equal(
            batched_pair.requirement_violated, random_pair.requirement_violated
        )
    markers = np.concatenate([item.requirement_violated for item in per_pair])
    # The fifteen random markers select both requirements.
    assert set(markers.tolist()) == {1, 2}


@pytest.mark.parametrize("batch_size", [1, 2, 7])
def test_affine_channels_are_chunk_invariant(batch_size: int) -> None:
    """The evaluation batch size does not change raw measures, deficits, or labels."""
    (projection,) = evaluate_selective_projection(
        _analytic,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=7,
        maximum_evaluation_batch_size=batch_size,
        rng=np.random.default_rng(12),
    )
    np.testing.assert_allclose(
        projection.performance_deficit, projection.samples[:, :1] - 0.5, atol=1e-12
    )
    np.testing.assert_allclose(
        projection.performance_measure, 2 * projection.samples[:, :1] + 3, atol=1e-12
    )
    np.testing.assert_array_equal(projection.is_good, projection.samples[:, 0] <= 0.5)


def test_canceling_raw_channel_rows_fail_before_aggregation() -> None:
    """Too few raw metadata rows in one batch raise and cannot cancel extra rows in another."""

    def malformed(samples: np.ndarray) -> DesignEvaluation:
        """Return one metadata row for a two-row batch and two rows otherwise."""
        rows = 1 if len(samples) == 2 else 2
        return DesignEvaluation(
            samples[:, :1] - 0.5,
            np.empty((len(samples), 0)),
            {"performance_measure": np.zeros((rows, 1))},
        )

    with pytest.raises(ValueError, match="performance_measure"):
        evaluate_selective_projection(
            malformed,
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            number_samples=3,
            maximum_evaluation_batch_size=2,
        )


def test_projection_batches_keep_every_evaluator_metadata_field() -> None:
    """Batch aggregation keeps a custom metadata field of each batch, in order."""

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return x - 0.5 and the custom metadata prediction_standard_deviation = 10*x."""
        return DesignEvaluation(
            samples[:, :1] - 0.5,
            np.empty((len(samples), 0)),
            {"prediction_standard_deviation": 10 * samples[:, :1]},
        )

    (projection,) = evaluate_selective_projection(
        evaluate,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=3,
        maximum_evaluation_batch_size=1,
        rng=np.random.default_rng(8),
    )
    metadata = projection.evaluation_metadata
    assert isinstance(metadata, Mapping)
    assert metadata["chunk_lengths"] == (1, 1, 1)
    batches = metadata["batch_metadata"]
    assert len(batches) == 3
    for row, batch in enumerate(batches):
        np.testing.assert_allclose(
            batch["prediction_standard_deviation"], 10 * projection.samples[row : row + 1, :1]
        )


@pytest.mark.parametrize("function", [evaluate_selective_projection, plot_selective_projection])
def test_projection_total_sample_cap_rejects_before_sampling(
    function: Callable[..., tuple[ProjectionEvaluation, ...] | SelectiveProjectionPlotResult],
) -> None:
    """A request above maximum_total_samples raises before sampling or figure creation."""

    def forbidden(*args: object, **kwargs: object) -> Never:
        """Fail if a rejected request reaches sampling or evaluation."""
        raise AssertionError("a rejected request must not sample or evaluate")

    box = Box(np.zeros(3), np.ones(3))
    prior = set(plt.get_fignums())
    with pytest.raises(ValueError, match="maximum_total_samples"):
        function(
            forbidden,
            box,
            box,
            number_samples=5,
            maximum_total_samples=14,
            sampling_method=forbidden,
        )
    assert set(plt.get_fignums()) == prior


def test_reduced_evidence_is_honest_and_renders_nonfirst_pair() -> None:
    """Reduced evidence keeps only plotted coordinates and reports raw arrays as unavailable."""
    result = plot_selective_projection(
        _analytic,
        Box([0, 10, 100], [1, 20, 200]),
        Box([0, 10, 100], [1, 20, 200]),
        desired_pairs=((1, 2),),
        number_samples=3,
        retain_full_evidence=False,
        maximum_evaluation_batch_size=1,
    )
    figure, projections = result.figure, result.projections
    try:
        (projection,) = projections
        assert projection.samples_are_projected
        assert projection.performance_measure is None
        assert projection.performance_deficit is None
        assert projection.evaluation_metadata is None
        assert np.all((projection.samples[:, 0] >= 10) & (projection.samples[:, 0] <= 20))
        assert np.all((projection.samples[:, 1] >= 100) & (projection.samples[:, 1] <= 200))
        figure.canvas.draw()
    finally:
        plt.close(figure)


def test_repeated_projection_export_preserves_existing_bytes(tmp_path: Path) -> None:
    """A second save into the same folder adds a numbered file and keeps the first file."""

    def save() -> None:
        """Render and save one selective projection figure into the shared folder."""
        plot_selective_projection(
            _analytic,
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            number_samples=2,
            save_folder=tmp_path,
            save_options={"dpi": 50},
            close_after_saving=True,
        )

    save()
    (first,) = tmp_path.rglob("*.png")
    before = first.read_bytes()
    save()
    paths = tuple(tmp_path.rglob("*.png"))
    assert len(paths) == 2
    assert len({path.resolve() for path in paths}) == 2
    assert first.read_bytes() == before


@pytest.mark.parametrize(
    ("stage", "error", "message"),
    [
        ("evaluation", RuntimeError, "controlled evaluation failure"),
        ("render", AttributeError, "invalid_artist_option"),
        ("formatter", RuntimeError, "controlled formatter failure"),
        ("save", ValueError, "got 'unsupported'"),
    ],
)
def test_owned_projection_failure_releases_created_figure(
    stage: str, error: type[Exception], message: str, tmp_path: Path
) -> None:
    """A failure in evaluation, rendering, formatting, or saving closes the figure it created."""
    prior = set(plt.get_fignums())
    # New figures open at each callback. The evaluation runs before every failing stage.
    open_in_callbacks: list[set[int]] = []

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Return good rows, or raise in the evaluation stage."""
        open_in_callbacks.append(set(plt.get_fignums()) - prior)
        if stage == "evaluation":
            raise RuntimeError("controlled evaluation failure")
        return DesignEvaluation(np.zeros((len(samples), 1)), np.empty((len(samples), 0)))

    def formatter(figure: Figure) -> Never:
        """Raise at the formatting step."""
        open_in_callbacks.append(set(plt.get_fignums()) - prior)
        raise RuntimeError("controlled formatter failure")

    options: dict[str, Path | Callable[[Figure], None] | dict[str, str | dict[str, int]]] = {}
    if stage == "render":
        options["projection_options"] = {"valid_options": {"invalid_artist_option": 1}}
    elif stage == "formatter":
        options["figure_formatter"] = formatter
    elif stage == "save":
        options["save_folder"] = tmp_path
        options["save_options"] = {"formats": "unsupported"}
    try:
        with pytest.raises(error, match=message):
            plot_selective_projection(
                evaluator, Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), number_samples=2, **options
            )
        assert open_in_callbacks
        assert all(len(created) == 1 for created in open_in_callbacks)
        assert set(plt.get_fignums()) == prior
    finally:
        for number in set(plt.get_fignums()) - prior:
            plt.close(number)


def test_projection_formatter_failure_preserves_borrowed_figure() -> None:
    """A formatter failure leaves a caller-owned figure open."""
    figure = plt.figure()

    def formatter(target: Figure) -> Never:
        """Raise after rendering into the caller-owned figure."""
        raise RuntimeError("controlled formatter failure")

    try:
        with pytest.raises(RuntimeError):
            plot_selective_projection(
                _analytic,
                Box([0, 0], [1, 1]),
                Box([0, 0], [1, 1]),
                number_samples=2,
                figure=figure,
                figure_formatter=formatter,
            )
        assert plt.fignum_exists(figure.number)
        figure.canvas.draw()
    finally:
        plt.close(figure)


def _three_overlapping_deficits(samples: np.ndarray) -> DesignEvaluation:
    """Return three performance deficits that many rows violate together."""
    first, second = samples[:, :1], samples[:, 1:2]
    deficits = np.hstack((first - 0.3, second - 0.3, first + second - 0.8))
    return DesignEvaluation(deficits, np.empty((len(samples), 0)))


def test_random_marker_colors_repeat_and_name_an_active_violation() -> None:
    """Seeded random markers repeat, name a violated requirement, and keep the samples."""

    def evaluate(criterion: Literal["worst", "random"]) -> ProjectionEvaluation:
        """Evaluate the one projection of the unit square with seed 7."""
        (record,) = evaluate_selective_projection(
            _three_overlapping_deficits,
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            number_samples=200,
            rng=7,
            marker_colors_criterion=criterion,
        )
        return record

    first, second, worst = evaluate("random"), evaluate("random"), evaluate("worst")
    np.testing.assert_array_equal(first.requirement_violated, second.requirement_violated)
    # The markers draw from their own stream, so the samples do not depend on the criterion.
    np.testing.assert_array_equal(first.samples, worst.samples)
    assert first.performance_deficit is not None
    bad = ~first.is_good
    marker = first.requirement_violated
    assert np.all(marker[~bad] == 0)
    assert np.all(first.performance_deficit[bad, marker[bad] - 1] > 0.0)
    # Rows with several violations do not always show the worst one.
    assert np.any(marker != worst.requirement_violated)
