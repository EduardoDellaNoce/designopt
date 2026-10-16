"""Test selective solution space projections.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from designopt.core import MappingResult
from designopt.sso.evaluation import DesignEvaluation
from designopt.sso.models import Box
from designopt.sso.plotting import (
    SelectiveProjectionPlotResult,
    evaluate_selective_projection,
    plot_projection,
    plot_selective_projection,
)


@pytest.fixture(autouse=True)
def _close_owned_figures() -> Iterator[None]:
    """Close this test's figures even if an assertion fails.

    This test fixture controls figure state around each test. Its cleanup after the test is
    teardown.
    """
    existing = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


class ProjectionEvaluator:
    """Return two performance requirements and one physical requirement."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Use each coordinate as a requirement deficit."""

        return DesignEvaluation(samples[:, :2], samples[:, :1])


class ProjectionMapping:
    """Return measures so the plotting interface must apply supplied limits."""

    def response(self, samples: np.ndarray) -> MappingResult:
        """Expose the first coordinate as performance and physical measures."""

        return MappingResult(samples[:, :1], samples[:, :1], None)


def test_custom_sampler_and_active_status_control_projection_labels() -> None:
    """Sampler results and independent requirement masks control projection labels."""

    def sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
        *,
        value: float,
    ) -> np.ndarray:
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
        physical_feasibility_active=np.array([False]),
        marker_colors_criterion="worst",
        rng=np.random.default_rng(2),
    )

    np.testing.assert_allclose(projection.samples, 0.2, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(projection.is_good, False)
    np.testing.assert_array_equal(projection.is_feasible, True)
    np.testing.assert_array_equal(projection.requirement_violated, 2)


def test_projection_sampler_receives_the_generator_as_third_positional_argument() -> None:
    """A custom sampler gets the projection box, the row count, and the caller's generator."""

    def sampler(box: Box, count: int, rng: np.random.Generator, /) -> np.ndarray:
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


def test_projection_plot_exposes_requirement_colors_intervals_and_navigation() -> None:
    """Projection rendering applies requirement-specific colors and supplied plot controls."""

    (projection,) = evaluate_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(2, -0.25), np.full(2, 0.25)),
        Box(-np.ones(2), np.ones(2)),
        desired_pairs=((0, 1),),
        number_samples=3,
        sampling_method=lambda box, count, rng, **options: np.array(
            [[0.5, -0.5], [-0.5, 0.5], [-0.5, -0.5]]
        ),
        physical_feasibility_active=np.array([False]),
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
        if hasattr(collection, "get_offsets") and len(collection.get_facecolors()):
            colors = collection.get_facecolors()
            for index, point in enumerate(collection.get_offsets()):
                point_colors[tuple(point)] = colors[0 if len(colors) == 1 else index]
    np.testing.assert_allclose(point_colors[(0.5, -0.5)], to_rgba("red"), atol=1e-12)
    np.testing.assert_allclose(point_colors[(-0.5, 0.5)], to_rgba("blue"), atol=1e-12)
    attached = (*axes.lines, *axes.patches, *axes.collections)
    assert all(artist in attached for artist in artists)
    assert any(artist.get_alpha() == pytest.approx(0.4, abs=1e-12) for artist in attached)
    plt.close(figure)


def test_selective_projection_preserves_shared_axes_labels_from_options() -> None:
    """User labels supplied via projection_options survive the generic fallback."""

    figure, projections = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 1), (0, 2)),
        number_samples=5,
        rng=np.random.default_rng(4),
        projection_options={"axes_labels": ("shared x", "shared y")},
    )
    axes = figure.axes
    assert len(projections) == 2
    for subplot in axes:
        assert subplot.get_xlabel() == "shared x"
        assert subplot.get_ylabel() == "shared y"
    plt.close(figure)


def test_selective_projection_slices_per_pair_axes_labels() -> None:
    """Each variable pair receives its corresponding design-variable labels."""

    figure, projections = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 1), (0, 2)),
        number_samples=5,
        rng=np.random.default_rng(5),
        axes_labels=("var 0", "var 1", "var 2"),
        columns=2,
    )
    assert len(projections) == 2
    first_axes, second_axes = figure.axes[0], figure.axes[1]
    assert first_axes.get_xlabel() == "var 0"
    assert first_axes.get_ylabel() == "var 1"
    assert second_axes.get_xlabel() == "var 0"
    assert second_axes.get_ylabel() == "var 2"
    plt.close(figure)


def test_selective_projection_defaults_to_generic_labels_when_unset() -> None:
    """Without any caller-supplied labels the generic x{i} fallback still applies."""

    figure, projections = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(2, -0.25), np.full(2, 0.25)),
        Box(-np.ones(2), np.ones(2)),
        desired_pairs=((0, 1),),
        number_samples=5,
        rng=np.random.default_rng(6),
    )
    assert len(projections) == 1
    (subplot,) = figure.axes
    assert subplot.has_data()
    assert "0" in subplot.get_xlabel()
    assert "1" in subplot.get_ylabel()
    assert subplot.get_xlabel() != subplot.get_ylabel()
    plt.close(figure)


def test_bottom_up_mapping_requires_and_applies_measure_limits() -> None:
    """Direct mapping inputs apply supplied performance and physical measure limits."""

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
    assert projection.physical_feasibility_active is not None
    for array in (
        projection.samples,
        projection.performance_measure,
        projection.performance_deficit,
        projection.performance_active,
    ):
        assert array is not None
        assert not array.flags.writeable


def test_selective_projection_reuses_axes_and_returns_provenance() -> None:
    """Caller-owned layouts and initial random number generator (RNG) state remain available for
    composition.
    """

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
        return_result=True,
    )

    assert isinstance(result, SelectiveProjectionPlotResult)
    assert result.figure is figure
    assert result.axes == tuple(axes)
    assert result.initial_rng_state == initial_state
    assert result.plot_options["plot_grid"] == (1, 2)
    plt.close(figure)
