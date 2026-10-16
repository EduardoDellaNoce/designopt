"""Test projection geometry, export containment, and batch validation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from designopt.sso import (
    BatchCase,
    Box,
    BoxRunMetrics,
    ComponentSsoOptions,
    DesignEvaluation,
    OptimizationPhase,
    SamplingResult,
    optimize_components,
    plot_batch_box_metrics,
    plot_component_evolution,
    run_batch,
)
from designopt.sso._component_trimming import trim_components
from designopt.sso.box_plotting import plot_box
from designopt.sso.family import AssignmentScheme, optimize_box_product_family_exhaustive
from designopt.sso.plotting import (
    evaluate_selective_projection,
    plot_region,
    plot_selective_projection,
)
from designopt.sso.regions import ComponentLayout, PlanarRegion


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """Close figures created by the test even when a test assertion fails.

    This test fixture controls figure state around each test. Its cleanup after the test is
    teardown.
    """
    previous = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - previous:
            plt.close(number)


def test_custom_linewidth_reaches_one_dimensional_box_artist() -> None:
    """User line style overrides replace the one-dimensional defaults."""
    _, axis = plt.subplots()
    artists = plot_box(axis, Box([0], [1]), linewidth=3)
    assert artists[0].get_linewidth() == pytest.approx(3)


def test_region_dimension_order_controls_axis_orientation() -> None:
    """Reversing two coordinates also reverses their displayed spans."""
    region = PlanarRegion(Box([0, 0], [1, 10])).generated([[0, 0], [1, 10]])
    _, axis = plt.subplots()
    plot_region(axis, region, dimensions=(1, 0), step_size=0.25)
    assert axis.get_xlim()[1] > 9
    assert axis.get_ylim()[1] < 2


def test_projection_scores_obey_inactive_requirement_masks() -> None:
    """Inactive violations cannot contradict the returned goodness and score."""

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return an otherwise violated performance requirement."""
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


def test_invalid_projection_layout_fails_before_evaluation() -> None:
    """Invalid layout controls never trigger expensive model work."""

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Fail if invalid layout reaches the model boundary."""
        raise AssertionError("evaluator should not run")

    with pytest.raises(ValueError, match="plot_grid"):
        plot_selective_projection(
            evaluate, Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), plot_grid=(0, 1)
        )
    with pytest.raises(ValueError, match="axes"):
        plot_selective_projection(evaluate, Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), axes=[])


def test_initial_component_regions_must_stay_in_the_declared_domain() -> None:
    """A supplied region cannot evaluate an undeclared component coordinate."""
    with pytest.raises(ValueError, match="design space"):
        optimize_components(
            lambda x: x,
            (PlanarRegion(Box([2], [3])),),
            Box([0], [1]),
            ComponentLayout((np.array([0]),), 1),
        )


def test_supplied_family_bounds_must_restrict_variant_intersections() -> None:
    """Prepared assignment bounds cannot override the source variant domain."""
    with pytest.raises(ValueError, match="intersections"):
        optimize_box_product_family_exhaustive(
            lambda x, assignment: float(x[0]),
            np.array([[[0.0]], [[1.0]]]),
            assignment_schemes_by_component=((AssignmentScheme((0,)),),),
            assignment_bounds_by_component=(((np.array([2.0]), np.array([3.0])),),),
        )


def test_noop_component_trimming_uses_sampling_box_measure() -> None:
    """Unavailable geometric measure remains distinct from a zero-volume region."""
    result = trim_components(
        [[0.25], [0.75]],
        [True, True],
        np.empty((0, 1), dtype=int),
        [PlanarRegion(Box([0], [1]))],
        ComponentLayout((np.array([0]),), 1),
    )
    np.testing.assert_allclose(result.component_measure, [1.0], atol=1e-12)


def test_batch_entropy_seed_is_paired_across_cases() -> None:
    """An unseeded batch still uses one shared starting generator state."""

    def runner(*, evaluator: object, rng: np.random.Generator) -> np.ndarray:
        """Expose the stochastic design sample drawn by each case."""
        return rng.uniform(size=4)

    result = run_batch((BatchCase("base", "", {}), BatchCase("other", "base", {})), runner)
    np.testing.assert_allclose(result.runs[0].result, result.runs[1].result, atol=1e-12)


def test_batch_preflight_rejects_missing_references() -> None:
    """Broken comparison metadata is rejected before any case runs."""

    def runner(**kwargs: object) -> object:
        """Fail if invalid case metadata reaches execution."""
        raise AssertionError("runner should not run")

    with pytest.raises(ValueError, match="reference_id"):
        run_batch((BatchCase("case", "missing", {}),), runner)


def test_sensitivity_exports_create_nested_contained_directories(tmp_path: Path) -> None:
    """Derived names remain below the requested output root after sanitizing."""
    metrics = BoxRunMetrics(
        phase=(OptimizationPhase.EXPLORATION,),
        evaluations=np.array([2]),
        cumulative_evaluations=np.array([2]),
        purity=np.array([1.0]),
        measure_before_trim=np.array([1.0]),
        measure_after_trim=np.array([1.0]),
        normalized_measure=np.array([1.0]),
        growth_rate=np.array([0.1]),
        cumulative_time=np.array([0.0]),
    )
    folder = tmp_path / "plots"
    plot_batch_box_metrics(
        (
            BatchCase("base", "base", {"../growth": 0.1}),
            BatchCase("../../other", "base", {"../growth": 0.2}),
        ),
        (metrics, metrics),
        save_folder=folder,
    )
    outputs = list(tmp_path.rglob("*.png"))
    assert outputs
    assert all(path.resolve().is_relative_to(folder.resolve()) for path in outputs)
    assert any("OptionSensitivity" in path.parts for path in outputs)


def test_component_evolution_exports_into_new_nested_directory(tmp_path: Path) -> None:
    """Component/iteration output folders are created by the export boundary."""
    result = optimize_components(
        lambda x: DesignEvaluation(-np.ones((len(x), 1)), np.empty((len(x), 0))),
        Box([0.25], [0.75]),
        Box([0], [1]),
        ComponentLayout((np.array([0]),), 1),
        options=ComponentSsoOptions(
            maximum_iterations=1,
            number_samples=2,
            save_evaluated_samples=True,
            save_is_acceptable=True,
            save_candidate_regions_before_trim=True,
            save_candidate_regions_after_trim=True,
            candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                np.array([[0.4], [0.6]]), np.empty((0, 1)), count, 1
            ),
        ),
        rng=np.random.default_rng(1),
    )
    folder = tmp_path / "evolution"
    caller, caller_axes = plt.subplots()
    caller_axes.plot([0, 1], [2, 3])
    figures = plot_component_evolution(result, save_folder=folder, close_after_saving=True)
    assert figures
    assert all(not plt.fignum_exists(figure.number) for figure in figures)
    assert plt.fignum_exists(caller.number)
    np.testing.assert_allclose(caller_axes.lines[0].get_ydata(), [2, 3], atol=1e-12)
    coordinates = np.concatenate(
        [
            np.asarray(artist.get_offsets())[:, 0]
            for figure in figures
            for axes in figure.axes
            for artist in axes.collections
            if hasattr(artist, "get_offsets") and artist.get_offsets().size
        ]
    )
    np.testing.assert_allclose(np.sort(coordinates), [0.4, 0.6], atol=1e-12)
    assert any(path.stat().st_size > 0 for path in folder.rglob("*.png"))
