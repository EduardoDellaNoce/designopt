"""Check benchmark sampling, statistics, bounded retention, and plotted numeric geometry.

One- and two-dimensional benchmarks use structured grids; higher dimensions use random
samples. Batched evaluation must not change the observations. Retention keeps a bounded,
spread subset of paired design and output rows for plotting while the statistics use every
observation. Literal Booth and Forrester values give the expected numbers.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d

from designopt.point.benchmarks import BENCHMARK_REGISTRY
from examples.simple_examples.visualize_benchmark_functions import (
    BenchmarkStatistics,
    compute_benchmark_statistics,
    plot_benchmark,
    plot_benchmark_1d,
    plot_benchmark_2d_projection,
    plot_benchmark_2d_surface,
    print_benchmark_statistics_table,
)


def _assert_booth_surface(figure: Figure) -> None:
    """Locate the actual surface through projected formula-based corner heights."""
    FigureCanvasAgg(figure).draw()
    axes = next(axis for axis in figure.axes if axis.name == "3d")
    surfaces = [artist for artist in axes.collections if artist.get_array() is not None]
    assert surfaces
    corners = np.array([[-10, -10, 2594], [-10, 10, 234], [10, -10, 314], [10, 10, 1154]])
    x, y, _ = proj3d.proj_transform(*corners.T, axes.get_proj())
    expected = np.column_stack((x, y))
    assert any(
        all(
            np.any(
                np.linalg.norm(
                    np.vstack([path.vertices for path in artist.get_paths()]) - point,
                    axis=1,
                )
                < 1e-10
            )
            for point in expected
        )
        for artist in surfaces
    )


def _projection_points_by_class(
    statistics: BenchmarkStatistics, figure: Figure
) -> dict[bool, list[np.ndarray]]:
    """Return plotted points grouped by their source-data requirement class.

    Match coordinates to source rows within numerical tolerance.
    Require each nonempty collection to contain one class.
    Drawing order and palette are unrestricted.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Source designs and their accepted or rejected labels. Designs must be distinct.
    figure : Figure
        Projection figure whose public collection offsets contain displayed designs.

    Returns
    -------
    dict[bool, list[ndarray]]
        Displayed coordinates grouped by accepted (True) or rejected (False) source labels.
    """
    displayed: dict[bool, list[np.ndarray]] = {True: [], False: []}
    for axes in figure.axes:
        for collection in axes.collections:
            points = np.asarray(collection.get_offsets())
            if not len(points):
                continue
            matches = np.all(
                np.isclose(
                    points[:, None, :],
                    statistics.design_samples[None, :, :],
                    rtol=1e-12,
                    atol=1e-12,
                ),
                axis=2,
            )
            assert np.all(np.sum(matches, axis=1) == 1)
            labels = statistics.is_within_desired_limits[np.argmax(matches, axis=1)]
            assert np.all(labels == labels[0])
            displayed[bool(labels[0])].extend(points)
    return displayed


def test_1d_benchmark_uses_a_structured_linspace_grid() -> None:
    """The Forrester grid spans [0, 1] uniformly and retains formula-based responses."""
    result = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=25)
    assert result.design_samples.shape == (25, 1)
    assert result.output_values.shape == (25, 1)
    np.testing.assert_allclose(np.diff(result.design_samples[:, 0]), 1 / 24, atol=1e-12)
    np.testing.assert_allclose(result.design_samples[[0, -1], 0], [0, 1], atol=1e-12)
    np.testing.assert_allclose(
        result.output_values[[0, 12, 24], 0],
        [3.027209981231713, 0.9092974268256817, 15.829731945974109],
        atol=1e-12,
    )


def test_gramacy_lee_grid_includes_its_finite_zero_endpoint() -> None:
    """The structured grid evaluates the stored named list's zero lower bound."""
    result = compute_benchmark_statistics("GramacyLee2012", n_samples_1d=25)
    assert result.design_samples[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert result.output_values[0, 0] == pytest.approx(5 * np.pi + 1)
    assert np.all(np.isfinite(result.output_values))


def test_2d_benchmark_uses_a_structured_grid_of_the_requested_resolution() -> None:
    """A three-level Cartesian Booth grid associates each point with its literal value."""
    result = compute_benchmark_statistics("Booth", n_levels_2d=3)
    rows = np.column_stack((result.design_samples, result.output_values))
    np.testing.assert_allclose(
        sorted(map(tuple, rows)),
        [
            (-10, -10, 2594),
            (-10, 0, 914),
            (-10, 10, 234),
            (0, -10, 954),
            (0, 0, 74),
            (0, 10, 194),
            (10, -10, 314),
            (10, 0, 234),
            (10, 10, 1154),
        ],
        atol=1e-12,
    )


def test_higher_dimensional_benchmark_uses_bounded_varied_random_samples() -> None:
    """Random draws stay inside the [-5, 5] box, vary in every coordinate, and keep row pairs.

    Each retained output row must equal the registered function at its retained design row.
    """
    result = compute_benchmark_statistics(
        "Ackley-10-RegularLimits", n_samples_high_d=64, rng=np.random.default_rng(3)
    )
    assert result.design_samples.shape == (64, 10)
    assert np.all((result.design_samples >= -5) & (result.design_samples <= 5))
    assert np.all(np.ptp(result.design_samples, axis=0) > 1)
    function = BENCHMARK_REGISTRY["Ackley-10-RegularLimits"].function
    np.testing.assert_allclose(
        result.output_values[:, 0], np.ravel(function(result.design_samples)), atol=1e-12
    )


def test_four_corner_booth_statistics_have_analytic_values() -> None:
    """The four corner objectives are 2594, 314, 234 and 1154."""
    result = compute_benchmark_statistics("Booth", n_levels_2d=2)
    (stats,) = result.per_output
    assert result.percentage_good == pytest.approx(0.0, abs=1e-10)
    assert stats.mean == pytest.approx(1074.0)
    assert stats.median == pytest.approx(734.0)
    assert stats.minimum == pytest.approx(234.0)
    assert stats.maximum == pytest.approx(2594.0)


def test_statistics_table_returns_one_result_per_requested_benchmark() -> None:
    results = print_benchmark_statistics_table(("Booth", "Branin"))
    assert all(isinstance(result, BenchmarkStatistics) for result in results)
    assert [result.benchmark_key for result in results] == ["Booth", "Branin"]


def test_default_booth_grid_recovers_manual_coupled_minimum() -> None:
    """The default grid includes [110/99,290/99], with residuals -3/99 and 15/99."""
    result = compute_benchmark_statistics("Booth", batch_size=137)
    assert result.per_output[0].minimum == pytest.approx(234 / 9801, abs=1e-10)
    assert result.number_evaluations == result.number_samples_requested
    np.testing.assert_allclose(np.min(result.design_samples, axis=0), [-10, -10], atol=1e-12)
    np.testing.assert_allclose(np.max(result.design_samples, axis=0), [10, 10], atol=1e-12)


@pytest.mark.parametrize(
    ("key", "settings"),
    [
        ("ForresterEtAl2008", {"n_samples_1d": 25}),
        ("Booth", {"n_levels_2d": 7}),
        ("Ackley-10-RegularLimits", {"n_samples_high_d": 31}),
    ],
)
def test_batch_partitions_preserve_statistics_and_retained_values(
    key: str, settings: dict[str, int]
) -> None:
    """The same private seed and domain produce the same observations across batch boundaries."""
    first = compute_benchmark_statistics(
        key, **settings, batch_size=3, maximum_projection_points=9, rng=np.random.default_rng(17)
    )
    second = compute_benchmark_statistics(
        key, **settings, batch_size=100, maximum_projection_points=9, rng=np.random.default_rng(17)
    )
    np.testing.assert_allclose(first.design_samples, second.design_samples, atol=1e-12)
    np.testing.assert_allclose(first.output_values, second.output_values, atol=1e-12)
    assert first.number_good == second.number_good
    assert first.per_output[0].minimum == pytest.approx(second.per_output[0].minimum)
    assert first.per_output[0].median == pytest.approx(second.per_output[0].median)
    assert first.per_output[0].std == pytest.approx(second.per_output[0].std)


def test_retention_keeps_full_statistics_and_spread_paired_evidence() -> None:
    """All nine manual Booth observations contribute; bounded retained rows remain paired."""
    result = compute_benchmark_statistics("Booth", n_levels_2d=3, maximum_projection_points=2)
    assert result.number_evaluations == 9
    assert result.number_good == 1
    assert result.percentage_good == pytest.approx(100 / 9)
    assert result.per_output[0].minimum == pytest.approx(74.0)
    assert result.per_output[0].median == pytest.approx(314.0)
    assert result.per_output[0].mean == pytest.approx(6666 / 9)
    sources = np.array(
        [
            [-10, -10],
            [-10, 0],
            [-10, 10],
            [0, -10],
            [0, 0],
            [0, 10],
            [10, -10],
            [10, 0],
            [10, 10],
        ]
    )
    responses = np.array([2594, 914, 234, 954, 74, 194, 314, 234, 1154])
    accepted = np.array([False, False, False, False, True, False, False, False, False])
    assert 0 < len(result.design_samples) <= 2
    assert len(np.unique(result.design_samples, axis=0)) == len(result.design_samples)
    source_indices = []
    for design, output, label in zip(
        result.design_samples, result.output_values, result.is_within_desired_limits, strict=True
    ):
        matches = np.flatnonzero(np.all(np.isclose(sources, design, atol=1e-12), axis=1))
        assert matches.size
        source_index = int(matches[0])
        source_indices.append(source_index)
        np.testing.assert_allclose(output, [responses[source_index]], atol=1e-12)
        assert label == accepted[source_index]
    assert np.ptp(source_indices) >= 4


def test_retained_projection_remains_renderable_without_inventing_a_surface() -> None:
    """Render retained classifications and reject a surface with omitted grid rows."""
    result = compute_benchmark_statistics("Booth", n_levels_2d=3, maximum_projection_points=2)
    with pytest.raises(ValueError, match="surface"):
        plot_benchmark_2d_surface(result)
    figures = plot_benchmark("Booth", statistics=result)
    try:
        displayed = []
        for figure in figures:
            FigureCanvasAgg(figure).draw()
            for axes in figure.axes:
                for collection in axes.collections:
                    displayed.extend(map(tuple, collection.get_offsets()))
        np.testing.assert_allclose(
            sorted(displayed), sorted(map(tuple, result.design_samples)), rtol=1e-12, atol=1e-12
        )
    finally:
        for figure in figures:
            figure.clear()


@pytest.mark.parametrize("value", [0, -1, True, 1.5, np.nan, np.inf])
@pytest.mark.parametrize("parameter", ["batch_size", "maximum_projection_points"])
def test_batch_and_retention_limits_require_positive_integer_counts(
    value: object, parameter: str
) -> None:
    """Invalid work and retention limits fail before evaluating any benchmark."""
    with pytest.raises(ValueError, match=parameter):
        compute_benchmark_statistics("Booth", **{parameter: value})  # type: ignore[arg-type]


@pytest.mark.parametrize("count", [0, -1, 1.5, True, np.nan, np.inf])
@pytest.mark.parametrize("parameter", ["n_samples_1d", "n_levels_2d", "n_samples_high_d"])
def test_benchmark_sample_counts_fail_at_the_boundary(count: int, parameter: str) -> None:
    """All configured sampling counts require positive integers before selecting a path."""
    with pytest.raises(ValueError, match=parameter):
        compute_benchmark_statistics("Booth", **{parameter: count})


def test_one_level_statistics_use_midpoint_but_surface_requires_two_levels() -> None:
    """One-point statistics are useful while a surface needs a two-dimensional grid."""
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=1)
    np.testing.assert_allclose(statistics.design_samples, [[0.0, 0.0]], atol=1e-12)
    np.testing.assert_allclose(statistics.output_values, [[74.0]], atol=1e-12)
    with pytest.raises(ValueError, match="surface"):
        plot_benchmark_2d_surface(statistics)
    with pytest.raises(ValueError, match="max_points"):
        plot_benchmark_2d_projection(statistics, max_points=0)
    with pytest.raises(ValueError, match="benchmark_key"):
        plot_benchmark("Branin", statistics=statistics)


def test_benchmark_statistics_are_equal_after_pickle_and_read_only() -> None:
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=3)
    assert pickle.loads(pickle.dumps(statistics)) == statistics
    with pytest.raises(ValueError):
        statistics.design_samples[0, 0] = 9.0


def test_1d_plot_draws_the_sampled_curve(request: pytest.FixtureRequest) -> None:
    statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=20)
    figure = plot_benchmark_1d(statistics)
    request.addfinalizer(figure.clear)
    assert isinstance(figure, Figure)
    curve = figure.axes[0].get_lines()[0]
    np.testing.assert_allclose(curve.get_ydata(), statistics.output_values[:, 0])


def test_2d_surface_preserves_analytic_corner_heights(request: pytest.FixtureRequest) -> None:
    """Independent nonzero corner heights survive in the public drawn surface paths."""
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=2)
    figure = plot_benchmark_2d_surface(statistics)
    request.addfinalizer(figure.clear)
    assert figure.axes[0].name == "3d"
    _assert_booth_surface(figure)


def test_2d_projection_figure_partitions_every_sample(request: pytest.FixtureRequest) -> None:
    """Every source design appears once in its class, independent of palette and grouping."""
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=10)
    figure = plot_benchmark_2d_projection(statistics, max_points=1000)
    request.addfinalizer(figure.clear)
    displayed = _projection_points_by_class(statistics, figure)
    for within in (True, False):
        expected = statistics.design_samples[statistics.is_within_desired_limits == within]
        np.testing.assert_allclose(
            sorted(map(tuple, displayed[within])),
            sorted(map(tuple, expected)),
            rtol=1e-12,
            atol=1e-12,
        )


def test_projection_subsamples_when_above_the_point_limit(request: pytest.FixtureRequest) -> None:
    """The requested cap contains unique source designs with their correct classes."""
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=20)
    figure = plot_benchmark_2d_projection(statistics, max_points=50, rng=np.random.default_rng(3))
    request.addfinalizer(figure.clear)
    displayed = _projection_points_by_class(statistics, figure)
    shown = [point for points in displayed.values() for point in points]
    assert len(shown) == 50
    shown_array = np.asarray(shown)
    separation = np.linalg.norm(shown_array[:, None, :] - shown_array[None, :, :], axis=2)
    assert np.all(separation[np.triu_indices(len(shown), k=1)] > 1e-12)


def test_dispatch_renders_curve_surface_and_projection_content(
    request: pytest.FixtureRequest,
) -> None:
    """Dispatch exposes the requested curve, surface and classified source designs."""
    one = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=3)
    curves = plot_benchmark("ForresterEtAl2008", statistics=one)
    for figure in curves:
        request.addfinalizer(figure.clear)
    assert any(
        np.asarray(line.get_xdata()).shape == (3,)
        and np.allclose(line.get_xdata(), [0, 0.5, 1])
        and np.allclose(
            line.get_ydata(), [3.027209981231713, 0.9092974268256817, 15.829731945974109]
        )
        for figure in curves
        for axes in figure.axes
        for line in axes.lines
    )
    two = compute_benchmark_statistics("Booth", n_levels_2d=2)
    figures = plot_benchmark("Booth", statistics=two)
    for figure in figures:
        request.addfinalizer(figure.clear)
    surface = next(figure for figure in figures if any(axes.name == "3d" for axes in figure.axes))
    _assert_booth_surface(surface)
    displayed = [
        tuple(point)
        for figure in figures
        for axes in figure.axes
        if axes.name != "3d"
        for artist in axes.collections
        for point in artist.get_offsets()
    ]
    np.testing.assert_allclose(
        sorted(displayed), [(-10, -10), (-10, 10), (10, -10), (10, 10)], atol=1e-12
    )


def test_dispatch_returns_no_figure_for_higher_dimensional_benchmarks() -> None:
    assert plot_benchmark("Ackley-10-RegularLimits", rng=np.random.default_rng(1)) == ()


@pytest.mark.parametrize("plot_kind", ["curve", "surface", "projection"])
def test_concrete_plot_helpers_preserve_supplied_figure_and_caller_content(
    plot_kind: str, request: pytest.FixtureRequest
) -> None:
    """Draw each plot in a caller-owned headless figure while retaining existing numeric content.

    Public accessors check figure ownership, the caller's original line, and analytic plot data.
    Cleanup clears only the figure allocated by this test, including after an assertion failure.
    """
    figure = Figure(figsize=(6.5, 5.5))
    FigureCanvasAgg(figure)
    request.addfinalizer(figure.clear)
    original_axes = figure.add_axes((0.02, 0.02, 0.15, 0.15))
    (original_line,) = original_axes.plot([0.0, 1.0], [2.0, 3.0])
    if plot_kind == "curve":
        statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=3)
        returned = plot_benchmark_1d(statistics, figure=figure)
        assert any(
            np.asarray(line.get_xdata()).shape == (3,)
            and np.allclose(line.get_xdata(), [0.0, 0.5, 1.0], atol=1e-12)
            and np.allclose(
                line.get_ydata(),
                [3.027209981231713, 0.9092974268256817, 15.829731945974109],
                atol=1e-12,
            )
            for axes in returned.axes
            for line in axes.lines
        )
    elif plot_kind == "surface":
        statistics = compute_benchmark_statistics("Booth", n_levels_2d=2)
        returned = plot_benchmark_2d_surface(statistics, figure=figure)
        _assert_booth_surface(returned)
    else:
        statistics = compute_benchmark_statistics("Booth", n_levels_2d=2)
        returned = plot_benchmark_2d_projection(statistics, figure=figure)
        displayed = [
            tuple(point)
            for axes in returned.axes
            for collection in axes.collections
            for point in collection.get_offsets()
        ]
        np.testing.assert_allclose(
            sorted(displayed), [(-10, -10), (-10, 10), (10, -10), (10, 10)], atol=1e-12
        )
    assert returned is figure
    assert original_axes in returned.axes
    assert original_line in original_axes.lines
    np.testing.assert_allclose(original_line.get_xdata(), [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(original_line.get_ydata(), [2.0, 3.0], atol=1e-12)
    returned.canvas.draw()
