# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check benchmark sampling, bounded summaries, saved summaries, and plotted numeric geometry."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import Collection
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d

from designoptpy.point.benchmarks import BENCHMARK_REGISTRY
from examples.research_studies.visualize_benchmark_functions import (
    BenchmarkStatistics,
    compute_benchmark_statistics,
    plot_benchmark,
    plot_benchmark_1d,
    plot_benchmark_2d_projection,
    plot_benchmark_2d_surface,
    print_benchmark_statistics_table,
    run,
)


def _assert_surface_passes_through(figure: Figure, points: np.ndarray) -> None:
    """Assert that one drawn surface has a projected vertex within 1e-10 of each 3-D point.

    Parameters
    ----------
    points : ndarray of shape (n, 3)
        Points ``(x1, x2, z)`` that the surface must pass through.
    """
    FigureCanvasAgg(figure).draw()
    axes = next(axis for axis in figure.axes if axis.name == "3d")
    surfaces = [artist for artist in axes.collections if artist.get_array() is not None]
    assert surfaces
    x, y, _ = proj3d.proj_transform(*points.T, axes.get_proj())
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


def _assert_booth_surface(figure: Figure) -> None:
    """Assert that the drawn Booth surface passes through its four analytic corner heights."""
    # The Booth values (x+2*y-7)**2+(2*x+y-5)**2 at the four corners of [-10, 10]^2.
    corners = np.array([[-10, -10, 2594], [-10, 10, 234], [10, -10, 314], [10, 10, 1154]])
    _assert_surface_passes_through(figure, corners.astype(float))


def _projection_points_by_class(
    statistics: BenchmarkStatistics, figure: Figure
) -> dict[bool, list[np.ndarray]]:
    """Return the plotted points grouped by the good (True) or bad (False) source label."""
    displayed: dict[bool, list[np.ndarray]] = {True: [], False: []}
    for axes in figure.axes:
        for collection in axes.collections:
            points = np.asarray(collection.get_offsets())
            if not len(points):
                continue
            matches = np.all(
                np.isclose(
                    points[:, None, :],
                    statistics.retained_designs[None, :, :],
                    rtol=1e-12,
                    atol=1e-12,
                ),
                axis=2,
            )
            assert np.all(np.sum(matches, axis=1) == 1)
            labels = statistics.retained_is_good[np.argmax(matches, axis=1)]
            assert np.all(labels == labels[0])
            displayed[bool(labels[0])].extend(points)
    return displayed


def _sorted_rows(rows: np.ndarray) -> np.ndarray:
    """Return the rows of a matrix in lexicographic order, to compare sets of rows."""
    rows = np.asarray(rows, dtype=float).reshape(len(rows), -1)
    return rows[np.lexsort(rows.T[::-1])]


def test_1d_benchmark_uses_a_structured_linspace_grid() -> None:
    """The Forrester grid spans [0, 1] uniformly and keeps each response aligned with its row."""
    result = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=25)
    assert result.retained_designs.shape == (25, 1)
    assert result.retained_measures.shape == (25, 1)
    # Twenty-five inclusive levels give the spacing 1/24. Responses are (6*x-2)**2*sin(12*x-4).
    np.testing.assert_allclose(np.diff(result.retained_designs[:, 0]), 1 / 24, atol=1e-12)
    np.testing.assert_allclose(result.retained_designs[[0, -1], 0], [0, 1], atol=1e-12)
    np.testing.assert_allclose(
        result.retained_measures[[0, 12, 24], 0],
        [3.027209981231713, 0.9092974268256817, 15.829731945974109],
        atol=1e-12,
    )


def test_gramacy_lee_grid_includes_its_finite_zero_endpoint() -> None:
    """The Gramacy-Lee grid evaluates its zero lower bound to a finite value."""
    result = compute_benchmark_statistics("GramacyLee2012", n_samples_1d=25)
    assert result.retained_designs[0, 0] == pytest.approx(0.0, abs=1e-12)
    # The removable singularity at zero has the limit 5*pi+1.
    assert result.retained_measures[0, 0] == pytest.approx(5 * np.pi + 1)
    assert np.all(np.isfinite(result.retained_measures))


def test_2d_benchmark_uses_a_structured_grid_of_the_requested_resolution() -> None:
    """A three-level Booth grid holds all nine combinations, each with its literal value."""
    # The budget 9 gives three levels in each coordinate. Values are (x+2*y-7)**2+(2*x+y-5)**2.
    result = compute_benchmark_statistics("Booth", n_samples_2d=9)
    rows = np.column_stack((result.retained_designs, result.retained_measures))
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


def test_two_dimensional_budget_uses_the_largest_complete_grid() -> None:
    """A budget of seven rows evaluates the complete 2 by 3 grid and reports both counts."""
    # floor(sqrt(7)) = 2 levels of x1 and floor(7 / 2) = 3 levels of x2 give six rows.
    booth = compute_benchmark_statistics("Booth", n_samples_2d=7)
    assert (booth.number_samples_requested, booth.number_evaluations) == (7, 6)
    assert booth.grid_shape == (2, 3)
    assert booth.sampling_policy == "complete-cartesian-grid"
    assert len(np.unique(booth.retained_designs, axis=0)) == 6
    assert set(booth.retained_designs[:, 0]) == {-10.0, 10.0}
    assert set(booth.retained_designs[:, 1]) == {-10.0, 0.0, 10.0}
    # The levels span both bounds of [-10, 10], so the mean design is (0, 0).
    np.testing.assert_allclose(booth.retained_designs.mean(axis=0), [0, 0], atol=1e-12)
    # Hartman3 has three variables, so it evaluates all seven uniform rows without a grid.
    hartman = compute_benchmark_statistics("Hartman3", n_samples_high_d=7, rng=1)
    assert hartman.number_evaluations == 7
    assert hartman.grid_shape is None
    assert hartman.sampling_policy == "independent-uniform"


def test_higher_dimensional_benchmark_uses_bounded_varied_random_samples() -> None:
    """Random samples stay inside the bounds, vary in every coordinate, and keep row pairs."""
    result = compute_benchmark_statistics(
        "Ackley-10-RegularLimits", n_samples_high_d=64, rng=np.random.default_rng(3)
    )
    assert result.retained_designs.shape == (64, 10)
    assert np.all((result.retained_designs >= -5) & (result.retained_designs <= 5))
    assert np.all(np.ptp(result.retained_designs, axis=0) > 1)
    function = BENCHMARK_REGISTRY["Ackley-10-RegularLimits"].function
    np.testing.assert_allclose(
        result.retained_measures[:, 0], np.ravel(function(result.retained_designs)), atol=1e-12
    )


def test_four_corner_booth_statistics_have_analytic_values() -> None:
    """The four-corner Booth summary has the analytic mean, median, minimum, and maximum."""
    # The budget 4 gives the 2 by 2 corner grid with the values 2594, 314, 234, and 1154.
    # All four rows are retained, so the median is available.
    result = compute_benchmark_statistics("Booth", n_samples_2d=4)
    (stats,) = result.per_output
    assert result.percentage_good == pytest.approx(0.0, abs=1e-10)
    assert stats.mean == pytest.approx(1074.0)
    assert stats.median == pytest.approx(734.0)
    assert stats.minimum == pytest.approx(234.0)
    assert stats.maximum == pytest.approx(2594.0)


def test_retention_and_batches_keep_every_row_in_the_summary() -> None:
    """Retention and batches keep every row in the summary; partial retention gives no median."""
    # The five-point grid on [0, 1] keeps only its ends. The minimum 6.25*sin(5) lies at 0.75,
    # a row that is not retained. The good rows (limits [0, 5]) are f(0) and f(0.5).
    result = compute_benchmark_statistics(
        "ForresterEtAl2008", n_samples_1d=5, batch_size=2, max_retained_points=2
    )
    assert result.number_evaluations == 5
    np.testing.assert_array_equal(result.retained_row_indices, [0, 4])
    np.testing.assert_allclose(result.retained_designs, [[0.0], [1.0]], atol=1e-12)
    (stats,) = result.per_output
    assert stats.minimum == pytest.approx(6.25 * np.sin(5), abs=1e-12)
    assert stats.maximum == pytest.approx(16 * np.sin(8), abs=1e-12)
    assert result.number_good == 2
    # Three rows are not retained, so the median must not be estimated from the retained rows.
    assert stats.median is None
    x = np.linspace(0, 1, 5)
    values = (6 * x - 2) ** 2 * np.sin(12 * x - 4)
    assert stats.mean == pytest.approx(np.mean(values), rel=1e-12)
    assert stats.std == pytest.approx(np.std(values), rel=1e-12)


def test_multi_output_summary_is_independent_of_the_batch_size() -> None:
    """Batches of two or nine rows give the same Trid plus Zakharov labels and retained rows."""
    # The 3 by 3 grid on [-4, 4]^2 has four good rows (Trid >= 10 and Zakharov <= 100).
    # Four retained rows of nine sit at round(linspace(0, 8, 4)) = [0, 3, 5, 8].
    entry = BENCHMARK_REGISTRY["TridZakharov"]
    small, whole = (
        compute_benchmark_statistics(
            "TridZakharov", n_samples_2d=9, max_retained_points=4, batch_size=batch_size
        )
        for batch_size in (2, 9)
    )
    for result in (small, whole):
        assert result.number_good == 4
        np.testing.assert_array_equal(result.retained_row_indices, [0, 3, 5, 8])
        expected = np.all(
            (result.retained_measures >= entry.desired_output_lower_limit)
            & (result.retained_measures <= entry.desired_output_upper_limit),
            axis=1,
        )
        np.testing.assert_array_equal(result.retained_is_good, expected)
    for first, second in zip(small.per_output, whole.per_output, strict=True):
        assert (first.minimum, first.maximum) == (second.minimum, second.maximum)
        assert first.mean == pytest.approx(second.mean, rel=1e-12)
        assert first.std == pytest.approx(second.std, rel=1e-12)
    np.testing.assert_array_equal(small.retained_designs, whole.retained_designs)
    np.testing.assert_array_equal(small.retained_measures, whole.retained_measures)


def test_seeded_uniform_sample_is_independent_of_the_batch_size() -> None:
    """One seeded Hartman3 sample gives the same summary in batches of 3 or of 31 rows."""
    # Each batch draws whole rows from one generator, so the sequence ignores batch boundaries.
    small, whole = (
        compute_benchmark_statistics(
            "Hartman3", n_samples_high_d=31, max_retained_points=9, batch_size=batch, rng=17
        )
        for batch in (3, 31)
    )
    assert small.number_good == whole.number_good
    for first, second in zip(small.per_output, whole.per_output, strict=True):
        assert (first.minimum, first.maximum) == (second.minimum, second.maximum)
    np.testing.assert_array_equal(small.retained_measures, whole.retained_measures)
    assert np.all((small.retained_designs >= 0) & (small.retained_designs <= 1))


def test_statistics_table_returns_one_result_per_requested_benchmark(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The table returns ordered statistics per benchmark and prints one row per output."""
    results = print_benchmark_statistics_table(("Booth", "TridZakharov"), n_samples_2d=9)
    assert all(isinstance(result, BenchmarkStatistics) for result in results)
    assert [result.benchmark_key for result in results] == ["Booth", "TridZakharov"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split()[:3] == ["Benchmark", "d", "Evaluations"]
    name = BENCHMARK_REGISTRY["TridZakharov"].display_name
    # Trid plus Zakharov has two outputs, so it prints two labeled rows.
    assert sum(line.startswith(f"{name} [") for line in lines) == 2


def test_default_booth_grid_recovers_manual_coupled_minimum() -> None:
    """The default Booth grid reaches its best coupled grid point and keeps both domain ends."""
    result = compute_benchmark_statistics("Booth")
    # The grid holds (110/99, 290/99) with residuals -3/99 and 15/99: (9 + 225)/99**2 = 234/9801.
    assert result.per_output[0].minimum == pytest.approx(234 / 9801, abs=1e-10)
    np.testing.assert_allclose(np.min(result.retained_designs, axis=0), [-10, -10], atol=1e-12)
    np.testing.assert_allclose(np.max(result.retained_designs, axis=0), [10, 10], atol=1e-12)
    bounded = compute_benchmark_statistics("Booth", batch_size=137, max_retained_points=17)
    assert bounded.per_output[0].minimum == pytest.approx(234 / 9801, abs=1e-10)
    assert bounded.retained_designs.shape == (17, 2)
    np.testing.assert_allclose(bounded.retained_designs[[0, -1]], [[-10, -10], [10, 10]])


def test_one_level_axes_use_the_midpoint() -> None:
    """A one-level axis uses the midpoint of its bounds, and an incomplete grid draws no surface."""
    # The budget 1 gives the midpoint (0, 0) with the value 7**2 + 5**2 = 74.
    one = compute_benchmark_statistics("Booth", n_samples_2d=1)
    np.testing.assert_allclose(one.retained_designs, [[0.0, 0.0]], atol=1e-12)
    assert one.per_output[0].minimum == pytest.approx(74.0)
    # The budget 2 gives the midpoint level of x1 and both bounds of x2.
    two = compute_benchmark_statistics("Booth", n_samples_2d=2)
    assert two.grid_shape == (1, 2)
    assert set(map(tuple, two.retained_designs)) == {(0.0, -10.0), (0.0, 10.0)}
    for statistics in (one, two):
        views = plot_benchmark("Booth", statistics=statistics)
        for figure in views.values():
            figure.clear()
        assert "surface" not in views
        with pytest.raises(ValueError, match="surface"):
            plot_benchmark_2d_surface(statistics)
    with pytest.raises(ValueError, match="benchmark_key"):
        plot_benchmark("Branin", statistics=one)


def test_benchmark_statistics_are_equal_after_pickle_and_read_only() -> None:
    """Benchmark statistics stay equal after pickling, and their arrays are read-only."""
    statistics = compute_benchmark_statistics("Booth", n_samples_2d=9)
    assert pickle.loads(pickle.dumps(statistics)) == statistics
    with pytest.raises(ValueError):
        statistics.retained_designs[0, 0] = 9.0


def test_output_projection_carries_the_selected_output_limits_and_units() -> None:
    """Output index 1 of Trid plus Zakharov selects the Zakharov values, limits, and unit."""
    statistics = compute_benchmark_statistics("TridZakharov", n_samples_2d=9, output_index=1)
    np.testing.assert_array_equal(statistics.selected_values, statistics.retained_measures[:, 1])
    projection = statistics.projection
    # The benchmark states no unit for Zakharov, so the unit is dimensionless.
    assert projection.lower_limit == -np.inf
    assert projection.upper_limit == 100.0
    assert projection.unit == "dimensionless"
    assert projection.coordinate_indices == (0, 1)


def test_output_index_beyond_the_outputs_raises_before_evaluation(tmp_path: Path) -> None:
    """An output index past the outputs or an unknown key raises before any work or file."""
    # Trid plus Zakharov has two outputs, so the zero-based index 2 names no output.
    with pytest.raises(ValueError, match="TridZakharov"):
        compute_benchmark_statistics("TridZakharov", output_index=2)
    with pytest.raises(ValueError, match="TridZakharov"):
        run(keys=("TridZakharov",), output_index=2, results_folder=tmp_path, show_figures=False)
    with pytest.raises(KeyError):
        run(keys=("NoSuchCase",), results_folder=tmp_path, show_figures=False)
    assert not any(tmp_path.iterdir())


def test_1d_plot_draws_the_sampled_curve(request: pytest.FixtureRequest) -> None:
    """The one-dimensional plot draws the retained response values."""
    statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=20)
    figure = plot_benchmark_1d(statistics)
    request.addfinalizer(figure.clear)
    assert isinstance(figure, Figure)
    curve = figure.axes[0].get_lines()[0]
    np.testing.assert_allclose(curve.get_ydata(), statistics.retained_measures[:, 0])


def test_2d_surface_preserves_analytic_corner_heights(request: pytest.FixtureRequest) -> None:
    """The drawn Booth surface keeps the four analytic corner heights."""
    statistics = compute_benchmark_statistics("Booth", n_samples_2d=4)
    figure = plot_benchmark_2d_surface(statistics)
    request.addfinalizer(figure.clear)
    assert figure.axes[0].name == "3d"
    _assert_booth_surface(figure)


def test_two_variable_surface_shows_the_selected_output(request: pytest.FixtureRequest) -> None:
    """The surface of output index 1 passes through the nine Zakharov grid points."""
    statistics = compute_benchmark_statistics("TridZakharov", n_samples_2d=9, output_index=1)
    figure = plot_benchmark_2d_surface(statistics)
    request.addfinalizer(figure.clear)
    points = np.column_stack((statistics.retained_designs, statistics.retained_measures[:, 1]))
    _assert_surface_passes_through(figure, points)


def test_2d_projection_figure_partitions_every_sample(request: pytest.FixtureRequest) -> None:
    """The projection shows every retained design once, in its good or bad class."""
    statistics = compute_benchmark_statistics("Booth", n_samples_2d=100)
    figure = plot_benchmark_2d_projection(statistics, max_points=1000)
    request.addfinalizer(figure.clear)
    displayed = _projection_points_by_class(statistics, figure)
    for within in (True, False):
        expected = statistics.retained_designs[statistics.retained_is_good == within]
        np.testing.assert_allclose(
            sorted(map(tuple, displayed[within])),
            sorted(map(tuple, expected)),
            rtol=1e-12,
            atol=1e-12,
        )


def test_projection_subsamples_when_above_the_point_limit(request: pytest.FixtureRequest) -> None:
    """A projection above its point cap shows the cap of distinct, correctly classed designs."""
    statistics = compute_benchmark_statistics("Booth", n_samples_2d=400)
    figure = plot_benchmark_2d_projection(statistics, max_points=50, rng=np.random.default_rng(3))
    request.addfinalizer(figure.clear)
    displayed = _projection_points_by_class(statistics, figure)
    shown = [point for points in displayed.values() for point in points]
    assert len(shown) == 50
    shown_array = np.asarray(shown)
    separation = np.linalg.norm(shown_array[:, None, :] - shown_array[None, :, :], axis=2)
    assert np.all(separation[np.triu_indices(len(shown), k=1)] > 1e-12)


def test_three_variable_view_plots_retained_designs_and_both_classes(
    request: pytest.FixtureRequest,
) -> None:
    """The 3-D view shows every retained design by response and splits the good and bad ones."""
    statistics = compute_benchmark_statistics("Hartman3", n_samples_high_d=50, rng=1)
    views = plot_benchmark("Hartman3", statistics=statistics)
    assert list(views) == ["projection-3d"]
    figure = views["projection-3d"]
    request.addfinalizer(figure.clear)
    collections: dict[str, tuple[Collection, Axes]] = {
        str(collection.get_gid()): (collection, axes)
        for axes in figure.axes
        if axes.name == "3d"
        for collection in axes.collections
    }
    response, _ = collections["selected-response"]
    np.testing.assert_allclose(
        np.sort(np.asarray(response.get_array())), np.sort(statistics.selected_values)
    )
    # After drawing, a 3-D scatter holds its projected positions as offsets. Drawing can
    # reorder points by depth, so the rows compare as sets.
    FigureCanvasAgg(figure).draw()
    good = statistics.retained_is_good
    for gid, rows in (
        ("selected-response", statistics.retained_designs),
        ("good-designs", statistics.retained_designs[good]),
        ("bad-designs", statistics.retained_designs[~good]),
    ):
        collection, axes = collections[gid]
        x, y, _ = proj3d.proj_transform(*rows.T, axes.get_proj())
        np.testing.assert_allclose(
            _sorted_rows(np.asarray(collection.get_offsets())),
            _sorted_rows(np.column_stack((x, y))),
            atol=1e-10,
        )


def test_dispatch_renders_curve_surface_and_projection_content(
    request: pytest.FixtureRequest,
) -> None:
    """Dispatch returns the curve, surface, and projection views with correct numeric content."""
    one = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=3)
    curves = plot_benchmark("ForresterEtAl2008", statistics=one)
    for figure in curves.values():
        request.addfinalizer(figure.clear)
    assert list(curves) == ["curve"]
    assert any(
        np.asarray(line.get_xdata()).shape == (3,)
        and np.allclose(line.get_xdata(), [0, 0.5, 1])
        and np.allclose(
            line.get_ydata(), [3.027209981231713, 0.9092974268256817, 15.829731945974109]
        )
        for axes in curves["curve"].axes
        for line in axes.lines
    )
    two = compute_benchmark_statistics("Booth", n_samples_2d=4)
    figures = plot_benchmark("Booth", statistics=two)
    for figure in figures.values():
        request.addfinalizer(figure.clear)
    assert list(figures) == ["surface", "projection"]
    _assert_booth_surface(figures["surface"])
    displayed = [
        tuple(point)
        for axes in figures["projection"].axes
        for artist in axes.collections
        for point in artist.get_offsets()
    ]
    np.testing.assert_allclose(
        sorted(displayed), [(-10, -10), (-10, 10), (10, -10), (10, 10)], atol=1e-12
    )


def test_dispatch_draws_a_3d_view_for_higher_dimensional_benchmarks(
    request: pytest.FixtureRequest,
) -> None:
    """A ten-variable benchmark gets the three-panel 3-D view of its first three coordinates."""
    statistics = compute_benchmark_statistics("Ackley-10-RegularLimits", n_samples_high_d=40, rng=1)
    views = plot_benchmark("Ackley-10-RegularLimits", statistics=statistics, rng=1)
    for figure in views.values():
        request.addfinalizer(figure.clear)
    assert list(views) == ["projection-3d"]
    assert [axes.name for axes in views["projection-3d"].axes].count("3d") == 3


@pytest.mark.parametrize("plot_kind", ["curve", "surface", "projection"])
def test_concrete_plot_helpers_preserve_supplied_figure_and_caller_content(
    plot_kind: str, request: pytest.FixtureRequest
) -> None:
    """Each plot helper draws into a caller figure and keeps the content already there."""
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
        statistics = compute_benchmark_statistics("Booth", n_samples_2d=4)
        returned = plot_benchmark_2d_surface(statistics, figure=figure)
        _assert_booth_surface(returned)
    else:
        statistics = compute_benchmark_statistics("Booth", n_samples_2d=4)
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


def test_run_saves_views_and_summaries(tmp_path: Path) -> None:
    """A run with kept figures saves each view, the summaries, and the retained rows."""
    open_figures = set(plt.get_fignums())
    # Booth gets a surface and a projection; Hartman3 has three variables, so it gets the 3-D view.
    results = run(
        keys=("Booth", "Hartman3"),
        n_samples_2d=16,
        n_samples_high_d=40,
        results_folder=tmp_path,
        show_figures=False,
        keep_figures=True,
    )
    (run_folder,) = (tmp_path / "visualize_benchmark_functions").iterdir()
    for name in ("Booth_surface.png", "Booth_projection.png", "Hartman3_projection-3d.png"):
        assert (run_folder / name).read_bytes().startswith(b"\x89PNG")
    summary = json.loads((run_folder / "benchmark_summaries.json").read_text(encoding="utf-8"))
    assert summary["options"]["keys"] == ["Booth", "Hartman3"]
    assert summary["options"]["rng_seed"] == 13
    for record, saved in zip(results, summary["benchmarks"], strict=True):
        assert saved["benchmark_key"] == record.benchmark_key
        assert saved["number_evaluations"] == record.number_evaluations
        assert saved["number_good"] == record.number_good
        assert saved["number_bad"] == record.number_bad
        with np.load(run_folder / saved["retained_file"]) as arrays:
            np.testing.assert_array_equal(arrays["retained_designs"], record.retained_designs)
            np.testing.assert_array_equal(arrays["retained_measures"], record.retained_measures)
            np.testing.assert_array_equal(arrays["retained_is_good"], record.retained_is_good)
            np.testing.assert_array_equal(
                arrays["retained_row_indices"], record.retained_row_indices
            )
    # The kept figures stay open; the autouse fixture of conftest.py closes them after the test.
    assert len(set(plt.get_fignums()) - open_figures) == 3


def test_numpy_integer_settings_give_a_readable_summary_file(tmp_path: Path) -> None:
    """A run with NumPy integer settings writes the summary file with plain integers."""
    # The json module cannot write a NumPy integer, so the run must record built-in integers.
    (result,) = run(
        keys=("Booth",),
        n_samples_2d=np.int64(4),
        max_retained_points=np.int64(3),
        output_index=np.int64(0),
        create_figures=False,
        results_folder=tmp_path,
        show_figures=False,
    )
    (run_folder,) = (tmp_path / "visualize_benchmark_functions").iterdir()
    summary = json.loads((run_folder / "benchmark_summaries.json").read_text(encoding="utf-8"))
    assert summary["options"]["n_samples_2d"] == 4
    assert summary["options"]["max_retained_points"] == 3
    (saved,) = summary["benchmarks"]
    assert saved["number_samples_requested"] == 4
    assert saved["number_evaluations"] == 4
    assert saved["grid_shape"] == [2, 2]
    assert saved["retained_rows"] == 3
    assert saved["projection"]["output_index"] == 0
    assert type(result.number_evaluations) is int
