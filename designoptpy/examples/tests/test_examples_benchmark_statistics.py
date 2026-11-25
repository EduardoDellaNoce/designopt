# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check benchmark sampling, bounded summaries, saved summaries, and plotted numeric geometry.

One- and two-dimensional benchmarks use complete grids; higher dimensions use random samples.
Literal Booth, Forrester, and Trid plus Zakharov values give the expected numbers. The calls of
the example entry ``run`` pass a temporary results folder and ``show_figures=False``, so they
write no file into the repository and open no window.
"""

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
from examples.simple_examples.visualize_benchmark_functions import (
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
    """Check that one drawn surface has a projected vertex at each given 3-D point.

    Parameters
    ----------
    figure : Figure
        Caller-owned headless figure containing the plotted numeric geometry to inspect.
    points : ndarray of shape (n, 3)
        Points ``(x1, x2, z)`` that the surface must pass through.

    Returns
    -------
    None
        No value is returned; missing surface geometry fails an assertion.

    Notes
    -----
    The points are projected with the public axes transform and compared within 1e-10 to the
    projected surface vertices after drawing.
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
    """Locate the actual Booth surface through projected formula-based corner heights.

    Parameters
    ----------
    figure : Figure
        Caller-owned headless figure containing the plotted numeric geometry to inspect.

    Returns
    -------
    None
        No value is returned; missing nonzero corner geometry fails an assertion.

    Notes
    -----
    The four literal heights 2594, 234, 314, and 1154 are the Booth values at the corners.
    """
    corners = np.array([[-10, -10, 2594], [-10, 10, 234], [10, -10, 314], [10, 10, 1154]])
    _assert_surface_passes_through(figure, corners.astype(float))


def _projection_points_by_class(
    statistics: BenchmarkStatistics, figure: Figure
) -> dict[bool, list[np.ndarray]]:
    """Return plotted points grouped by their source-data requirement class.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Retained benchmark samples, values, and acceptance labels; source coordinates must
        be distinct.
    figure : Figure
        Caller-owned headless figure containing the plotted numeric geometry to inspect.

    Returns
    -------
    dict[bool, list[ndarray]]
        Displayed coordinates grouped by accepted (True) or rejected (False) source labels.

    Notes
    -----
    The function matches coordinates to retained rows within 1e-12. It requires each nonempty
    collection to contain one class. Drawing order and palette are unrestricted.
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
    """Return the rows of a matrix in lexicographic order, to compare sets of rows.

    Parameters
    ----------
    rows : ndarray of shape (n, k)
        Rows to sort.

    Returns
    -------
    ndarray of shape (n, k)
        The same rows, sorted by the first column, then the second, and so on.
    """
    rows = np.asarray(rows, dtype=float).reshape(len(rows), -1)
    return rows[np.lexsort(rows.T[::-1])]


def test_1d_benchmark_uses_a_structured_linspace_grid() -> None:
    """The Forrester grid spans [0, 1] uniformly and retains formula-based responses.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Twenty-five inclusive levels give spacing 1/24. The Forrester response is
    (6*x-2)**2*sin(12*x-4).

    Regression: one-dimensional grids losing endpoints or response-row alignment.
    """
    result = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=25)
    assert result.retained_designs.shape == (25, 1)
    assert result.retained_measures.shape == (25, 1)
    np.testing.assert_allclose(np.diff(result.retained_designs[:, 0]), 1 / 24, atol=1e-12)
    np.testing.assert_allclose(result.retained_designs[[0, -1], 0], [0, 1], atol=1e-12)
    np.testing.assert_allclose(
        result.retained_measures[[0, 12, 24], 0],
        [3.027209981231713, 0.9092974268256817, 15.829731945974109],
        atol=1e-12,
    )


def test_gramacy_lee_grid_includes_its_finite_zero_endpoint() -> None:
    """The structured grid evaluates the stored named list's zero lower bound.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The removable singularity has limit 5*pi+1 at zero.

    Regression: the Gramacy-Lee zero endpoint becoming missing or nonfinite.
    """
    result = compute_benchmark_statistics("GramacyLee2012", n_samples_1d=25)
    assert result.retained_designs[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert result.retained_measures[0, 0] == pytest.approx(5 * np.pi + 1)
    assert np.all(np.isfinite(result.retained_measures))


def test_2d_benchmark_uses_a_structured_grid_of_the_requested_resolution() -> None:
    """A three-level Cartesian Booth grid associates each point with its literal value.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The Booth objective is (x+2*y-7)**2+(2*x+y-5)**2. The budget 9 gives three levels in each
    coordinate and nine combinations.

    Regression: Cartesian grids dropping combinations or misaligning response rows.
    """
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
    """A budget of seven rows evaluates the complete 2 by 3 grid, and reports both counts.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    ``floor(sqrt(7)) = 2`` levels of coordinate 1 and ``floor(7 / 2) = 3`` levels of
    coordinate 2 give six rows; the seventh row of the budget stays unused. The levels span
    both bounds of ``[-10, 10]``, so the mean design is ``(0, 0)``. Hartman3 has three
    variables, so its budget of seven uniform rows is evaluated in full without a grid.

    Regression: budgets reported as work; a diagonal or partial grid instead of a complete one.
    """
    booth = compute_benchmark_statistics("Booth", n_samples_2d=7)
    assert (booth.number_samples_requested, booth.number_evaluations) == (7, 6)
    assert booth.grid_shape == (2, 3)
    assert booth.sampling_policy == "complete-cartesian-grid"
    assert len(np.unique(booth.retained_designs, axis=0)) == 6
    assert set(booth.retained_designs[:, 0]) == {-10.0, 10.0}
    assert set(booth.retained_designs[:, 1]) == {-10.0, 0.0, 10.0}
    np.testing.assert_allclose(booth.retained_designs.mean(axis=0), [0, 0], atol=1e-12)
    hartman = compute_benchmark_statistics("Hartman3", n_samples_high_d=7, rng=1)
    assert hartman.number_evaluations == 7
    assert hartman.grid_shape is None
    assert hartman.sampling_policy == "independent-uniform"


def test_higher_dimensional_benchmark_uses_bounded_varied_random_samples() -> None:
    """Random draws stay inside the [-5, 5] box, vary in every coordinate, and keep row pairs.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each retained output row must equal the registered function at its retained design row.

    Regression: random samples leaving bounds, collapsing, or mispairing responses.
    """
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
    """The four corner objectives are 2594, 314, 234 and 1154.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Their mean is 1074, median 734, minimum 234, and maximum 2594. The Booth objective is
    (x+2*y-7)**2+(2*x+y-5)**2 on the four combinations of -10 and 10. The budget 4 gives the
    2 by 2 grid. All four rows are retained, so the median is available.

    Regression: benchmark summary reductions disagreeing with the four analytic corner values.
    """
    result = compute_benchmark_statistics("Booth", n_samples_2d=4)
    (stats,) = result.per_output
    assert result.percentage_good == pytest.approx(0.0, abs=1e-10)
    assert stats.mean == pytest.approx(1074.0)
    assert stats.median == pytest.approx(734.0)
    assert stats.minimum == pytest.approx(234.0)
    assert stats.maximum == pytest.approx(2594.0)


def test_retention_and_batches_keep_every_row_in_the_summary() -> None:
    """Two retained rows of five keep every row in the counts, extrema, and moments.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The Forrester grid of five points on ``[0, 1]`` is evaluated in batches of two. The two
    retained rows are the ends, positions 0 and 4. The minimum ``6.25 * sin(5)`` lies at 0.75
    and the maximum ``16 * sin(8)`` at 1, so the minimum is a row that is not retained. The good
    rows (limits ``[0, 5]``) are ``f(0) = 3.03`` and ``f(0.5) = 0.91``. Three rows are not
    retained, so the median is unavailable; it must not be estimated from the retained rows.

    Regression: retention or batching changing counts, extrema, or moments; a median estimated
    from retained rows.
    """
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
    assert stats.median is None
    x = np.linspace(0, 1, 5)
    values = (6 * x - 2) ** 2 * np.sin(12 * x - 4)
    assert stats.mean == pytest.approx(np.mean(values), rel=1e-12)
    assert stats.std == pytest.approx(np.std(values), rel=1e-12)


def test_multi_output_summary_is_independent_of_the_batch_size() -> None:
    """Batches of two or nine rows give the same Trid plus Zakharov labels and retained rows.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The 3 by 3 grid on ``[-4, 4]^2`` has four good rows (``Trid >= 10`` and
    ``Zakharov <= 100``): ``(-4, 0)``, ``(-4, 4)``, ``(4, -4)``, and ``(4, 0)``. Four retained
    rows of nine sit at ``round(linspace(0, 8, 4)) = [0, 3, 5, 8]``. A retained row is good only
    when both outputs meet their limits.

    Regression: the batch size changing multi-output labels or retained rows.
    """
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
    """One seeded Hartman3 sample gives the same summary in batches of 3 or of 31 rows.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each batch draws its rows from the one generator, all coordinates of a row together, so the
    sequence of 31 rows does not depend on the batch boundaries.

    Regression: batches changing the seeded sequence.
    """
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
    """Return ordered statistics for every requested benchmark and print a row per output.

    Parameters
    ----------
    capsys : pytest.CaptureFixture[str]
        Captures the printed table.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Booth has one output and one row; Trid plus Zakharov has two outputs and two rows, each
    labelled with its output name.

    Regression: statistics tables dropping or reordering requested result records.
    """
    results = print_benchmark_statistics_table(("Booth", "TridZakharov"), n_samples_2d=9)
    assert all(isinstance(result, BenchmarkStatistics) for result in results)
    assert [result.benchmark_key for result in results] == ["Booth", "TridZakharov"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split()[:3] == ["Benchmark", "d", "Evaluations"]
    name = BENCHMARK_REGISTRY["TridZakharov"].display_name
    assert sum(line.startswith(f"{name} [") for line in lines) == 2


def test_default_booth_grid_recovers_manual_coupled_minimum() -> None:
    """The default grid includes [110/99,290/99], with residuals -3/99 and 15/99.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The two residual squares sum to ((-3)**2+15**2)/99**2=234/9801. With 137-row batches and
    at most 17 retained rows, every row still enters the minimum, and the retained rows keep
    both ends of the grid, ``(-10, -10)`` and ``(10, 10)``.

    Regression: the default Booth grid missing its best coupled grid point or the domain ends.
    """
    result = compute_benchmark_statistics("Booth")
    assert result.per_output[0].minimum == pytest.approx(234 / 9801, abs=1e-10)
    np.testing.assert_allclose(np.min(result.retained_designs, axis=0), [-10, -10], atol=1e-12)
    np.testing.assert_allclose(np.max(result.retained_designs, axis=0), [10, 10], atol=1e-12)
    bounded = compute_benchmark_statistics("Booth", batch_size=137, max_retained_points=17)
    assert bounded.per_output[0].minimum == pytest.approx(234 / 9801, abs=1e-10)
    assert bounded.retained_designs.shape == (17, 2)
    np.testing.assert_allclose(bounded.retained_designs[[0, -1]], [[-10, -10], [10, 10]])


def test_one_level_axes_use_the_midpoint() -> None:
    """A one-level axis uses the midpoint of its bounds, and no surface is drawn without two levels.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The budget 1 gives the midpoint ``(0, 0)`` of Booth with value
    ``(0+0-7)**2 + (0+0-5)**2 = 74``. The budget 2 gives one level of coordinate 1 (the midpoint
    0) and two of coordinate 2 (the bounds). Statistics of another benchmark are rejected by the
    dispatcher.

    Regression: one-level axes placed at a bound, or surfaces drawn from incomplete grids.
    """
    one = compute_benchmark_statistics("Booth", n_samples_2d=1)
    np.testing.assert_allclose(one.retained_designs, [[0.0, 0.0]], atol=1e-12)
    assert one.per_output[0].minimum == pytest.approx(74.0)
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
    """Keep benchmark statistics equal after serialization and protect their arrays.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Read-only arrays prevent later edits from changing the statistical evidence.

    Regression: serialization changing statistics or exposing writable retained designs.
    """
    statistics = compute_benchmark_statistics("Booth", n_samples_2d=9)
    assert pickle.loads(pickle.dumps(statistics)) == statistics
    with pytest.raises(ValueError):
        statistics.retained_designs[0, 0] = 9.0


def test_output_projection_carries_the_selected_output_limits_and_units() -> None:
    """Output index 1 of Trid plus Zakharov selects the Zakharov values, limits, and unit.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The Zakharov output has no lower limit and the upper limit 100; the benchmark states no
    unit, so the unit is ``dimensionless``. The benchmark has two variables, so the views show
    coordinates 0 and 1.

    Regression: another output's values, limits, units, or coordinates in a projection.
    """
    statistics = compute_benchmark_statistics("TridZakharov", n_samples_2d=9, output_index=1)
    np.testing.assert_array_equal(statistics.selected_values, statistics.retained_measures[:, 1])
    projection = statistics.projection
    assert projection.lower_limit == -np.inf
    assert projection.upper_limit == 100.0
    assert projection.unit == "dimensionless"
    assert projection.coordinate_indices == (0, 1)


def test_output_index_beyond_the_outputs_raises_before_evaluation(tmp_path: Path) -> None:
    """An output index past the outputs or an unknown key raises before any work or file.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that would receive the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Trid plus Zakharov has two outputs, so the zero-based index 2 names no output. The run
    checks its keys before it creates the run folder.

    Regression: a nonexistent output column or key reaching the evaluation or the run folder.
    """
    with pytest.raises(ValueError, match="TridZakharov"):
        compute_benchmark_statistics("TridZakharov", output_index=2)
    with pytest.raises(ValueError, match="TridZakharov"):
        run(keys=("TridZakharov",), output_index=2, results_folder=tmp_path, show_figures=False)
    with pytest.raises(KeyError):
        run(keys=("NoSuchCase",), results_folder=tmp_path, show_figures=False)
    assert not any(tmp_path.iterdir())


def test_1d_plot_draws_the_sampled_curve(request: pytest.FixtureRequest) -> None:
    """Plot the retained one-dimensional response values.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Pytest request fixture used to register cleanup for figures allocated by this test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The public line data must match the retained output column.

    Regression: curve plots drawing values that differ from retained statistics.
    """
    statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=20)
    figure = plot_benchmark_1d(statistics)
    request.addfinalizer(figure.clear)
    assert isinstance(figure, Figure)
    curve = figure.axes[0].get_lines()[0]
    np.testing.assert_allclose(curve.get_ydata(), statistics.retained_measures[:, 0])


def test_2d_surface_preserves_analytic_corner_heights(request: pytest.FixtureRequest) -> None:
    """Independent nonzero corner heights survive in the public drawn surface paths.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Pytest request fixture used to register cleanup for figures allocated by this test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Booth values at the four corners are 2594, 234, 314, and 1154. Public projected paths
    retain those heights.

    Regression: surface rendering losing the independent Booth corner heights.
    """
    statistics = compute_benchmark_statistics("Booth", n_samples_2d=4)
    figure = plot_benchmark_2d_surface(statistics)
    request.addfinalizer(figure.clear)
    assert figure.axes[0].name == "3d"
    _assert_booth_surface(figure)


def test_two_variable_surface_shows_the_selected_output(request: pytest.FixtureRequest) -> None:
    """The surface of output index 1 passes through the nine grid points of the Zakharov output.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Pytest request fixture used to register cleanup for figures allocated by this test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The 3 by 3 grid retains every row, so the surface vertices are the grid points
    ``(x1, x2, Zakharov(x1, x2))``.

    Regression: the surface always showing output 1.
    """
    statistics = compute_benchmark_statistics("TridZakharov", n_samples_2d=9, output_index=1)
    figure = plot_benchmark_2d_surface(statistics)
    request.addfinalizer(figure.clear)
    points = np.column_stack((statistics.retained_designs, statistics.retained_measures[:, 1]))
    _assert_surface_passes_through(figure, points)


def test_2d_projection_figure_partitions_every_sample(request: pytest.FixtureRequest) -> None:
    """Every retained design appears once in its class, independent of palette and grouping.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Pytest request fixture used to register cleanup for figures allocated by this test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Every plotted point must match one retained design. Accepted and rejected source labels
    form disjoint classes.

    Regression: projection rendering omitting, duplicating, or misclassifying source designs.
    """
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
    """The requested cap contains unique source designs with their correct classes.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Pytest request fixture used to register cleanup for figures allocated by this test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The 400-row source grid exceeds the cap of fifty. Sampling without replacement gives
    fifty distinct correctly classified rows.

    Regression: projection caps returning duplicate designs or an incorrect point count.
    """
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
    """The 3-D view shows every retained design by response and splits the good and bad ones.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Pytest request fixture used to register cleanup for figures allocated by this test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    After drawing, a 3-D scatter holds the projected positions of its points as its public
    offsets. Projecting the retained designs with the public axes transform must give the
    same rows (as sets; drawing can reorder points by depth). The response panel colors every
    retained design by the selected output.

    Regression: 3-D views using other coordinates than the retained designs; one class hiding
    the other.
    """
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
    """Dispatch exposes the requested curve, surface and classified source designs.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Pytest request fixture used to register cleanup for figures allocated by this test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The dispatcher must preserve the Forrester formula values and all four analytic Booth
    corners in their supported views, keyed by view name.

    Regression: plot dispatch producing missing or numerically incorrect content.
    """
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
    """A ten-variable benchmark gets the three-panel 3-D view of its first three coordinates.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Pytest request fixture used to register cleanup for figures allocated by this test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Small statistics keep the test short. The view has three 3-D panels.

    Regression: higher-dimensional benchmarks without a figure.
    """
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
    """Draw each plot in a caller-owned headless figure while retaining existing numeric
    content.

    Parameters
    ----------
    plot_kind : str
        Concrete plot helper selected by parameterization: curve, surface, or projection.
    request : pytest.FixtureRequest
        Pytest request fixture used to register cleanup for figures allocated by this test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Public accessors check figure ownership, the caller's original line, and analytic plot
    data. Cleanup clears only the figure allocated by this test, including after an
    assertion failure.

    Regression: plot helpers replacing caller figures or erasing their existing numeric content.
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
    """A run with kept figures saves each view, the summaries, and the retained rows.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that receives the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Booth has two variables, and its 4 by 4 grid is retained in full, so the run draws a
    surface and a projection. Hartman3 has three variables, so it gets the 3-D view. The run
    folder must hold one PNG file per view, ``benchmark_summaries.json``, and one retained-row
    file per benchmark. The JSON counts and the NPZ arrays must equal the returned records. The
    three figures stay in the pyplot figure list after the call; the autouse fixture of
    ``conftest.py`` closes them after the test.

    Regression: missing views, summaries, or data files.
    """
    open_figures = set(plt.get_fignums())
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
    assert len(set(plt.get_fignums()) - open_figures) == 3


def test_numpy_integer_settings_give_a_readable_summary_file(tmp_path: Path) -> None:
    """A run with NumPy integer settings writes the summary file with plain integers.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that receives the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The counts and the output index accept NumPy integers, because counts often come from
    arrays. The ``json`` module cannot write a NumPy integer, so the run must record the
    settings and the counts of the 2 by 2 Booth grid as built-in integers.

    Regression: ``TypeError: Object of type int64 is not JSON serializable`` after the
    evaluation, when the summary file is written.
    """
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
