# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check benchmark sampling, statistics, and plotted numeric geometry.

One- and two-dimensional benchmarks use structured grids; higher dimensions use random
samples. Literal Booth and Forrester values give the expected numbers. The call of the example
entry ``run`` passes a temporary results folder and ``show_figures=False``, so it writes no file
into the repository and opens no window.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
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


def _assert_booth_surface(figure: Figure) -> None:
    """Locate the actual surface through projected formula-based corner heights.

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
    The four literal heights are projected with the public axes transform and compared
    within 1e-10.
    """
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
    The function matches coordinates to source rows within numerical tolerance. It requires
    each nonempty collection to contain one class. Drawing order and palette are
    unrestricted.

    Coordinate matching uses 1e-12 tolerances; distinct source designs make each match
    unique.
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
    assert result.design_samples[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert result.output_values[0, 0] == pytest.approx(5 * np.pi + 1)
    assert np.all(np.isfinite(result.output_values))


def test_2d_benchmark_uses_a_structured_grid_of_the_requested_resolution() -> None:
    """A three-level Cartesian Booth grid associates each point with its literal value.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The Booth objective is (x+2*y-7)**2+(2*x+y-5)**2. Three levels in each coordinate give
    nine combinations.

    Regression: Cartesian grids dropping combinations or misaligning response rows.
    """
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
    assert result.design_samples.shape == (64, 10)
    assert np.all((result.design_samples >= -5) & (result.design_samples <= 5))
    assert np.all(np.ptp(result.design_samples, axis=0) > 1)
    function = BENCHMARK_REGISTRY["Ackley-10-RegularLimits"].function
    np.testing.assert_allclose(
        result.output_values[:, 0], np.ravel(function(result.design_samples)), atol=1e-12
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
    (x+2*y-7)**2+(2*x+y-5)**2 on the four combinations of -10 and 10.

    Regression: benchmark summary reductions disagreeing with the four analytic corner values.
    """
    result = compute_benchmark_statistics("Booth", n_levels_2d=2)
    (stats,) = result.per_output
    assert result.percentage_good == pytest.approx(0.0, abs=1e-10)
    assert stats.mean == pytest.approx(1074.0)
    assert stats.median == pytest.approx(734.0)
    assert stats.minimum == pytest.approx(234.0)
    assert stats.maximum == pytest.approx(2594.0)


def test_statistics_table_returns_one_result_per_requested_benchmark() -> None:
    """Return ordered statistics for every requested benchmark.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Printing is observational; the returned records retain the requested benchmark
    identities.

    Regression: statistics tables dropping or reordering requested result records.
    """
    results = print_benchmark_statistics_table(("Booth", "Branin"))
    assert all(isinstance(result, BenchmarkStatistics) for result in results)
    assert [result.benchmark_key for result in results] == ["Booth", "Branin"]


def test_default_booth_grid_recovers_manual_coupled_minimum() -> None:
    """The default grid includes [110/99,290/99], with residuals -3/99 and 15/99.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The two residual squares sum to ((-3)**2+15**2)/99**2=234/9801.

    Regression: the default Booth grid missing its best coupled grid point.
    """
    result = compute_benchmark_statistics("Booth")
    assert result.per_output[0].minimum == pytest.approx(234 / 9801, abs=1e-10)
    np.testing.assert_allclose(np.min(result.design_samples, axis=0), [-10, -10], atol=1e-12)
    np.testing.assert_allclose(np.max(result.design_samples, axis=0), [10, 10], atol=1e-12)


def test_one_level_grid_uses_the_midpoint_and_has_no_surface() -> None:
    """One Booth level is the midpoint (0, 0) with value 74; a surface needs two levels.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Statistics of another benchmark are rejected by the dispatcher.

    Regression: one-level grids losing midpoint or surface and identity validation.
    """
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=1)
    np.testing.assert_allclose(statistics.design_samples, [[0.0, 0.0]], atol=1e-12)
    np.testing.assert_allclose(statistics.output_values, [[74.0]], atol=1e-12)
    with pytest.raises(ValueError, match="surface"):
        plot_benchmark_2d_surface(statistics)
    with pytest.raises(ValueError, match="benchmark_key"):
        plot_benchmark("Branin", statistics=statistics)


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
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=3)
    assert pickle.loads(pickle.dumps(statistics)) == statistics
    with pytest.raises(ValueError):
        statistics.design_samples[0, 0] = 9.0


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
    The public line data must match the source output column.

    Regression: curve plots drawing values that differ from retained statistics.
    """
    statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=20)
    figure = plot_benchmark_1d(statistics)
    request.addfinalizer(figure.clear)
    assert isinstance(figure, Figure)
    curve = figure.axes[0].get_lines()[0]
    np.testing.assert_allclose(curve.get_ydata(), statistics.output_values[:, 0])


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
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=2)
    figure = plot_benchmark_2d_surface(statistics)
    request.addfinalizer(figure.clear)
    assert figure.axes[0].name == "3d"
    _assert_booth_surface(figure)


def test_2d_projection_figure_partitions_every_sample(request: pytest.FixtureRequest) -> None:
    """Every source design appears once in its class, independent of palette and grouping.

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
    corners in their supported views.

    Regression: plot dispatch producing missing or numerically incorrect content.
    """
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
    """Return no plot for benchmarks with more than two variables.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The dispatcher supports only one-variable curves and two-variable surfaces and
    projections.

    Regression: high-dimensional benchmarks receiving misleading low-dimensional plots.
    """
    assert plot_benchmark("Ackley-10-RegularLimits", rng=np.random.default_rng(1)) == ()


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


def test_run_with_kept_figures_saves_each_view_and_leaves_it_open(tmp_path: Path) -> None:
    """A run with ``keep_figures=True`` saves the table and both views and keeps them open.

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
    Booth has two variables and one output, so the run draws a surface and a classification
    projection. The run folder must hold the printed table and one Portable Network Graphics
    (PNG) file per view. The two figures must stay in the pyplot figure list after the call,
    so that the caller can show them. The autouse fixture of ``conftest.py`` closes them after
    the test.

    Regression: kept figures that are closed, unsaved, or not managed by pyplot, or a table
    that is printed outside the run folder.
    """
    open_figures = set(plt.get_fignums())
    (statistics,) = run(
        keys=("Booth",), results_folder=tmp_path, show_figures=False, keep_figures=True
    )
    assert statistics.benchmark_key == "Booth"
    (run_folder,) = (tmp_path / "visualize_benchmark_functions").iterdir()
    for name in ("Booth_surface.png", "Booth_projection.png"):
        assert (run_folder / name).read_bytes().startswith(b"\x89PNG")
    assert statistics.display_name in (run_folder / "Console Output.txt").read_text(
        encoding="utf-8"
    )
    assert len(set(plt.get_fignums()) - open_figures) == 2
