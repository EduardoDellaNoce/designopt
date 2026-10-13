"""Test spreadsheet limits, projection work, and who creates and closes figures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pytest
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

from designopt.core import DeficitScoringPolicy, ResourceBudgetPolicy
from designopt.core.io import WorkbookReadLimits, parse_spreadsheet_value
from designopt.sso import (
    BatchCase,
    Box,
    BoxRunMetrics,
    ComponentRunMetrics,
    DesignEvaluation,
    GeometryWorkPolicy,
    OptimizationPhase,
    SsoResourcePolicy,
    evaluate_selective_projection,
    plot_batch_box_metrics,
    plot_batch_component_metrics,
    plot_box_metrics,
    plot_component_metrics,
    plot_selective_projection,
    read_batch_cases,
)
from designopt.sso.batch import (
    BatchResult,
    BatchRun,
    _configure_callback,
    batch_sso_stochastic_analysis,
    run_batch,
)
from designopt.sso.plotting import (
    SlicePlotPolicy,
    plot_candidate_space_1d,
    plot_candidate_space_2d,
    plot_candidate_space_3d,
)


@pytest.fixture(autouse=True)
def close_test_figures() -> Iterator[None]:
    """Restore only the figures created by this controlled test.

    This test fixture controls figure state around each test. Its cleanup after the test is
    teardown.
    """
    before = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def _table(tmp_path: Path, suffix: str, rows: list[list[object]]) -> Path:
    """Write the same controlled header-inclusive table in either format."""
    path = tmp_path / ("cases" + suffix)
    if suffix == ".csv":
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(rows)
    else:
        workbook = openpyxl.Workbook()
        for row in rows:
            workbook.active.append(row)
        workbook.save(path)
        workbook.close()
    return path


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize(
    "policy,literal,token",
    [
        (ResourceBudgetPolicy(maximum_literal_elements=1), "[1 2]", "elements"),
        (ResourceBudgetPolicy(maximum_literal_depth=1), "{{1}}", "depth"),
    ],
)
def test_batch_forwards_literal_policy(
    tmp_path: Path, suffix: str, policy: ResourceBudgetPolicy, literal: str, token: str
) -> None:
    """Direct, comma-separated values (CSV) and Excel workbook (XLSX) parsing enforce the same
    literal element/depth policy.
    """
    path = _table(tmp_path, suffix, [["ID", "ReferenceID", "Vector"], ["case", "", literal]])
    with pytest.raises(ValueError, match=token):
        parse_spreadsheet_value(literal, resource_policy=policy)
    with pytest.raises(ValueError, match=token):
        read_batch_cases(path, limits=policy)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize("identifier", [None, "   "])
def test_blank_case_ids_reject_with_source_row(
    tmp_path: Path, suffix: str, identifier: object
) -> None:
    """Required IDs cannot become the text None or whitespace-only identifiers."""
    path = _table(tmp_path, suffix, [["ID", "ReferenceID"], [identifier, ""]])
    with pytest.raises(ValueError, match=r"row 2.*ID"):
        read_batch_cases(path)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_numeric_ids_and_text_ids_normalize_predictably(tmp_path: Path, suffix: str) -> None:
    """Numeric identifiers use decimal text and surrounding whitespace is stripped."""
    path = _table(tmp_path, suffix, [["ID", "ReferenceID"], [12, ""], [" case ", " 12 "]])
    cases = read_batch_cases(path)
    assert cases[0].id == "12" and cases[1].id == "case" and cases[1].reference_id == "12"


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize(
    "rows,maximum_rows,maximum_cells,allowed",
    [
        (0, 1, 2, True),
        (1, 1, 4, False),
        (1, 2, 4, True),
        (1, 2, 3, False),
        (2, 2, 6, False),
        (2, 3, 6, True),
    ],
)
def test_csv_and_workbook_share_header_inclusive_caps(
    tmp_path: Path, suffix: str, rows: int, maximum_rows: int, maximum_cells: int, allowed: bool
) -> None:
    """Equivalent format requests accept and reject identical row/cell boundaries."""
    path = _table(
        tmp_path, suffix, [["ID", "ReferenceID"]] + [[str(index), ""] for index in range(rows)]
    )
    limits = WorkbookReadLimits(maximum_rows=maximum_rows, maximum_cells=maximum_cells)
    if allowed:
        cases = read_batch_cases(path, limits=limits)
        assert tuple(case.id for case in cases) == tuple(str(index) for index in range(rows))
    else:
        token = "row" if rows + 1 > maximum_rows else "maximum_cells"
        with pytest.raises(ValueError, match=token):
            read_batch_cases(path, limits=limits)


def test_blank_case_option_inherits_fixed_runner_policy() -> None:
    """A blank cell inherits the fixed cap and a nonblank override changes it."""

    def runner(
        *, evaluator: object, rng: np.random.Generator, maximum_function_evaluations: int
    ) -> int:
        """Return the effective cap as observable configured runner behavior."""
        return maximum_function_evaluations

    result = run_batch(
        (
            BatchCase("blank", "", {"maximum_function_evaluations": None}),
            BatchCase("override", "", {"maximum_function_evaluations": 3}),
        ),
        runner,
        fixed_options={"maximum_function_evaluations": 7},
    )
    assert tuple(run.result for run in result.runs) == (7, 3)


def test_typed_blank_and_explicit_infinite_caps_preserve_intent() -> None:
    """Typed batch workflows inherit blanks and use explicit infinity for unlimited caps."""

    class Evaluator:
        """Provide the model interface without performing model work."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Reject unexpected model evaluations in this test of configuration only."""
            raise AssertionError("unexpected model evaluation")

    def optimizer(
        evaluator: object,
        initial: object,
        bounds: Box,
        *,
        options: object,
        rng: np.random.Generator,
    ) -> SimpleNamespace:
        """Expose the effective cap through a tiny result accepted by the interface."""

        return SimpleNamespace(candidate_box=bounds, cap=options.maximum_function_evaluations)

    result = batch_sso_stochastic_analysis(
        (
            BatchCase("blank", "", {"maximum_function_evaluations": None}),
            BatchCase("unlimited", "", {"maximum_function_evaluations": np.inf}),
        ),
        Evaluator(),
        [0.5],
        [0],
        [1],
        fixed_options={"maximum_function_evaluations": 7},
        box_optimizer=optimizer,
        box_postprocessor=lambda result: result.cap,
    )
    assert result.metrics == (7, None)


def test_bound_callback_keeps_tighter_outer_pass_cap() -> None:
    """Configuration cannot override a stricter hard pass budget supplied by its caller."""

    def callback(*, maximum_passes: int) -> int:
        """Return the cap observed by the actual configured function."""
        return maximum_passes

    bound = _configure_callback(callback, {"maximum_passes": 8})
    assert bound(maximum_passes=3) == 3
    assert bound(maximum_passes=10) == 8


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
    """Inactive performance and physical requirements are neutral while raw evidence survives."""

    class Evaluator:
        """Return controlled requirements in two output columns independent of random samples."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Repeat the controlled requirement row for each sample."""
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
        physical_feasibility_active=mask,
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
    """A custom scoring policy ranks active deficits while labels remain requirement-derived."""

    class Evaluator:
        """Supply one violated requirement and one disabled requirement column."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return a hand-controlled active violation independent of samples."""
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


@pytest.mark.parametrize(
    "dimension,plotter,subplot",
    [
        (1, plot_candidate_space_1d, None),
        (2, plot_candidate_space_2d, None),
        (3, plot_candidate_space_3d, "3d"),
    ],
)
def test_slice_full_dimension_budget_rejects_before_classification(
    dimension: int, plotter: Callable[..., object], subplot: str | None
) -> None:
    """Every slice path budgets embedded design width before classifier work."""

    class Region:
        """Expose a wide domain but reject any classification call."""

        bounds = Box(np.zeros(100), np.ones(100))

        def classify(self, samples: np.ndarray) -> object:
            """Fail if allocation validation accepts the controlled oversized embedding."""
            raise AssertionError("unexpected classification")

    figure = plt.figure()
    axis = figure.add_subplot(projection=subplot)
    fixed = np.zeros(100)
    fixed[:dimension] = np.nan
    with pytest.raises(ValueError, match="maximum_bytes"):
        plotter(
            axis,
            Region(),
            fixed_variables=fixed,
            step_size=0.5,
            allocation_policy=SlicePlotPolicy(maximum_bytes=100),
        )
    axis.plot([0, 1], [0, 1])
    assert plt.fignum_exists(figure.number)


@pytest.mark.parametrize(
    "dimension,plotter,projection",
    [
        (1, plot_candidate_space_1d, None),
        (2, plot_candidate_space_2d, None),
        (3, plot_candidate_space_3d, "3d"),
    ],
)
def test_membership_selection_cannot_redirect_candidate_graphics(
    dimension: int, plotter: Callable[..., object], projection: str | None
) -> None:
    """Draw on the supplied axes even when membership selects another figure.

    Explicit axes references preserve the target after callback side effects.
    The borrowed axes retain their data and display limits.
    """
    target = plt.figure()
    target_axes = target.add_subplot(projection=projection)
    borrowed, borrowed_axes = plt.subplots()
    borrowed_line = borrowed_axes.plot([0, 1], [2, 3])[0]
    borrowed_axes.set_xlim(-2, 2)
    borrowed_axes.set_ylim(-4, 4)

    class Region:
        """Supply spherical membership while selecting the borrowed axes."""

        bounds = Box(np.zeros(dimension), np.ones(dimension))

        def classify(self, samples: np.ndarray) -> SimpleNamespace:
            """Return spherical membership after changing the current axes."""
            plt.sca(borrowed_axes)
            return SimpleNamespace(is_inside=np.sum((samples - 0.5) ** 2, axis=1) <= 0.16)

    graphics = plotter(target_axes, Region(), step_size=0.2)
    artists = graphics if isinstance(graphics, tuple) else (graphics,)
    assert artists
    assert all(artist.axes is target_axes for artist in artists)
    assert target_axes.has_data()
    np.testing.assert_allclose(borrowed_axes.get_xlim(), [-2, 2], atol=1e-12)
    np.testing.assert_allclose(borrowed_axes.get_ylim(), [-4, 4], atol=1e-12)
    np.testing.assert_allclose(borrowed_line.get_ydata(), [2, 3], atol=1e-12)
    assert plt.fignum_exists(borrowed.number)


@pytest.mark.parametrize(
    "kwargs", [{"number_samples": 2, "maximum_total_samples": 1}, {"plot_grid": (1000, 1000)}, {}]
)
def test_projection_plot_resource_preflight_preserves_borrowed_figure(
    kwargs: dict[str, object],
) -> None:
    """High-dimensional pairs and oversized layouts reject before sampling or owned figures."""

    class Evaluator:
        """Reject evaluator work when the projection plan is invalid."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Fail if oversized work reaches evaluation."""
            raise AssertionError("unexpected evaluation")

    dimension = 100 if not kwargs else 2
    _figure, axis = plt.subplots()
    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match=r"maximum_(total_samples|axes)"):
        plot_selective_projection(
            Evaluator(),
            Box(np.zeros(dimension), np.ones(dimension)),
            Box(np.zeros(dimension), np.ones(dimension)),
            **kwargs,
        )
    assert set(plt.get_fignums()) == before
    axis.plot([0, 1], [1, 0])


def _metrics(record: type[BoxRunMetrics] | type[ComponentRunMetrics]) -> BoxRunMetrics:
    """Build two iterations with analytically specified metric histories."""
    return record(
        phase=(OptimizationPhase.EXPLORATION, OptimizationPhase.CONSOLIDATION),
        evaluations=np.array([2, 2]),
        cumulative_evaluations=np.array([2, 4]),
        purity=np.array([0.5, 1.0]),
        measure_before_trim=np.array([1.0, 2.0]),
        measure_after_trim=np.array([0.8, 1.5]),
        normalized_measure=np.array([0.4, 0.75]),
        growth_rate=np.array([0.1, 0.05]),
        cumulative_time=np.array([0.01, 0.02]),
    )


@pytest.mark.parametrize(
    "plotter,record",
    [(plot_box_metrics, BoxRunMetrics), (plot_component_metrics, ComponentRunMetrics)],
)
@pytest.mark.parametrize("stage", ["render", "format_first", "format_later", "save"])
def test_metric_failure_closes_owned_suite_only(
    tmp_path: Path,
    plotter: Callable[..., tuple[Figure, ...]],
    record: type[BoxRunMetrics] | type[ComponentRunMetrics],
    stage: str,
) -> None:
    """Rendering, formatting and saving failures release all invocation-owned figures."""
    sentinel, axis = plt.subplots()
    before = set(plt.get_fignums())
    seen: set[Figure] = set()

    def formatter(figure: Figure) -> None:
        """Raise in the first or a later formatted view, with separately tracked figures created by
        the caller and the test.
        """
        if stage == "format_first" or (stage == "format_later" and seen):
            raise RuntimeError("controlled formatting failure")
        seen.add(figure)

    kwargs: dict[str, object] = {}
    if stage == "render":
        kwargs["line_options"] = {"linewidth": "invalid"}
    elif stage.startswith("format"):
        kwargs["figure_formatter"] = formatter
    else:
        kwargs.update(save_folder=tmp_path, save_options={"formats": "unsupported"})
    with pytest.raises((ValueError, RuntimeError)):
        plotter(_metrics(record), **kwargs)
    assert set(plt.get_fignums()) == before
    axis.plot([0, 1], [0, 1])
    assert plt.fignum_exists(sentinel.number)


@pytest.mark.parametrize(
    "plotter,record",
    [(plot_batch_box_metrics, BoxRunMetrics), (plot_batch_component_metrics, ComponentRunMetrics)],
)
def test_batch_later_render_failure_closes_previous_owned_figures(
    plotter: Callable[..., tuple[Figure, ...]],
    record: type[BoxRunMetrics] | type[ComponentRunMetrics],
) -> None:
    """A later collated render failure also closes successful individual call figures."""
    sentinel, axis = plt.subplots()
    before = set(plt.get_fignums())
    with pytest.raises(ValueError):
        plotter(
            (BatchCase("a", "", {}),),
            (_metrics(record),),
            collated_options={"linewidth": "invalid"},
        )
    assert set(plt.get_fignums()) == before
    axis.plot([0, 1], [1, 0])
    assert plt.fignum_exists(sentinel.number)


def test_batch_value_records_compare_nested_array_results_by_value() -> None:
    """Generic batch results own and compare array values without ambiguous truth values."""
    left = BatchResult(
        (BatchRun(BatchCase("case", "", {"weights": np.array([1, 2])}), np.array([3, 4])),)
    )
    right = BatchResult(
        (BatchRun(BatchCase("case", "", {"weights": np.array([1, 2])}), np.array([3, 4])),)
    )
    assert left == right
    assert not left.runs[0].result.flags.writeable


def test_empty_batch_runs_return_empty_results_without_work() -> None:
    """A known empty case sequence requires no runner or evaluator factory work."""

    def runner(**kwargs: object) -> object:
        """Reject unexpected work for the empty batch."""
        raise AssertionError("unexpected runner")

    assert run_batch((), runner).runs == ()


def test_bound_resource_policies_intersect_and_keep_diagnostics_opt_in() -> None:
    """Bound trimming policies cannot relax caller caps or re-enable disabled diagnostics."""

    def callback(
        *, resources: SsoResourcePolicy, geometry_work: GeometryWorkPolicy, retain_diagnostics: bool
    ) -> tuple[int, int, bool]:
        """Return the effective work limits and retention choice observed by the supplied function
        or object.
        """
        return (
            resources.maximum_trimming_candidates,
            geometry_work.maximum_cells,
            retain_diagnostics,
        )

    bound = _configure_callback(
        callback,
        {
            "resources": SsoResourcePolicy(maximum_trimming_candidates=20),
            "geometry_work": GeometryWorkPolicy(maximum_cells=30),
            "retain_diagnostics": True,
        },
    )
    assert bound(
        resources=SsoResourcePolicy(maximum_trimming_candidates=7),
        geometry_work=GeometryWorkPolicy(maximum_cells=11),
        retain_diagnostics=False,
    ) == (7, 11, False)
    assert bound(
        resources=SsoResourcePolicy(maximum_trimming_candidates=50),
        geometry_work=GeometryWorkPolicy(maximum_cells=60),
        retain_diagnostics=True,
    ) == (20, 30, True)


def test_bound_callback_preserves_positional_outer_pass_cap() -> None:
    """A positional hard pass budget survives configured keyword binding."""

    def callback(maximum_passes: int) -> int:
        """Return the observed pass budget."""
        return maximum_passes

    bound = _configure_callback(callback, {"maximum_passes": 8})
    assert bound(3) == 3


@pytest.mark.parametrize("size", [0, 1])
def test_projection_empty_and_fully_disabled_channels_keep_neutral_score(size: int) -> None:
    """Absent requirements and disabled physical requirements keep the neutral good score."""

    class Evaluator:
        """Expose no performance requirements and optionally one disabled physical violation."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return an empty performance array and a controlled physical-deficit column."""
            return DesignEvaluation(np.empty((len(samples), 0)), np.full((len(samples), size), 9.0))

    (projection,) = evaluate_selective_projection(
        Evaluator(),
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=2,
        physical_feasibility_active=np.zeros(size, dtype=bool),
    )
    np.testing.assert_allclose(projection.score, [-1, -1], atol=1e-12)
    assert np.all(projection.is_good) and np.all(projection.is_feasible)


@pytest.mark.parametrize(
    "plot_dimension,plotter,projection",
    [
        (1, plot_candidate_space_1d, None),
        (2, plot_candidate_space_2d, None),
        (3, plot_candidate_space_3d, "3d"),
    ],
)
def test_slice_classification_batches_preserve_all_inside_geometry(
    plot_dimension: int, plotter: Callable[..., object], projection: str | None
) -> None:
    """Classify bounded batches and render the full all-inside interval, square, or cube.

    The batch cap limits each classifier request. It must not suppress classification
    or truncate the accepted region.

    Parameters
    ----------
    plot_dimension : int
        Number of displayed design coordinates.
    plotter : callable
        Public slice plotter for the displayed dimension.
    projection : str or None
        Use three-dimensional axes for the cube and ordinary axes otherwise.
    """
    classified_batches = []

    class Region:
        """Classify finite unit-domain rows and retain the actual requests."""

        bounds = Box(np.zeros(plot_dimension), np.ones(plot_dimension))

        def classify(self, samples: np.ndarray) -> object:
            """Check the request cap and return membership for every supplied row."""
            assert 0 < len(samples) <= 2
            assert samples.shape[1] == plot_dimension
            assert np.all(np.isfinite(samples))
            assert np.all(self.bounds.classify(samples)[0])
            classified_batches.append(samples.copy())
            return SimpleNamespace(is_inside=np.ones(len(samples), dtype=bool))

    figure = plt.figure()
    axis = figure.add_subplot(projection=projection)
    artists = plotter(
        axis,
        Region(),
        step_size=0.5,
        allocation_policy=SlicePlotPolicy(classification_batch_size=2),
    )
    assert classified_batches
    assert artists
    assert all(artist.axes is axis for artist in artists)
    if plot_dimension == 1:
        horizontal = np.concatenate([artist.get_xdata() for artist in artists])
        vertical = np.concatenate([artist.get_ydata() for artist in artists])
        assert horizontal.size
        assert np.all((horizontal >= 0.0) & (horizontal <= 1.0))
        np.testing.assert_allclose([horizontal.min(), horizontal.max()], [0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(vertical, 0.0, atol=1e-12)
    elif plot_dimension == 2:
        vertices = np.concatenate(
            [
                artist.get_patch_transform().transform(artist.get_path().vertices)
                for artist in artists
            ]
        )
        assert vertices.size
        assert np.all((vertices >= -1e-12) & (vertices <= 1.0 + 1e-12))
        np.testing.assert_allclose(vertices.min(axis=0), [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(vertices.max(axis=0), [1.0, 1.0], atol=1e-12)
    else:
        assert all(isinstance(artist, Poly3DCollection) for artist in artists)
        corners = np.array(
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 1, 1],
            ],
            dtype=float,
        )
        for elevation, azimuth in ((20.0, 15.0), (40.0, 110.0)):
            axis.view_init(elev=elevation, azim=azimuth)
            figure.canvas.draw()
            vertices = np.concatenate(
                [path.vertices for artist in artists for path in artist.get_paths()]
            )
            assert vertices.size and np.all(np.isfinite(vertices))
            projected = np.column_stack(proj3d.proj_transform(*corners.T, axis.get_proj())[:2])
            hull = ConvexHull(projected)
            assert np.all(vertices @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-8)
            for corner in projected:
                assert np.min(np.linalg.norm(vertices - corner, axis=1)) < 1e-8
            np.testing.assert_allclose(vertices.min(axis=0), projected.min(axis=0), atol=1e-8)
            np.testing.assert_allclose(vertices.max(axis=0), projected.max(axis=0), atol=1e-8)


def test_empty_typed_batch_preserves_empty_result_channels_without_work() -> None:
    """An empty solution space optimization (SSO) batch returns aligned empty output arrays without
    model
    or factory work.
    """

    class Evaluator:
        """Expose the required model interface while rejecting unexpected work."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Reject any model call from an empty case sequence."""
            raise AssertionError("unexpected model evaluation")

    def factory(case: BatchCase) -> Evaluator:
        """Reject any factory call from an empty case sequence."""
        raise AssertionError("unexpected factory")

    result = batch_sso_stochastic_analysis(
        (), Evaluator(), [0.5], [0], [1], evaluator_factory=factory
    )
    assert result.cases == () and result.solution_spaces == ()
    assert result.metrics == () and result.optimization_results == ()


def test_projection_rejects_complex_sampler_output_without_discarding_imaginary_data() -> None:
    """The public sampler boundary preserves the real design input and result rules before
    evaluation.
    """

    class Evaluator:
        """Reject evaluator work for an invalid sampled design."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Fail if complex output is silently coerced and reaches evaluation."""
            raise AssertionError("unexpected evaluation")

    def sampler(box: Box, number_samples: int, *, rng: np.random.Generator) -> np.ndarray:
        """Return a controlled complex with one sample per row design batch."""
        return np.full((number_samples, box.dimension), 0.5 + 0j)

    with pytest.raises(ValueError, match="real"):
        evaluate_selective_projection(
            Evaluator(),
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            sampling_method=sampler,
            number_samples=2,
        )


def test_invalid_projection_scoring_policy_rejects_before_evaluator_work() -> None:
    """A malformed scoring supplied function or object is diagnosed at the public boundary."""

    class Evaluator:
        """Reject any evaluation caused by invalid scoring configuration."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Fail if an invalid scoring policy reaches evaluator work."""
            raise AssertionError("unexpected evaluation")

    with pytest.raises(TypeError, match="performance_scoring"):
        evaluate_selective_projection(
            Evaluator(), Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), performance_scoring={}
        )


def test_blank_unknown_case_option_still_rejects_before_factory() -> None:
    """Blank inheritance does not suppress validation of unknown option names."""

    class Evaluator:
        """Provide a valid model interface with no allowed work."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Reject unexpected model work for invalid options."""
            raise AssertionError("unexpected model evaluation")

    def factory(case: BatchCase) -> Evaluator:
        """Reject any evaluator construction before complete option validation."""
        raise AssertionError("unexpected factory")

    with pytest.raises(ValueError, match="unsupported batch SSO options"):
        batch_sso_stochastic_analysis(
            (BatchCase("invalid", "", {"unknown_policy": None}),),
            Evaluator(),
            [0.5],
            [0],
            [1],
            evaluator_factory=factory,
        )
