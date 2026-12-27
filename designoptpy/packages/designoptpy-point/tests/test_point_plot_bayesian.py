# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Bayesian optimization plots against recorded models and evaluation chronology."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex
from numpy.typing import ArrayLike
from PIL import Image
from point_bayesian_feasibility_fixtures import NearestNeighborModel, modeled_feasibility_run
from point_plot_fixtures import ControlledSurrogate, bayesian_stage_result

from designoptpy.core.arrays import FloatArray
from designoptpy.point.methods.bayesian_optimization import (
    BayesianIteration,
    BayesianOptions,
    GaussianProcessPrediction,
    bayesian_optimization,
    expected_improvement,
    probability_of_improvement,
)
from designoptpy.point.plotting import (
    PlotOptions,
    plot_bayesian,
    plot_bayesian_history,
    plot_bayesian_progress_1d,
)
from designoptpy.point.problem import OptimizationProblem
from designoptpy.point.results import BayesianOptimizationResult


def _bayesian_history(result: BayesianOptimizationResult) -> tuple[BayesianIteration, ...]:
    """Require a Bayesian record for every retained iteration."""
    records: list[BayesianIteration] = []
    for record in result.history:
        assert isinstance(record, BayesianIteration)
        records.append(record)
    return tuple(records)


def test_acquisition_uses_an_independent_nonnegative_scale() -> None:
    """Acquisition values use their own nonnegative y-axis, apart from the objective scale."""
    result = bayesian_stage_result()
    plots = plot_bayesian_progress_1d(result, number_evaluation_points=64)
    assert len(plots) == (len(result.history) + 1)
    for plotted in plots[1:]:
        objective_axis, acquisition_axis = plotted.axes[0], plotted.axes[-1]
        # Expected improvement has its own units, so it needs its own y-axis.
        assert not objective_axis.get_shared_y_axes().joined(objective_axis, acquisition_axis)
        assert acquisition_axis.lines
        for line in acquisition_axis.lines:
            acquisition = np.asarray(line.get_ydata())
            assert np.all(acquisition >= -1e-12)


def test_frames_split_previous_and_newly_evaluated_points() -> None:
    """Each frame draws its newly evaluated points apart from the previous samples."""

    result = bayesian_stage_result()
    plots = plot_bayesian_progress_1d(result, number_evaluation_points=32)
    # Rows that no record evaluated are the initial samples.
    history = _bayesian_history(result)
    initial_count = result.evaluated_points.shape[0] - sum(
        item.evaluated_points.shape[0] for item in history
    )
    for plot, expected_points, expected_values in (
        (
            plots[0],
            result.evaluated_points[:initial_count],
            result.evaluated_objectives[:initial_count],
        ),
        (plots[1], history[0].evaluated_points, history[0].evaluated_objectives),
        (
            plots[1],
            result.evaluated_points[:initial_count],
            result.evaluated_objectives[:initial_count],
        ),
    ):
        assert any(
            np.asarray(line.get_xdata()).shape == expected_points[:, 0].shape
            and np.allclose(line.get_xdata(), expected_points[:, 0], atol=1e-12)
            and np.allclose(line.get_ydata(), np.asarray(expected_values).reshape(-1), atol=1e-12)
            for line in plot.axes[0].lines
        )


def test_sparse_bayesian_frames_keep_initial_doe_and_actual_previous_samples() -> None:
    """Capped history does not relabel acquisition samples as initial samples."""
    result = bayesian_stage_result()
    # The dropped first record evaluated 0.25. The next frame must show it as a
    # previous sample, and frame 0 must keep the three initial samples only.
    result = replace(result, history=result.history[1:])
    plots = plot_bayesian_progress_1d(result, number_evaluation_points=8)
    assert any(
        np.shape(line.get_xdata()) == (3,)
        and np.allclose(line.get_xdata(), [-0.5, 0.0, 0.5], rtol=0.0, atol=1e-12)
        for line in plots[0].axes[0].lines
    )
    assert any(
        np.shape(line.get_xdata()) == (4,)
        and np.allclose(line.get_xdata(), [-0.5, 0.0, 0.5, 0.25], rtol=0.0, atol=1e-12)
        for line in plots[1].axes[0].lines
    )


def test_save_folder_writes_readable_progress_frames_and_closes_owned_figures() -> None:
    """Saved progress frames decode as nonconstant images, and their figures close."""

    result = bayesian_stage_result()
    with TemporaryDirectory() as folder:
        plots = plot_bayesian_progress_1d(
            result,
            number_evaluation_points=16,
            save_folder=folder,
            close_figure_after_saving=True,
            save_options={"dpi": 60},
        )
        images = tuple(Path(folder).glob("*.png"))
        assert images
        assert plots
        for plotted in plots:
            assert not plt.fignum_exists(plotted.figure.number)
        for filename in images:
            with Image.open(filename) as image:
                image.load()
                assert image.width > 1
                assert image.height > 1
                assert np.ptp(np.asarray(image)) > 0


def test_invalid_requests_and_the_snapshot_save_hook() -> None:
    """Invalid grid sizes, save options, and dimensions raise; saved snapshots are not blank."""

    result = bayesian_stage_result()
    with pytest.raises(ValueError, match="number_evaluation_points"):
        plot_bayesian_progress_1d(result, number_evaluation_points=1)
    with pytest.raises(TypeError, match="save_options"):
        plot_bayesian_progress_1d(result, save_options=("dpi", 60))  # type: ignore[arg-type]
    multi_dimensional = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.array([[0.0, 0.0]]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
    )
    two_dimensional = bayesian_optimization(
        multi_dimensional,
        options=BayesianOptions(
            max_iterations=1,
            initial_evaluations=3,
            trial_batch_size=2,
            rng=np.random.default_rng(32),
        ),
    )
    with pytest.raises(ValueError, match="one design variable"):
        plot_bayesian_progress_1d(two_dimensional)
    with TemporaryDirectory() as folder:
        plot_bayesian(result, plot_options=PlotOptions(save_path=folder))
        images = tuple(Path(folder).glob("*.png"))
        assert images
        for filename in images:
            with Image.open(filename) as image:
                image.load()
                assert np.ptp(np.asarray(image)) > 0


def _counting_problem(calls: list[int]) -> OptimizationProblem:
    """Return the ``bayesian_stage_result`` problem with an objective that records row counts."""

    def objective(points: FloatArray) -> FloatArray:
        """Record one call and return ``(x - 0.25) ** 2`` per design row."""
        calls.append(int(np.shape(points)[0]))
        return np.asarray((points[:, 0] - 0.25) ** 2, dtype=np.float64)

    return OptimizationProblem.from_bounds(objective, [[0.0]], [-1.0], [1.0])


def test_bayesian_history_draws_retained_scalars_without_models() -> None:
    """The history view draws retained scalars without models or calls, broken at gaps."""

    def refuse(points: FloatArray) -> FloatArray:
        """Fail the test if the history view evaluates the objective."""
        raise AssertionError(f"the history view called the objective with {len(points)} rows")

    result = bayesian_stage_result()
    history = tuple(
        replace(record, iteration=iteration, surrogate=None, previous_surrogate=None)
        # Renumber the two records to iterations 1 and 3 of 3, and remove every model.
        for record, iteration in zip(_bayesian_history(result), (1, 3), strict=True)
    )
    result = replace(
        result,
        problem=OptimizationProblem.from_bounds(refuse, [[0.0]], [-1.0], [1.0]),
        history=history,
        n_iterations=3,
        surrogate=None,
        initial_surrogate=None,
    )
    plotted = plot_bayesian_history(result)
    objective_axis, acquisition_axis = plotted.axes
    (objective_line,) = objective_axis.lines
    (acquisition_line,) = acquisition_axis.lines
    # Iteration 0 holds the initial value (0 - 0.25) ** 2 = 0.0625. Iteration 2 is not
    # retained, so a NaN point separates iterations 1 and 3.
    np.testing.assert_array_equal(objective_line.get_xdata(), [0.0, 1.0, np.nan, 3.0])
    np.testing.assert_array_equal(objective_line.get_ydata(), [0.0625, 0.0, np.nan, 0.0])
    np.testing.assert_array_equal(acquisition_line.get_xdata(), [1.0, np.nan, 3.0])
    np.testing.assert_array_equal(acquisition_line.get_ydata(), [0.4, np.nan, 0.4])
    assert plotted.figure.get_suptitle() == (
        "Bayesian optimization history, 2 of 3 iterations retained"
    )


@pytest.mark.parametrize(
    ("objective_curve", "expected_calls", "expected_label"),
    [
        # One 16-point grid serves all three frames.
        ("evaluate", [16], "objective (true)"),
        ("omit", [], None),
        (np.array([[-1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]), [], "objective (supplied)"),
    ],
    ids=["evaluate", "omit", "supplied"],
)
def test_objective_curve_modes_control_objective_calls(
    objective_curve: str | FloatArray, expected_calls: list[int], expected_label: str | None
) -> None:
    """Each objective-curve mode makes only its own objective calls, and the grid is capped."""
    calls: list[int] = []
    result = replace(bayesian_stage_result(), problem=_counting_problem(calls))
    plots = plot_bayesian_progress_1d(
        result, number_evaluation_points=16, objective_curve=objective_curve
    )
    assert calls == expected_calls
    assert len(plots) == 3
    for plotted in plots:
        curves = [
            line for line in plotted.axes[0].lines if str(line.get_label()).startswith("objective")
        ]
        if expected_label is None:
            assert not curves
            continue
        (curve,) = curves
        assert curve.get_label() == expected_label
        legend = plotted.axes[0].get_legend()
        assert legend is not None
        assert expected_label in [text.get_text() for text in legend.get_texts()]
        if not isinstance(objective_curve, str):
            np.testing.assert_array_equal(curve.get_xdata(), objective_curve[:, 0])
            np.testing.assert_array_equal(curve.get_ydata(), objective_curve[:, 1])
    # The cap check runs before the grid exists, so it makes no call and opens no figure.
    calls.clear()
    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="max_evaluation_points"):
        plot_bayesian_progress_1d(
            result,
            number_evaluation_points=11,
            max_evaluation_points=10,
            objective_curve=objective_curve,
        )
    assert calls == []
    assert set(plt.get_fignums()) == before


def test_supplied_acquisition_function_draws_its_scores() -> None:
    """Frames of a probability-of-improvement run draw and name that acquisition."""
    result = bayesian_stage_result()
    plots = plot_bayesian_progress_1d(
        result, number_evaluation_points=9, acquisition_function=probability_of_improvement
    )
    grid = np.linspace(-1.0, 1.0, 9).reshape(-1, 1)
    for plotted, record in zip(plots[1:], _bayesian_history(result), strict=True):
        acquisition_axis = plotted.axes[-1]
        (line,) = [
            line for line in acquisition_axis.lines if not str(line.get_label()).startswith("_")
        ]
        assert line.get_label() == "probability of improvement (previous model)"
        assert record.previous_best_value is not None
        assert isinstance(record.previous_surrogate, ControlledSurrogate)
        expected = probability_of_improvement(
            grid,
            record.previous_surrogate,
            record.previous_best_value,
            record.exploration,
        )
        np.testing.assert_allclose(np.asarray(line.get_ydata()), expected, rtol=0.0, atol=1e-12)
        assert acquisition_axis.get_title(loc="left").startswith(
            "acquisition: probability of improvement (PI) of the previous model"
        )
        assert acquisition_axis.get_ylabel() == "probability of\nimprovement"


def test_frame_names_pad_to_the_largest_retained_iteration(tmp_path: Path) -> None:
    """Frame names pad to the largest retained iteration; figure options reach every frame."""
    result = bayesian_stage_result()
    history = tuple(
        replace(record, iteration=iteration)
        for record, iteration in zip(result.history, (1, 10), strict=True)
    )
    plots = plot_bayesian_progress_1d(
        replace(result, history=history, n_iterations=10),
        number_evaluation_points=8,
        save_folder=tmp_path,
        save_options={"dpi": 40},
        figure_options={"facecolor": "#eeeeee"},
    )
    # The iterations are 1 and 10. Padding to the record count (one digit) would give
    # names that sort out of iteration order beyond nine.
    assert sorted(path.name for path in tmp_path.glob("*.png")) == [
        "InitialData.png",
        "Iteration-01.png",
        "Iteration-10.png",
    ]
    assert len(plots) == 3
    for plotted in plots:
        assert to_hex(plotted.figure.get_facecolor()) == "#eeeeee"


class _ConstantDeviationSurrogate:
    """Predict mean 0 and one fixed standard deviation at every design row."""

    def __init__(self, standard_deviation: float) -> None:
        """Store the finite nonnegative standard deviation of every prediction."""
        self.standard_deviation = standard_deviation

    def predict(
        self, points: ArrayLike, *, uncertainty_kind: Literal["response", "latent"] = "response"
    ) -> GaussianProcessPrediction:
        """Return mean 0 and the stored standard deviation for each query row."""
        count = np.atleast_2d(np.asarray(points, dtype=np.float64)).shape[0]
        return GaussianProcessPrediction(
            np.zeros(count),
            np.full(count, self.standard_deviation),
            uncertainty_kind=uncertainty_kind,
        )


@pytest.mark.filterwarnings("error:constrained_layout not applied")
def test_an_overflowing_band_is_an_input_error() -> None:
    """Overflowing edges raise ValueError. Wide finite bands keep score ticks on the page."""
    results: dict[float, BayesianOptimizationResult] = {}
    # The band edges are +/- 1.96 * deviation. 1.96e308 exceeds the largest float64
    # (about 1.8e308) and overflows; 1.96e307 is finite.
    for deviation in (1e308, 1e307):
        model = _ConstantDeviationSurrogate(deviation)
        result = bayesian_stage_result()
        history = tuple(
            replace(record, surrogate=model, previous_surrogate=model)
            for record in _bayesian_history(result)
        )
        results[deviation] = replace(
            result, surrogate=model, initial_surrogate=model, history=history
        )
    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="95 % band needs finite edges"):
        plot_bayesian_progress_1d(
            results[1e308], number_evaluation_points=9, objective_curve="omit"
        )
    assert set(plt.get_fignums()) == before
    plots = plot_bayesian_progress_1d(
        results[1e307], number_evaluation_points=9, objective_curve="omit"
    )
    assert len(plots) == 3
    for plotted in plots:
        plotted.figure.canvas.draw()
        for label in plotted.axes[1].get_yticklabels():
            assert label.get_window_extent().x0 >= plotted.figure.bbox.x0
        (band,) = plotted.axes[0].collections
        heights = np.asarray(band.get_paths()[0].vertices, dtype=np.float64)[:, 1]
        np.testing.assert_allclose(
            np.array([heights.min(), heights.max()]), np.array([-1.96e307, 1.96e307])
        )


def test_progress_views_label_the_feasibility_score_of_each_iteration() -> None:
    """Progress views name and draw the feasibility score that each iteration optimized."""
    # Iteration 1 seeks feasibility. Iteration 2 weights expected improvement by the
    # probability of feasibility.
    result = modeled_feasibility_run()
    frames = plot_bayesian_progress_1d(result, number_evaluation_points=16, objective_curve="omit")
    grid = np.linspace(0.0, 1.0, 16).reshape(-1, 1)
    first, second = _bayesian_history(result)
    # The multiplication sign is math text, because the text font has no such glyph.
    times = r"$\times$"
    expected_lines = {
        1: (
            "probability of\nfeasibility",
            "acquisition: probability of feasibility (PF); no feasible observation yet",
            "probability of feasibility (previous models)",
        ),
        2: (
            f"EI {times} PF",
            f"acquisition: expected improvement (EI) {times} probability of feasibility (PF)",
            f"EI {times} PF (previous models)",
        ),
    }
    assert first.previous_feasibility_model is not None
    assert second.previous_feasibility_model is not None
    assert second.previous_best_value is not None
    assert isinstance(second.previous_surrogate, NearestNeighborModel)
    expected_scores = {
        1: first.previous_feasibility_model.probability(grid),
        2: expected_improvement(
            grid,
            second.previous_surrogate,
            second.previous_best_value,
            second.exploration,
        )
        * second.previous_feasibility_model.probability(grid),
    }
    for iteration, frame in zip((1, 2), frames[1:], strict=True):
        acquisition_axis = frame.axes[1]
        y_label, title, line_label = expected_lines[iteration]
        assert acquisition_axis.get_ylabel() == y_label
        assert acquisition_axis.get_title(loc="left").startswith(title)
        (score_line,) = (line for line in acquisition_axis.lines if line.get_label() == line_label)
        np.testing.assert_allclose(
            np.asarray(score_line.get_ydata()), expected_scores[iteration], rtol=0.0, atol=1e-12
        )
    history = plot_bayesian_history(result)
    # A PF-alone record proves an infeasible start: the legend must not claim feasibility.
    incumbent_labels = {str(line.get_label()) for line in history.axes[0].lines}
    assert "incumbent: best design so far" in incumbent_labels
    assert not any("best feasible" in label for label in incumbent_labels)
    acquisition_axis = history.axes[1]
    assert acquisition_axis.get_ylabel() == "largest\nsearch score"
    assert acquisition_axis.get_title(loc="left").splitlines()[1] == (
        f"diamonds: acquisition {times} PF; squares: PF alone; PF: probability of feasibility"
    )
    # The two score kinds have different meanings, so no line joins them.
    series = {line.get_marker(): line for line in acquisition_axis.lines}
    assert set(series) == {"D", "s"}
    np.testing.assert_array_equal(series["s"].get_xdata(), [1.0])
    np.testing.assert_array_equal(series["D"].get_xdata(), [2.0])
