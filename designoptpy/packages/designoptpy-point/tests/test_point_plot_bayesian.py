# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Bayesian optimization plots against recorded models and evaluation chronology.

Each frame shows the prediction model available at that iteration.
Previous acquisition values stay separate from newly evaluated points.
Acquisition values use their own nonnegative axis because their units differ from the objective.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image
from point_plot_fixtures import bayesian_stage_result

from designoptpy.point.methods.bayesian_optimization import BayesianOptions, bayesian_optimization
from designoptpy.point.plotting import PlotOptions, plot_bayesian, plot_bayesian_progress_1d
from designoptpy.point.problem import OptimizationProblem


def test_acquisition_uses_an_independent_nonnegative_scale() -> None:
    """Every iteration displays acquisition separately from objective values.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Expected improvement has its own units and scale, so it uses a separate y-axis.

    Regression: Prevent acquisition values from sharing the objective scale or becoming negative.
    """
    result = bayesian_stage_result()
    plots = plot_bayesian_progress_1d(result, number_evaluation_points=64)
    assert len(plots) == (len(result.history) + 1)
    for plotted in plots[1:]:
        objective_axis, acquisition_axis = plotted.axes[0], plotted.axes[-1]
        assert not objective_axis.get_shared_y_axes().joined(objective_axis, acquisition_axis)
        assert acquisition_axis.lines
        for line in acquisition_axis.lines:
            acquisition = np.asarray(line.get_ydata())
            assert np.all(acquisition >= -1e-12)


def test_frames_split_previous_and_newly_evaluated_points() -> None:
    """Newly evaluated points of one iteration are drawn separately.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The fixture records three initial samples and later evaluated rows with offsets.
    Separate public data series preserve which observations were newly added at each
    frame.

    Regression: Prevent newly evaluated samples from being merged with the previous-sample series.
    """

    result = bayesian_stage_result()
    plots = plot_bayesian_progress_1d(result, number_evaluation_points=32)
    initial_count = result.evaluated_points.shape[0] - sum(
        item.evaluated_points.shape[0] for item in result.history
    )
    for plot, expected_points, expected_values in (
        (
            plots[0],
            result.evaluated_points[:initial_count],
            result.evaluated_objectives[:initial_count],
        ),
        (plots[1], result.history[0].evaluated_points, result.history[0].evaluated_objectives),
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
    """Capped records cannot relabel earlier acquisition trials as initial design of
    experiments (DOE).

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Evaluation offsets preserve the initial sample set and the chronology of later
    training points.

    Regression: Prevent capped history from relabeling acquisition samples as initial samples.
    """
    result = bayesian_stage_result()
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
    """Saved progress frames decode as images.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Requested cleanup closes their figures.

    A saved raster must decode to nonconstant image data. Explicit close-after-save
    applies only to figures allocated for those progress frames.

    Regression: Prevent saved progress frames from being unreadable or leaving owned figures open.
    """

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
    """Dimension, grid-size, and save-option validation stay explicit.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    One-dimensional progress requires one design coordinate and at least two grid
    nodes. Save options must be a mapping, and saved snapshots must contain rendered
    data.

    Regression: Prevent accepted invalid plot requests or blank saved snapshot images.
    """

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
