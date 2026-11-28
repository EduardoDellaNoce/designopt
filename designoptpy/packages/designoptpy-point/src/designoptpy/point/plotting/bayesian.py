# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw Bayesian surrogate predictions, uncertainty, acquisition curves, and run histories.

The surrogate and progress views require one design variable and saved predictive models.
Prediction standard deviations set the displayed uncertainty intervals.
Progress figures use the previous model for acquisition and the updated model for prediction.
The history view draws only the retained scalar records of a run: it accepts any number of
design variables, needs no model, and calls no objective.

A surrogate is a model fitted to recorded observations.
Acquisition is the score used to select the next evaluation.

Under modeled feasibility, the stored score of an iteration is the acquisition weighted by the
modeled probability of feasibility (PF), or PF alone before a feasible observation exists. Each
record names its score in ``acquisition_kind``, and both progress views label the drawn score by
that kind, so a feasibility-weighted score never reads as plain expected improvement.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_size, item_color
from designoptpy.core.validation import validate_integer
from designoptpy.point.methods.bayesian_optimization import (
    AcquisitionFunction,
    BayesianAcquisitionKind,
    BayesianIteration,
    SurrogateModel,
    expected_improvement,
    probability_of_improvement,
)
from designoptpy.point.results import BayesianOptimizationResult

from .base import (
    PlotOptions,
    PlotResult,
    _close_new_figures_on_error,
    _figure_context,
    _finalize_plot,
    _finish_owned_figure,
    _iteration_axis,
    _legend_above,
    _log_if_wide,
    _number,
    _save_point_figure,
    _target_axes,
    _tick_number,
)

type ObjectiveCurve = Literal["evaluate", "omit"] | ArrayLike
"""Source of the objective curve of the Bayesian progress frames.

``"evaluate"`` evaluates the problem objective once on the prediction grid. ``"omit"`` draws
no objective curve. A finite real array of shape ``(n, 2)``, ``n >= 2``, supplies the curve:
column 0 holds the designs and column 1 the objective values.
"""

_BAND_ALPHA = 0.2
"""Opacity of a prediction uncertainty band."""

_NEW_POINT: dict[str, object] = {
    "linestyle": "None",
    "marker": "D",
    "markersize": 8.0,
    "markerfacecolor": item_color(2),
    "markeredgecolor": NEUTRAL_COLOR,
    "markeredgewidth": 1.0,
    "zorder": 4.0,
    "clip_on": False,
}
"""Marker of a newly evaluated design: a yellow diamond with a dark edge."""

_OLD_POINT: dict[str, object] = {
    "linestyle": "None",
    "marker": "o",
    "markersize": 6.0,
    "markerfacecolor": NEUTRAL_COLOR,
    "markeredgecolor": "white",
    "markeredgewidth": 0.8,
    "zorder": 3.5,
    "clip_on": False,
}
"""Marker of an earlier evaluated design: a dark circle with a white edge."""


@_close_new_figures_on_error
def plot_bayesian(
    result: BayesianOptimizationResult,
    *,
    ax: Axes | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a one-dimensional Bayesian surrogate, uncertainty, and samples.

    The surrogate is a model fitted to stored observations.
    Posterior predictions use those observations to update the predicted mean and uncertainty.

    Parameters
    ----------
    result : BayesianOptimizationResult
        One-dimensional Bayesian result containing a predictive surrogate
        and its evaluated points/objectives.
    ax : Axes | None
        Axes that receive the plot. ``None`` creates a new figure with one axes.
    plot_options : PlotOptions | None
        Grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult
        Figure with posterior mean, 95-percent response uncertainty band, and samples.

    Notes
    -----
    The function predicts on 400 equally spaced points across the design bounds.
    It draws the mean as a blue line and ``mean +/- 1.96 * standard_deviation`` as a light blue
    band, with the evaluated designs as dark points on top. An open dark diamond marks the best
    evaluated design (lowest objective), and short ticks just inside the bottom edge (a rug)
    mark the position of every evaluated design, so designs that overlap in a cluster stay
    countable.
    The band approximates a central 95-percent interval for a Gaussian predictive response,
    as in the progress frames. A supplied axes keeps the font of its caller; ``None`` creates a
    figure in the package style.
    """

    if result.problem.bounds.dimension != 1:
        raise ValueError("Bayesian surrogate plotting currently requires one dimension.")
    model = _saved_model(result.surrogate)
    grid = np.linspace(result.problem.bounds.lower[0], result.problem.bounds.upper[0], 400).reshape(
        -1, 1
    )
    prediction = model.predict(grid)
    with _figure_context(ax is None):
        figure, axis = _target_axes(ax)
        axis.fill_between(
            grid[:, 0],
            prediction.mean - 1.96 * prediction.standard_deviation,
            prediction.mean + 1.96 * prediction.standard_deviation,
            color=item_color(0),
            alpha=_BAND_ALPHA,
            linewidth=0.0,
            label=r"95 % interval, mean $\pm 1.96\,\sigma$",
        )
        axis.plot(
            grid[:, 0], prediction.mean, color=item_color(0), linewidth=1.6, label="surrogate mean"
        )
        axis.scatter(
            result.evaluated_points[:, 0],
            result.evaluated_objectives,
            s=30.0,
            color=NEUTRAL_COLOR,
            edgecolors="white",
            linewidths=0.6,
            zorder=3.0,
            clip_on=False,
            label="evaluated design",
        )
        objectives = np.asarray(result.evaluated_objectives, dtype=np.float64).reshape(-1)
        if objectives.size and np.any(np.isfinite(objectives)):
            best = int(np.nanargmin(objectives))
            axis.plot(
                result.evaluated_points[best : best + 1, 0],
                objectives[best : best + 1],
                linestyle="None",
                marker="D",
                markersize=10.0,
                markerfacecolor="none",
                markeredgecolor=NEUTRAL_COLOR,
                markeredgewidth=1.6,
                zorder=3.5,
                clip_on=False,
                label=f"best evaluated design, {_number(float(objectives[best]))}",
            )
        # A rug: one tick per evaluated design along the bottom edge, in axes height units.
        axis.plot(
            result.evaluated_points[:, 0],
            # Just inside the bottom edge, so the rug does not read as axis ticks.
            np.full(result.evaluated_points.shape[0], 0.04),
            linestyle="None",
            marker="|",
            markersize=8.0,
            markeredgewidth=0.9,
            color=NEUTRAL_COLOR,
            transform=axis.get_xaxis_transform(),
            clip_on=False,
            label="evaluated position (rug)",
        )
        axis.set_xlim(float(grid[0, 0]), float(grid[-1, 0]))
        axis.set_xlabel("$x_{1}$")
        axis.set_ylabel("objective")
        _legend_above(axis)
    if ax is None:
        _finish_owned_figure(figure)
    elif figure.get_layout_engine() is None:
        figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure=figure, axes=(axis,)), plot_options, "bayesian_surrogate.png"
    )


def _saved_model(model: object) -> SurrogateModel:
    """Return a retained prediction model, or explain how to retain one.

    A frame needs a model with a callable ``predict`` (the :class:`SurrogateModel` contract).
    Results keep these models only on request; None marks a model that was not kept.

    Parameters
    ----------
    model : object
        Retained surrogate, or None.

    Returns
    -------
    SurrogateModel
        The same object, typed by its prediction interface.

    Raises
    ------
    ValueError
        The object has no callable ``predict``, for example None.
    """
    if not callable(getattr(model, "predict", None)):
        raise ValueError(
            "the result does not retain a surrogate for this frame; rerun the optimization "
            "with BayesianOptions(retain_surrogates=True) and retained iteration history."
        )
    return cast(SurrogateModel, model)


@dataclass(frozen=True, slots=True)
class _AcquisitionText:
    """Name, abbreviation, and numerically-zero test of the acquisition that a frame draws.

    Attributes
    ----------
    name : str
        Lowercase name, for example ``"expected improvement"``. The y label, the notes, the
        panel title, and the line label of a frame are built from it.
    abbreviation : str | None
        Short name in the panel title, for example ``"EI"``; None for a supplied function.
    zero_test : tuple[float, str] | None
        Scale and scale name of the numerically-zero test: values at most
        ``NUMERICALLY_ZERO_EI * scale`` count as zero. None: no test, because the scale of a
        supplied function is not known.
    """

    name: str
    abbreviation: str | None
    zero_test: tuple[float, str] | None


def _acquisition_text(
    acquisition_function: AcquisitionFunction | None, objective_scale: float
) -> _AcquisitionText:
    """Return the texts and the zero test of the acquisition of a progress frame.

    Parameters
    ----------
    acquisition_function : AcquisitionFunction | None
        Acquisition of the run. None means :func:`expected_improvement`, the solver default.
    objective_scale : float
        Finite positive objective range of the zero test of expected improvement.

    Returns
    -------
    _AcquisitionText
        ``expected improvement`` (``EI``, zero test against the objective range) for None or
        :func:`expected_improvement`; ``probability of improvement`` (``PI``, zero test against
        1) for :func:`probability_of_improvement`; ``acquisition`` without an abbreviation and
        without a zero test for any other callable.

    Notes
    -----
    The function compares the callable with ``is``, as the solver does when it decides which
    acquisitions are built in. A wrapper around a built-in function is therefore a supplied
    function. Expected improvement is in objective units, so rounding noise is small compared
    with the objective range. Probability of improvement lies in ``[0, 1]``, so its scale is 1.
    """
    if acquisition_function is None or acquisition_function is expected_improvement:
        return _AcquisitionText("expected improvement", "EI", (objective_scale, "objective range"))
    if acquisition_function is probability_of_improvement:
        return _AcquisitionText("probability of improvement", "PI", (1.0, "scale"))
    return _AcquisitionText("acquisition", None, None)


_TIMES = r"$\times$"
"""Multiplication sign of the score texts, as math text: the text font has no such glyph."""

_SCORE_KIND_ORDER: tuple[BayesianAcquisitionKind, ...] = (
    "acquisition",
    "feasibility_weighted",
    "feasibility",
)
"""Order of the score kinds in the history view."""

_HISTORY_MARKERS: dict[BayesianAcquisitionKind, str] = {
    "acquisition": "o",
    "feasibility_weighted": "D",
    "feasibility": "s",
}
"""History marker of each score kind: circles, diamonds, and squares."""

_HISTORY_MARK_NAMES: dict[BayesianAcquisitionKind, str] = {
    "acquisition": "circles",
    "feasibility_weighted": "diamonds",
    "feasibility": "squares",
}
"""Plural marker name of each score kind in the history panel title."""

_HISTORY_SCORE_NAMES: dict[BayesianAcquisitionKind, str] = {
    "acquisition": "acquisition",
    "feasibility_weighted": f"acquisition {_TIMES} PF",
    "feasibility": "PF alone",
}
"""Score name of each kind in the history panel title."""

_HISTORY_LEGEND_LABELS: dict[BayesianAcquisitionKind, str] = {
    "acquisition": "largest acquisition value",
    "feasibility_weighted": f"largest acquisition {_TIMES} PF",
    "feasibility": "largest PF (no feasible observation yet)",
}
"""Legend label of each score kind in the history view."""


@dataclass(frozen=True, slots=True)
class _ScoreTexts:
    """Texts of the acquisition panel of one iteration frame, by score kind.

    Attributes
    ----------
    y_label : str
        Y label of the panel.
    panel_title : str
        Two-line panel title.
    line_label : str
        Legend label of the score curve.
    zero_name : str
        Name of the score in the first line of the numerically-zero note.
    zero_test : tuple[float, str] | None
        Scale and scale name of the numerically-zero test, or None for no test.
    """

    y_label: str
    panel_title: str
    line_label: str
    zero_name: str
    zero_test: tuple[float, str] | None


def _score_texts(acquisition: _AcquisitionText, kind: BayesianAcquisitionKind) -> _ScoreTexts:
    """Return the texts of an iteration frame for the score kind of its record.

    Parameters
    ----------
    acquisition : _AcquisitionText
        Texts and zero test of the acquisition of the frame (expected improvement, probability
        of improvement, or a supplied function).
    kind : {"acquisition", "feasibility_weighted", "feasibility"}
        ``acquisition_kind`` of the record.

    Returns
    -------
    _ScoreTexts
        For ``"acquisition"``, the texts of the acquisition. For ``"feasibility_weighted"``, the
        acquisition times the probability of feasibility (PF), with the zero test of the
        acquisition (``EI * PF <= EI``, so the objective scale still applies). For
        ``"feasibility"``, PF alone, with the zero-test scale 1.
    """
    name, abbreviation = acquisition.name, acquisition.abbreviation
    selected = "dotted line: selected design"
    if kind == "acquisition":
        first = (
            "acquisition: supplied function of the previous model"
            if abbreviation is None
            else f"acquisition: {name} ({abbreviation}) of the previous model"
        )
        return _ScoreTexts(
            "\n".join(name.rsplit(" ", 1)),
            f"{first}\n{selected}",
            f"{name} (previous model)",
            name,
            acquisition.zero_test,
        )
    second = f"of the previous models; {selected}"
    if kind == "feasibility":
        return _ScoreTexts(
            "probability of\nfeasibility",
            "acquisition: probability of feasibility (PF); no feasible observation yet\n" + second,
            "probability of feasibility (previous models)",
            "probability of feasibility",
            (1.0, "scale"),
        )
    short = "acquisition" if abbreviation is None else abbreviation
    source = "supplied function" if abbreviation is None else f"{name} ({abbreviation})"
    return _ScoreTexts(
        f"{short} {_TIMES} PF",
        f"acquisition: {source} {_TIMES} probability of feasibility (PF)\n{second}",
        f"{short} {_TIMES} PF (previous models)",
        f"{short} {_TIMES} PF",
        acquisition.zero_test,
    )


def _frame_scores(
    record: BayesianIteration,
    grid: FloatArray,
    acquisition: AcquisitionFunction,
) -> FloatArray:
    """Return the search score of one iteration record on the design grid.

    Parameters
    ----------
    record : BayesianIteration
        Retained record with its previous model, incumbent, and exploration.
    grid : FloatArray
        One-variable design grid, shape (n_points, 1).
    acquisition : AcquisitionFunction
        Acquisition of the run.

    Returns
    -------
    FloatArray
        Finite nonnegative scores, shape (n_points,): the acquisition for kind
        ``"acquisition"``, the acquisition times ``previous_feasibility_model.probability``
        for ``"feasibility_weighted"``, and the probability alone for ``"feasibility"``.

    Raises
    ------
    ValueError
        The chronology evidence or a retained model is missing, or a score is not one finite
        nonnegative value per grid point.
    """
    previous_best = record.previous_best_value
    if record.evaluation_offset is None or previous_best is None:
        raise ValueError("acquisition chronology evidence is unavailable.")
    kind = record.acquisition_kind
    if kind != "acquisition" and record.previous_feasibility_model is None:
        raise ValueError(
            "the result does not retain a feasibility model for this frame; rerun the "
            "optimization with BayesianOptions(retain_surrogates=True) and retained iteration "
            "history."
        )
    if kind == "feasibility":
        assert record.previous_feasibility_model is not None
        return _acquisition_scores(
            record.previous_feasibility_model.probability(grid), grid.shape[0]
        )
    scores = _acquisition_scores(
        acquisition(
            grid,
            _saved_model(record.previous_surrogate),
            float(previous_best),
            record.exploration,
        ),
        grid.shape[0],
    )
    if kind == "acquisition":
        return scores
    assert record.previous_feasibility_model is not None
    return _acquisition_scores(
        scores * record.previous_feasibility_model.probability(grid), grid.shape[0]
    )


def _bayesian_progress_frame(
    grid: FloatArray,
    objective_curve: tuple[FloatArray, str] | None,
    model: object,
    title: str,
    acquisition: _AcquisitionText,
    *,
    with_acquisition: bool,
    figure_options: Mapping[str, Any] | None,
    kind: BayesianAcquisitionKind = "acquisition",
) -> tuple[Figure, Axes, Axes]:
    """Draw the objective, surrogate mean, and uncertainty band of one frame.

    The function calls the saved model's ``predict`` method on the supplied grid.
    It draws the objective as a dark dashed line, the mean as a blue line, and a light blue
    band ``mean +/- 1.96 * standard_deviation``, the central 95-percent interval of a Gaussian
    prediction, as in :func:`plot_bayesian`.
    It rejects a frame whose model does not retain prediction support.
    It also rejects a frame with an infinite band edge, so no band disappears without an error.

    Domain: the means and deviations are finite, so the band edges are finite when
    ``|mean| + 1.96 * standard_deviation`` stays below the largest float64 (about 1.8e308).
    Near that limit, 1.96 times a finite deviation overflows to an infinity. Matplotlib would
    silently drop such an edge from the band. A finite band can still be too wide to draw:
    the tick computation of Matplotlib overflows for a vertical axis span near the float64
    limit. Matplotlib then raises its own ValueError when the figure is drawn.

    Parameters
    ----------
    grid : FloatArray
        One-variable design grid, shape (n_points, 1).
    objective_curve : tuple[FloatArray, str] | None
        Objective curve as design and objective columns, shape (n_curve, 2), drawn in row
        order, and its legend label. None draws no objective curve.
    model : object
        Retained Gaussian-process model with a ``predict`` method.
    title : str
        Figure title.
    acquisition : _AcquisitionText
        Texts of the acquisition panel: its y label is the name with the last space replaced
        by a line break.
    with_acquisition : bool
        True leaves the lower panel, on the same design axis, for the acquisition curve; False
        writes there that the initial designs have no acquisition.
    figure_options : Mapping[str, Any] | None
        Matplotlib figure properties applied with ``Figure.set`` right after the figure is
        created, or None.
    kind : {"acquisition", "feasibility_weighted", "feasibility"}, default="acquisition"
        Score kind of the iteration record; it selects the y label and the panel title (see
        :func:`_score_texts`). The initial frame keeps the acquisition texts.

    Returns
    -------
    tuple[Figure, Axes, Axes]
        New figure, its prediction axes, and its acquisition axes. The band uses the model's
        default response uncertainty.

    Raises
    ------
    ValueError
        The result did not retain a model for this frame, or a band edge
        ``mean +/- 1.96 * standard_deviation`` overflows to an infinity at a grid point.
    """
    prediction = _saved_model(model).predict(grid)
    # The overflow is reported by the ValueError below, so NumPy does not warn about it.
    with np.errstate(over="ignore"):
        band_lower = prediction.mean - 1.96 * prediction.standard_deviation
        band_upper = prediction.mean + 1.96 * prediction.standard_deviation
    if not (np.all(np.isfinite(band_lower)) and np.all(np.isfinite(band_upper))):
        raise ValueError(
            "the 95 % band needs finite edges: mean +/- 1.96 standard deviations overflows at a "
            "grid point; |mean| + 1.96 * standard_deviation must stay below about 1.8e308."
        )
    # An iteration frame predicts with the model updated by that iteration's evaluation, while
    # its acquisition comes from the model before it.
    mean_label = "surrogate mean (updated)" if with_acquisition else "surrogate mean"
    # Every frame has the acquisition panel, so the layout stays the same from frame to frame.
    figure, (axis, acquisition_axis) = plt.subplots(
        2, 1, sharex=True, figsize=figure_size("landscape"), height_ratios=(3.0, 1.6)
    )
    if figure_options is not None:
        figure.set(**dict(figure_options))
    if not with_acquisition:
        acquisition_axis.text(
            0.5,
            0.5,
            f"{acquisition.name} is not evaluated during initialization",
            transform=acquisition_axis.transAxes,
            ha="center",
            va="center",
            color=NEUTRAL_COLOR,
            fontsize=0.9 * plt.rcParams["font.size"],
        )
        acquisition_axis.tick_params(left=False, labelleft=False)
        acquisition_axis.grid(False)
    axis.fill_between(
        grid[:, 0],
        band_lower,
        band_upper,
        color=item_color(0),
        alpha=_BAND_ALPHA,
        linewidth=0.0,
        label=r"95 % interval, mean $\pm 1.96\,\sigma$",
    )
    if objective_curve is not None:
        curve, curve_label = objective_curve
        axis.plot(
            curve[:, 0],
            curve[:, 1],
            "--",
            color=NEUTRAL_COLOR,
            linewidth=1.3,
            label=curve_label,
        )
    axis.plot(
        grid[:, 0],
        prediction.mean,
        "-",
        color=item_color(0),
        linewidth=1.8,
        label=mean_label,
    )
    axis.set_xlim(float(np.min(grid)), float(np.max(grid)))
    axis.set_ylabel("objective")
    figure.suptitle(title)
    # "expected improvement" reads "expected" above "improvement".
    y_label, panel_title = _frame_panel_texts(acquisition, kind, with_acquisition=with_acquisition)
    acquisition_axis.set_ylabel(y_label)
    # Both y labels sit at one fixed distance from the spine, so they line up and do not move
    # between frames with and without tick labels.
    for labeled in (axis, acquisition_axis):
        labeled.yaxis.set_label_coords(-0.14, 0.5)
    acquisition_axis.set_title(
        panel_title,
        loc="left",
        fontsize=plt.rcParams["legend.fontsize"],
    )
    acquisition_axis.set_xlabel("$x_{1}$")
    return figure, axis, acquisition_axis


def _frame_panel_texts(
    acquisition: _AcquisitionText, kind: BayesianAcquisitionKind, *, with_acquisition: bool
) -> tuple[str, str]:
    """Return the y label and the panel title of a progress frame.

    Parameters
    ----------
    acquisition : _AcquisitionText
        Texts of the acquisition of the run.
    kind : {"acquisition", "feasibility_weighted", "feasibility"}
        Score kind of the iteration record.
    with_acquisition : bool, keyword-only
        False for the initial frame, whose title is ``"acquisition"``.

    Returns
    -------
    tuple[str, str]
        Y label and panel title.
    """
    texts = _score_texts(acquisition, kind)
    return texts.y_label, texts.panel_title if with_acquisition else "acquisition"


def _supplied_objective_curve(objective_curve: ObjectiveCurve) -> FloatArray | None:
    """Validate the ``objective_curve`` choice and return a supplied curve.

    Parameters
    ----------
    objective_curve : ObjectiveCurve
        ``"evaluate"``, ``"omit"``, or an array-like curve.

    Returns
    -------
    FloatArray | None
        None for ``"evaluate"`` and ``"omit"``. For a supplied curve, a new float64 array of
        shape ``(n, 2)``, ``n >= 2``, with finite entries: column 0 holds designs and column 1
        objective values, in the row order of the input.

    Raises
    ------
    ValueError
        Another text, or an array that is not real numeric, not two columns wide, shorter
        than two rows, or not finite. Boolean, complex, text, and object data are rejected.
    """
    message = (
        "objective_curve must be 'evaluate', 'omit', or a finite array with two columns and "
        "at least two rows."
    )
    if isinstance(objective_curve, str):
        if objective_curve in ("evaluate", "omit"):
            return None
        raise ValueError(message)
    try:
        array = np.asarray(objective_curve)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    # Kinds "i", "u", and "f": signed and unsigned integers and real floats.
    if (
        array.dtype.kind not in "iuf"
        or array.ndim != 2
        or array.shape[1] != 2
        or array.shape[0] < 2
    ):
        raise ValueError(message)
    curve = np.array(array, dtype=np.float64)
    if not np.all(np.isfinite(curve)):
        raise ValueError(message)
    return curve


def _acquisition_scores(values: object, count: int) -> FloatArray:
    """Check the acquisition scores of a frame on the design grid.

    Parameters
    ----------
    values : object
        Return value of the acquisition function on the grid.
    count : int
        Number of grid points.

    Returns
    -------
    FloatArray
        The scores as a float64 vector of shape ``(count,)``, finite and nonnegative.

    Raises
    ------
    ValueError
        The values are not real numbers, not one per grid point, not finite, or negative.

    Notes
    -----
    The solver requires the same of every acquisition: one finite nonnegative score per
    design, so a larger score means a higher priority.
    """
    message = "acquisition_function must return one finite nonnegative value per grid point."
    try:
        scores = as_float_array(values, name="acquisition_function").reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if scores.size != count or not np.all(np.isfinite(scores)) or np.any(scores < 0.0):
        raise ValueError(message)
    return scores


FRAME_LEFT = 0.18
"""Left edge of the panels of every progress frame, as a fraction of the figure width."""

NUMERICALLY_ZERO_EI = 1e-12
"""Acquisition at most this fraction of its zero-test scale counts as zero.

The scale is the objective range for expected improvement and 1 for probability of improvement.
"""


@_close_new_figures_on_error
def plot_bayesian_progress_1d(
    result: BayesianOptimizationResult,
    *,
    number_evaluation_points: int = 1000,
    max_evaluation_points: int = 1_000_000,
    objective_curve: ObjectiveCurve = "evaluate",
    acquisition_function: AcquisitionFunction | None = None,
    figure_options: Mapping[str, Any] | None = None,
    save_folder: str | Path | None = None,
    close_figure_after_saving: bool = False,
    save_options: Mapping[str, Any] | None = None,
    include_legend: bool = True,
    retain_figures: bool = True,
    frame_stride: int = 1,
) -> tuple[PlotResult, ...]:
    """Plot saved one-variable Bayesian models before and after selected iterations.

    The function draws objective values, prediction means, and the 95-percent band
    ``mean +/- 1.96 * standard_deviation``.
    It shows previous and newly evaluated points separately. The record of an iteration that found
    no new candidate has no newly evaluated point, so its frame omits that series.
    Each iteration also shows the acquisition of the previous model, by default its expected
    improvement.
    The initial figure shows the initial data and its model.

    A surrogate is a model fitted to observations.
    Acquisition is the score used to choose the next evaluation.
    Expected improvement averages possible improvement sizes under the previous prediction model.

    Parameters
    ----------
    result : BayesianOptimizationResult
        One-dimensional Bayesian result whose trace retains per-iteration
        surrogates and whose ``initial_surrogate`` is available.
    number_evaluation_points : int
        Number of grid samples used to draw every curve, at least two.
    max_evaluation_points : int
        Largest accepted ``number_evaluation_points``, a positive integer, default 1000000.
        A larger grid raises ``ValueError`` before the grid exists and before any objective
        or model call, so a mistyped size cannot start a long computation.
    objective_curve : ObjectiveCurve
        Source of the objective curve, default ``"evaluate"``. ``"evaluate"`` calls the
        problem objective once with all grid rows and draws the result as
        ``objective (true)``. ``"omit"`` draws no objective curve and calls nothing. A finite
        real array of shape ``(n, 2)``, ``n >= 2``, is drawn in row order as
        ``objective (supplied)`` (column 0 designs, column 1 objective values), and nothing is
        called.
    acquisition_function : AcquisitionFunction | None
        Acquisition of the run, default None (:func:`expected_improvement`, the solver
        default). Each iteration frame calls it once as
        ``acquisition_function(grid, previous_surrogate, previous_best_value, exploration)``.
        It must return one finite nonnegative value per grid point. The choice also sets the
        texts of the acquisition panel: :func:`expected_improvement` is ``expected
        improvement (EI)``, :func:`probability_of_improvement` is ``probability of improvement
        (PI)``, and any other callable is ``acquisition`` of a ``supplied function``.
    figure_options : Mapping[str, Any] | None
        Matplotlib figure properties, applied with ``Figure.set(**figure_options)`` to every
        created figure right after its creation, for example ``{"facecolor": "#eeeeee"}``.
        None, the default, changes nothing.
    save_folder : str | Path | None
        Folder receiving ``InitialData`` and ``Iteration-<n>`` images. ``<n>`` is the iteration
        number padded with zeros to the digits of the largest retained iteration number, so
        the names sort in iteration order. An existing image with
        the same name is replaced. Each image renders into a temporary file first, so a failed
        image keeps its previous bytes; images written earlier in the call keep their new bytes.
    close_figure_after_saving : bool
        Whether to close each figure once it has been saved.
    save_options : Mapping[str, Any] | None
        Dictionary-like named options forwarded to :meth:`Figure.savefig`. Raster images
        have 200 dots per inch unless ``"dpi"`` is given. Each image also gets the editable
        figure file ``<name>.pickle.gz``; the entry ``"pickle_file"`` set to False leaves it
        out and is not forwarded.
    include_legend : bool
        Whether to add the legend entries of every frame.
    retain_figures : bool
        Retain figures in the returned tuple. False saves and releases each figure.
        Each retained figure holds its artists in memory until the caller closes it.
    frame_stride : int
        Positive stride; render every stride-th recorded iteration plus the final one.

    Returns
    -------
    tuple[PlotResult, ...]
        Initial-data figure followed by selected iteration figures. Empty in
        save-only mode (retain_figures=False). The acquisition uses its
        own labeled y-axis. frame_stride selects fewer iterations before plotting.

    Raises
    ------
    TypeError
        ``number_evaluation_points`` or ``max_evaluation_points`` is not an integer (a Boolean
        is not), ``save_options`` or ``figure_options`` is not a mapping, or
        ``acquisition_function`` is neither callable nor None.
    ValueError
        ``frame_stride`` is not a positive integer, ``retain_figures`` is False without
        ``save_folder``, the problem has more than one design variable,
        ``number_evaluation_points`` is below two or above ``max_evaluation_points``,
        ``max_evaluation_points`` is below one, ``objective_curve`` is invalid, the objective
        or the acquisition returns other than one finite value per grid point (the
        acquisition also no negative value), a band edge ``mean +/- 1.96 *
        standard_deviation`` overflows to an infinity (``|mean| + 1.96 * standard_deviation``
        above about 1.8e308), or the result lacks the initial design, a model, the feasibility
        model of a modeled-feasibility frame, or the chronology evidence of a frame.

    Notes
    -----
    Each frame shows the objective curve (dark dashed line), the surrogate mean (blue line), its
    95-percent band (light blue), earlier evaluated designs (dark circles), and the
    newly evaluated design (yellow diamond). A lower panel on the same design axis shows the
    acquisition of the previous model, with a dotted line at the new design; the
    initial frame keeps that panel empty with a note, so every frame has the same layout.
    The band is the central 95-percent interval of a Gaussian prediction; it shows the
    predictive spread of the model, not a calibrated probability. A band with an infinite edge
    raises ``ValueError`` instead of disappearing from the frame. A finite band whose vertical
    span nears the float64 limit fails in Matplotlib's tick computation with its own
    ``ValueError``.

    With ``objective_curve="evaluate"``, the function evaluates the objective once on the
    shared grid. The initial figure uses the
    initial design of experiments and its saved model. Each selected iteration uses its updated
    model for prediction. The acquisition uses the previous model, previous best value, and
    that iteration's exploration setting, because the previous model chose the new design.
    The acquisition curve is truthful only when ``acquisition_function`` is the acquisition of
    the run; the result does not record which function the run used.

    Under modeled feasibility, each record names its score in ``acquisition_kind``. A frame of
    kind ``"feasibility_weighted"`` draws ``acquisition_function(grid, previous_surrogate,
    previous_best_value, exploration) * previous_feasibility_model.probability(grid)``, labeled
    ``EI`` times ``PF`` (the abbreviation of the acquisition, or ``acquisition`` for a supplied
    function), with the zero test of the acquisition. A frame of kind ``"feasibility"`` draws
    the probability of feasibility (PF) alone, with the zero-test scale 1, and its title states
    that no feasible observation exists yet. The search optimized exactly this score with these
    models, so the curve shows the search score, not the plain acquisition of the objective
    model. A record of these kinds without ``previous_feasibility_model`` raises
    ``ValueError`` before its figure exists. Records of kind ``"acquisition"`` keep every text.
    A separate y-axis prevents acquisition values from being
    interpreted as objective values. An acquisition whose largest value is at most
    ``NUMERICALLY_ZERO_EI`` of its scale (expected improvement: the range of the drawn
    objective curve, without a curve the range of the finite evaluated objectives, 1 when the
    range is zero; probability of improvement: 1) is rounding noise; the panel then states
    this instead of drawing the noise as a curve. A supplied acquisition has no such test.
    Plot objective and acquisition evaluations are outside the solver counts.
    Frame stride reduces rendered iteration figures and always
    includes the final retained iteration. Enable BayesianOptions.retain_surrogates to retain the
    prediction models required by these views. Keep iteration history when per-iteration views are
    needed; its stride and cap limit the available chronology. Retaining figures here controls
    rendered figures, independently of solver evidence retention.
    """

    if (
        isinstance(frame_stride, bool)
        or not isinstance(frame_stride, (int, np.integer))
        or frame_stride < 1
    ):
        raise ValueError("frame_stride must be a positive integer.")
    if not retain_figures and save_folder is None:
        raise ValueError("save_folder is required when retain_figures is false.")
    if result.problem.bounds.dimension != 1:
        raise ValueError("Bayesian progress plotting requires one design variable.")
    if isinstance(number_evaluation_points, bool) or not isinstance(
        number_evaluation_points, (int, np.integer)
    ):
        raise TypeError("number_evaluation_points must be an integer.")
    if number_evaluation_points < 2:
        raise ValueError("number_evaluation_points must be at least two.")
    if save_options is not None and not isinstance(save_options, Mapping):
        raise TypeError("save_options must be a mapping when supplied.")
    grid_cap = validate_integer(max_evaluation_points, "max_evaluation_points", minimum=1)
    if isinstance(objective_curve, str):
        objective_curve = parse_choice(
            objective_curve, ("evaluate", "omit"), name="objective_curve"
        )
    supplied_curve = _supplied_objective_curve(objective_curve)
    if acquisition_function is not None and not callable(acquisition_function):
        raise TypeError("acquisition_function must be callable when supplied.")
    if figure_options is not None and not isinstance(figure_options, Mapping):
        raise TypeError("figure_options must be a mapping when supplied.")
    # The cap is checked before the grid exists, so no allocation or call precedes it.
    if number_evaluation_points > grid_cap:
        raise ValueError("number_evaluation_points exceeds max_evaluation_points.")
    iterations = tuple(item for item in result.history if isinstance(item, BayesianIteration))
    grid = np.linspace(
        float(result.problem.bounds.lower[0]),
        float(result.problem.bounds.upper[0]),
        int(number_evaluation_points),
    ).reshape(-1, 1)
    evaluated = np.asarray(result.evaluated_points, dtype=np.float64)
    objectives = np.asarray(result.evaluated_objectives, dtype=np.float64).reshape(-1)
    curve: tuple[FloatArray, str] | None = None
    if supplied_curve is not None:
        curve = (supplied_curve, "objective (supplied)")
    elif isinstance(objective_curve, str) and objective_curve == "evaluate":
        objective_values = as_float_array(result.problem.objective(grid), name="objective").reshape(
            -1
        )
        if objective_values.size != grid.shape[0] or not np.all(np.isfinite(objective_values)):
            raise ValueError("objective must return one finite scalar per evaluation point.")
        curve = (np.column_stack((grid[:, 0], objective_values)), "objective (true)")
    folder = None if save_folder is None else Path(save_folder)
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    keyword_save_options = {} if save_options is None else dict(save_options)
    # The digits of the largest retained iteration number, so Iteration-005 sorts before
    # Iteration-100 also in a sparse history.
    digits = max(1, len(str(max((item.iteration for item in iterations), default=0))))
    if result.initial_points is None:
        raise ValueError("initial DOE evidence is unavailable.")
    offset = result.initial_points.shape[0]
    if offset < 1:
        raise ValueError("the result does not retain its initial design of experiments.")
    # The zero test of expected improvement compares with the range of the drawn objective;
    # without a curve, with the range of the observed objectives.
    scale_source = objectives if curve is None else curve[0][:, 1]
    finite_objective = scale_source[np.isfinite(scale_source)]
    objective_scale = (float(np.ptp(finite_objective)) if finite_objective.size else 0.0) or 1.0
    text = _acquisition_text(acquisition_function, objective_scale)
    acquisition = expected_improvement if acquisition_function is None else acquisition_function
    plots: list[PlotResult] = []

    def finish(figure: Figure, axis: Axes, filename: str) -> None:
        """Add the legend, then save, retain, or release one completed frame.

        Parameters
        ----------
        figure : Figure
            Completed frame figure to save, retain, or close under the enclosing plot options.
        axis : Axes
            Frame axes receiving an optional legend above them.
        filename : str
            Frame filename relative to the configured output folder; unused when no folder is
            configured.

        Returns
        -------
        None
            The function optionally saves the frame through a temporary sibling file. It appends
            retained figure handles or closes the figure according to the configured policy.
        """
        if include_legend:
            _legend_above(axis)
        _finish_owned_figure(figure)
        # Frames are separate figures; one left edge for every frame keeps the design axis in
        # place when a reader flips through them. The layout is computed once and then frozen,
        # with the panels starting at FRAME_LEFT of the figure width.
        figure.draw_without_rendering()
        figure.set_layout_engine("none")
        for frame_axis in figure.axes:
            box = frame_axis.get_position()
            frame_axis.set_position((FRAME_LEFT, box.y0, box.x1 - FRAME_LEFT, box.height))
        if folder is not None:
            # Render into a temporary sibling first; a failed frame keeps the previous bytes.
            _save_point_figure(figure, folder / filename, keyword_save_options)
            if close_figure_after_saving:
                plt.close(figure)
        if retain_figures:
            plots.append(PlotResult(figure=figure, axes=tuple(figure.axes)))
        else:
            plt.close(figure)

    with _figure_context(True):
        figure, axis, _ = _bayesian_progress_frame(
            grid,
            curve,
            result.initial_surrogate,
            f"Bayesian optimization, initial data ({offset} designs)",
            text,
            with_acquisition=False,
            figure_options=figure_options,
        )
        axis.plot(
            evaluated[:offset, 0],
            objectives[:offset],
            label="evaluated design",
            **cast(dict[str, Any], _OLD_POINT),
        )
        finish(figure, axis, "InitialData.png")
        for index, record in enumerate(iterations):
            if index % frame_stride and index != len(iterations) - 1:
                continue
            # The scores are checked before the figure exists.
            scores = _frame_scores(record, grid, acquisition)
            assert record.evaluation_offset is not None
            offset = record.evaluation_offset
            score_texts = _score_texts(text, record.acquisition_kind)
            figure, axis, acquisition_axis = _bayesian_progress_frame(
                grid,
                curve,
                record.surrogate,
                f"Bayesian optimization, iteration {record.iteration}",
                text,
                with_acquisition=True,
                figure_options=figure_options,
                kind=record.acquisition_kind,
            )
            axis.plot(
                evaluated[:offset, 0],
                objectives[:offset],
                label="earlier design",
                **cast(dict[str, Any], _OLD_POINT),
            )
            # The last record of a run that found no new candidate holds no evaluated point.
            if record.evaluated_points.shape[0]:
                axis.plot(
                    record.evaluated_points[:, 0],
                    np.asarray(record.evaluated_objectives, dtype=np.float64).reshape(-1),
                    label="new design",
                    **cast(dict[str, Any], _NEW_POINT),
                )
                for design in record.evaluated_points[:, 0]:
                    acquisition_axis.axvline(
                        float(design), color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0
                    )
            top = float(np.max(scores))
            zero_test = score_texts.zero_test
            # An acquisition far below its scale is rounding noise of the normal distribution
            # tail; drawn to its own scale it would look like structure.
            if zero_test is not None and top <= NUMERICALLY_ZERO_EI * zero_test[0]:
                scale, scale_label = zero_test
                acquisition_axis.text(
                    0.5,
                    0.5,
                    f"{score_texts.zero_name} numerically zero on the whole grid\n"
                    f"(largest {_number(top)}, {scale_label} {_number(scale)});\n"
                    "the search still returns its candidate with the largest value",
                    transform=acquisition_axis.transAxes,
                    ha="center",
                    va="center",
                    color=NEUTRAL_COLOR,
                    fontsize=0.9 * plt.rcParams["font.size"],
                    # A white box keeps the note readable where the selected-design line crosses.
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
                    zorder=3.0,
                )
                acquisition_axis.set_ylim(0.0, 1.0)
                acquisition_axis.tick_params(left=False, labelleft=False)
            else:
                acquisition_axis.fill_between(
                    grid[:, 0], 0.0, scores, color=item_color(3), alpha=0.18, linewidth=0.0
                )
                acquisition_axis.plot(
                    grid[:, 0],
                    scores,
                    "-",
                    color=item_color(3),
                    linewidth=1.5,
                    label=score_texts.line_label,
                )
                # A supplied acquisition without a zero test can be zero everywhere.
                acquisition_axis.set_ylim(0.0, 1.05 * top or 1.0)
                # Tick labels in the number form of the figure, without an offset text.
                acquisition_axis.yaxis.set_major_locator(MaxNLocator(3))
                acquisition_axis.yaxis.set_major_formatter(FuncFormatter(_tick_number))
            finish(figure, axis, f"Iteration-{record.iteration:0{digits}d}.png")
    return tuple(plots)


def _with_gaps(iterations: FloatArray, values: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Insert a NaN point between neighbors that a history line must not join.

    Parameters
    ----------
    iterations : FloatArray
        Iteration numbers of the points, shape (n,), in record order.
    values : FloatArray
        Values of the points, shape (n,); NaN marks an unavailable value.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Line data with a ``(NaN, NaN)`` point between two neighbors whose iteration numbers
        differ by other than one or of which one value is not finite. Every input point is
        kept, in order.

    Notes
    -----
    Matplotlib draws no line segment to or from a NaN point. A step line also draws its
    horizontal part from a point to the x position of the next point, so the separator needs a
    NaN x as well as a NaN y: then neither part is drawn. A point between two separators shows
    as a marker without a line.
    """
    joined = (np.diff(iterations) == 1.0) & np.isfinite(values[:-1]) & np.isfinite(values[1:])
    x: list[float] = []
    y: list[float] = []
    for index, (iteration, value) in enumerate(zip(iterations, values, strict=True)):
        if index and not joined[index - 1]:
            x.append(np.nan)
            y.append(np.nan)
        x.append(float(iteration))
        y.append(float(value))
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


@_close_new_figures_on_error
def plot_bayesian_history(
    result: BayesianOptimizationResult,
    *,
    include_legend: bool = True,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot the best objective and the largest acquisition value of each retained iteration.

    The function reads the ``BayesianIteration`` records of ``result.history`` in order. It
    accepts any number of design variables, needs no retained model, and calls no objective.
    The upper panel draws the best objective after each iteration as a blue step line with
    circle markers: the initial value at iteration 0, then ``record.objective_value`` at
    ``record.iteration``. It uses a logarithmic axis when the positive values span more than
    two decades. The lower panel draws the largest acquisition value of each iteration,
    ``max(record.predicted_improvement)``, as a purple line with circle markers, from 0
    upward. A line joins two neighboring points only when their iteration numbers differ by
    one and both values are finite. A record without candidates has no largest value (NaN),
    and nothing is drawn for it. Without records, the lower panel states that no acquisition
    iteration is retained.

    Parameters
    ----------
    result : BayesianOptimizationResult
        Bayesian result of any dimension. Only ``initial_objective_value``,
        ``n_iterations``, and the scalar fields of the retained records are read.
    include_legend : bool
        Whether to add one legend above the panels, default True.
    plot_options : PlotOptions | None
        Grid, title, figure-size, save, and close controls. A folder ``save_path`` receives
        ``bayesian_history.png``.

    Returns
    -------
    PlotResult
        Figure titled ``Bayesian optimization history, <k> of <n> iterations retained`` and
        its two axes, best objective first. Both share the iteration axis.

    Under modeled feasibility, the records hold other scores, named by ``acquisition_kind``.
    When every retained record has kind ``"acquisition"``, or no record exists, every text and
    mark above stays. Otherwise the lower panel draws one purple series per kind present, in the
    order ``"acquisition"`` (circles), ``"feasibility_weighted"`` (diamonds), and
    ``"feasibility"`` (squares). The gap rule applies inside each series, and no line joins
    points of different kinds, because the kinds have different meanings and scales. The y label
    is ``largest`` / ``search score``, the panel title names each present score, and the legend
    has one entry per present kind.

    Notes
    -----
    The best objective is the incumbent of the run after each iteration: the best observation,
    feasible designs first. The largest acquisition value is the largest score of the round's
    candidates under the run's acquisition, computed with the model before the round's
    evaluations; scores are nonnegative by the solver contract. The stored score of a
    modeled-feasibility iteration is the acquisition weighted by the modeled probability of
    feasibility (PF), or PF alone before a feasible observation exists. The solver can retain a
    sparse history (``history_stride`` and ``history_limit``). A gap in the iteration numbers then
    breaks the lines, so the plot does not claim values between retained records. The title
    states how many of the completed iterations the result retains.
    """
    records = tuple(item for item in result.history if isinstance(item, BayesianIteration))
    iterations = np.asarray([0, *(record.iteration for record in records)], dtype=np.float64)
    best_objective = np.asarray(
        [result.initial_objective_value, *(record.objective_value for record in records)],
        dtype=np.float64,
    )
    largest_score = np.asarray(
        [
            float(np.max(record.predicted_improvement))
            if np.size(record.predicted_improvement)
            else np.nan
            for record in records
        ],
        dtype=np.float64,
    )
    with _figure_context(True):
        figure, (objective_axis, acquisition_axis) = plt.subplots(
            2, 1, sharex=True, figsize=figure_size("landscape")
        )
        (objective_line,) = objective_axis.plot(
            *_with_gaps(iterations, best_objective),
            "-o",
            drawstyle="steps-post",
            color=item_color(0),
            linewidth=1.5,
            markersize=4.0,
            label="best objective",
        )
        _log_if_wide(objective_axis, best_objective)
        objective_axis.set_ylabel("best objective")
        kinds = np.asarray([record.acquisition_kind for record in records], dtype=object)
        present: list[BayesianAcquisitionKind] = [
            kind for kind in _SCORE_KIND_ORDER if np.any(kinds == kind)
        ]
        modeled = bool(present) and present != ["acquisition"]
        score_lines = []
        # One series per score kind: a line never joins scores of different kinds.
        series_kinds: list[BayesianAcquisitionKind] = present if modeled else ["acquisition"]
        for kind in series_kinds:
            members = kinds == kind if modeled else np.ones(len(records), dtype=bool)
            (score_line,) = acquisition_axis.plot(
                *_with_gaps(iterations[1:][members], largest_score[members]),
                "-" + _HISTORY_MARKERS[kind],
                color=item_color(3),
                linewidth=1.5,
                markersize=4.0,
                label=_HISTORY_LEGEND_LABELS[kind],
            )
            score_lines.append(score_line)
        if not records:
            acquisition_axis.text(
                0.5,
                0.5,
                "no retained acquisition iteration",
                transform=acquisition_axis.transAxes,
                ha="center",
                va="center",
                color=NEUTRAL_COLOR,
                fontsize=0.9 * plt.rcParams["font.size"],
            )
        acquisition_axis.set_ylim(bottom=0.0)
        if modeled:
            if len(present) == 1:
                scores_line = f"score: {_HISTORY_SCORE_NAMES[present[0]]}"
            else:
                scores_line = "; ".join(
                    f"{_HISTORY_MARK_NAMES[kind]}: {_HISTORY_SCORE_NAMES[kind]}" for kind in present
                )
            acquisition_axis.set_ylabel("largest\nsearch score")
            panel_title = (
                "largest search score among the candidates of each iteration\n"
                f"{scores_line}; PF: probability of feasibility"
            )
        else:
            acquisition_axis.set_ylabel("largest\nacquisition")
            panel_title = "largest acquisition value among the candidates of each iteration"
        acquisition_axis.set_title(
            panel_title,
            loc="left",
            fontsize=plt.rcParams["legend.fontsize"],
        )
        _iteration_axis(acquisition_axis)
        figure.align_ylabels((objective_axis, acquisition_axis))
        figure.suptitle(
            f"Bayesian optimization history, {len(records)} of {result.n_iterations} "
            "iterations retained"
        )
        if include_legend:
            _legend_above(objective_axis, [objective_line, *score_lines])
    _finish_owned_figure(figure)
    return _finalize_plot(
        PlotResult(figure=figure, axes=(objective_axis, acquisition_axis)),
        plot_options,
        "bayesian_history.png",
    )
