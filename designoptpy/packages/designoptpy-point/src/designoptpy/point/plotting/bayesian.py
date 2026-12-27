# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw Bayesian surrogate predictions, uncertainty, acquisition curves, and run histories.

A surrogate is a model fitted to the recorded observations. An acquisition is the score that
selects the next evaluation. Expected improvement (EI) is the mean improvement over the
incumbent under the predictive distribution of the model. Probability of improvement (PI) is
the probability that a design improves on the incumbent. The incumbent is the best feasible
observation so far, or the best observation while none is feasible.

Uncertainty band. The band ``mean +/- 1.96 * standard_deviation`` is the central 95-percent
interval of a Gaussian prediction. It shows the predictive spread of the model, not a
calibrated probability. A band edge that overflows to an infinity raises ``ValueError``,
because Matplotlib would silently leave that edge out.

Chronology. The progress frame of an iteration predicts with the model updated by the
evaluations of that iteration. Its acquisition comes from the model before them, because that
model chose the new design. The frames read only retained evidence: the models need
``BayesianOptions(retain_surrogates=True)``, and the chronology needs the retained iteration
history, which the history stride and limit of the solver shorten.

Modeled feasibility. Under modeled feasibility, the stored score of an iteration is the
acquisition weighted by the modeled probability of feasibility (PF), or PF alone before a
feasible observation exists. Each record names its score in ``acquisition_kind``. Both
progress views label the drawn score by that kind, so a feasibility-weighted score never reads
as plain expected improvement.

Numerically zero acquisition. Far from the incumbent, expected improvement is rounding noise of
the normal-distribution tail. Drawn to its own scale, this noise would look like structure, so
a frame states that the score is numerically zero instead of drawing it.

The objective evaluations of a view follow the plot-evaluation rule of
:mod:`designoptpy.point.plotting.base`. The acquisition evaluations use the stored surrogates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import ExactDecimalFormatter, tick_locator
from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_size, item_color, text_size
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
    _build_legend,
    _close_new_figures_on_error,
    _figure_context,
    _finalize_plot,
    _finish_owned_figure,
    _iteration_axis,
    _legend_above,
    _log_if_wide,
    _number,
    _place_legend_in_column,
    _save_point_figure,
    _target_axes,
)
from .results import _center_legends

type ObjectiveCurve = Literal["evaluate", "omit"] | ArrayLike
"""Source of the objective curve of the Bayesian progress frames.

``"evaluate"`` evaluates the problem objective once on the prediction grid. ``"omit"`` draws
no objective curve. A finite real array of shape ``(n, 2)``, ``n >= 2``, supplies the curve:
column 0 holds the designs and column 1 the objective values.
"""

_SQUARE_SIZE = (figure_size("golden_landscape")[0],) * 2
"""Size of the progress frames and of the history: a square at the full print width, so the
panel titles keep their size and fit."""

_BAND_ALPHA = 0.2
"""Opacity of a prediction uncertainty band."""

_NEW_POINT: dict[str, object] = {
    "linestyle": "None",
    "marker": "D",
    # The diagonal is about twice the circle diameter of an earlier design, as in DesignOptRs,
    # and the light tint keeps an earlier design at nearly the same place visible with its edge.
    "markersize": 9.0,
    "markerfacecolor": to_rgba(item_color(2), 0.3),
    "markeredgecolor": NEUTRAL_COLOR,
    "markeredgewidth": 1.0,
    "zorder": 4.0,
    "clip_on": False,
}
"""Marker of a newly evaluated design: a large, light yellow diamond with a dark edge."""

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
    """Plot a one-variable Bayesian surrogate, its uncertainty band, and the evaluated designs.

    The function predicts on 400 equally spaced points across the bounds. It draws the surrogate
    mean, the uncertainty band (see the module docstring), the evaluated designs, an open diamond
    around the best evaluated design (lowest objective), and a rug: one short tick per evaluated
    design just inside the bottom edge, so that designs in a cluster stay countable.

    Parameters
    ----------
    result : BayesianOptimizationResult
        Result of a one-variable problem with a retained ``surrogate``.
    ax : Axes | None
        Axes that receive the plot; they keep the font of the caller. None creates a figure with
        one axes in the package style.
    plot_options : PlotOptions | None
        Styling and export of the figure. A folder ``save_path`` receives
        ``bayesian_surrogate.png``.

    Returns
    -------
    PlotResult
        The figure and its one axes.

    Raises
    ------
    ValueError
        The problem has more than one design variable, or the result retains no surrogate.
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
    """Return a retained surrogate, or raise an error that tells how to retain one.

    Parameters
    ----------
    model : object
        Retained surrogate, or None when the result did not keep it.

    Returns
    -------
    SurrogateModel
        The same object, typed by its prediction interface.

    Raises
    ------
    ValueError
        The object has no callable ``predict``.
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
        Lowercase name, for example ``"expected improvement"``. The texts of a frame use it.
    abbreviation : str | None
        Short name in the panel title, for example ``"EI"``; None for a supplied function.
    zero_test : tuple[float, str] | None
        Scale and scale name of the test of :data:`NUMERICALLY_ZERO_EI`. None for a supplied
        function, whose scale is unknown.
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
        Acquisition of the run. None means :func:`expected_improvement`.
    objective_scale : float
        Finite positive scale of the zero test of expected improvement.

    Returns
    -------
    _AcquisitionText
        EI with the scale ``objective_scale`` for None or :func:`expected_improvement`, PI with
        the scale 1 for :func:`probability_of_improvement`, and ``acquisition`` without an
        abbreviation or a zero test for any other callable.

    Notes
    -----
    The function compares the callable with ``is``, as the solver does when it identifies a
    built-in acquisition. A wrapper around a built-in function is therefore a supplied function.
    Expected improvement is in objective units, so its scale is the objective range.
    Probability of improvement lies in ``[0, 1]``, so its scale is 1.
    """
    if acquisition_function is None or acquisition_function is expected_improvement:
        return _AcquisitionText("expected improvement", "EI", (objective_scale, "objective range"))
    if acquisition_function is probability_of_improvement:
        return _AcquisitionText("probability of improvement", "PI", (1.0, "scale"))
    return _AcquisitionText("acquisition", None, None)


_TIMES = r"$\times$"
"""Multiplication sign of the score texts, as math text: the text font has no such glyph."""


def _whole_iteration_ticks() -> MaxNLocator:
    """Return the locator of an iteration axis: whole steps of 1, 2, or 5 times a power of ten."""
    return MaxNLocator(nbins=8, steps=[1, 2, 5, 10], integer=True)


def _history_value_ticks() -> MaxNLocator:
    """Return the locator of a linear history value axis: about four steps of 1, 2, or 5."""
    return MaxNLocator(nbins=4, steps=[1, 2, 5, 10])


_LEGEND_RANKS: tuple[tuple[str, int], ...] = (
    ("surrogate mean", 0),
    ("95 %", 1),
    ("earlier design", 2),
    ("evaluated design", 2),
    ("new design", 4),
)
"""Rank of each frame legend entry by the start of its label; another entry (the objective
curve) has rank 3.

Matplotlib fills the three legend columns column by column, so these ranks give the rows of
DesignOptRs: the mean, the earlier designs, and the new design, then the band and the objective.
"""


def _frame_legend_order(label: str) -> int:
    """Return the legend rank of a frame entry from :data:`_LEGEND_RANKS`."""
    for start, rank in _LEGEND_RANKS:
        if label.startswith(start):
            return rank
    return 3


def _note_position(axis: Axes, designs: FloatArray) -> float:
    """Return the axes x fraction of the center of the widest gap between selected designs.

    The gaps lie between the selected-design lines and the two panel edges, so a note centered
    there does not cross a line when it is narrower than the gap.

    Parameters
    ----------
    axis : Axes
        Acquisition panel with its final x limits.
    designs : FloatArray
        Coordinates of the selected designs, shape (n,); nonfinite entries are left out.

    Returns
    -------
    float
        Fraction in ``(0, 1)``; 0.5 without a selected design inside the panel.
    """
    low, high = axis.get_xlim()
    fractions = (designs[np.isfinite(designs)] - low) / (high - low)
    edges = np.sort(np.concatenate(([0.0, 1.0], fractions[(fractions > 0.0) & (fractions < 1.0)])))
    widest = int(np.argmax(np.diff(edges)))
    return float(0.5 * (edges[widest] + edges[widest + 1]))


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
    "feasibility": "largest PF (none feasible yet)",
}
"""Legend label of each score kind in the history view."""

PANEL_TITLE_PAD = 9.0
"""Gap in points between the title lines of the lower panel and the panel: about one line of the
title text, as in DesignOptRs."""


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
        Name of the score in the numerically-zero note.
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
        Texts and zero test of the acquisition of the run.
    kind : {"acquisition", "feasibility_weighted", "feasibility"}
        ``acquisition_kind`` of the record.

    Returns
    -------
    _ScoreTexts
        For ``"acquisition"``, the texts of the acquisition. For ``"feasibility_weighted"``, the
        acquisition times PF, with the zero test of the acquisition: ``EI * PF <= EI``, so the
        objective scale still applies. For ``"feasibility"``, PF alone, with the scale 1.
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
        Retained record with its previous models, incumbent, and exploration.
    grid : FloatArray
        One-variable design grid, shape (n_points, 1).
    acquisition : AcquisitionFunction
        Acquisition of the run.

    Returns
    -------
    FloatArray
        Finite nonnegative scores, shape (n_points,): the acquisition for kind
        ``"acquisition"``, the acquisition times ``previous_feasibility_model.probability`` for
        ``"feasibility_weighted"``, and the probability alone for ``"feasibility"``.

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
    """Create one progress frame with its prediction panel and its acquisition panel.

    The prediction panel shows the uncertainty band, the objective curve, and the surrogate mean.
    The acquisition panel stays empty here; the initial frame writes a note in it instead.

    Parameters
    ----------
    grid : FloatArray
        One-variable design grid, shape (n_points, 1).
    objective_curve : tuple[FloatArray, str] | None
        Design and objective columns, shape (n_curve, 2), drawn in row order, and the legend
        label. None draws no objective curve.
    model : object
        Retained surrogate with a ``predict`` method; the band uses its default uncertainty.
    title : str
        Figure title.
    acquisition : _AcquisitionText
        Texts of the acquisition of the run.
    with_acquisition : bool
        True for an iteration frame. False for the initial frame, whose panel notes that the
        initial designs have no acquisition.
    figure_options : Mapping[str, Any] | None
        Properties for ``Figure.set``, applied right after the figure is created, or None.
    kind : {"acquisition", "feasibility_weighted", "feasibility"}
        Score kind of the record; it selects the y label and the panel title.

    Returns
    -------
    tuple[Figure, Axes, Axes]
        New figure, its prediction axes, and its acquisition axes.

    Raises
    ------
    ValueError
        The result retains no model for this frame, or a band edge overflows to an infinity.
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
        2, 1, sharex=True, figsize=_SQUARE_SIZE, height_ratios=(3.0, 1.6)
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
            fontsize=text_size("note"),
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
        # A shared exponent belongs above the ticks, clear of the legend and panel title.
        labeled.yaxis.get_offset_text().set(x=-0.035, ha="right", fontsize=text_size("panel_title"))
    acquisition_axis.set_title(
        panel_title,
        loc="left",
        fontsize=text_size("panel_title"),
        pad=PANEL_TITLE_PAD,
    )
    acquisition_axis.set_xlabel("$x_{1}$")
    return figure, axis, acquisition_axis


def _center_suptitle(figure: Figure, axis: Axes) -> None:
    """Center the figure title over the data area of ``axis``, as its legend is centered.

    Call it after :func:`~designoptpy.point.plotting.results._center_legends`, when the panels
    have their final places. The layout keeps the new horizontal position.

    Parameters
    ----------
    figure : Figure
        Figure whose title moves; a figure without a title stays unchanged.
    axis : Axes
        Panel over whose data area the title is centered.
    """
    # The Text of Figure.suptitle; Matplotlib has no public accessor for it.
    title = getattr(figure, "_suptitle", None)
    if isinstance(title, Text):
        box = axis.get_position()
        title.set_x(0.5 * (box.x0 + box.x1))


def _frame_panel_texts(
    acquisition: _AcquisitionText, kind: BayesianAcquisitionKind, *, with_acquisition: bool
) -> tuple[str, str]:
    """Return the y label and the panel title of a progress frame.

    Parameters
    ----------
    acquisition : _AcquisitionText
        Texts of the acquisition of the run.
    kind : {"acquisition", "feasibility_weighted", "feasibility"}
        Score kind of the record.
    with_acquisition : bool
        False for the initial frame, whose title is ``"acquisition"``.

    Returns
    -------
    tuple[str, str]
        Y label and panel title.
    """
    texts = _score_texts(acquisition, kind)
    return texts.y_label, texts.panel_title if with_acquisition else "acquisition"


def _name_selected_design(acquisition_axis: Axes, design: float) -> None:
    """Add the coordinate of the one selected design to the acquisition panel title.

    Parameters
    ----------
    acquisition_axis : Axes
        Acquisition panel whose left title holds ``"dotted line: selected design"``.
    design : float
        Coordinate of the selected design.
    """
    title = acquisition_axis.get_title(loc="left")
    acquisition_axis.set_title(
        title.replace(
            "dotted line: selected design",
            f"dotted line: selected design, $x_{{1}}$ = {_number(design)}",
        ),
        loc="left",
        fontsize=text_size("panel_title"),
        pad=PANEL_TITLE_PAD,
    )


def _supplied_objective_curve(objective_curve: ObjectiveCurve) -> FloatArray | None:
    """Validate the ``objective_curve`` choice and return a supplied curve.

    Parameters
    ----------
    objective_curve : ObjectiveCurve
        ``"evaluate"``, ``"omit"``, or an array-like curve.

    Returns
    -------
    FloatArray | None
        None for ``"evaluate"`` and ``"omit"``. For a supplied curve, a new finite float64 array
        of shape ``(n, 2)``, ``n >= 2``, in the row order of the input.

    Raises
    ------
    ValueError
        Another text, or an array that is not real numeric, not two columns wide, shorter than
        two rows, or not finite. Boolean, complex, text, and object data are rejected.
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
        The scores as a finite nonnegative float64 vector of shape ``(count,)``.

    Raises
    ------
    ValueError
        The values are not real numbers, not one per grid point, not finite, or negative.

    Notes
    -----
    The solver requires the same of every acquisition: one finite nonnegative score per design,
    where a larger score means a higher priority.
    """
    message = "acquisition_function must return one finite nonnegative value per grid point."
    try:
        scores = as_float_array(values, name="acquisition_function").reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if scores.size != count or not np.all(np.isfinite(scores)) or np.any(scores < 0.0):
        raise ValueError(message)
    return scores


INCUMBENT_LABEL = "incumbent: best design so far"
"""Legend text of the incumbent line of the history."""

WITHOUT_FEASIBLE_LABEL = "incumbent: best design (none feasible yet)"
"""Legend text of the open markers of the history: incumbents without a feasible observation."""

FRAME_LEFT = 0.18
"""Left edge of the panels of every progress frame, as a fraction of the figure width."""

NUMERICALLY_ZERO_EI = 1e-12
"""Acquisition at most this fraction of its zero-test scale counts as zero.

The scale of expected improvement is the range of the drawn objective curve or, without a curve,
of the finite evaluated objectives; a zero range gives 1. The scale of probability of
improvement is 1.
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
    """Plot one figure per retained iteration of a one-variable Bayesian run.

    The first figure shows the initial design of experiments and its model. Each selected
    iteration then has a figure. Its upper panel shows the objective curve (dark dashed line), the
    updated surrogate mean (blue line), its uncertainty band, the earlier designs (dark circles),
    and the new design (yellow diamond). An iteration that found no new candidate has no new
    design. Its lower panel, on the same design axis, shows the search score of the previous
    models, with a dotted line at the new design. The module docstring explains the chronology,
    the band, and the score under modeled feasibility.

    Parameters
    ----------
    result : BayesianOptimizationResult
        Result of a one-variable problem with ``initial_surrogate``, the initial design, and
        retained iteration records with their models.
    number_evaluation_points : int
        Number of grid points of every curve, at least 2.
    max_evaluation_points : int
        Largest accepted ``number_evaluation_points``, at least 1. The check runs before the
        grid exists and before any callback, so a mistyped size cannot start a long computation.
    objective_curve : ObjectiveCurve
        ``"evaluate"`` calls the problem objective once on all grid rows and draws
        ``objective (true)``. ``"omit"`` draws no curve. A finite real array of shape
        ``(n, 2)``, ``n >= 2``, with designs in column 0 and objective values in column 1, is
        drawn in row order as ``objective (supplied)``.
    acquisition_function : AcquisitionFunction | None
        Acquisition of the run; None means :func:`expected_improvement`. Each iteration frame
        calls it once as ``acquisition_function(grid, previous_surrogate, previous_best_value,
        exploration)``, and it returns one finite nonnegative value per grid point. The result
        does not record the acquisition of the run, so the curve is truthful only when this is
        that acquisition. The panel names :func:`expected_improvement` EI,
        :func:`probability_of_improvement` PI, and any other callable a supplied function.
    figure_options : Mapping[str, Any] | None
        Properties for ``Figure.set`` of every created figure, applied right after its creation,
        for example ``{"facecolor": "#eeeeee"}``. None changes nothing.
    save_folder : str | Path | None
        Folder that receives ``InitialData.png`` and ``Iteration-<n>.png``. ``<n>`` is padded
        with zeros to the digit count of the largest retained iteration number, so the names sort
        in iteration order. An existing image is replaced. Each image renders into a temporary
        file first, so a failed image keeps its previous bytes; the images written earlier in
        the call keep their new bytes.
    close_figure_after_saving : bool
        True closes each figure after it is saved.
    save_options : Mapping[str, Any] | None
        Options for ``Figure.savefig``. Raster images have 200 dots per inch unless ``"dpi"`` is
        given. The entry ``"pickle_file"`` is not forwarded: False leaves out the editable figure
        file ``<name>.pickle.gz``.
    include_legend : bool
        True adds the legend of every frame.
    retain_figures : bool
        True returns the figures, which hold their artists in memory until the caller closes
        them. False saves and closes each figure, and requires ``save_folder``.
    frame_stride : int
        Positive stride: every stride-th retained iteration is drawn, and the last one always.

    Returns
    -------
    tuple[PlotResult, ...]
        The initial figure, then the selected iteration figures. Empty when ``retain_figures``
        is False.

    Raises
    ------
    TypeError
        ``number_evaluation_points`` or ``max_evaluation_points`` is not an integer (a Boolean
        is not one), ``save_options`` or ``figure_options`` is not a mapping, or
        ``acquisition_function`` is neither callable nor None.
    ValueError
        ``frame_stride`` is not a positive integer; ``retain_figures`` is False without
        ``save_folder``; the problem has more than one design variable;
        ``number_evaluation_points`` is below 2 or above ``max_evaluation_points``;
        ``max_evaluation_points`` is below 1; ``objective_curve`` is invalid; the objective
        returns other than one finite value per grid point, or the acquisition other than one
        finite nonnegative value; a band edge overflows (``|mean| + 1.96 * standard_deviation``
        above about ``1.8e308``); or the result lacks the initial design, a model, the
        feasibility model of a modeled-feasibility frame, or the chronology evidence of a frame.
        A finite band whose vertical span nears the float64 limit makes Matplotlib raise its own
        ``ValueError`` when the figure is drawn.

    Notes
    -----
    A score whose largest value is at most :data:`NUMERICALLY_ZERO_EI` times its scale shows as a
    note instead of a curve. A supplied acquisition has no such test, because its scale is
    unknown. All frames share one left edge of the panels, so the design axis stays in place when
    a reader flips through them.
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
        """Add the legend, fix the panel positions, then save, retain, or close one frame."""
        if include_legend:
            handles, labels = axis.get_legend_handles_labels()
            order = sorted(range(len(labels)), key=lambda index: _frame_legend_order(labels[index]))
            _legend_above(
                axis, [handles[index] for index in order], [labels[index] for index in order]
            )
        _finish_owned_figure(figure)
        # Frames are separate figures; one left edge for every frame keeps the design axis in
        # place when a reader flips through them. The layout is computed once and then frozen,
        # with the panels starting at FRAME_LEFT of the figure width.
        figure.draw_without_rendering()
        figure.set_layout_engine("none")
        for frame_axis in figure.axes:
            box = frame_axis.get_position()
            frame_axis.set_position((FRAME_LEFT, box.y0, box.x1 - FRAME_LEFT, box.height))
        # The legend and the title are centered over the prediction panel, as in DesignOptRs.
        _center_legends([axis])
        _center_suptitle(figure, axis)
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
                # The line stays above the numerically-zero note, so the selection stays visible.
                for design in record.evaluated_points[:, 0]:
                    acquisition_axis.axvline(
                        float(design), color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0, zorder=4.0
                    )
                if record.evaluated_points.shape[0] == 1:
                    _name_selected_design(acquisition_axis, float(record.evaluated_points[0, 0]))
            top = float(np.max(scores))
            zero_test = score_texts.zero_test
            # An acquisition far below its scale is rounding noise of the normal distribution
            # tail; drawn to its own scale it would look like structure.
            if zero_test is not None and top <= NUMERICALLY_ZERO_EI * zero_test[0]:
                scale, scale_label = zero_test
                # Short lines in the widest gap beside the selected-design lines, so no line
                # crosses the note.
                acquisition_axis.text(
                    _note_position(acquisition_axis, record.evaluated_points[:, 0]),
                    0.5,
                    f"largest {score_texts.zero_name}\n"
                    f"on the grid: {_number(top)}, numerically zero\n"
                    f"({scale_label} {_number(scale)});\n"
                    "the search still selects\na highest-scoring candidate",
                    transform=acquisition_axis.transAxes,
                    ha="center",
                    va="center",
                    color=NEUTRAL_COLOR,
                    fontsize=text_size("note"),
                    # A white box keeps the note readable where a line still crosses it.
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
                    zorder=3.0,
                )
                acquisition_axis.set_ylim(0.0, 1.0)
                # Tick marks without labels, as in DesignOptRs: the values carry no information.
                acquisition_axis.yaxis.set_major_locator(tick_locator(2))
                acquisition_axis.tick_params(labelleft=False)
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
                # Large scores need a shared power of ten to fit the left margin.
                acquisition_axis.yaxis.set_major_locator(tick_locator(3))
                acquisition_axis.yaxis.set_major_formatter(ExactDecimalFormatter(useOffset=False))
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
        differ by other than one or of which one value is not finite. Every input point is kept,
        in order.

    Notes
    -----
    Matplotlib draws no line segment to or from a NaN point. A step line also draws its
    horizontal part to the x position of the next point, so the separator needs a NaN x as well
    as a NaN y. A point between two separators shows as a marker without a line.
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
    """Plot the incumbent objective and the largest acquisition value of each retained iteration.

    The function reads only ``initial_objective_value``, ``n_iterations``, and the scalar fields
    of the retained ``BayesianIteration`` records. It accepts any number of design variables,
    needs no model, and calls no callback. The upper panel draws the incumbent after each
    iteration as a step line, from the initial value at iteration 0; a logarithmic axis is used
    when its positive values span more than two decades. The lower panel draws
    ``max(record.predicted_improvement)``, the largest score among the candidates of the
    iteration, from 0 upward. A record without candidates draws nothing. Without records, the
    lower panel states that no acquisition iteration is retained. Under modeled
    feasibility, each score kind present has its own series: circles (``"acquisition"``),
    diamonds (``"feasibility_weighted"``), and squares (``"feasibility"``).

    Parameters
    ----------
    result : BayesianOptimizationResult
        Bayesian result of any dimension.
    include_legend : bool
        True adds one legend above the panels.
    plot_options : PlotOptions | None
        Styling and export of the figure. A folder ``save_path`` receives
        ``bayesian_history.png``.

    Returns
    -------
    PlotResult
        The figure, titled ``Bayesian optimization history, <k> of <n> iterations retained``,
        and its two axes, incumbent objective first. Both share the iteration axis.

    Notes
    -----
    A line joins two neighboring points only when their iteration numbers differ by one and both
    values are finite. A sparse history (``history_stride`` and ``history_limit`` of the solver)
    therefore does not claim values between retained records. No line joins two score kinds,
    because they have different meanings and scales.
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
            2, 1, sharex=True, figsize=_SQUARE_SIZE
        )
        (objective_line,) = objective_axis.plot(
            *_with_gaps(iterations, best_objective),
            "-o",
            drawstyle="steps-post",
            color=item_color(0),
            linewidth=1.5,
            markersize=4.0,
            label=INCUMBENT_LABEL,
        )
        if not _log_if_wide(objective_axis, best_objective):
            objective_axis.yaxis.set_major_locator(_history_value_ticks())
        # The incumbent is recorded after the evaluations of its iteration.
        objective_axis.set_ylabel("incumbent objective\nafter the iteration")
        kinds = np.asarray([record.acquisition_kind for record in records], dtype=object)
        # A record scored by PF alone had no feasible observation before it, so the incumbent of
        # the retained iteration just before it is not a feasible observation.
        without_feasible = np.isin(
            iterations,
            [
                record.iteration - 1
                for record in records
                if record.acquisition_kind == "feasibility"
            ],
        )
        open_markers = []
        if np.any(without_feasible):
            open_markers = objective_axis.plot(
                iterations[without_feasible],
                best_objective[without_feasible],
                "o",
                color=item_color(0),
                markerfacecolor="white",
                markeredgewidth=1.3,
                markersize=6.0,
                zorder=3.0,
                label=WITHOUT_FEASIBLE_LABEL,
            )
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
                # The search by feasibility alone is a result signal, so its squares are larger.
                markersize=6.0 if kind == "feasibility" else 4.0,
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
                fontsize=text_size("note"),
            )
        # The axis starts a little below zero, so the marks of zero scores stay whole.
        top = acquisition_axis.get_ylim()[1] if records else 1.0
        acquisition_axis.set_ylim(-0.05 * top, top)
        acquisition_axis.yaxis.set_major_locator(_history_value_ticks())
        if modeled:
            if len(present) == 1:
                scores_line = f"score: {_HISTORY_SCORE_NAMES[present[0]]}"
            else:
                scores_line = "; ".join(
                    f"{_HISTORY_MARK_NAMES[kind]}: {_HISTORY_SCORE_NAMES[kind]}" for kind in present
                )
            acquisition_axis.set_ylabel("largest\nsearch score")
            panel_title = (
                "largest search score of the candidates of each iteration, before evaluation\n"
                f"{scores_line}; PF: probability of feasibility"
            )
        else:
            acquisition_axis.set_ylabel("largest\nacquisition")
            panel_title = (
                "largest acquisition value of the candidates of each iteration, before evaluation"
            )
        acquisition_axis.set_title(
            panel_title,
            loc="left",
            fontsize=text_size("panel_title"),
            pad=PANEL_TITLE_PAD,
        )
        _iteration_axis(acquisition_axis)
        acquisition_axis.set_xlabel("iteration (0: initial designs)")
        acquisition_axis.xaxis.set_major_locator(_whole_iteration_ticks())
        figure.align_ylabels((objective_axis, acquisition_axis))
        figure.suptitle(
            f"Bayesian optimization history, {len(records)} of {result.n_iterations} "
            "iterations retained"
        )
        if include_legend:
            # The squares of PF alone stand alone in the panel, so their key has no line.
            score_keys = [
                Line2D(
                    [],
                    [],
                    linestyle="None",
                    marker=line.get_marker(),
                    markersize=line.get_markersize(),
                    color=line.get_color(),
                    label=line.get_label(),
                )
                if kind == "feasibility"
                else line
                for line, kind in zip(score_lines, series_kinds, strict=True)
            ]
            upper, lower = [objective_line, *open_markers], score_keys
            # Two columns fill column by column, so this order puts the incumbent entries in the
            # first row and the score entries in the second, as in DesignOptRs.
            handles = (
                [upper[0], lower[0], upper[1], lower[1]]
                if len(upper) == len(lower) == 2
                else [*upper, *lower]
            )
            # The legend may start over the y label, so two columns can take the figure width.
            _place_legend_in_column(objective_axis, 0.0)
            legend = _build_legend(
                objective_axis, handles, [str(h.get_label()) for h in handles], 2, None, True
            )
            if legend.get_window_extent().width > 0.96 * figure.bbox.width:
                # One column lists the incumbent entries first.
                _legend_above(objective_axis, [*upper, *lower], max_columns=1)
    _finish_owned_figure(figure)
    _center_legends([objective_axis])
    _center_suptitle(figure, objective_axis)
    return _finalize_plot(
        PlotResult(figure=figure, axes=(objective_axis, acquisition_axis)),
        plot_options,
        "bayesian_history.png",
    )
