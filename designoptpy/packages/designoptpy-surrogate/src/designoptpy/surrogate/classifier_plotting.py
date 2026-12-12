# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plots of the decision boundary and the labeled training data of a classifier.

The functions need only a classifier with a ``decision_function`` method
(:class:`DecisionClassifier`), not a particular training implementation. The classifiers of
:mod:`designoptpy.surrogate.classification` and of scikit-learn qualify.

A decision score is a signed number per design. A score above the boundary level predicts
the positive class, an accepted design, as in scikit-learn. The magnitude of a score need
not be a distance in coordinate units. The decision boundary is the set of designs where the
score equals the level.

The functions score a uniform grid that spans the training range (the extrema of the
training designs) and extract the boundary from the grid scores. In two dimensions it is a
contour line. In three dimensions it is a surface from marching tetrahedra: each grid cell
is split into tetrahedra, and the edges that cross the level are interpolated. This needs
only NumPy and Matplotlib. A finer grid places the boundary more accurately, at a higher
scoring cost. Outside the training range no score is computed, so the plots mark that
region as not predicted.

Colors follow one rule. The boundary is a prediction, so it is blue, the color of computed
results. Green and red mark only accepted and rejected designs. Rejected designs and the
predicted rejected side also have a different marker or a hatch, so the plots stay readable
in grayscale.

A three-dimensional surface shows the shape of the boundary, but a marker drawn over it
does not show on which side the design lies. Two tools help. Markers behind a shaded
decision surface recede: they are drawn dimmed toward the surface tone.
:func:`plot_classifier_slices` shows sections at fixed values of the third coordinate,
where the boundary and the designs lie in the same plane.

A Matplotlib artist is a plot object, such as a line or a contour set. A legend cannot show
a contour set, so the functions add proxy artists: empty lines or rectangles that carry a
legend label, draw nothing, and do not change the axes limits. ``axes.legend()`` finds
them. The caller owns the axes and the figures and closes them. Support vectors are the
training points that define the boundary of a fitted support vector machine (SVM).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rc_context
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.cbook import normalize_kwargs
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Transform
from mpl_toolkits.mplot3d.art3d import Line3D, Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import FloatArray, as_samples
from designoptpy.core.plotting.figures import ExactDecimalFormatter
from designoptpy.core.plotting.level_sets import crosses_level, marching_tetrahedra
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    GOOD_COLOR,
    NEUTRAL_COLOR,
    NOTE_LINE_SPACING,
    figure_style,
    text_size,
)
from designoptpy.surrogate.boundary_plotting import (
    _CONTOUR_STYLE,
    _SURFACE_STYLE,
    _UNPREDICTED_COLOR,
    _UNPREDICTED_EDGE,
    _axes_width_inches,
    _camera_toward,
    _contour_legend_line,
    _diagonal_hatch,
    _fit_hatch_spacing,
    _hidden_behind,
    _in_row_batches,
    _number,
    _oriented_triangles,
    _prediction_batch_size,
    _prediction_range_outline,
    _ShadedSurface,
    _with_defaults,
)
from designoptpy.surrogate.model_protocols import _real_numeric_array

# Fraction of the training range added on each side of the two-dimensional view, so that
# the markers of the extreme training points are not cut by the frame.
_VIEW_MARGIN = 0.06
# Opacity of the optional predicted-side fills, and the color and line width of the
# rejected-side hatch: the red of rejected designs, strong enough that the rejected side
# stays recognizable without color, and lighter above 40 training designs.
_SIDE_OPACITY = 0.12
_SIDE_HATCH_COLOR = (*to_rgba(BAD_COLOR)[:3], 0.6)
_DENSE_HATCH_COLOR = (*to_rgba(BAD_COLOR)[:3], 0.45)
_HATCH_WIDTH = 1.0
# Fill of the caps that close the three-dimensional accepted region at the training range: the
# grey of the region outside the prediction range, more opaque, so the cap reads as a face.
_CAP_COLOR = (*to_rgba(_UNPREDICTED_COLOR)[:3], 0.7)
# Hatch of the legend key of the rejected side: a few stripes in the small key box.
_KEY_HATCH = "///"
# Drawing order of the two-dimensional decision boundary: above the predicted-side fills
# (order 0) and below the training markers (order 2 of Matplotlib lines), so that a boundary
# through a marker does not cover it, whatever the call order.
_BOUNDARY_ZORDER = 1.5


class DecisionClassifier(Protocol):
    """Classifier protocol: any object with a signed ``decision_function``."""

    def decision_function(self, design_samples: FloatArray) -> ArrayLike:
        """Return the signed scores of the designs.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs.

        Returns
        -------
        array_like
            Finite scores: a vector with one score per design, or a matrix with one row per
            design and one column per score output.
        """


def plot_classifier_decision_boundary_2d(
    axes: Axes,
    classifier: DecisionClassifier,
    training_samples: ArrayLike,
    *,
    resolution: int = 201,
    level: float = 0.0,
    score_index: int = 0,
    prediction_batch_size: int | None = 10_000,
    show_predicted_sides: bool = False,
    **artist_options: object,
) -> tuple[Artist, ...]:
    """Plot the decision boundary of a classifier over its two-dimensional training range.

    When the scores cross ``level``, the axes limits become the training range widened by 6 %
    on each side, so that the markers of extreme training points stay whole. Without the
    predicted sides, a thin grey outline, labeled "prediction range (training extrema)", marks
    where the scores end. The function changes no font or axis label.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional axes, changed in place.
    classifier : DecisionClassifier
        Fitted classifier.
    training_samples : array_like
        Finite matrix with at least one row and two nonconstant columns. Its extrema bound the
        query grid.
    resolution : int, default=201
        Grid coordinates per axis, at least 2. The classifier scores ``resolution**2`` designs.
    level : float, default=0.0
        Finite decision-score level of the boundary.
    score_index : int, default=0
        Zero-based score column of a matrix-valued decision function, at least 0.
    prediction_batch_size : int or None, default=10000
        Largest number of grid designs per ``decision_function`` call, at least 1. The grid is
        scored in order, and each batch is checked before the next call. None scores the grid
        in one call. The option bounds the working memory of each call, not of the grid arrays.
        The scores can differ from a single call by rounding, because a classifier can group
        its arithmetic differently for another row count. The default grid makes 5 calls.
    show_predicted_sides : bool, default=False
        True shades the two predicted sides: light green where the score exceeds ``level``
        (predicted accepted), light red with a red hatch below it (predicted rejected). The
        hatch lines lie about 2.5 % of the axes width apart, at the axes size of the call. The
        hatch is fainter above 40 training designs, so that red crosses on it stay readable.
        The axes outside the training range become grey ("outside the prediction range
        (training extrema)"), as in the progress maps of :mod:`designoptpy.surrogate.plotting`.
        The filled axes get a closed frame and no grid.
    **artist_options : object
        Properties for :meth:`Axes.contour`. They replace the default blue 1.8-point line,
        drawn below the training markers (``zorder=1.5``); a ``colors`` or ``cmap`` replaces
        the default color. ``label`` replaces the default
        legend label ``"decision boundary (score <level>; accepted above <level>)"``. With
        ``show_predicted_sides``, the default is ``"decision boundary (score <level>)"``,
        because the legend keys of the sides state the score rule.

    Returns
    -------
    tuple of matplotlib.artist.Artist
        The contour set, or an empty tuple when the grid scores do not cross ``level``. With
        ``show_predicted_sides``, the tuple continues with the accepted fill, the rejected
        fill, and the rejected hatch (filled contour sets), and the legend keys of the two
        sides and of the region outside the training range.

    Raises
    ------
    ValueError
        If ``training_samples``, ``resolution``, ``level``, ``score_index``, or the classifier
        scores are invalid, or ``prediction_batch_size`` is below 1.
    TypeError
        If ``prediction_batch_size`` is neither None nor an integer.

    Notes
    -----
    The predicted sides use a low opacity so that the training markers on top stay readable.
    The hatch is a separate layer without that opacity, because an artist opacity also fades
    its hatch, which would then vanish in grayscale.
    """

    batch_size = _prediction_batch_size(prediction_batch_size)
    samples, intervals = _grid_intervals(training_samples, 2, resolution)
    first, second = np.meshgrid(intervals[0], intervals[1], indexing="xy")
    query = np.column_stack((first.ravel(), second.ravel()))
    scores = _in_row_batches(
        lambda rows: _signed_score(classifier, rows, score_index), query, batch_size
    ).reshape(first.shape)
    if not crosses_level(scores, level):
        return ()
    if show_predicted_sides:
        # The sides fill the axes, so the frame is closed and the grid would only cover them.
        for spine in axes.spines.values():
            spine.set_visible(True)
        axes.grid(False)
    contour_options = _with_defaults({**_CONTOUR_STYLE, "zorder": _BOUNDARY_ZORDER}, artist_options)
    # A contour set cannot carry a legend entry, so the label goes to a proxy line.
    number = _number(level).strip("$")
    label = str(
        contour_options.pop(
            "label",
            # With the predicted sides, their keys state the score rule.
            f"decision boundary (score ${number}$)"
            if show_predicted_sides
            else f"decision boundary (score ${number}$; accepted above ${number}$)",
        )
    )
    contour = axes.contour(first, second, scores, levels=[level], **contour_options)
    _contour_legend_line(axes, contour, label)
    for set_limits, values in ((axes.set_xlim, samples[:, 0]), (axes.set_ylim, samples[:, 1])):
        low, high = float(np.min(values)), float(np.max(values))
        margin = _VIEW_MARGIN * (high - low)
        set_limits(low - margin, high + margin)
    if not show_predicted_sides:
        # The scores cover only the training box; its outline shows where the boundary
        # ends. With the predicted sides, the grey region outside it does the same.
        _prediction_range_outline(
            axes,
            np.array([intervals[0][0], intervals[1][0]]),
            np.array([intervals[0][-1], intervals[1][-1]]),
            "prediction range (training extrema)",
        )
        return (contour,)
    reach = float(np.max(np.abs(scores))) + abs(level) + 1.0
    plot_axes: Any = axes
    # The scores cover only the training box. The rest of the axes is grey, as in the
    # progress maps: there, nothing is predicted.
    axes.add_patch(
        Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            transform=axes.transAxes,
            facecolor=_UNPREDICTED_COLOR,
            linewidth=0.0,
            zorder=-2,
        )
    )
    axes.add_patch(
        Rectangle(
            (float(intervals[0][0]), float(intervals[1][0])),
            float(intervals[0][-1] - intervals[0][0]),
            float(intervals[1][-1] - intervals[1][0]),
            facecolor="white",
            edgecolor=_UNPREDICTED_EDGE,
            linewidth=0.8,
            zorder=-1,
        )
    )
    # Above 40 training designs, a fainter hatch keeps the red crosses readable on it.
    hatch_color = _SIDE_HATCH_COLOR if samples.shape[0] <= 40 else _DENSE_HATCH_COLOR
    accepted = plot_axes.contourf(
        first,
        second,
        scores,
        levels=[level, level + reach],
        colors=[GOOD_COLOR],
        alpha=_SIDE_OPACITY,
        zorder=0,
    )
    rejected = plot_axes.contourf(
        first,
        second,
        scores,
        levels=[level - reach, level],
        colors=[BAD_COLOR],
        alpha=_SIDE_OPACITY,
        zorder=0,
    )
    # A separate hatch layer without the fill opacity: an artist opacity also fades its
    # hatch, which would then vanish in grayscale.
    with rc_context({"hatch.color": hatch_color, "hatch.linewidth": _HATCH_WIDTH}):
        hatch_layer = plot_axes.contourf(
            first,
            second,
            scores,
            levels=[level - reach, level],
            colors="none",
            hatches=[_diagonal_hatch(_axes_width_inches(axes))],
            zorder=0,
        )
    keys: list[Artist] = []
    for label, color, hatch in (
        (f"predicted accepted (score above ${number}$)", GOOD_COLOR, None),
        (f"predicted rejected (score below ${number}$)", BAD_COLOR, _KEY_HATCH),
    ):
        # An empty rectangle at an undefined position draws nothing and leaves the
        # limits alone; it only carries the legend entry of the filled side. The pale
        # accepted tint has a thin gray edge, so its key stays visible in a gray print; the
        # hatch marks the rejected key.
        key = Rectangle(
            (np.nan, np.nan),
            0.0,
            0.0,
            facecolor=(*to_rgba(color)[:3], _SIDE_OPACITY),
            edgecolor=hatch_color if hatch else _UNPREDICTED_EDGE,
            hatch=hatch,
            linewidth=0.0 if hatch else 0.8,
            label=label,
        )
        key.set_in_layout(False)
        axes.add_artist(key)
        keys.append(key)
    outside = Rectangle(
        (np.nan, np.nan),
        0.0,
        0.0,
        facecolor=_UNPREDICTED_COLOR,
        edgecolor=_UNPREDICTED_EDGE,
        linewidth=0.8,
        label="outside the prediction range (training extrema)",
    )
    outside.set_in_layout(False)
    axes.add_artist(outside)
    keys.append(outside)
    return (contour, accepted, rejected, hatch_layer, *keys)


def plot_classifier_decision_boundary_3d(
    axes: Axes3D,
    classifier: DecisionClassifier,
    training_samples: ArrayLike,
    *,
    resolution: int = 41,
    level: float = 0.0,
    score_index: int = 0,
    prediction_batch_size: int | None = 10_000,
    **artist_options: object,
) -> Poly3DCollection:
    """Plot the decision surface of a classifier over its three-dimensional training range.

    The function sets the axes limits to the training range, the camera angles (elevation 24
    degrees, azimuth -55 degrees), and at most four round ticks per axis, so that the tick
    labels of neighboring axes do not collide; the tick labels have no trailing zeros. Where
    the accepted region reaches the training range, a grey cap on the box face closes the
    surface, and a thin grey line marks the cut. The cap has the legend entry "accepted region
    cut by the prediction range". The function keeps the vertical axis and
    the roll of the caller's camera. The shaded side of the surface faces the camera. It
    changes no font or axis label.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional axes, changed in place.
    classifier : DecisionClassifier
        Fitted classifier.
    training_samples : array_like
        Finite matrix with at least one row and three nonconstant columns. Its extrema bound
        the query grid.
    resolution : int, default=41
        Grid coordinates per axis, at least 2. The classifier scores ``resolution**3``
        designs, so the work grows with the cube of the resolution. The default gives 40 cells
        per axis and 68,921 designs. Tradeoff: a smaller value is cheaper and places the
        surface less accurately.
    level : float, default=0.0
        Finite decision-score level of the surface.
    score_index : int, default=0
        Zero-based score column of a matrix-valued decision function, at least 0.
    prediction_batch_size : int or None, default=10000
        Largest number of grid designs per ``decision_function`` call, as in
        :func:`plot_classifier_decision_boundary_2d`. The default grid makes 7 calls.
    **artist_options : object
        Properties of the surface collection. They replace the defaults: a blue face, 35 %
        opaque, shaded by a light from the upper left, without edges, and the legend label
        ``"decision boundary (score <level>; accepted above <level>)"``. A caller face color
        is drawn as given, without the default shading. The legend key keeps one color, the
        face color at 75 % brightness and at least 62 % opacity, so it does not change with
        the shading or the camera.

    Returns
    -------
    mpl_toolkits.mplot3d.art3d.Poly3DCollection
        Surface added to ``axes``. It has no polygons if the grid scores do not cross
        ``level``.

    Raises
    ------
    ValueError
        If ``training_samples``, ``resolution``, ``level``, ``score_index``, or the classifier
        scores are invalid, or ``prediction_batch_size`` is below 1.
    TypeError
        If ``prediction_batch_size`` is neither None nor an integer.
    """

    batch_size = _prediction_batch_size(prediction_batch_size)
    samples, intervals = _grid_intervals(training_samples, 3, resolution)
    first, second, third = np.meshgrid(*intervals, indexing="ij")
    query = np.column_stack((first.ravel(), second.ravel(), third.ravel()))
    scores = _in_row_batches(
        lambda rows: _signed_score(classifier, rows, score_index), query, batch_size
    ).reshape(first.shape)
    triangles = marching_tetrahedra(
        first,
        second,
        third,
        scores,
        level,
    )
    # The camera angles of all DesignOptPy three-dimensional views. Setting the angles
    # directly keeps the caller's vertical axis and roll, which view_init would reset.
    axes.elev, axes.azim = 24.0, -55.0
    lower, upper = np.min(samples, axis=0), np.max(samples, axis=0)
    axes.set_xlim(float(lower[0]), float(upper[0]))
    axes.set_ylim(float(lower[1]), float(upper[1]))
    axes.set_zlim(float(lower[2]), float(upper[2]))
    # The surface faces the camera of the axes, with their final limits.
    faces = _oriented_triangles(
        triangles, (first, second, third), scores, _camera_toward(axes, lower, upper)
    )
    number = _number(level).strip("$")
    surface_options = _with_defaults(
        {
            **_SURFACE_STYLE,
            "label": f"decision boundary (score ${number}$; accepted above ${number}$)",
        },
        artist_options,
    )
    if len(faces) == 0:
        # Shading needs at least one face; an empty surface has nothing to shade.
        surface_options.pop("shade", None)
    # The legend key keeps one color, whatever the shading of the surface.
    collection = _ShadedSurface(faces, **surface_options)
    axes.add_collection3d(collection)
    if len(faces) and collection.face_color[3] > 0.0:
        from designoptpy.surrogate.plotting import _draw_box_cuts

        # Where the accepted region reaches the training range, the surface ends at a box
        # face. A cap closes it there, and a grey line marks the cut, so the opening does not
        # read as a hole. The caps fill the accepted part of a face: the part below the
        # negated level. They take the grey of the region outside the prediction range, not
        # the surface color: a cap is not part of the score-zero surface.
        if _draw_box_cuts(axes, (first, second, third), -scores, -level, _CAP_COLOR):
            # A surface without triangles draws nothing; it carries the legend entry, whose
            # key shows the cap color with the grey outline of the cut.
            key = _ShadedSurface(
                np.zeros((0, 3, 3)),
                facecolors=[_CAP_COLOR],
                edgecolor="none",
                label="accepted region cut by the prediction range",
            )
            key.key_color, key.key_edge = _CAP_COLOR, NEUTRAL_COLOR
            axes.add_collection3d(key)
    # At most four round ticks per axis keep the tick labels of neighbouring axes apart. The
    # tick labels share one decimal count per axis, as in the two-dimensional views.
    for coordinate_axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        coordinate_axis.set_major_locator(MaxNLocator(nbins=3, steps=[1.0, 2.0, 2.5, 5.0, 10.0]))
        coordinate_axis.set_major_formatter(
            ExactDecimalFormatter(useOffset=False, useMathText=True)
        )
    return collection


def _label_text(value: bool | int | float | str) -> str:
    """Return the legend text of one class label (a Python value, not a NumPy scalar).

    Returns
    -------
    str
        ``"true"`` or ``"false"`` for a Boolean. The digits for an integer, or for an integral
        float of magnitude below 1e15 (``-1``, ``2``). The shortest text that reads back to the
        same value for any other float (``0.5``). The text itself for a string.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)
    return value


def _python_value(value: object) -> object:
    """Return ``value.item()`` for a NumPy scalar, else ``value`` unchanged."""
    return value.item() if isinstance(value, np.generic) else value


def _training_groups(
    training_samples: ArrayLike,
    labels: ArrayLike,
    dimension: int,
    positive_class: object,
) -> tuple[FloatArray, NDArray[np.bool_], tuple[str, str]]:
    """Split classifier training data into the accepted and the rejected group.

    Parameters
    ----------
    training_samples : array_like
        Finite training designs.
    labels : array_like
        One class label per training row: Boolean, numeric (integer, unsigned, or float), or
        text (a ``str`` array, or an object array of ``str`` only).
    dimension : int
        Required number of design columns.
    positive_class : bool, int, float, str, or None
        Label of the accepted group, of the kind of ``labels``. A NumPy scalar is converted
        with ``.item()``. None selects True for Boolean labels, the largest numeric label, or
        the last distinct text label in code-point order.

    Returns
    -------
    samples : ndarray of shape (n_samples, dimension)
        Validated designs.
    accepted : ndarray of bool, shape (n_samples,)
        True where the label equals the positive class.
    texts : tuple of two str
        Legend texts of the accepted and the rejected group, as stated in
        :func:`plot_classifier_training_data_2d`.

    Raises
    ------
    ValueError
        If the designs are invalid or have another width, the label count differs from the
        row count, a numeric label is NaN, or a numeric or text ``positive_class`` equals no
        label.
    TypeError
        If the labels are not Boolean, numeric, or text, or ``positive_class`` has another
        kind than the labels (a ``bool`` is not numeric).
    """
    samples = as_samples(training_samples, name="training_samples")
    if samples.shape[1] != dimension:
        raise ValueError(f"training_samples must have {dimension} columns")
    values = np.asarray(labels).reshape(-1)
    if values.shape[0] != samples.shape[0]:
        raise ValueError("labels must contain one entry per training sample")
    if values.dtype == np.bool_:
        kind = "Boolean"
    elif values.dtype.kind in "iuf":
        kind = "numeric"
    elif values.dtype.kind == "U" or (
        values.dtype == np.object_ and all(isinstance(value, str) for value in values)
    ):
        kind = "text"
    else:
        raise TypeError("labels must be Boolean, numeric, or text")
    if kind == "numeric" and np.any(np.isnan(values)):
        raise ValueError("labels must not contain NaN")
    chosen = _python_value(positive_class)
    if chosen is not None:
        matches_kind = {
            "Boolean": isinstance(chosen, bool),
            "numeric": isinstance(chosen, (int, float)) and not isinstance(chosen, bool),
            "text": isinstance(chosen, str),
        }[kind]
        if not matches_kind:
            raise TypeError("positive_class must have the type of the labels")
        # Both Boolean values are classes, also when one is absent from the labels.
        if kind != "Boolean" and not np.any(values == chosen):
            raise ValueError("positive_class must equal one of the training labels")
    elif kind == "Boolean":
        chosen = True
    elif values.size:
        # Code-point order of text labels is the order of numpy.unique.
        chosen = _python_value(np.max(values) if kind == "numeric" else np.unique(values)[-1])
    if chosen is None:
        # Numeric or text labels without rows: no class exists to select.
        return (
            samples,
            np.zeros(0, dtype=bool),
            ("accepted (no label)", "rejected (no other label)"),
        )
    accepted = np.asarray(values == chosen, dtype=bool)
    others = np.unique(values[~accepted])
    if kind == "Boolean":
        rejected = f"rejected (label: {_label_text(not chosen)})"
    elif others.size == 0:
        rejected = "rejected (no other label)"
    elif others.size == 1:
        other = cast(int | float | str, _python_value(others[0]))
        rejected = f"rejected (label: {_label_text(other)})"
    else:
        rejected = "rejected (other labels)"
    positive = cast(bool | int | float | str, chosen)
    return samples, accepted, (f"accepted (label: {_label_text(positive)})", rejected)


def _support_vectors(
    classifier: object,
    support_vectors: ArrayLike | None,
    dimension: int,
) -> FloatArray:
    """Return the support vectors as a validated matrix.

    Parameters
    ----------
    classifier : object
        Fitted classifier. Its ``support_vectors_`` attribute is read when
        ``support_vectors`` is None; a missing attribute means no support vectors.
    support_vectors : array_like or None
        Explicit support vectors. They take precedence over the attribute.
    dimension : int
        Required number of design columns.

    Returns
    -------
    ndarray of shape (n_support, dimension)
        Finite support vectors. An empty input gives shape ``(0, dimension)``.

    Raises
    ------
    ValueError
        If the values are not real, cannot form rows of ``dimension`` columns, or are not
        finite.
    """
    raw = (
        support_vectors
        if support_vectors is not None
        else getattr(classifier, "support_vectors_", np.empty((0, dimension)))
    )
    vectors = _real_numeric_array(raw, "support_vectors")
    if vectors.size == 0:
        return np.empty((0, dimension), dtype=float)
    vectors = vectors.reshape(-1, dimension)
    if np.any(~np.isfinite(vectors)):
        raise ValueError("support vectors must be finite")
    return vectors


def _training_styles(
    count: int,
    overall_options: Mapping[str, Any] | None,
    true_options: Mapping[str, Any] | None,
    false_options: Mapping[str, Any] | None,
    support_options: Mapping[str, Any] | None,
    texts: tuple[str, str] = ("accepted (label: true)", "rejected (label: false)"),
    counts: tuple[int, int, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return the line properties of the accepted, rejected, and support-vector groups.

    Parameters
    ----------
    count : int
        Number of training samples. Above 40, the markers are smaller and the circles slightly
        transparent, so that dense regions stay readable.
    overall_options : mapping or None
        Caller properties of all groups. They replace every default except the colors, the
        support-vector marker, and its open face.
    true_options, false_options, support_options : mapping or None
        Caller properties of one group. They replace every default of that group.
    texts : tuple of two str, default=("accepted (label: true)", "rejected (label: false)")
        Default legend labels of the accepted and the rejected group.
    counts : tuple of three int or None, default=None
        Sizes of the accepted group, the rejected group, and the support vectors. They follow
        the default legend labels in parentheses, as in the Rust scene legends. None adds no
        count.

    Returns
    -------
    true_style, false_style, support_style : dict
        Keyword properties for :meth:`Axes.plot`.

    Notes
    -----
    Accepted designs are green filled circles and rejected designs red crosses, so the groups
    differ by marker shape also in grayscale. Support vectors are larger grey rings, with a
    gap around the class marker inside.
    """
    dense = count > 40
    suffixes = ("", "", "") if counts is None else tuple(f" ({number})" for number in counts)
    base = {
        "linestyle": "none",
        "markersize": 4.0 if dense else 6.0,
        "alpha": 0.75 if dense else 1.0,
    }
    # Aliases such as "ms" become canonical names, so a caller alias replaces the default
    # instead of reaching Matplotlib together with it.
    overall = normalize_kwargs(dict(overall_options or {}), Line2D)
    true_options = normalize_kwargs(dict(true_options or {}), Line2D)
    false_options = normalize_kwargs(dict(false_options or {}), Line2D)
    support_options = normalize_kwargs(dict(support_options or {}), Line2D)
    true_style = {
        "marker": "o",
        "label": texts[0] + suffixes[0],
        **base,
        **overall,
        "color": GOOD_COLOR,
        **({} if true_options is None else true_options),
    }
    false_style = {
        "marker": "x",
        "label": texts[1] + suffixes[1],
        "markeredgewidth": 1.2 if dense else 1.5,
        **base,
        # A cross has little ink, so it stays opaque also in dense data.
        "alpha": 1.0,
        **overall,
        "color": BAD_COLOR,
        **({} if false_options is None else false_options),
    }
    support_style = {
        **base,
        "label": "support vector" + suffixes[2],
        # A ring clearly larger than the class marker leaves a visible gap around it.
        "markersize": 7.5 if dense else 11.0,
        "markeredgewidth": 0.7 if dense else 0.9,
        "alpha": 1.0,
        **overall,
        "marker": "o",
        "color": "#666666" if dense else NEUTRAL_COLOR,
        "markerfacecolor": "none",
        **({} if support_options is None else support_options),
    }
    return true_style, false_style, support_style


def plot_classifier_training_data_2d(
    axes: Axes,
    classifier: object,
    training_samples: ArrayLike,
    labels: ArrayLike,
    *,
    positive_class: bool | int | float | str | None = None,
    support_vectors: ArrayLike | None = None,
    overall_options: Mapping[str, Any] | None = None,
    true_options: Mapping[str, Any] | None = None,
    false_options: Mapping[str, Any] | None = None,
    support_options: Mapping[str, Any] | None = None,
) -> tuple[Artist, Artist, Artist]:
    """Plot two-dimensional classifier training data as two labeled groups and support vectors.

    The plot does not evaluate the accuracy of the classifier.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional axes, changed in place.
    classifier : object
        Fitted classifier. Its ``support_vectors_`` attribute is used when
        ``support_vectors`` is None.
    training_samples : array_like
        Finite matrix with two columns.
    labels : array_like
        One class label per training row: Boolean, numeric (integer, unsigned, or float,
        without NaN), or text (``str``). Rows whose label equals ``positive_class`` form the
        accepted group; all other rows form the rejected group.
    positive_class : bool, int, float, str, or None, default=None
        Class of the accepted group, of the kind of ``labels``; a NumPy scalar is converted
        with ``.item()``. True and False are valid also when absent from Boolean labels; a
        numeric or text class must equal one of the labels. None selects True for Boolean
        labels, the largest numeric label, or the last distinct text label in code-point
        order. This matches scikit-learn, where a positive score predicts the larger of the
        two sorted classes.
    support_vectors : array_like or None, default=None
        Finite two-column support-vector matrix. None reads the classifier attribute; a
        missing attribute means no support vectors.
    overall_options : mapping or None, default=None
        :meth:`Axes.plot` properties of all three groups.
    true_options, false_options, support_options : mapping or None, default=None
        Properties of one group; they override ``overall_options``. By default, the accepted
        group is green circles, the rejected group red crosses with a thin white outline
        (``path_effects``), and the support vectors grey rings. A ``label`` here replaces the
        default legend text.

    Returns
    -------
    true_artist, false_artist, support_artist : matplotlib.artist.Artist
        Line artists of the accepted group, the rejected group, and the support vectors. An
        empty group still gives an artist. The default legend texts are
        ``"accepted (label: <p>)"`` for the positive class ``p``, and for the rejected group
        ``"rejected (label: <o>)"`` with exactly one other label ``o`` (Boolean labels always
        name the complementary value), ``"rejected (other labels)"`` with two or more, and
        ``"rejected (no other label)"`` with none. Numeric or text labels without rows give
        ``"accepted (no label)"``. A label reads ``true`` or ``false``, an integral number as
        an integer (``-1``), another float as its shortest exact text (``0.5``), and text as
        itself. Each default text ends with the group size, such as ``"support vector (84)"``.

    Raises
    ------
    ValueError
        If ``training_samples`` is not a finite real matrix with two columns, the label count
        differs from the row count, a numeric label is NaN, a numeric or text
        ``positive_class`` equals no label, or the support vectors are not real, not finite,
        or cannot form rows of two columns.
    TypeError
        If the labels are not Boolean, numeric, or text, or ``positive_class`` has another
        kind than the labels (a ``bool`` is not numeric).
    """

    samples, binary, texts = _training_groups(training_samples, labels, 2, positive_class)
    support = _support_vectors(classifier, support_vectors, 2)
    counts = (int(np.count_nonzero(binary)), int(np.count_nonzero(~binary)), support.shape[0])
    true_style, false_style, support_style = _training_styles(
        samples.shape[0],
        overall_options,
        true_options,
        false_options,
        support_options,
        texts,
        counts,
    )
    # The white outline keeps a cross readable on the hatch of the predicted rejected side
    # and where the decision boundary passes; on a plain background it is invisible.
    false_style.setdefault(
        "path_effects", _cross_outline(float(false_style.get("markeredgewidth", 1.5)))
    )
    return (
        axes.plot(*samples[binary].T, **true_style)[0],
        axes.plot(*samples[~binary].T, **false_style)[0],
        axes.plot(*support.T, **support_style)[0],
    )


def plot_classifier_training_data_3d(
    axes: Axes3D,
    classifier: object,
    training_samples: ArrayLike,
    labels: ArrayLike,
    *,
    positive_class: bool | int | float | str | None = None,
    support_vectors: ArrayLike | None = None,
    overall_options: Mapping[str, Any] | None = None,
    true_options: Mapping[str, Any] | None = None,
    false_options: Mapping[str, Any] | None = None,
    support_options: Mapping[str, Any] | None = None,
) -> tuple[Artist, Artist, Artist]:
    """Plot three-dimensional classifier training data as two labeled groups and support vectors.

    The parameters, the default styles, the legend texts, and the errors are those of
    :func:`plot_classifier_training_data_2d`, with three columns instead of two.

    If :func:`plot_classifier_decision_boundary_3d` drew a shaded surface on the same axes
    before, the markers behind it recede (see the module docstring). Draw the surface and set
    the camera first, because the test uses the camera and the limits at the time of the call.
    The axes then also get a legend entry "behind the decision boundary", whose key shows a
    dimmed accepted and a dimmed rejected marker side by side.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional axes, changed in place.
    classifier : object
        Fitted classifier.
    training_samples : array_like
        Finite matrix with three columns.
    labels : array_like
        One class label per training row.
    positive_class : bool, int, float, str, or None, default=None
        Class of the accepted group.
    support_vectors : array_like or None, default=None
        Finite three-column support-vector matrix.
    overall_options : mapping or None, default=None
        Plot properties of all three groups.
    true_options, false_options, support_options : mapping or None, default=None
        Properties of one group.

    Returns
    -------
    true_artist, false_artist, support_artist : matplotlib.artist.Artist
        Line artists of the accepted group, the rejected group, and the support vectors.

    Raises
    ------
    ValueError, TypeError
        As stated in :func:`plot_classifier_training_data_2d`.
    """

    samples, binary, texts = _training_groups(training_samples, labels, 3, positive_class)
    support = _support_vectors(classifier, support_vectors, 3)
    counts = (int(np.count_nonzero(binary)), int(np.count_nonzero(~binary)), support.shape[0])
    true_style, false_style, support_style = _training_styles(
        samples.shape[0],
        overall_options,
        true_options,
        false_options,
        support_options,
        texts,
        counts,
    )
    artists = []
    surface_color = None
    for positions, style in (
        (samples[binary], true_style),
        (samples[~binary], false_style),
        (support, support_style),
    ):
        artist = axes.plot(*positions.T, **style)[0]
        hiding = _recede_hidden_markers(axes, artist, positions, style)
        if hiding is not None:
            surface_color = hiding
        artists.append(artist)
    if surface_color is not None:
        # One fixed key, added last: a dimmed accepted marker and a dimmed rejected marker
        # side by side, so it never reads as a third class.
        axes.add_line(_DepthKey(artists[0], artists[1], surface_color))
    return artists[0], artists[1], artists[2]


def _receded(color: object, surface_color: np.ndarray) -> tuple[float, float, float, float] | str:
    """Return ``color`` blended 50 % toward a dark tone of the surface (40 % of its color).

    Parameters
    ----------
    color : object
        Matplotlib color, or ``"none"``.
    surface_color : ndarray of shape (3,)
        Flat RGB color of the surface, each channel in [0, 1].

    Returns
    -------
    tuple of float or str
        The blended RGBA color with the input opacity. An invisible color gives ``"none"``,
        because a line ``alpha`` would otherwise make a transparent black visible.
    """
    rgba = np.asarray(to_rgba(cast(Any, color)))
    if rgba[3] == 0.0:
        return "none"
    mixed = 0.5 * (0.4 * surface_color) + 0.5 * rgba[:3]
    return (float(mixed[0]), float(mixed[1]), float(mixed[2]), float(rgba[3]))


def _cross_outline(edge_width: float) -> list[withStroke]:
    """Return the thin white outline of a rejected cross with stroke width ``edge_width`` points.

    The outline adds 0.8 point on each side of the stroke. It cuts a hatch line or a boundary
    line around the cross, so a stroke parallel to the hatch stays visible.
    """
    return [withStroke(linewidth=float(edge_width) + 1.6, foreground="white")]


def _surface_halo(surface_color: np.ndarray) -> list[withStroke]:
    """Return a 1.6-point halo in a light tone of the surface (30 % of its color, 70 % white).

    ``surface_color`` is a flat RGB color, each channel in [0, 1].
    """
    return [withStroke(linewidth=1.6, foreground=tuple(0.3 * surface_color + 0.7))]


class _DepthKey(Line3D):  # type: ignore[misc]  # untyped base class
    """Empty line whose legend key shows the receding look of hidden markers.

    The line has no data, so it draws nothing in the axes. The legend handler
    :class:`_SideBySideMarkers`, registered for this class only, draws its key.

    Parameters
    ----------
    accepted, rejected : matplotlib.lines.Line2D
        Marker lines of the accepted and rejected designs; the key shows their markers,
        dimmed.
    surface_color : ndarray of shape (3,)
        Flat RGB color of the decision surface, each channel in [0, 1].
    """

    def __init__(self, accepted: Line2D, rejected: Line2D, surface_color: np.ndarray) -> None:
        """Create the key line and its two dimmed glyphs."""
        super().__init__([], [], [], linestyle="none", label="behind the decision boundary")
        halo = _surface_halo(surface_color)
        self.glyphs: list[dict[str, Any]] = [
            {
                "marker": line.get_marker(),
                "markersize": line.get_markersize(),
                "markeredgewidth": line.get_markeredgewidth(),
                "markerfacecolor": _receded(line.get_markerfacecolor(), surface_color),
                "markeredgecolor": _receded(line.get_markeredgecolor(), surface_color),
                "path_effects": halo,
            }
            for line in (accepted, rejected)
        ]


class _SideBySideMarkers(HandlerBase):
    """Legend handler that draws the markers of a :class:`_DepthKey` side by side."""

    def create_artists(
        self,
        legend: Legend,
        orig_handle: Artist,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
        trans: Transform,
    ) -> list[Artist]:
        """Return one marker line per glyph of the key, spread over the key width.

        The parameters are those of :meth:`matplotlib.legend_handler.HandlerBase.create_artists`.
        """
        glyphs = cast(_DepthKey, orig_handle).glyphs
        return [
            Line2D(
                [-xdescent + width * (index + 0.5) / len(glyphs)],
                [-ydescent + 0.5 * height],
                linestyle="none",
                transform=trans,
                **glyph,
            )
            for index, glyph in enumerate(glyphs)
        ]


# The handler serves only the key lines of this module, so other legends are unchanged.
Legend.update_default_handler_map({_DepthKey: _SideBySideMarkers()})


def _recede_hidden_markers(
    axes: Axes3D, artist: Line2D, positions: np.ndarray, style: dict[str, Any]
) -> np.ndarray | None:
    """Draw the markers behind a shaded decision surface as receding markers.

    A marker is behind a surface when a surface triangle covers its projected position nearer
    to the camera (:func:`~designoptpy.surrogate.boundary_plotting._hidden_behind`). Only
    surfaces of at least 20 % opacity hide markers. ``artist`` keeps every position, and its
    ``markevery`` draws only the markers in front. A second line without a legend entry draws
    the hidden markers in :func:`_receded` colors.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Axes that can hold surfaces of :func:`plot_classifier_decision_boundary_3d`.
    artist : matplotlib.lines.Line2D
        Marker line of one training group, with one marker per row of ``positions``.
    positions : ndarray of shape (n_markers, 3)
        Marker positions.
    style : dict
        Line properties of the group.

    Returns
    -------
    ndarray of shape (3,) or None
        Flat color of the hiding surface if at least one marker is hidden, else None.

    Notes
    -----
    A filled or line marker also gets a :func:`_surface_halo`. The dark core contrasts with the
    lit part of the surface and the light halo with its shaded part, so the marker stays
    visible everywhere and keeps its hue. An open ring (a support vector) gets no halo: it
    surrounds a class marker that has its own halo, and a second halo would give a hidden ring
    more contrast than a ring in front.
    """
    if positions.shape[0] == 0:
        return None
    surfaces = [
        item
        for item in axes.collections
        if isinstance(item, _ShadedSurface) and item.face_color[3] >= 0.2 and len(item.triangles)
    ]
    hidden = np.zeros(positions.shape[0], dtype=bool)
    for surface in surfaces:
        hidden |= _hidden_behind(axes, surface.triangles, positions)
    if not np.any(hidden):
        return None
    surface_color = np.asarray(surfaces[0].face_color[:3])
    # A core blended 50 % toward a dark tone of the surface, as in the progress view. A
    # filled or line marker also gets a thin halo in a light tone of the surface; an open
    # ring (a support vector) gets none, because it surrounds a class marker that has its
    # own halo, and a second halo would give it more contrast than a ring in front.
    ring = to_rgba(cast(Any, artist.get_markerfacecolor()))[3] == 0.0
    artist.set_markevery([int(index) for index in np.flatnonzero(~hidden)])
    axes.plot(
        *positions.T,
        **{
            **style,
            "color": _receded(artist.get_color(), surface_color),
            "markerfacecolor": _receded(artist.get_markerfacecolor(), surface_color),
            "markeredgecolor": _receded(artist.get_markeredgecolor(), surface_color),
            "path_effects": [] if ring else _surface_halo(surface_color),
            "markevery": [int(index) for index in np.flatnonzero(hidden)],
            "label": "_nolegend_",
        },
    )
    return surface_color


class _SliceClassifier:
    """Two-dimensional view of a three-dimensional classifier at a fixed third coordinate.

    Parameters
    ----------
    classifier : DecisionClassifier
        Classifier of three design coordinates.
    height : float
        Fixed value of the third coordinate.
    """

    def __init__(self, classifier: DecisionClassifier, height: float) -> None:
        """Store the classifier and the slice height."""
        self.classifier = classifier
        self.height = height

    def decision_function(self, design_samples: FloatArray) -> ArrayLike:
        """Return the classifier scores of the designs completed with the slice height.

        ``design_samples`` has shape (n_samples, 2). The scores are returned as the classifier
        gives them.
        """
        full = np.column_stack((design_samples, np.full(design_samples.shape[0], self.height)))
        return self.classifier.decision_function(full)


def plot_classifier_slices(
    classifier: DecisionClassifier,
    training_samples: ArrayLike,
    labels: ArrayLike,
    *,
    slices: int = 3,
    resolution: int = 101,
    level: float = 0.0,
    score_index: int = 0,
    support_vectors: ArrayLike | None = None,
    design_variable_names: Sequence[str] | None = None,
    max_columns: int = 3,
    title: str | None = None,
) -> Figure:
    """Plot a three-dimensional classifier as two-dimensional slices at fixed third coordinates.

    The training range of the third coordinate is split into equal slabs, and each slice lies
    at the center of its slab. Each panel shows the predicted sides and the boundary (with
    :func:`plot_classifier_decision_boundary_2d` and ``show_predicted_sides=True``), and the
    training designs and support vectors of its slab. A slice whose scores do not cross
    ``level`` is filled with its one predicted side.

    Parameters
    ----------
    classifier : DecisionClassifier
        Fitted classifier of three design coordinates.
    training_samples : array_like
        Finite matrix with at least one row and three nonconstant columns. Its extrema bound
        the plotted box.
    labels : array_like
        One class label per training row, as in :func:`plot_classifier_training_data_2d`. The
        accepted group is the default positive class of the whole data set. Every slice uses
        these groups and legend texts, so a slab without the positive class does not select
        another one.
    slices : int, default=3
        Number of slices, at least 1.
    resolution : int, default=101
        Grid coordinates per axis of each slice, at least 2. Each slice scores
        ``resolution**2`` designs in batches of 10000, so the default makes two calls per
        slice. A slice without a crossing makes one more one-row call to find its side.
    level : float, default=0.0
        Decision-score level of the boundary.
    score_index : int, default=0
        Zero-based score column of a matrix-valued decision function, at least 0.
    support_vectors : array_like or None, default=None
        Three-column support-vector matrix. None reads the classifier's ``support_vectors_``
        attribute; a missing attribute means no support vectors.
    design_variable_names : sequence of str or None, default=None
        Three display names. None gives ``$x_{1}$``, ``$x_{2}$``, ``$x_{3}$``.
    max_columns : int, default=3
        Largest number of panels per row, at least 1. The figure keeps its 8-inch width, so
        fewer columns give larger panels in a taller figure, for example 2 to inspect
        individual designs.
    title : str or None, default=None
        Figure title, drawn as the title of the legend. None gives
        ``"Classifier slices at fixed <third name>"``; an empty string draws no title.

    Returns
    -------
    matplotlib.figure.Figure
        New figure with one axes per slice, at most ``max_columns`` per row, and a legend
        above them, headed by the title (``figure.legends[0].get_title()``). Each panel title
        states its slab, and a footer states the approximation of the projection. The caller
        closes the figure.

    Raises
    ------
    ValueError
        If the training samples, labels, resolution, level, score index, support vectors, or
        names are invalid, or ``slices`` or ``max_columns`` is below 1.
    TypeError
        If ``slices`` or ``max_columns`` is not an integer, or the labels are not Boolean,
        numeric, or text.

    Notes
    -----
    The designs of a slab are projected onto its slice, but their labels hold at their own
    third coordinate. Their distance from the boundary in a slice is therefore approximate,
    and a label can differ from the predicted region around it.
    """
    from designoptpy.core.validation import validate_integer
    from designoptpy.surrogate.plotting import (
        _figure_legend,
        _fit_height_to_content,
        _keep_off_edges,
        _slice_figure_size,
    )

    count = validate_integer(slices, "slices", minimum=1)
    level_text = _number(float(level)).strip("$")
    column_limit = validate_integer(max_columns, "max_columns", minimum=1)
    # The groups and texts of the whole data set: a per-slab default could select another
    # class in a slab without the positive class, and per-slab texts would differ.
    samples, binary, (accepted_text, rejected_text) = _training_groups(
        training_samples, labels, 3, None
    )
    _grid_intervals(samples, 3, resolution)
    support = _support_vectors(classifier, support_vectors, 3)
    names = (
        tuple(f"$x_{{{index + 1}}}$" for index in range(3))
        if design_variable_names is None
        else tuple(design_variable_names)
    )
    if len(names) != 3:
        raise ValueError("design_variable_names must hold three names")
    lower, upper = np.min(samples, axis=0), np.max(samples, axis=0)
    edges = np.linspace(float(lower[2]), float(upper[2]), count + 1)
    # An inner edge within 0.1 % of the range from zero is zero, so a title reads 0.
    edges[1:-1][np.abs(edges[1:-1]) <= 1e-3 * float(edges[-1] - edges[0])] = 0.0
    heights = 0.5 * (edges[:-1] + edges[1:])
    # A height within 0.1 % of the range from zero is taken as zero, so the panel title
    # reads 0 instead of a tiny number; the slice moves by at most that 0.1 %.
    heights[np.abs(heights) <= 1e-3 * float(edges[-1] - edges[0])] = 0.0
    columns = min(count, column_limit)
    rows = -(-count // columns)
    # An 8-inch width gives three slices about 2.4 inches each, so the panels, not the
    # legend, take most of the figure.
    panel = (8.0 - 0.9) / columns
    with plt.rc_context(cast(Any, figure_style())):
        figure = plt.figure(
            figsize=_slice_figure_size(rows, panel, 4, 0, footer_lines=1, width=8.0)
        )
        try:
            grid = figure.add_gridspec(rows, columns)
            axes_list: list[Axes] = []
            true_style, false_style, support_style = _training_styles(
                samples.shape[0], None, None, None, None
            )
            sizes = ("markersize", "alpha", "markeredgewidth")
            marks_true = {key: true_style[key] for key in sizes if key in true_style}
            # Rejected crosses at full strength: on the pink hatch, a translucent cross has
            # the lowest contrast of the set. They have the white outline of the 2-D view.
            marks_false = {
                **{key: false_style[key] for key in sizes if key in false_style},
                "alpha": 1.0,
                "path_effects": _cross_outline(float(false_style["markeredgewidth"])),
            }
            marks_support = {key: support_style[key] for key in sizes if key in support_style}
            for index, height in enumerate(heights):
                row, column = divmod(index, columns)
                axis = figure.add_subplot(
                    grid[row, column],
                    sharex=axes_list[0] if axes_list else None,
                    sharey=axes_list[0] if axes_list else None,
                )
                axes_list.append(axis)
                view = _SliceClassifier(classifier, float(height))
                drawn = plot_classifier_decision_boundary_2d(
                    axis,
                    view,
                    samples[:, :2],
                    resolution=resolution,
                    level=level,
                    score_index=score_index,
                    show_predicted_sides=True,
                )
                if not drawn:
                    # No crossing: the whole slice lies on one predicted side. Outside the
                    # training box, the slice is grey as in the other slices.
                    axis.add_patch(
                        Rectangle(
                            (0.0, 0.0),
                            1.0,
                            1.0,
                            transform=axis.transAxes,
                            facecolor=_UNPREDICTED_COLOR,
                            edgecolor=_UNPREDICTED_EDGE,
                            # The edge lies under the axes frame; it shows only in the key.
                            linewidth=0.8,
                            zorder=-2,
                            # The regions carry their legend labels, so a figure whose
                            # slices all lie on one side still lists them.
                            label="outside the prediction range (training extrema)",
                        )
                    )
                    axis.add_patch(
                        Rectangle(
                            (float(lower[0]), float(lower[1])),
                            float(upper[0] - lower[0]),
                            float(upper[1] - lower[1]),
                            facecolor="white",
                            edgecolor=_UNPREDICTED_EDGE,
                            linewidth=0.8,
                            zorder=-1,
                        )
                    )
                    accepted = (
                        float(
                            _signed_score(
                                view, np.array([0.5 * (lower[:2] + upper[:2])]), score_index
                            )[0]
                        )
                        > level
                    )
                    axis.add_patch(
                        Rectangle(
                            (float(lower[0]), float(lower[1])),
                            float(upper[0] - lower[0]),
                            float(upper[1] - lower[1]),
                            facecolor=(
                                *to_rgba(GOOD_COLOR if accepted else BAD_COLOR)[:3],
                                _SIDE_OPACITY,
                            ),
                            edgecolor=_SIDE_HATCH_COLOR if not accepted else "none",
                            hatch=None if accepted else "//",
                            linewidth=0.0,
                            zorder=0,
                            label=(
                                f"predicted accepted (score above ${level_text}$)"
                                if accepted
                                else f"predicted rejected (score below ${level_text}$)"
                            ),
                        )
                    )
                    for set_limits, position in ((axis.set_xlim, 0), (axis.set_ylim, 1)):
                        margin = _VIEW_MARGIN * float(upper[position] - lower[position])
                        set_limits(float(lower[position]) - margin, float(upper[position]) + margin)
                # The last slab includes the upper end of the range.
                upper_edge = edges[index + 1] if index < count - 1 else np.inf
                in_slab = (samples[:, 2] >= edges[index]) & (samples[:, 2] < upper_edge)
                support_in_slab = (support[:, 2] >= edges[index]) & (support[:, 2] < upper_edge)
                # The marker sizes and the legend texts follow the whole data set, not the
                # slab, so every slice and every slice count draws the same marks. The
                # slab passes its accepted-group mask as Boolean labels.
                plot_classifier_training_data_2d(
                    axis,
                    view,
                    samples[in_slab, :2],
                    binary[in_slab],
                    support_vectors=support[support_in_slab, :2],
                    true_options={**marks_true, "label": accepted_text},
                    false_options={**marks_false, "label": rejected_text},
                    support_options={**marks_support, "label": "support vector"},
                )
                axis.set_aspect("equal", adjustable="box")
                for spine in axis.spines.values():
                    spine.set_visible(True)
                axis.grid(False)
                for coordinate_axis in (axis.xaxis, axis.yaxis):
                    coordinate_axis.set_major_locator(
                        MaxNLocator(nbins=3, steps=[1.0, 2.0, 5.0, 10.0])
                    )
                # The second title line states the slab whose designs the panel shows. A
                # slice without a decision boundary says so in a short third line, so the
                # note covers no design and the title keeps the width of the others.
                axis.set_title(
                    f"{names[2]} = {_two_decimals(float(height))} "
                    f"({int(np.count_nonzero(in_slab))} designs)\n"
                    f"slab {_two_decimals(float(edges[index]))} to "
                    f"{_two_decimals(float(edges[index + 1]))}"
                    + ("" if drawn else "\nno decision boundary here"),
                    fontsize=text_size("panel_title"),
                )
                if row == rows - 1 or index + columns >= count:
                    axis.set_xlabel(names[0])
                else:
                    axis.tick_params(labelbottom=False)
                if column == 0:
                    axis.set_ylabel(names[1])
                else:
                    axis.tick_params(labelleft=False)
            figure.supxlabel(
                f"regions use the stated {names[2]}; points show all designs of the stated "
                f"slab, labeled at their own {names[2]}",
                fontsize=text_size("note"),
                color=NEUTRAL_COLOR,
                linespacing=NOTE_LINE_SPACING,
            )
            engine = figure.get_layout_engine()
            if isinstance(engine, ConstrainedLayoutEngine):
                engine.set(wspace=0.08)
            # Lines and regions in the left legend column, design marks in the right.
            # Every label once, from the first panel that has it: a panel without a
            # boundary has no boundary key, but another panel has.
            seen: dict[str, Artist] = {}
            for axis in axes_list:
                for handle, label in zip(*axis.get_legend_handles_labels(), strict=True):
                    seen.setdefault(label, handle)
            handles, legend_labels = list(seen.values()), list(seen)
            marks = ("accepted (", "rejected (", "support vector")
            left = [
                h for h, t in zip(handles, legend_labels, strict=True) if not t.startswith(marks)
            ]
            right = [h for h, t in zip(handles, legend_labels, strict=True) if t.startswith(marks)]
            _figure_legend(
                figure,
                left,
                right,
                title=f"Classifier slices at fixed {names[2]}" if title is None else title,
            )
            _keep_off_edges(figure)
            # Square panels fill the width; the figure takes the lowest shape that holds
            # them, with the legend directly above and the footer directly below.
            _fit_height_to_content(figure)
            _fit_hatch_spacing(figure)
            return figure
        except BaseException:
            plt.close(figure)
            raise


def _two_decimals(value: float) -> str:
    """Return ``value`` with two decimals as mathematical text, with ``0.00`` for ``-0.00``."""
    text = f"{value:.2f}"
    return "$0.00$" if text == "-0.00" else f"${text}$"


def _grid_intervals(
    training_samples: ArrayLike,
    dimension: int,
    resolution: int,
) -> tuple[FloatArray, tuple[FloatArray, ...]]:
    """Validate the training designs and the resolution, and return the grid coordinates.

    Parameters
    ----------
    training_samples : array_like
        Finite training matrix with at least one row.
    dimension : int
        Required number of columns, 2 or 3.
    resolution : int
        Grid coordinates per axis, at least 2.

    Returns
    -------
    samples : ndarray of shape (n_samples, dimension)
        Validated designs.
    intervals : tuple of ndarray
        Evenly spaced coordinates from the minimum to the maximum of each column.

    Raises
    ------
    ValueError
        If the samples have another shape or a constant column, or ``resolution`` is invalid.
    """
    samples = as_samples(training_samples, name="training_samples")
    if samples.shape[0] == 0 or samples.shape[1] != dimension:
        raise ValueError(f"training_samples must be a nonempty matrix with {dimension} columns")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution < 2:
        raise ValueError("resolution must be an integer of at least two")
    lower = np.min(samples, axis=0)
    upper = np.max(samples, axis=0)
    if np.any(lower == upper):
        raise ValueError("each plotted training dimension must have a nonzero range")
    intervals = tuple(
        np.linspace(lower[index], upper[index], resolution) for index in range(dimension)
    )
    return samples, intervals


def _signed_score(
    classifier: DecisionClassifier,
    samples: FloatArray,
    score_index: int,
) -> FloatArray:
    """Return one finite signed score per design from the selected score column.

    Parameters
    ----------
    classifier : DecisionClassifier
        Fitted classifier.
    samples : ndarray of shape (n_samples, n_dimensions)
        Query designs.
    score_index : int
        Score column, at least 0. It must be 0 for a score vector.

    Returns
    -------
    ndarray of float64, shape (n_samples,)

    Raises
    ------
    ValueError
        If ``score_index`` is invalid, the scores do not have one value or one row per design,
        or a score is not finite.
    """
    if not isinstance(score_index, int) or isinstance(score_index, bool) or score_index < 0:
        raise ValueError("score_index must be a nonnegative integer")
    value = _real_numeric_array(classifier.decision_function(samples), "classifier scores")
    if value.ndim == 1:
        if score_index != 0:
            raise ValueError("score_index must be zero for one-dimensional classifier scores")
        score = value
    elif value.ndim == 2 and value.shape[0] == samples.shape[0]:
        if score_index >= value.shape[1]:
            raise ValueError("score_index is outside the classifier score columns")
        score = value[:, score_index]
    else:
        raise ValueError("decision_function must return one row per design sample")
    if score.shape[0] != samples.shape[0] or not np.all(np.isfinite(score)):
        raise ValueError("classifier scores must contain one finite value per sample")
    return np.asarray(score, dtype=np.float64)
