# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot classifier boundaries and labeled training data without requiring a training implementation.

Query the public decision-score interface on two-dimensional or three-dimensional grids.
Extract contours or surfaces where scores equal the selected boundary level.

A decision score indicates the predicted boundary side. Its magnitude need not be a
distance in coordinate units.
The plotting interface needs scores without requiring any particular training
implementation.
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
from designoptpy.core.plotting.level_sets import crosses_level, marching_tetrahedra
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, NEUTRAL_COLOR, figure_style
from designoptpy.surrogate.boundary_plotting import (
    _CONTOUR_STYLE,
    _SURFACE_STYLE,
    _UNPREDICTED_COLOR,
    _UNPREDICTED_EDGE,
    _camera_toward,
    _contour_legend_line,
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
_VIEW_MARGIN = 0.03
# Opacity of the optional predicted-side fills, and the color of the rejected-side hatch
# (the red of rejected designs at 45 % opacity).
_SIDE_OPACITY = 0.12
_SIDE_HATCH_COLOR = (*to_rgba(BAD_COLOR)[:3], 0.35)
_DENSE_HATCH_COLOR = (*to_rgba(BAD_COLOR)[:3], 0.22)


class DecisionClassifier(Protocol):
    """Minimal protocol implemented by classifiers with signed scores.

    A Python Protocol specifies the required method without requiring inheritance from
    this class. Matching that method by its interface is structural typing.
    """

    def decision_function(self, design_samples: FloatArray) -> ArrayLike:
        """Return one signed score, or a score matrix, per design sample.

        Parameters
        ----------
        design_samples : numpy.ndarray
            Finite sample-major query matrix.

        Returns
        -------
        array_like
            Finite vector with one score per row or a sample-major matrix of
            score columns.

        Notes
        -----
        Each score column is one output column. Sample-major means one row per design.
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
    """Plot a classifier's zero-score contours over its 2-D training domain.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional axes modified by the contour and training-domain limits.
    classifier : DecisionClassifier
        Fitted classifier providing finite signed decision scores.
    training_samples : array_like
        Nonempty finite matrix with two nonconstant columns; its extrema define
        the rectangular query grid.
    resolution : int, default=201
        Number of grid coordinates per dimension; must be at least two. The
        classifier scores ``resolution**2`` designs.
    level : float, default=0.0
        Finite decision-score level to contour.
    score_index : int, default=0
        Nonnegative score column selected from a matrix-valued decision function.
    prediction_batch_size : int or None, default=10000
        Largest number of grid designs per ``decision_function`` call, a positive integer.
        The grid is scored in consecutive batches of at most this many rows, in grid
        order, and each batch is checked before the next call. None scores the whole grid
        in one call. The option bounds the working memory of each call, not the grid
        arrays. The scores agree with one call up to floating-point rounding, because a
        classifier can group the arithmetic of different row counts differently. The
        default grid (201**2 = 40,401 designs) makes 5 calls.
    show_predicted_sides : bool, default=False
        True shades the two predicted sides of the boundary: a light green fill where
        the score exceeds ``level`` (predicted accepted) and a light red fill with a red
        hatch where it lies below (predicted rejected). Two legend entries name them.
    **artist_options : object
        Keyword properties forwarded to :meth:`Axes.contour`. They replace the default
        blue line of 1.8 points; a caller ``colors`` or ``cmap`` replaces the default
        color. ``label`` replaces the default legend label
        ``"decision boundary (score <level>; accepted above <level>)"``, which is
        ``"decision boundary (score <level>)"`` with ``show_predicted_sides``, because
        the keys of the sides then state the score rule.

    Returns
    -------
    tuple of matplotlib.artist.Artist
        The contour set, or an empty tuple when the sampled scores do not cross
        ``level``. With ``show_predicted_sides``, the tuple continues with the accepted
        fill, the rejected fill, and the rejected hatch (filled contour sets), and the
        legend keys of the two sides and of the grey region outside the training box.

    Raises
    ------
    ValueError
        If training_samples, resolution, level, score_index, or classifier scores are
        invalid, or if ``prediction_batch_size`` is below one.
    TypeError
        If ``prediction_batch_size`` is not None and not an integer.

    Notes
    -----
    The function queries signed scores on a uniform rectangular grid. It draws a contour
    only when the sampled score range reaches the selected level.

    A contour joins points at the selected decision-score level. The first score-column
    index is zero.
    A Matplotlib artist is a plot object, such as a line or contour, whose properties
    control its appearance.
    The caller owns the supplied axes and remains responsible for closing its figure.

    When the level is crossed, the axes limits become the training range widened by 3 %
    on each side, so that markers of extreme training points stay whole. The scores
    cover only the training range, so the contour ends at its edges; a thin grey
    outline with the legend entry "prediction range (training extrema)" marks them, or,
    with ``show_predicted_sides``, the grey "not predicted" region. The boundary is a
    prediction, so it is blue, the color of computed results: green and red mark only
    accepted and rejected designs. The function changes no font or axis label. A
    Matplotlib legend cannot show a contour set, so the function adds an empty line with
    the label and the look of the contour to the axes (a proxy artist), which
    ``axes.legend()`` finds; it draws nothing and does not change the limits.

    A positive score predicts the true label (an accepted design), as in scikit-learn
    and in :mod:`designoptpy.surrogate.classification`. The predicted sides use the
    accepted and rejected colors at a low opacity, so the training markers on top stay
    readable; the hatch keeps the rejected side recognizable in grayscale. A Matplotlib
    legend cannot show a filled contour set, so each side gets a legend key: an empty
    rectangle with the label and the look of the fill, added to the axes. It draws
    nothing and does not change the axes limits. Outside the training box, where no
    score is computed, the axes are grey ("not predicted (outside training)"), as in the
    progress maps of :mod:`designoptpy.surrogate.plotting`. Above 40 training designs,
    the hatch is fainter, so the red crosses on it stay readable.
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
    contour_options = _with_defaults(_CONTOUR_STYLE, artist_options)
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
    with rc_context({"hatch.color": hatch_color, "hatch.linewidth": 0.8}):
        hatch_layer = plot_axes.contourf(
            first,
            second,
            scores,
            levels=[level - reach, level],
            colors="none",
            hatches=["//"],
            zorder=0,
        )
    keys: list[Artist] = []
    for label, color, hatch in (
        (f"predicted accepted (score above ${number}$)", GOOD_COLOR, None),
        (f"predicted rejected (score below ${number}$)", BAD_COLOR, "//"),
    ):
        # An empty rectangle at an undefined position draws nothing and leaves the
        # limits alone; it only carries the legend entry of the filled side.
        key = Rectangle(
            (np.nan, np.nan),
            0.0,
            0.0,
            facecolor=(*to_rgba(color)[:3], _SIDE_OPACITY),
            edgecolor=hatch_color if hatch else "none",
            hatch=hatch,
            linewidth=0.0,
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
        label="not predicted (outside training)",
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
    """Plot a classifier's implicit decision surface over a 3-D domain.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional axes receiving the generated surface collection and
        training-domain limits.
    classifier : DecisionClassifier
        Fitted classifier providing finite signed decision scores.
    training_samples : array_like
        Nonempty finite matrix with three nonconstant columns; its extrema
        define the cuboid query grid.
    resolution : int, default=41
        Number of grid coordinates per dimension; must be at least two. The
        classifier scores ``resolution**3`` designs, so the work grows with the cube
        of the resolution. The default 41 gives 40 cells per axis and 68,921 scored
        designs. A smaller value is cheaper and places the surface less accurately.
    level : float, default=0.0
        Finite decision-score level extracted from the grid.
    score_index : int, default=0
        Nonnegative score column selected from a matrix-valued decision function.
    prediction_batch_size : int or None, default=10000
        Largest number of grid designs per ``decision_function`` call, a positive integer.
        The grid is scored in consecutive batches of at most this many rows, in grid
        order, and each batch is checked before the next call. None scores the whole grid
        in one call. The option bounds the working memory of each call, not the grid
        arrays. The scores agree with one call up to floating-point rounding, because a
        classifier can group the arithmetic of different row counts differently. The
        default grid (41**3 = 68,921 designs) makes 7 calls.
    **artist_options : object
        Keyword properties used to construct the surface collection. They replace the
        default blue face, 35 % opaque, shaded by a light from the upper left, without
        edges, and the default legend label
        ``"decision boundary (score <level>; accepted above <level>)"`` (a
        positive score predicts an accepted design). A caller face color is drawn as
        given, without the default shading. The legend key keeps one color, the lit
        mid-tone (the face color at 75 % brightness, at least 62 % opaque), so it does
        not change with the shading or the camera.

    Returns
    -------
    mpl_toolkits.mplot3d.art3d.Poly3DCollection
        Collection added to ``axes``. It contains no polygons if the sampled
        score field does not cross ``level``.

    Raises
    ------
    ValueError
        If training_samples, resolution, level, score_index, or classifier scores are
        invalid, or if ``prediction_batch_size`` is below one.
    TypeError
        If ``prediction_batch_size`` is not None and not an integer.

    Notes
    -----
    Query signed scores on a cuboid grid. Subdivide cells into tetrahedra and
    interpolate edges that cross the selected score level. A compact
    marching-tetrahedra implementation keeps this visualization within NumPy and
    Matplotlib; scikit-image is not required.

    The first score-column index is zero. An implicit surface is specified by a score
    equation rather than explicit coordinates.
    Marching tetrahedra splits each grid cell into four-corner solids and interpolates
    edges crossing the selected level.
    A surface collection is the Matplotlib object containing the resulting polygon
    faces.
    The caller owns the supplied axes and remains responsible for closing its figure.
    The function sets the axes limits to the training range, the camera angles
    (elevation 24 degrees, azimuth -55 degrees), and at most four round ticks per axis,
    so that the tick labels of neighbouring axes do not collide. It keeps the vertical
    axis and the roll of the caller's camera. The shaded side of the surface faces the
    camera. It changes no font or axis label.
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
    # At most four round ticks per axis keep the tick labels of neighbouring axes apart.
    for coordinate_axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        coordinate_axis.set_major_locator(MaxNLocator(nbins=3, steps=[1.0, 2.0, 2.5, 5.0, 10.0]))
    return collection


def _label_text(value: bool | int | float | str) -> str:
    """Return the legend text of one class label.

    Parameters
    ----------
    value : bool, int, float, or str
        Class label as a Python value (a NumPy scalar converted with ``.item()``).

    Returns
    -------
    str
        ``"true"`` or ``"false"`` for a Boolean; the integer digits for an integer, or for
        an integral float of magnitude below 1e15 (``-1``, ``2``); the shortest text that
        reads back to the same float for any other float (``repr``, such as ``0.5``); the
        text itself for a string.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)
    return value


def _python_value(value: object) -> object:
    """Return a NumPy scalar as the equal Python value; other values unchanged.

    Parameters
    ----------
    value : object
        Any value, for example ``numpy.int64(1)``, ``numpy.True_``, or ``"good"``.

    Returns
    -------
    object
        ``value.item()`` for a NumPy scalar, else ``value``.
    """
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
        Finite training designs, one row per sample (sample-major).
    labels : array_like
        One class label per training row: Boolean, numeric (integer, unsigned, or float),
        or text (a ``str`` array, or an object array whose elements are all ``str``).
    dimension : int
        Required number of design columns.
    positive_class : bool, int, float, str, or None
        Label of the accepted group, of the kind of ``labels``; a NumPy scalar is
        converted with ``.item()``. None selects True for Boolean labels, the largest
        label for numeric labels, and the last distinct label in code-point order for
        text labels.

    Returns
    -------
    samples : ndarray of shape (n_samples, dimension)
        Validated designs.
    accepted : ndarray of bool, shape (n_samples,)
        True for a row whose label equals the positive class (``==``).
    texts : tuple of two str
        Legend texts of the accepted and the rejected group: ``"accepted (label: <p>)"``,
        and ``"rejected (label: <o>)"`` with exactly one other label (Boolean labels
        always name the complementary value), ``"rejected (other labels)"`` with two or
        more, or ``"rejected (no other label)"`` with none. Numeric or text labels without
        rows select no class and give ``"accepted (no label)"`` and
        ``"rejected (no other label)"``.

    Raises
    ------
    ValueError
        If the designs are invalid or have another width, if the label count differs
        from the row count, if a numeric label is NaN, or if a numeric or text
        ``positive_class`` equals no label.
    TypeError
        If the labels are not Boolean, numeric, or text, or if ``positive_class`` has
        another kind than the labels (a ``bool`` is not numeric).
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
    """Extract optional support vectors and validate their design dimension.

    Parameters
    ----------
    classifier : object
        Fitted classifier. Its ``support_vectors_`` attribute is read when
        ``support_vectors`` is None; a missing attribute means no support vectors.
    support_vectors : array_like or None
        Explicit support vectors. They take precedence over the classifier attribute.
    dimension : int
        Required number of design columns.

    Returns
    -------
    ndarray of shape (n_support, dimension)
        Finite support vectors. An empty input gives a ``(0, dimension)`` matrix.

    Raises
    ------
    ValueError
        If the values are not real, cannot form rows of ``dimension`` columns, or are
        not finite.

    Notes
    -----
    Support vectors are selected training points that define a fitted support-vector
    machine boundary.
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
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return the line properties of the true, false, and support-vector groups.

    Parameters
    ----------
    count : int
        Number of training samples; more than 40 samples get smaller markers.
    overall_options : mapping or None
        Caller properties of all groups. They replace every default except the colors,
        the support-vector marker, and its open face.
    true_options, false_options, support_options : mapping or None
        Caller properties of one group. They replace every default of that group.
    texts : tuple of two str, default=("accepted (label: true)", "rejected (label: false)")
        Default legend labels of the accepted (true) and the rejected (false) group, as
        :func:`_training_groups` returns them.

    Returns
    -------
    true_style, false_style, support_style : dict
        Keyword properties for :meth:`Axes.plot`.

    Notes
    -----
    The accepted group (true) is green filled circles and the rejected group (false) is
    red crosses, so the two groups differ by color and by marker shape, also in
    grayscale. Support vectors are larger dark grey rings around their training points.
    Each group has a legend label, so ``axes.legend()`` names the groups.
    Above 40 samples, smaller and slightly transparent markers keep dense regions readable.
    """
    dense = count > 40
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
        "label": texts[0],
        **base,
        **overall,
        "color": GOOD_COLOR,
        **({} if true_options is None else true_options),
    }
    false_style = {
        "marker": "x",
        "label": texts[1],
        "markeredgewidth": 1.2 if dense else 1.5,
        **base,
        **overall,
        "color": BAD_COLOR,
        **({} if false_options is None else false_options),
    }
    support_style = {
        **base,
        "label": "support vector",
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
    """Plot classifier training labels as two groups and highlighted support vectors in 2-D.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional axes modified in place.
    classifier : object
        Fitted classifier. Its ``support_vectors_`` attribute is used when
        ``support_vectors`` is omitted.
    training_samples : array_like
        Finite sample-major (one row per sample) matrix with two columns.
    labels : array_like
        One class label per training row: Boolean, numeric (integer, unsigned, or
        float, without NaN), or text (``str``). The rows whose label equals
        ``positive_class`` form the accepted group; all other rows form the rejected
        group.
    positive_class : bool, int, float, str, or None, default=None
        Class drawn as the accepted group, of the kind of ``labels`` (a NumPy scalar is
        converted with ``.item()``). None selects True for Boolean labels, the largest
        label for numeric labels, and the last distinct label in code-point order for
        text labels. True or False is valid also when absent from Boolean labels; a
        numeric or text class must equal one of the labels.
    support_vectors : array_like, optional
        Explicit finite two-column support-vector matrix. An absent classifier
        attribute is treated as an empty matrix.
    overall_options : mapping, optional
        Base :meth:`Axes.plot` properties shared by all three groups.
    true_options, false_options, support_options : mapping, optional
        Group-specific properties overriding the base style. By default, the accepted
        group is green circles, the rejected group red crosses, and support vectors are
        dark grey rings; each group carries a legend label (see the notes). A ``label``
        here replaces the default text.

    Returns
    -------
    true_artist, false_artist, support_artist : matplotlib.artist.Artist
        Line artists for the accepted group, the rejected group, and the support
        vectors, respectively. Empty groups still produce an artist.

    Raises
    ------
    ValueError
        If ``training_samples`` is not a finite real matrix with two columns. If the
        label count differs from the row count. If a numeric label is NaN
        (``"labels must not contain NaN"``) or a numeric or text ``positive_class``
        equals no label (``"positive_class must equal one of the training labels"``). If
        the support vectors are not real, are not finite, or cannot form rows of two
        columns.
    TypeError
        If the labels are not Boolean, numeric, or text, or if ``positive_class`` has
        another kind than the labels (``"positive_class must have the type of the
        labels"``; a ``bool`` is not numeric).

    Notes
    -----
    The legend labels name the classes: ``"accepted (label: <p>)"`` for the positive
    class ``p``, and for the rejected group ``"rejected (label: <o>)"`` when exactly one
    other label ``o`` exists (Boolean labels always name the complementary value),
    ``"rejected (other labels)"`` for two or more, and ``"rejected (no other label)"``
    for none. A label reads ``true`` or ``false``, an integer or an integral float as an
    integer (``-1``), another float as its shortest exact text (``0.5``), and text as
    itself. Numeric or text labels without rows select no class: ``"accepted (no
    label)"`` and ``"rejected (no other label)"``.

    A positive decision score of :func:`plot_classifier_decision_boundary_2d` predicts
    the accepted group, as in scikit-learn, where the positive class is the larger of
    the two sorted classes; the default positive class follows the same rule. The
    display does not evaluate the accuracy of the classifier.
    Support vectors are selected observations that define the fitted support-vector
    machine boundary.
    An artist is a Matplotlib plot object. Each option mapping stores property names and
    values.
    """

    samples, binary, texts = _training_groups(training_samples, labels, 2, positive_class)
    support = _support_vectors(classifier, support_vectors, 2)
    true_style, false_style, support_style = _training_styles(
        samples.shape[0], overall_options, true_options, false_options, support_options, texts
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
    """Plot classifier training labels as two groups and highlighted support vectors in 3-D.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional axes modified in place.
    classifier : object
        Fitted classifier. Its ``support_vectors_`` attribute is used when
        ``support_vectors`` is omitted.
    training_samples : array_like
        Finite sample-major (one row per sample) matrix with three columns.
    labels : array_like
        One class label per training row: Boolean, numeric (integer, unsigned, or
        float, without NaN), or text (``str``). The rows whose label equals
        ``positive_class`` form the accepted group; all other rows form the rejected
        group.
    positive_class : bool, int, float, str, or None, default=None
        Class drawn as the accepted group, with the rules of
        :func:`plot_classifier_training_data_2d`: None selects True, the largest
        numeric label, or the last distinct text label in code-point order.
    support_vectors : array_like, optional
        Explicit finite three-column support-vector matrix. An absent classifier
        attribute is treated as an empty matrix.
    overall_options : mapping, optional
        Base three-dimensional plot properties shared by all groups.
    true_options, false_options, support_options : mapping, optional
        Group-specific properties overriding the base style. By default, the accepted
        group is green circles, the rejected group red crosses, and support vectors are
        dark grey rings; each group carries a legend label, named as in
        :func:`plot_classifier_training_data_2d`. A ``label`` here replaces the default
        text.

    Returns
    -------
    true_artist, false_artist, support_artist : matplotlib.artist.Artist
        Line artists for the accepted group, the rejected group, and the support
        vectors, respectively. Empty groups still produce an artist.

    Raises
    ------
    ValueError
        If ``training_samples`` is not a finite real matrix with three columns. If the
        label count differs from the row count. If a numeric label is NaN or a numeric
        or text ``positive_class`` equals no label. If the support vectors are not real,
        are not finite, or cannot form rows of three columns.
    TypeError
        If the labels are not Boolean, numeric, or text, or if ``positive_class`` has
        another kind than the labels.

    Notes
    -----
    A positive decision score of :func:`plot_classifier_decision_boundary_3d` predicts
    the accepted group. The display does not evaluate the accuracy of the classifier.
    Support vectors are selected observations that define the fitted support-vector
    machine boundary.
    An artist is a Matplotlib plot object. Each option mapping stores property names and
    values.
    Markers behind a shaded decision surface that :func:`plot_classifier_decision_boundary_3d`
    drew before on the same axes recede (see :func:`_recede_hidden_markers`). Then the axes
    also get an empty line with the legend label ``"behind the decision surface"``; its
    legend key shows a dimmed accepted and a dimmed rejected marker side by side.
    """

    samples, binary, texts = _training_groups(training_samples, labels, 3, positive_class)
    support = _support_vectors(classifier, support_vectors, 3)
    true_style, false_style, support_style = _training_styles(
        samples.shape[0], overall_options, true_options, false_options, support_options, texts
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
    """Return a color blended 50 % toward a dark tone of a surface.

    Parameters
    ----------
    color : object
        Matplotlib color, or ``"none"``.
    surface_color : ndarray of shape (3,)
        Flat RGB color of the surface, each channel in [0, 1]; its dark tone is 40 % of it.

    Returns
    -------
    tuple of float or str
        The blended RGBA color with the input opacity; an invisible color gives
        ``"none"``, because a line ``alpha`` would otherwise make a transparent black
        visible.
    """
    rgba = np.asarray(to_rgba(cast(Any, color)))
    if rgba[3] == 0.0:
        return "none"
    mixed = 0.5 * (0.4 * surface_color) + 0.5 * rgba[:3]
    return (float(mixed[0]), float(mixed[1]), float(mixed[2]), float(rgba[3]))


def _surface_halo(surface_color: np.ndarray) -> list[withStroke]:
    """Return the thin light halo of a receding marker.

    Parameters
    ----------
    surface_color : ndarray of shape (3,)
        Flat RGB color of the surface, each channel in [0, 1].

    Returns
    -------
    list of matplotlib.patheffects.withStroke
        One 1.6-point stroke in a light tone of the surface (30 % of its color, 70 %
        white), drawn under the marker.
    """
    return [withStroke(linewidth=1.6, foreground=tuple(0.3 * surface_color + 0.7))]


class _DepthKey(Line3D):  # type: ignore[misc]  # untyped base class
    """Empty line whose legend key shows the receding look of hidden markers.

    Parameters
    ----------
    accepted, rejected : matplotlib.lines.Line2D
        Marker lines of the accepted and rejected designs; the key copies their markers.
    surface_color : ndarray of shape (3,)
        Flat RGB color of the decision surface, each channel in [0, 1].

    Notes
    -----
    The line has no data, so it draws nothing in the axes. The legend handler
    :class:`_SideBySideMarkers`, registered for this class only, draws its key.
    """

    def __init__(self, accepted: Line2D, rejected: Line2D, surface_color: np.ndarray) -> None:
        """Create the key line.

        Parameters
        ----------
        accepted, rejected : matplotlib.lines.Line2D
            Marker lines whose markers the key shows, dimmed.
        surface_color : ndarray of shape (3,)
            Flat RGB color of the surface.

        Returns
        -------
        None
            No return value.
        """
        super().__init__([], [], [], linestyle="none", label="behind the decision surface")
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
        """Return one marker per glyph of the key, spread over the key width.

        Parameters
        ----------
        legend : matplotlib.legend.Legend
            Legend that draws the key.
        orig_handle : Artist
            The key line (a :class:`_DepthKey`).
        xdescent, ydescent, width, height : float
            Key box in display units, as Matplotlib passes it.
        fontsize : float
            Legend font size in points (unused by this key).
        trans : matplotlib.transforms.Transform
            Transform of the key box.

        Returns
        -------
        list of Artist
            One marker line per glyph.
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

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Axes that may hold surfaces of :func:`plot_classifier_decision_boundary_3d`.
    artist : matplotlib.lines.Line2D
        Marker line of one training group, with one marker per row of ``positions``.
    positions : ndarray of shape (n_markers, 3)
        Marker positions.
    style : dict
        Line properties of the group.

    Returns
    -------
    ndarray of shape (3,) or None
        Flat color of the hiding surface when at least one marker is hidden; otherwise
        None.

    Notes
    -----
    The test uses the camera and the limits of the axes at the time of the call, so the
    decision surface and the camera come first. A marker is behind a surface when a
    surface triangle covers its projected position nearer to the camera (see
    :func:`~designoptpy.surrogate.boundary_plotting._hidden_behind`). Only surfaces of at
    least 20 % opacity hide markers. The artist keeps every position; its ``markevery``
    draws only the markers in front. A second line without legend entry draws the hidden
    markers with their colors blended 50 % toward a dark tone of the surface (40 % of
    its color). A filled or line marker also gets a thin halo in a light tone of the
    surface (30 % of its color, 70 % white): the dark core contrasts with the lit part of
    the surface and the light halo with its shaded part, so the marker stays visible
    everywhere and keeps its hue. An open ring (a support vector) gets no halo, so one
    design carries one halo and a hidden ring never has more contrast than a ring in
    front.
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
        """Store the classifier and the slice height.

        Parameters
        ----------
        classifier : DecisionClassifier
            Classifier of three design coordinates.
        height : float
            Fixed value of the third coordinate.

        Returns
        -------
        None
            No return value.
        """
        self.classifier = classifier
        self.height = height

    def decision_function(self, design_samples: FloatArray) -> ArrayLike:
        """Return the scores of the designs completed with the slice height.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, 2)
            First two coordinates of the queried designs.

        Returns
        -------
        array_like
            Scores of the three-coordinate designs, as the classifier returns them.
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
) -> Figure:
    """Plot a three-dimensional classifier as two-dimensional slices at fixed third coordinate.

    Parameters
    ----------
    classifier : DecisionClassifier
        Fitted classifier of three design coordinates with signed decision scores.
    training_samples : array_like
        Nonempty finite matrix with three nonconstant columns; its extrema define the
        plotted box.
    labels : array_like
        One class label per training row: Boolean, numeric, or text, as in
        :func:`plot_classifier_training_data_2d`. The accepted group is the default
        positive class of the whole data set (True, the largest numeric label, or the
        last distinct text label in code-point order); every slice uses these groups
        and the legend texts of the whole data set, so a slab without the positive class
        does not select another one.
    slices : int, default=3
        Number of slices, at least one. The slices lie at the centers of equal slabs of
        the training range of the third coordinate.
    resolution : int, default=101
        Grid coordinates per axis of each slice; at least two. Each slice scores
        ``resolution**2`` designs. The slices use the default ``prediction_batch_size``
        of :func:`plot_classifier_decision_boundary_2d` (10000), so the default grid makes
        two grid calls per slice (10,201 designs) instead of one; a slice without a
        crossing keeps its one-row side check. The figure does not change beyond
        floating-point rounding.
    level : float, default=0.0
        Decision-score level of the boundary.
    score_index : int, default=0
        Nonnegative score column of a matrix-valued decision function.
    support_vectors : array_like, optional
        Three-column support-vector matrix. None reads the classifier's
        ``support_vectors_`` attribute; a missing attribute means no support vectors.
    design_variable_names : sequence of str, optional
        Three display names. The defaults are ``$x_{1}$``, ``$x_{2}$``, ``$x_{3}$``.
    max_columns : int, default=3
        Largest number of slice panels per row, at least one. The figure keeps its
        6.4-inch width, so fewer columns give larger panels in a taller figure, for
        example 2 to inspect individual designs.

    Returns
    -------
    matplotlib.figure.Figure
        Newly created figure with one axes per slice, at most three per row, and a
        legend above them. Each axes shows the predicted accepted side (green), the
        predicted rejected side (red hatch), the boundary (blue), and the training
        designs and support vectors of its slab.

    Raises
    ------
    ValueError
        If the training samples, labels, resolution, level, score index, support
        vectors, or names are invalid, or if ``slices`` or ``max_columns`` is below one.
    TypeError
        If ``slices`` or ``max_columns`` is not an integer, or if the labels are not
        Boolean, numeric, or text.

    Notes
    -----
    A slice is a section of the decision score at one value of the third coordinate.
    The three-dimensional surface of :func:`plot_classifier_decision_boundary_3d` shows
    the boundary shape, but a marker drawn over it does not show whether the design
    lies inside or outside. A slice shows the boundary and the designs in the same
    plane, so the classification of each design reads directly. The designs of a slab
    are projected onto its slice; their label holds at their own third coordinate, so
    their distance from the boundary in a slice is approximate. Each panel title states
    its slab, and a footer states the approximation.

    Each panel uses :func:`plot_classifier_decision_boundary_2d` with
    ``show_predicted_sides=True`` and :func:`plot_classifier_training_data_2d` on a
    two-coordinate view of the classifier at the slice height. A slice whose scores do
    not cross ``level`` is filled with the one predicted side. The caller owns the
    returned figure and closes it.
    """
    from designoptpy.core.validation import validate_integer
    from designoptpy.surrogate.plotting import (
        _figure_legend,
        _keep_off_edges,
        _slice_figure_height,
        _tick_label,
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
    panel = (6.4 - 0.9) / columns
    with plt.rc_context(cast(Any, figure_style())):
        figure = plt.figure(figsize=(6.4, _slice_figure_height(rows, panel, 4, 0, footer_lines=2)))
        try:
            grid = figure.add_gridspec(rows, columns)
            axes_list: list[Axes] = []
            true_style, false_style, support_style = _training_styles(
                samples.shape[0], None, None, None, None
            )
            sizes = ("markersize", "alpha", "markeredgewidth")
            marks_true = {key: true_style[key] for key in sizes if key in true_style}
            # Rejected crosses at full strength: on the pink hatch, a translucent cross has
            # the lowest contrast of the set.
            marks_false = {
                **{key: false_style[key] for key in sizes if key in false_style},
                "alpha": 1.0,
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
                            label="not predicted (outside training)",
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
                    support_options=marks_support,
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
                    f"{names[2]} = {_number(float(height))} "
                    f"({int(np.count_nonzero(in_slab))} designs)\n"
                    f"slab {_tick_label(float(f'{edges[index]:.3g}'), None)} to "
                    f"{_tick_label(float(f'{edges[index + 1]:.3g}'), None)}"
                    + ("" if drawn else "\nno decision boundary here"),
                    fontsize=10.0,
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
                f"the slabs split the training range of {names[2]}; each slice shows the designs "
                f"of its slab;\nregions hold at the slice's {names[2]}, labels at each design's "
                f"own {names[2]}, so a label can differ from its region",
                fontsize=10.0,
                color=NEUTRAL_COLOR,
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
            _figure_legend(figure, left, right)
            _keep_off_edges(figure)
            return figure
        except BaseException:
            plt.close(figure)
            raise


def _grid_intervals(
    training_samples: ArrayLike,
    dimension: int,
    resolution: int,
) -> tuple[FloatArray, tuple[FloatArray, ...]]:
    """Validate training bounds and resolution, then create the grid intervals.

    Parameters
    ----------
    training_samples : array_like
        Nonempty finite sample-major training matrix.
    dimension : int
        Required coordinate count, two or three for the public plotting routes.
    resolution : int
        At least two nodes along each coordinate.

    Returns
    -------
    samples, intervals : tuple
        Validated designs and one evenly spaced interval per coordinate.

    Raises
    ------
    ValueError
        If samples have invalid dimensions or constant coordinates, or resolution is invalid.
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
    """Normalize decision-function output to one finite signed score per design.

    Parameters
    ----------
    classifier : DecisionClassifier
        Fitted classifier with a ``decision_function`` method.
    samples : ndarray of shape (n_samples, n_dimensions)
        Grid query designs.
    score_index : int
        Nonnegative score column. It must be 0 for a one-dimensional score vector.

    Returns
    -------
    ndarray of float64, shape (n_samples,)
        Finite signed scores of the selected column.

    Raises
    ------
    ValueError
        If ``score_index`` is invalid, the scores are not one value or one row per
        design, or a score is not finite.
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
