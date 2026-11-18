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

from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.cbook import normalize_kwargs
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import FloatArray, as_samples
from designoptpy.core.plotting.level_sets import crosses_level, marching_tetrahedra
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, NEUTRAL_COLOR
from designoptpy.surrogate.boundary_plotting import (
    _CONTOUR_STYLE,
    _SURFACE_STYLE,
    _number,
    _oriented_triangles,
    _with_defaults,
)
from designoptpy.surrogate.model_protocols import _real_numeric_array

# Fraction of the training range added on each side of the two-dimensional view, so that
# the markers of the extreme training points are not cut by the frame.
_VIEW_MARGIN = 0.03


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
    **artist_options : object
        Keyword properties forwarded to :meth:`Axes.contour`. They replace the default
        dark grey line of 1.8 points; a caller ``colors`` or ``cmap`` replaces the default
        color.

    Returns
    -------
    tuple of matplotlib.artist.Artist
        One-element tuple containing the contour set, or an empty tuple when the
        sampled scores do not cross ``level``.

    Raises
    ------
    ValueError
        If training_samples, resolution, level, score_index, or classifier scores are invalid.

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
    cover only the training range, so the contour ends at its edges. The boundary is a
    prediction, so it is dark grey: green and red mark only accepted and rejected
    designs. The function changes no font or axis label.
    """

    samples, intervals = _grid_intervals(training_samples, 2, resolution)
    first, second = np.meshgrid(intervals[0], intervals[1], indexing="xy")
    query = np.column_stack((first.ravel(), second.ravel()))
    scores = _signed_score(classifier, query, score_index).reshape(first.shape)
    if not crosses_level(scores, level):
        return ()
    contour_options = _with_defaults(_CONTOUR_STYLE, artist_options)
    contour = axes.contour(first, second, scores, levels=[level], **contour_options)
    for set_limits, values in ((axes.set_xlim, samples[:, 0]), (axes.set_ylim, samples[:, 1])):
        low, high = float(np.min(values)), float(np.max(values))
        margin = _VIEW_MARGIN * (high - low)
        set_limits(low - margin, high + margin)
    return (contour,)


def plot_classifier_decision_boundary_3d(
    axes: Axes3D,
    classifier: DecisionClassifier,
    training_samples: ArrayLike,
    *,
    resolution: int = 41,
    level: float = 0.0,
    score_index: int = 0,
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
    **artist_options : object
        Keyword properties used to construct the surface collection. They replace the
        default blue face, 35 % opaque, shaded by a light from the upper left, without
        edges, and the default legend label ``"decision boundary (score <level>)"``. A
        caller face color is drawn as given, without the default shading.

    Returns
    -------
    mpl_toolkits.mplot3d.art3d.Poly3DCollection
        Collection added to ``axes``. It contains no polygons if the sampled
        score field does not cross ``level``.

    Raises
    ------
    ValueError
        If training_samples, resolution, level, score_index, or classifier scores are invalid.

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
    The function sets the axes limits to the training range, the camera, and at most
    four round ticks per axis, so that the tick labels of neighbouring axes do not
    collide. It changes no font or axis label.
    """

    samples, intervals = _grid_intervals(training_samples, 3, resolution)
    first, second, third = np.meshgrid(*intervals, indexing="ij")
    query = np.column_stack((first.ravel(), second.ravel(), third.ravel()))
    scores = _signed_score(classifier, query, score_index).reshape(first.shape)
    triangles = marching_tetrahedra(
        first,
        second,
        third,
        scores,
        level,
    )
    # The camera of all DesignOptPy three-dimensional views; the surface faces it.
    axes.view_init(elev=24.0, azim=-55.0)
    faces = _oriented_triangles(triangles, (first, second, third), scores, 24.0, -55.0)
    surface_options = _with_defaults(
        {**_SURFACE_STYLE, "label": f"decision boundary (score {_number(level)})"},
        artist_options,
    )
    if len(faces) == 0:
        # Shading needs at least one face; an empty surface has nothing to shade.
        surface_options.pop("shade", None)
    collection = Poly3DCollection(faces, **surface_options)
    axes.add_collection3d(collection)
    axes.set_xlim(float(np.min(samples[:, 0])), float(np.max(samples[:, 0])))
    axes.set_ylim(float(np.min(samples[:, 1])), float(np.max(samples[:, 1])))
    axes.set_zlim(float(np.min(samples[:, 2])), float(np.max(samples[:, 2])))
    # At most four round ticks per axis keep the tick labels of neighbouring axes apart.
    for coordinate_axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        coordinate_axis.set_major_locator(MaxNLocator(nbins=3, steps=[1.0, 2.0, 2.5, 5.0, 10.0]))
    return collection


def _training_data(
    training_samples: ArrayLike,
    labels: ArrayLike,
    dimension: int,
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Extract finite sample-major classifier data and Boolean labels for plotting.

    Parameters
    ----------
    training_samples : array_like
        Finite training designs, one row per sample (sample-major).
    labels : array_like
        One label per training row. NumPy truth conversion applies: any nonzero value
        becomes True.
    dimension : int
        Required number of design columns.

    Returns
    -------
    samples : ndarray of shape (n_samples, dimension)
        Validated designs.
    labels : ndarray of bool, shape (n_samples,)
        Boolean labels.

    Raises
    ------
    ValueError
        If the designs are invalid, have another width, or the label count differs.
    """
    samples = as_samples(training_samples, name="training_samples")
    if samples.shape[1] != dimension:
        raise ValueError(f"training_samples must have {dimension} columns")
    binary = np.asarray(labels, dtype=bool).reshape(-1)
    if binary.shape[0] != samples.shape[0]:
        raise ValueError("labels must contain one entry per training sample")
    return samples, binary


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

    Returns
    -------
    true_style, false_style, support_style : dict
        Keyword properties for :meth:`Axes.plot`.

    Notes
    -----
    True labels (accepted designs) are green filled circles and false labels (rejected
    designs) are red crosses, so the two groups differ by color and by marker shape, also
    in grayscale. Support vectors are larger dark grey rings around their training points.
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
        "label": "accepted (true label)",
        **base,
        **overall,
        "color": GOOD_COLOR,
        **({} if true_options is None else true_options),
    }
    false_style = {
        "marker": "x",
        "label": "rejected (false label)",
        "markeredgewidth": 1.2 if dense else 1.5,
        **base,
        **overall,
        "color": BAD_COLOR,
        **({} if false_options is None else false_options),
    }
    support_style = {
        **base,
        "label": "support vector",
        "markersize": 8.0 if dense else 11.0,
        "markeredgewidth": 0.8 if dense else 1.0,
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
    support_vectors: ArrayLike | None = None,
    overall_options: Mapping[str, Any] | None = None,
    true_options: Mapping[str, Any] | None = None,
    false_options: Mapping[str, Any] | None = None,
    support_options: Mapping[str, Any] | None = None,
) -> tuple[Artist, Artist, Artist]:
    """Plot binary training labels and highlighted support vectors in 2-D.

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
        One value converted to Boolean for each training row.
    support_vectors : array_like, optional
        Explicit finite two-column support-vector matrix. An absent classifier
        attribute is treated as an empty matrix.
    overall_options : mapping, optional
        Base :meth:`Axes.plot` properties shared by all three groups.
    true_options, false_options, support_options : mapping, optional
        Group-specific properties overriding the base style. By default, true labels
        (accepted designs) are green circles, false labels (rejected designs) are red
        crosses, and support vectors are dark grey rings; each group carries a legend
        label.

    Returns
    -------
    true_artist, false_artist, support_artist : matplotlib.artist.Artist
        Line artists for true labels, false labels, and support vectors,
        respectively. Empty groups still produce an artist.

    Raises
    ------
    ValueError
        If ``training_samples`` is not a finite real matrix with two columns. If the
        label count differs from the row count. If the support vectors are not real, are
        not finite, or cannot form rows of two columns.

    Notes
    -----
    Support vectors are selected observations that define the fitted support-vector
    machine boundary.
    An artist is a Matplotlib plot object. Each option mapping stores property names and
    values.
    """

    samples, binary = _training_data(training_samples, labels, 2)
    support = _support_vectors(classifier, support_vectors, 2)
    true_style, false_style, support_style = _training_styles(
        samples.shape[0], overall_options, true_options, false_options, support_options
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
    support_vectors: ArrayLike | None = None,
    overall_options: Mapping[str, Any] | None = None,
    true_options: Mapping[str, Any] | None = None,
    false_options: Mapping[str, Any] | None = None,
    support_options: Mapping[str, Any] | None = None,
) -> tuple[Artist, Artist, Artist]:
    """Plot binary training labels and highlighted support vectors in 3-D.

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
        One value converted to Boolean for each training row.
    support_vectors : array_like, optional
        Explicit finite three-column support-vector matrix. An absent classifier
        attribute is treated as an empty matrix.
    overall_options : mapping, optional
        Base three-dimensional plot properties shared by all groups.
    true_options, false_options, support_options : mapping, optional
        Group-specific properties overriding the base style. By default, true labels
        (accepted designs) are green circles, false labels (rejected designs) are red
        crosses, and support vectors are dark grey rings; each group carries a legend
        label.

    Returns
    -------
    true_artist, false_artist, support_artist : matplotlib.artist.Artist
        Line artists for true labels, false labels, and support vectors,
        respectively. Empty groups still produce an artist.

    Raises
    ------
    ValueError
        If ``training_samples`` is not a finite real matrix with three columns. If the
        label count differs from the row count. If the support vectors are not real, are
        not finite, or cannot form rows of three columns.

    Notes
    -----
    Support vectors are selected observations that define the fitted support-vector
    machine boundary.
    An artist is a Matplotlib plot object. Each option mapping stores property names and
    values.
    """

    samples, binary = _training_data(training_samples, labels, 3)
    support = _support_vectors(classifier, support_vectors, 3)
    true_style, false_style, support_style = _training_styles(
        samples.shape[0], overall_options, true_options, false_options, support_options
    )
    return (
        axes.plot(*samples[binary].T, **true_style)[0],
        axes.plot(*samples[~binary].T, **false_style)[0],
        axes.plot(*support.T, **support_style)[0],
    )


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
