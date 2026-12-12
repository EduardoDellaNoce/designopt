# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw boxes in one, two, or three dimensions, and their intervals per variable.

The functions accept a ``Box`` or a two-row array with the lower bounds first. Dimension
indices are zero based. The functions draw into axes that the caller supplies and return the
Matplotlib artists (the lines, patches, collections, and texts) that they create. They do not
create, display, or close figures.

A component solution space is a Cartesian product of component regions: each component, a
group of design variables, can take any value in its own region, whatever values the other
components take. Its box is therefore the product of the component boxes, and
:func:`plot_component_boxes` can show each component in its own variables, without a slice
through the others.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from matplotlib import patheffects
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgba
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.geometry import Box
from designoptpy.core.plotting.figures import tick_locator
from designoptpy.core.plotting.style import (
    ITEM_COLORS,
    MARKER_SIZE,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    darker_color,
    is_light_color,
    item_color,
    text_size,
)
from designoptpy.sso.regions.layout import ComponentLayout


def _box_array(box: object) -> np.ndarray:
    """Return a box as a finite ``(2, dimension)`` bound array.

    Parameters
    ----------
    box : object
        Object with ``lower`` and ``upper`` vectors, or a two-row array with the lower bounds
        first.

    Returns
    -------
    numpy.ndarray, shape (2, dimension)
        Finite ordered bounds with ``dimension >= 1``.

    Raises
    ------
    ValueError
        If the shape is wrong, a bound is not finite, or a lower bound exceeds its upper bound.
    """
    if hasattr(box, "lower") and hasattr(box, "upper"):
        values = np.vstack((box.lower, box.upper))
    else:
        values = np.asarray(box, dtype=float)
    if (
        values.ndim != 2
        or values.shape[0] != 2
        or values.shape[1] == 0
        or np.any(~np.isfinite(values))
        or np.any(values[0] > values[1])
    ):
        raise ValueError("box must contain finite ordered lower and upper rows")
    return values


def plot_box(
    axes: Axes,
    box: object,
    *,
    color: str | None = None,
    alpha: float | None = None,
    line_width: float = 2.0,
    dimensions: tuple[int, ...] | None = None,
    **kwargs: object,
) -> tuple[Artist, ...]:
    """Plot a box, or its projection onto one to three selected coordinates.

    One coordinate gives a horizontal line, two give a rectangle, and three give the six faces
    of a cuboid.

    Parameters
    ----------
    axes : Axes
        Axes to draw into.
    box : Box or array_like of shape (2, n_variables)
        Finite ordered bounds, the lower row first.
    color : str | None, default=None
        Matplotlib color of the edges and the fill. ``None`` selects the blue of the Paul
        Tol palette, the color of a computed result in the DesignOptPy figures.
    alpha : float | None, default=None
        Opacity in ``[0, 1]``. For a rectangle or cuboid, it is the fill opacity, and zero or
        ``None`` draws outlines only. For a one-coordinate line, it is the line opacity, and
        ``None`` draws an opaque line.
    line_width : float, default=2.0
        Positive finite line width in points.
    dimensions : tuple[int, ...] | None, default=None
        Unique zero-based box coordinates to show, one to three. ``None`` selects the
        first one to three coordinates.
    **kwargs : object
        Matplotlib line, patch, or collection properties. They override the color, opacity,
        and line-width defaults. ``y_value`` (default 0) sets the vertical coordinate of a
        one-coordinate box.

    Returns
    -------
    tuple[Artist, ...]
        The created line, rectangle, or face collection.

    Raises
    ------
    ValueError
        If ``box`` does not hold finite ordered lower and upper rows. If ``dimensions`` is
        empty or holds repeated or invalid indices. If ``alpha`` lies outside ``[0, 1]``.
        If ``line_width`` is not finite and positive. If ``y_value`` is not a finite scalar.
    TypeError
        If a three-dimensional view is requested on axes without 3-D support.
    """

    values = _box_array(box)
    selected = tuple(range(min(3, values.shape[1]))) if dimensions is None else dimensions
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(index < 0 or index >= values.shape[1] for index in selected)
    ):
        raise ValueError("dimensions must contain unique valid box indices")
    values = values[:, selected]
    dimension = values.shape[1]
    if alpha is not None and (not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between zero and one")
    fill_alpha = 0.0 if alpha is None else alpha
    if not np.isfinite(line_width) or line_width <= 0.0:
        raise ValueError("line_width must be finite and positive")
    selected_color = color or ITEM_COLORS[0]
    style = dict(cast(dict[str, Any], kwargs))
    if dimension == 1:
        y_value = np.asarray(style.pop("y_value", 0.0))
        if (
            y_value.ndim != 0
            or not np.issubdtype(y_value.dtype, np.number)
            or np.iscomplexobj(y_value)
            or not np.isfinite(y_value)
        ):
            raise ValueError("y_value must be a finite scalar")
        line_defaults: dict[str, Any] = {
            "color": style.pop("c", selected_color),
            "linewidth": line_width,
        }
        if alpha is not None:
            line_defaults["alpha"] = alpha
        line = axes.plot(
            values[:, 0], np.full(2, float(y_value.item())), **{**line_defaults, **style}
        )[0]
        return (line,)
    if dimension == 2:
        defaults: dict[str, Any] = {
            "facecolor": to_rgba(selected_color, fill_alpha),
            "edgecolor": selected_color,
            "linewidth": line_width,
        }
        defaults.update(style)
        rectangle = Rectangle(
            values[0],
            *(values[1] - values[0]),
            **defaults,
        )
        axes.add_patch(rectangle)
        axes.autoscale_view()
        return (rectangle,)
    if dimension == 3:
        corners = np.array(
            [[x, y, z] for x in values[:, 0] for y in values[:, 1] for z in values[:, 2]]
        )
        faces = [
            (0, 1, 3, 2),
            (4, 5, 7, 6),
            (0, 1, 5, 4),
            (2, 3, 7, 6),
            (0, 2, 6, 4),
            (1, 3, 7, 5),
        ]
        defaults = {
            "facecolors": to_rgba(selected_color, fill_alpha),
            "edgecolors": selected_color,
            "linewidths": line_width,
        }
        defaults.update(style)
        collection = Poly3DCollection([corners[list(face)] for face in faces], **defaults)
        add_collection = getattr(axes, "add_collection3d", None)
        if add_collection is None:
            raise TypeError("three-dimensional box plotting requires 3-D axes")
        add_collection(collection)
        auto_scale = getattr(axes, "auto_scale_xyz", None)
        if auto_scale is not None:
            auto_scale(values[:, 0], values[:, 1], values[:, 2])
        return (collection,)
    raise ValueError("box plotting supports one to three dimensions")


def plot_component_boxes(
    axes: Axes | Sequence[Axes] | NDArray[np.object_],
    box: Box | ArrayLike,
    layout: ComponentLayout,
    *,
    color: str | None = None,
    alpha: float | None = None,
    line_width: float = 2.0,
    **kwargs: object,
) -> tuple[tuple[Artist, ...], ...]:
    """Plot the box of each component in that component's own coordinates.

    A component is a group of design variables, such as the thickness and the modulus of
    one truss element, or the coordinates of one movable node (see the module docstring).
    The function draws each component box with :func:`plot_box`: one panel per component
    (tiles), or all components on one axes (overlay). The caller labels the axes.

    Parameters
    ----------
    axes : Axes, sequence of Axes, or ndarray of Axes
        One ``Axes`` overlays every component on it. A sequence or NumPy array holds one
        ``Axes`` per component, in layout order; an array is read in row-major order, as
        ``plt.subplots`` returns it. A three-coordinate component needs ``Axes3D``; a one- or
        two-coordinate component needs two-dimensional axes.
    box : Box or array_like of shape (2, n_variables)
        Finite ordered bounds of the full design, the lower row first.
    layout : ComponentLayout
        Zero-based design-variable indices of each component, one to three per component,
        with ``layout.dimension`` equal to ``n_variables``. The layout need not cover every
        variable (``require_complete=False``), so a subset of components can be plotted.
    color : str or None, default=None
        Edge and fill color of every box. None selects the Tol blue of :func:`plot_box`.
    alpha : float | None, default=None
        Opacity in ``[0, 1]`` of every box, as in :func:`plot_box`.
    line_width : float, default=2.0
        Positive finite edge width in points.
    **kwargs : object
        Matplotlib properties forwarded to :func:`plot_box` for every component, such as
        ``linestyle`` or ``label``.

    Returns
    -------
    tuple of tuple of Artist
        One artist tuple per component, in layout order.

    Raises
    ------
    TypeError
        If ``layout`` is not a :class:`~designoptpy.sso.regions.ComponentLayout`, ``axes``
        holds an object that is not an ``Axes``, ``kwargs`` holds ``dimensions`` (the layout
        selects the coordinates), or a three-coordinate component meets two-dimensional axes.
    ValueError
        If the box is not finite and ordered, the box and the layout have different
        dimensions, a component has more than three coordinates, the number of axes differs
        from the number of components, an overlay mixes coordinate counts or has one-coordinate
        components, or a one- or two-coordinate component meets ``Axes3D``. These checks run
        before anything is drawn. :func:`plot_box` checks ``alpha``, ``line_width``, and the
        Matplotlib properties before it draws its first component.

    Notes
    -----
    An overlay needs components of one coordinate count, two or three, because the boxes
    share the axes; one-coordinate boxes would all lie on one line.
    """
    values = _box_array(box)
    if not isinstance(layout, ComponentLayout):
        raise TypeError("layout must be a ComponentLayout")
    if values.shape[1] != layout.dimension:
        raise ValueError("box and layout must have the same dimension")
    if "dimensions" in kwargs:
        raise TypeError("the layout selects the coordinates; do not pass dimensions")
    targets = _component_targets(axes, [len(indices) for indices in layout.indices])
    # Matplotlib properties, checked by the artists that plot_box creates.
    style = cast(dict[str, Any], kwargs)
    return tuple(
        plot_box(
            target,
            values[:, indices],
            color=color,
            alpha=alpha,
            line_width=line_width,
            **style,
        )
        for target, indices in zip(targets, layout.indices, strict=True)
    )


def _component_targets(
    axes: Axes | Sequence[Axes] | NDArray[np.object_], counts: Sequence[int]
) -> list[Axes]:
    """Return one target axes per component and check the axes kind of each component.

    Parameters
    ----------
    axes : Axes, sequence of Axes, or ndarray of Axes
        One ``Axes`` for an overlay, or one ``Axes`` per component (an array in row-major
        order).
    counts : sequence of int
        Coordinate count of each component.

    Returns
    -------
    list of Axes
        The axes of each component; an overlay repeats the one axes.

    Raises
    ------
    TypeError
        If ``axes`` holds an object that is not an ``Axes``, or a three-coordinate component
        meets two-dimensional axes.
    ValueError
        If a count lies outside one to three, the number of axes differs from the number of
        components, an overlay has mixed counts or counts of one, or a one- or
        two-coordinate component meets ``Axes3D``.
    """
    if any(count < 1 or count > 3 for count in counts):
        raise ValueError("each component must have one to three coordinates")
    if isinstance(axes, Axes):
        if len(set(counts)) > 1 or any(count == 1 for count in counts):
            raise ValueError("overlay needs components of two or three coordinates of one count")
        targets = [axes] * len(counts)
    else:
        targets = list(np.asarray(axes, dtype=object).reshape(-1))
        if not all(isinstance(target, Axes) for target in targets):
            raise TypeError("axes must be one Axes or a sequence of Axes")
        if len(targets) != len(counts):
            raise ValueError("axes must be one Axes or one Axes per component")
    for target, count in zip(targets, counts, strict=True):
        three_d = isinstance(target, Axes3D)
        if count == 3 and not three_d:
            raise TypeError("three-coordinate components need 3-D axes")
        if count < 3 and three_d:
            raise ValueError("one- and two-coordinate components need 2-D axes")
    return targets


def plot_intervals(
    axes: Axes,
    boxes: Sequence[object] | object,
    *,
    domain: object | None = None,
    labels: Sequence[str] | None = None,
    normalize: bool = True,
    design_space_lower_bound: object | None = None,
    design_space_upper_bound: object | None = None,
    variable_labels: Sequence[str] | None = None,
    label_options: dict[str, Any] | None = None,
    text_formatting: str | None = None,
    text_options: dict[str, Any] | None = None,
    plot_corridor: bool = False,
    line_options: dict[str, Any] | None = None,
    corridor_options: dict[str, Any] | None = None,
    design_space_options: dict[str, Any] | None = None,
    design_intervals_options: dict[str, Any] | None = None,
    **kwargs: object,
) -> tuple[Artist, ...]:
    """Plot the interval of each design variable of one or several boxes.

    One box gives the single-box view. Each variable gets a light grey bar for its design-space
    range, a blue bar for its interval on top, and the four bound values as text: the
    design-space bounds left of the bar, the interval bounds right of the ends of the blue bar.
    When every variable has the same design-space bounds, the vertical axis shows them once.
    A legend above the axes names the two bar kinds.
    Several boxes give the multi-box view, a compact comparison: per variable, one thin bar
    per box, side by side, in the color and end marker of that box. With ``domain``, a light
    band behind each group shows the design-space range.

    Parameters
    ----------
    axes : Axes
        Axes to draw into.
    boxes : Sequence[object] | object
        One box, as a ``Box`` or a two-row lower/upper array, or a nonempty sequence of
        boxes, for example one per variant or run. Every box needs finite ordered bounds.
    domain : object | None, default=None
        Design-space box, or a two-row array of its lower and upper bounds.
    labels : Sequence[str] | None, default=None
        Legend labels, one per box, in the multi-box view only.
    normalize : bool, default=True
        Whether to show each variable as a fraction of a reference range, ``(value - lower) /
        (upper - lower)``, so that variables of different units share one axis. The reference
        is the design space in the single-box view. In the multi-box view it is ``domain``, or
        without it the range of all boxes.
    design_space_lower_bound, design_space_upper_bound : float, array_like, or None, default=None
        Design-space bounds of the single-box view: a scalar for every variable, or one value
        per variable. ``None`` takes the bound of ``domain``, or without it the interval bound.
    variable_labels : Sequence[str] | None, default=None
        Tick labels, one per variable, in the single-box view. ``None`` writes ``x_1``,
        ``x_2``, and so on.
    label_options : dict[str, Any] | None, default=None
        Matplotlib text properties of the tick labels of the single-box view.
    text_formatting : str | None, default=None
        ``%`` format string of the value texts, such as ``"%.1f"``. ``None`` gives every value
        of the figure the same number of decimals, so that the largest magnitude has three
        significant digits, and writes a true minus sign.
    text_options : dict[str, Any] | None, default=None
        Matplotlib text properties of the value texts. They override the position and color
        defaults.
    plot_corridor : bool, default=False
        Whether to draw a corridor in the single-box view: two dashed lines that join the
        lower and the upper interval bounds across variables. Off by default, because lines
        that join the variables suggest a relation between them.
    line_options : dict[str, Any] | None, default=None
        Matplotlib line properties of every line of the single-box view.
    corridor_options : dict[str, Any] | None, default=None
        Matplotlib line properties of both corridor lines.
    design_space_options : dict[str, Any] | None, default=None
        Matplotlib line properties of the design-space bars.
    design_intervals_options : dict[str, Any] | None, default=None
        Matplotlib line properties of the interval bars.
    **kwargs : object
        Matplotlib line properties of every bar. In the single-box view they override
        ``line_options`` and are overridden by the corridor, design-space, and interval
        options. In the multi-box view, ``color`` replaces the color of every box.

    Returns
    -------
    tuple[Artist, ...]
        Created artists in creation order. Single-box view: the corridor lines, then per
        variable the two bars and their value texts. Multi-box view: the design-space bands
        (with ``domain``), then one bar per box and variable.

    Raises
    ------
    ValueError
        If ``boxes`` is neither one valid box nor a nonempty sequence of valid boxes, the boxes
        and ``domain`` differ in dimension, ``labels`` is given for one box, an option of the
        single-box view (from ``design_space_lower_bound`` to ``design_intervals_options``) is
        given for several boxes, a design-space bound is invalid or does not contain the
        interval, or ``variable_labels`` has the wrong length. An invalid input draws nothing.
    TypeError
        If ``boxes`` contains values that cannot be read as numbers, or ``text_formatting`` is
        neither ``None`` nor text.
    """

    try:
        single = _box_array(boxes)
    except (TypeError, ValueError):
        # The input is not one valid box. Only a nonempty sequence of boxes remains valid;
        # report the original error for anything else instead of drawing nothing.
        if not isinstance(boxes, Sequence) or isinstance(boxes, str) or len(boxes) == 0:
            raise
        arrays = [_box_array(box) for box in boxes]
        single_input = False
    else:
        arrays = [single]
        single_input = True
    dimension = arrays[0].shape[1]
    if any(item.shape[1] != dimension for item in arrays):
        raise ValueError("all boxes must share the same dimension")
    reference = None if domain is None else _box_array(domain)
    if reference is not None and reference.shape[1] != dimension:
        raise ValueError("boxes and domain must share the same dimension")
    if single_input:
        if labels is not None:
            raise ValueError("labels names boxes in the multi-box view; use variable_labels")
        return _plot_single_interval_box(
            axes,
            arrays[0],
            reference=reference,
            labels=variable_labels,
            normalize=normalize,
            design_space_lower_bound=design_space_lower_bound,
            design_space_upper_bound=design_space_upper_bound,
            label_options=label_options,
            text_formatting=text_formatting,
            text_options=text_options,
            plot_corridor=plot_corridor,
            line_options=line_options,
            corridor_options=corridor_options,
            design_space_options=design_space_options,
            design_intervals_options=design_intervals_options,
            extra_line_options=cast(dict[str, Any], kwargs),
        )
    single_box_options = {
        "design_space_lower_bound": design_space_lower_bound,
        "design_space_upper_bound": design_space_upper_bound,
        "variable_labels": variable_labels,
        "label_options": label_options,
        "text_formatting": text_formatting,
        "text_options": text_options,
        "plot_corridor": plot_corridor or None,
        "line_options": line_options,
        "corridor_options": corridor_options,
        "design_space_options": design_space_options,
        "design_intervals_options": design_intervals_options,
    }
    supplied = [name for name, value in single_box_options.items() if value is not None]
    if supplied:
        # The multi-box view takes its reference range from domain and draws no value texts.
        raise ValueError(f"{', '.join(supplied)} apply to the single-box view only")
    scale_lower = (
        np.min(np.vstack([item[0] for item in arrays]), axis=0)
        if reference is None
        else reference[0]
    )
    scale_upper = (
        np.max(np.vstack([item[1] for item in arrays]), axis=0)
        if reference is None
        else reference[1]
    )
    scale = np.where(scale_upper > scale_lower, scale_upper - scale_lower, 1.0)
    artists: list[Artist] = []
    style = cast(dict[str, Any], kwargs)
    positions = np.arange(1, dimension + 1, dtype=float)
    markers = ("o", "s", "D", "^", "v", "P", "X")
    count = len(arrays)
    # Each variable holds one thin bar per box, side by side, from the lower to the upper
    # bound: the encoding of the single-box view, repeated per box. Lines that join the
    # variables would suggest a relation between them, and lower and upper lines look alike.
    spacing = min(0.18, 0.7 / count)
    half_group = 0.5 * spacing * count
    if reference is not None:
        space_low = (reference[0] - scale_lower) / scale if normalize else reference[0]
        space_high = (reference[1] - scale_lower) / scale if normalize else reference[1]
        for index, position in enumerate(positions):
            band = Rectangle(
                (position - half_group, space_low[index]),
                2.0 * half_group,
                space_high[index] - space_low[index],
                facecolor=to_rgba(PHASE_COLOR, 0.35),
                edgecolor="none",
                label="design space" if index == 0 else "_nolegend_",
            )
            axes.add_patch(band)
            artists.append(band)
    for index, values in enumerate(arrays):
        shown = (values - scale_lower) / scale if normalize else values
        label = labels[index] if labels is not None else "_nolegend_"
        color = cast(str, style.get("color", item_color(index)))
        # The end markers keep the boxes apart also without color; light colors get a darker
        # marker edge, so they stay visible on white.
        line_style = {
            "color": color,
            "marker": markers[index % len(markers)],
            "markersize": MARKER_SIZE,
            "markeredgecolor": to_hex(darker_color(color)) if is_light_color(color) else color,
            "linewidth": 2.5 if count <= 4 else 1.6,
            "solid_capstyle": "butt",
            **{key: value for key, value in style.items() if key != "color"},
        }
        offset = (index - 0.5 * (count - 1)) * spacing
        for variable, position in enumerate(positions):
            artists.extend(
                axes.plot(
                    [position + offset, position + offset],
                    shown[:, variable],
                    label=label if variable == 0 else "_nolegend_",
                    **line_style,
                )
            )
    axes.set_xticks(positions, [f"$x_{{{index + 1}}}$" for index in range(dimension)])
    axes.set_xlim(0.5, dimension + 0.5)
    axes.grid(False, axis="x")
    if normalize:
        # The whole design space stays in view, so the share of it that each box covers
        # is not exaggerated.
        axes.set_ylim(-0.04, 1.04)
        axes.set_ylabel(
            "position in the design space\n(0: lower, 1: upper bound)"
            if reference is not None
            else "position in the range of the boxes\n(0: lowest, 1: highest bound)"
        )
    return tuple(artists)


def _plot_single_interval_box(
    axes: Axes,
    intervals: np.ndarray,
    *,
    reference: np.ndarray | None,
    labels: Sequence[str] | None,
    normalize: bool,
    design_space_lower_bound: object | None,
    design_space_upper_bound: object | None,
    label_options: dict[str, Any] | None,
    text_formatting: str | None,
    text_options: dict[str, Any] | None,
    plot_corridor: bool,
    line_options: dict[str, Any] | None,
    corridor_options: dict[str, Any] | None,
    design_space_options: dict[str, Any] | None,
    design_intervals_options: dict[str, Any] | None,
    extra_line_options: dict[str, Any],
) -> tuple[Artist, ...]:
    """Draw the single-box view of :func:`plot_intervals`.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes to draw into.
    intervals : numpy.ndarray, shape (2, n_variables)
        Finite ordered interval bounds inside the design-space bounds.
    reference : numpy.ndarray | None
        Design-space bounds from ``domain``, or ``None``.
    labels, normalize, design_space_lower_bound, design_space_upper_bound, label_options
        As in :func:`plot_intervals`; ``labels`` holds the variable labels.
    text_formatting, text_options, plot_corridor, line_options, corridor_options
        As in :func:`plot_intervals`.
    design_space_options, design_intervals_options
        As in :func:`plot_intervals`.
    extra_line_options : dict[str, Any]
        Common line properties that override ``line_options``.

    Returns
    -------
    tuple[Artist, ...]
        The created lines and text artists.

    Raises
    ------
    ValueError
        If a design-space lower bound is not below its upper bound, an interval leaves the
        design space, or the label count differs from the dimension.
    TypeError
        If ``text_formatting`` is neither ``None`` nor text.
    """

    dimension = intervals.shape[1]
    lower_source = reference[0] if reference is not None else intervals[0]
    upper_source = reference[1] if reference is not None else intervals[1]
    lower = _interval_bound(design_space_lower_bound, lower_source, dimension, "lower")
    upper = _interval_bound(design_space_upper_bound, upper_source, dimension, "upper")
    if np.any(lower >= upper):
        raise ValueError("every design-space lower bound must be below its upper bound")
    if np.any(intervals[0] < lower) or np.any(intervals[1] > upper):
        raise ValueError("design intervals must lie inside the design-space bounds")
    if labels is None:
        tick_labels = tuple(f"$x_{{{index + 1}}}$" for index in range(dimension))
    else:
        if len(labels) != dimension:
            raise ValueError("variable labels must match the interval dimension")
        tick_labels = tuple(str(label) for label in labels)
    if text_formatting is not None and not isinstance(text_formatting, str):
        raise TypeError("text_formatting must be None or text")
    values = np.concatenate((lower, upper, intervals.ravel()))
    largest = float(np.max(np.abs(values)))
    # Without a format, every value gets the decimals that give the largest magnitude three
    # significant digits, and mathematical text draws a true minus sign.
    decimals = 2 if largest == 0.0 else int(max(0.0, 2.0 - np.floor(np.log10(largest))))

    def value_text(value: float) -> str:
        """Return the text of one bound value, as mathematical text without a format."""
        if text_formatting is not None:
            return text_formatting % value
        text = f"{value:.{decimals}f}"
        # A value that rounds to zero is written without a sign.
        return f"${text.lstrip('-') if float(text) == 0.0 else text}$"

    span = upper - lower
    shown_intervals = (intervals - lower) / span if normalize else intervals
    shown_lower = np.zeros(dimension) if normalize else lower
    shown_upper = np.ones(dimension) if normalize else upper
    positions = np.arange(1, dimension + 1, dtype=float)
    shared = dict(line_options or {})
    shared.update(extra_line_options)
    interval_color = ITEM_COLORS[0]
    # The corridor is a thin dashed guide between neighboring interval ends.
    corridor_style: dict[str, Any] = {
        "linewidth": 1.0,
        "linestyle": "--",
        "color": interval_color,
        "alpha": 0.7,
    }
    corridor_style.update(shared)
    corridor_style.update(corridor_options or {})
    # The design space is a wide light-grey bar; the interval is a narrower blue bar on it.
    # The design space is a light band, as in the several-box view, so the interval and its
    # values carry the weight.
    space_style: dict[str, Any] = {
        "linewidth": 9.0,
        "color": to_rgba(PHASE_COLOR, 0.55),
        "solid_capstyle": "butt",
    }
    space_style.update(shared)
    space_style.update(design_space_options or {})
    interval_style: dict[str, Any] = {
        "linewidth": 5.0,
        "color": interval_color,
        "solid_capstyle": "butt",
    }
    interval_style.update(shared)
    interval_style.update(design_intervals_options or {})
    artists: list[Artist] = []
    if plot_corridor:
        artists.extend(axes.plot(positions, shown_intervals[0], **corridor_style))
        artists.extend(axes.plot(positions, shown_intervals[1], **corridor_style))
    # A thin white halo keeps each value readable on the grey design-space bar without
    # cutting the bar the way a filled box would.
    configured_text: dict[str, Any] = {
        "fontsize": text_size("text"),
        "path_effects": [patheffects.withStroke(linewidth=2.0, foreground="white")],
    }
    configured_text.update(text_options or {})
    # Equal design-space bounds of every variable are written once, on the vertical axis.
    shared_space = bool(np.all(lower == lower[0]) and np.all(upper == upper[0]))
    interval_label = interval_style.get("label", "box interval")
    for index, position in enumerate(positions):
        artists.extend(
            axes.plot(
                [position, position],
                [shown_lower[index], shown_upper[index]],
                # One legend entry per bar kind; a supplied label names the first bar.
                **{
                    **space_style,
                    "label": space_style.get("label", "design-space range")
                    if index == 0
                    else "_nolegend_",
                },
            )
        )
        artists.extend(
            axes.plot(
                [position, position],
                shown_intervals[:, index],
                **{
                    **interval_style,
                    "label": interval_label if index == 0 else "_nolegend_",
                },
            )
        )
        # Design-space bounds left of the bar in grey, interval bounds right of the bar ends in
        # the interval color, on white beside the grey bar, so the four numbers never overlap.
        # Each entry: shown and raw value, text offset in points, alignments, color.
        annotated = (
            (shown_lower[index], lower[index], (-7.0, 0.0), ("right", "center"), NEUTRAL_COLOR),
            (shown_upper[index], upper[index], (-7.0, 0.0), ("right", "center"), NEUTRAL_COLOR),
            (
                shown_intervals[0, index],
                intervals[0, index],
                (7.0, 0.0),
                ("left", "center"),
                interval_color,
            ),
            (
                shown_intervals[1, index],
                intervals[1, index],
                (7.0, 0.0),
                ("left", "center"),
                interval_color,
            ),
        )
        for shown, raw, offset, (across, along), color in annotated[2 if shared_space else 0 :]:
            artists.append(
                axes.annotate(
                    value_text(float(raw)),
                    xy=(position, shown),
                    xytext=offset,
                    textcoords="offset points",
                    # Caller text options override the position and color defaults.
                    **{
                        "horizontalalignment": across,
                        "verticalalignment": along,
                        "color": to_hex(darker_color(color, 0.7)),
                        "zorder": 4,
                        **configured_text,
                    },
                )
            )
    axes.set_xticks(positions, tick_labels, **(label_options or {}))
    axes.set_xlabel("design variable")
    # One legend entry per bar kind, above the axes, clear of the bars and their values.
    axes.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=2,
        frameon=False,
    )
    # Bound values left of the first bar need room beside the vertical axis.
    axes.set_xlim(0.4 if shared_space else 0.1, dimension + 0.6)
    # The vertical axis names its quantity, as in the several-box view, so the two views read
    # the same way; the bound values at the bars give the numbers in each variable's unit.
    if normalize and shared_space:
        # One design space for all variables: normalized and raw positions differ by the same
        # linear map, so the axis shows raw values, in the unit of the value labels.
        axes.set_ylim(-0.04, 1.04)
        raw_ticks = tick_locator(6).tick_values(lower[0], upper[0])
        raw_ticks = raw_ticks[(raw_ticks >= lower[0]) & (raw_ticks <= upper[0])]
        axes.set_yticks(
            (raw_ticks - lower[0]) / (upper[0] - lower[0]),
            [f"${text}$" for text in _distinct_tick_texts(raw_ticks)],
        )
        axes.set_ylabel("variable value")
    elif normalize:
        axes.set_ylim(-0.04, 1.04)
        axes.set_yticks([0.0, 0.5, 1.0])
        axes.set_ylabel("position in the design space\n(0: lower, 1: upper bound)")
    else:
        axes.set_ylabel("variable value")
    axes.grid(False)
    return tuple(artists)


def _distinct_tick_texts(ticks: np.ndarray) -> list[str]:
    """Write tick values so that distinct ticks never read the same.

    Parameters
    ----------
    ticks : np.ndarray
        Distinct finite tick values, in increasing order.

    Returns
    -------
    list of str
        One text per tick, without math delimiters.

    Notes
    -----
    Fixed-point texts with 0 to 6 decimals are tried first: the fewest decimals whose texts
    are all different and whose rounding error is below a thousandth of the smallest tick
    step win, and a whole number drops its zero decimals (``0, 0.5, 1``, as on the other
    axes). Ticks that need more decimals (for example steps of 1e-11), or whose step is
    below the resolution of fixed decimals at their magnitude, get general texts with the
    fewest significant digits that keep them different (for example 1e-11, 2e-11). A fixed
    count of significant digits is not enough: with six, 1000000.2 and 1000000.8 both read
    1e+06.
    """
    values = [float(tick) + 0.0 for tick in ticks]
    steps = np.diff(np.asarray(values, dtype=float))
    step = float(np.min(np.abs(steps))) if steps.size else 1.0
    for decimals in range(7):
        texts = [f"{value:.{decimals}f}" for value in values]
        exact = all(abs(round(value, decimals) - value) <= 1e-3 * step for value in values)
        if exact and len(set(texts)) == len(texts):
            parts = [text.partition(".") for text in texts]
            return [
                text if fraction.strip("0") else ("0" if whole == "-0" else whole)
                for text, (whole, _, fraction) in zip(texts, parts, strict=True)
            ]
    for digits in range(2, 18):
        texts = [f"{value:.{digits}g}" for value in values]
        if len(set(texts)) == len(texts):
            return texts
    return [repr(value) for value in values]


def _interval_bound(
    supplied: object | None,
    default: np.ndarray,
    dimension: int,
    name: str,
) -> np.ndarray:
    """Return one design-space bound as a vector; a scalar applies to every variable.

    Parameters
    ----------
    supplied : object | None
        Scalar or vector bound, or ``None`` to use ``default``.
    default : numpy.ndarray
        Bound used when ``supplied`` is ``None``.
    dimension : int
        Number of design variables.
    name : str
        Bound name, ``"lower"`` or ``"upper"``, used in the error message.

    Returns
    -------
    numpy.ndarray, shape (dimension,)
        Finite bound vector.

    Raises
    ------
    ValueError
        If the bound is not a finite scalar or a finite vector of length ``dimension``.
    """

    values = np.asarray(default if supplied is None else supplied, dtype=float)
    if values.ndim == 0:
        values = np.full(dimension, float(values))
    if values.shape != (dimension,) or np.any(~np.isfinite(values)):
        raise ValueError(f"design-space {name} bound must be a finite scalar or vector")
    return values
