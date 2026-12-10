# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw the recorded stages of population optimization algorithms.

:func:`~designoptpy.point.plotting.plot_population_progress` selects these views with its
``stage`` option. Each view projects the recorded evidence of one generation onto pairs of
design coordinates. It draws saved decisions, so it never reruns a random operator.

Differential evolution. Mutation builds a donor vector for each target member from three other
members, the donor members r1, r2, and r3: the base member x_r1 plus the scaled difference
F (x_r2 - x_r3). Binomial crossover then takes each coordinate of the trial vector
from the donor or from the target. A projected trial therefore shares with the donor the
displayed coordinates that came from it, and the others with the target. Survivor selection
keeps either the target or its trial. The four panels show donor selection, donor vectors,
recombination, and survivor selection.

Genetic algorithm. Selection picks couples of parents. A couple that crosses over makes two
children, which take the rows of two members in the candidate set; the other members stay
candidates. Mutation then changes some candidates. In survivor selection, each candidate
competes with the population member of its row. The four panels show parent selection,
crossover, mutation, and survivor selection.

Particle swarm. The velocity of a particle combines its previous motion with pulls toward its
personal best position and the global best position. One panel per pair shows the current and
next swarm, both best positions at the start of the generation, and the velocity arrows in
design units. The panels have equal scaling, so the arrows keep their true directions.

Markers. Shape gives the role, so a figure stays readable in grayscale: an open circle for a
population member or target, a purple plus for a selected donor member, parent, or personal
best position, a yellow star for a donor vector, a child, or the global best position, and
a blue triangle for a trial vector or mutated candidate. In a survivor panel, green filled
markers enter the next population and red open markers are discarded; the legend counts each
decision.

Highlighted decision. Dark rings, squares, and links trace one decision through the stages:
the first target whose trial was accepted, the first couple that crossed over, or the particle
with the largest velocity magnitude. Each ring has a name and a role style, so a reader can follow
one design through the generation.

Connectors and stacks. A connector line joins the designs of one decision. Hundreds of
crossing connectors hide the markers and each other, so a large population draws the
connectors of an evenly spaced sample of decisions only; the markers still show every design,
and the title states the sample. A converged population sits on one point, so its markers
draw as one dot. A stack note then counts the designs, and their decisions, at the most
crowded point. A footnote of the figure defines the stack once.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations, pairwise
from typing import Any, Literal, cast
from weakref import WeakKeyDictionary, WeakSet

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure, SubFigure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.quiver import Quiver
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox
from matplotlib.typing import LineStyleType

from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import wrap_note
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    COLUMN_LAYOUTS,
    GOOD_COLOR,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    SHAPE_RATIOS,
    ColumnLayout,
    FigureColumn,
    column_layout,
    darker_color,
    item_color,
    nearest_shape_size,
    text_size,
)
from designoptpy.point.methods.differential_evolution import DifferentialEvolutionIteration
from designoptpy.point.methods.genetic_algorithm import GeneticIteration
from designoptpy.point.methods.particle_swarm import ParticleSwarmIteration
from designoptpy.point.results import PopulationIteration, PopulationOptimizationResult

from .base import (
    BOUNDS_GID,
    LEGEND_PADDING_GID,
    PopulationStage,
    ProgressStyleOptions,
    _artist_has_data,
    _artist_options,
    _check_landscape_budget,
    _figure_legend_above,
    _LandscapeSettings,
    _legend_above,
    _mark_counted,
    _objective_grid,
    _place_legend_in_column,
    _plot_objective_contour,
    _population_start,
    _set_design_axis_limits,
    _set_grid,
    _set_marker_offsets,
    _unavailable_symbols,
)

type FrameUpdate = Callable[[int], tuple[Artist, ...]]

_STAGE_TITLES: Mapping[str, tuple[str, ...]] = {
    "differential_evolution": (
        "1. donor selection",
        r"2. donor vectors: $x_{r1} + F\,(x_{r2} - x_{r3})$",
        "3. recombination",
        "4. survivor selection",
    ),
    "genetic_algorithm": (
        "1. parent selection",
        "2. crossover",
        "3. mutation",
        "4. survivor selection",
    ),
    "particle_swarm": (),
}

_STAGE_NAMES: Mapping[str, str] = {
    "differential_evolution": "Differential evolution",
    "genetic_algorithm": "Genetic algorithm",
    "particle_swarm": "Particle swarm",
}

MAX_STAGE_PAIR_ROWS = 3
"""Largest number of coordinate pairs, one row of four panels each, in a staged figure."""

MAX_SWARM_PANELS = 9
"""Largest number of coordinate-pair panels in a particle-swarm figure."""

SINGLE_COLUMN_PANELS = 4
"""Largest number of panels of a one-column stage figure without ``selected_pairs``.

A one-column figure is 3.4 inches wide, so it holds two panels side by side. Four panels in a
two-by-two grid show the four stages of one coordinate pair (differential evolution, genetic
algorithm) or four coordinate pairs (particle swarm). Smaller panels would leave no room for
the ring names. ``selected_pairs`` chooses other or more pairs; each pair then adds rows.
"""


def _is_full_width(layout: ColumnLayout) -> bool:
    """Return whether a layout is the full-width layout, which this module draws unchanged."""
    return layout == COLUMN_LAYOUTS["full"]


TITLE_CHARACTER_WIDTH = 0.45
"""Mean character width of a figure title, as a fraction of its font size.

Titles are mostly lowercase words and digits, narrower than the half font size that
:func:`_wrap_to_width` assumes for short legend entries with capitals and symbols."""


def _wrap_to_width(text: str, width: float, font_size: float, character_width: float = 0.5) -> str:
    """Break each line of a text so that it fits a width, after semicolons or commas if possible.

    Parameters
    ----------
    text : str
        Text with zero or more line breaks. Mathtext (between ``$`` signs) and a parenthesis of
        at most 40 characters never break.
    width : float
        Available width in points, positive.
    font_size : float
        Font size of the text in points, positive.
    character_width : float
        Estimated mean character width as a fraction of ``font_size``, positive.

    Returns
    -------
    str
        The text with each line broken into lines of at most
        ``width / (character_width * font_size)``
        visible characters (at least 10). A line breaks after its semicolons, so each clause
        stays whole, when that takes at most one line more than breaks at spaces; otherwise it
        breaks at spaces. A clause too long for one line breaks after its commas first. Words
        are never split, so a longer word keeps its own line. A last line of one word takes the
        last word of the line above it when that fits, so no word stands alone.

    Notes
    -----
    By default, half the font size estimates the mean character width of Computer Modern text.
    The estimate needs no renderer, so the text gets its line breaks before the layout runs, and
    the constrained layout reserves the height of the broken text. Mathtext markup (``$``, braces,
    ``_``, ``^``, and spacing commands) counts as no width.
    """
    characters = max(10, int(width / (character_width * font_size)))

    def visible(text: str) -> int:
        """Return the number of drawn characters of a text, without mathtext markup."""
        for markup in ("\\,", "$", "{", "}", "_", "^", "\x01"):
            text = text.replace(markup, "" if markup != "\x01" else " ")
        return len(text)

    def at_spaces(line: str) -> list[str]:
        """Break a line at spaces into lines of at most ``characters`` visible characters."""
        lines: list[str] = []
        for word in line.split(" "):
            if lines and visible(f"{lines[-1]} {word}") <= characters:
                lines[-1] = f"{lines[-1]} {word}"
            else:
                lines.append(word)
        return lines or [""]

    def pack(pieces: list[str], fallback: Callable[[str], list[str]]) -> list[str]:
        """Join pieces into lines that fit; a piece too long for a line breaks by ``fallback``."""
        lines: list[str] = []
        for piece in pieces:
            if lines and visible(f"{lines[-1]} {piece}") <= characters:
                lines[-1] = f"{lines[-1]} {piece}"
            elif visible(piece) <= characters:
                lines.append(piece)
            else:
                lines.extend(fallback(piece))
        return lines

    def at_commas(clause: str) -> list[str]:
        """Break a clause after its commas, and a part still too long at spaces."""
        return pack(re.split(r"(?<=,) ", clause), at_spaces)

    def without_orphan(lines: list[str]) -> list[str]:
        """Move the last word of the second-last line down to a last line of one word.

        A protected group (mathtext or a short parenthesis) is several words, not an orphan.
        """
        if len(lines) > 1 and not re.search("[ \x01]", lines[-1]) and " " in lines[-2]:
            head, word = lines[-2].rsplit(" ", 1)
            if visible(f"{word} {lines[-1]}") <= characters:
                return [*lines[:-2], head, f"{word} {lines[-1]}"]
        return lines

    wrapped: list[str] = []
    for line in text.split("\n"):
        # Spaces inside mathtext become a placeholder, so no break falls between two dollars.
        parts = line.split("$")
        line = "$".join(
            part.replace(" ", "\x01") if index % 2 else part for index, part in enumerate(parts)
        )
        # A short parenthesis (up to 40 characters) stays on one line.
        line = re.sub(r"\([^()]{1,40}\)", lambda match: match[0].replace(" ", "\x01"), line)
        packed = without_orphan(pack(re.split(r"(?<=;) ", line), at_commas))
        plain = without_orphan(at_spaces(line))
        # Whole clauses read better than a clause broken in its middle, so they win at the cost
        # of at most one more line.
        wrapped.extend(packed if len(packed) <= len(plain) + 1 else plain)
    return "\n".join(wrapped).replace("\x01", " ")


def _style_size(key: Literal["figure.titlesize", "legend.fontsize"]) -> float:
    """Return a text size of the current Matplotlib style in points.

    Parameters
    ----------
    key : {"figure.titlesize", "legend.fontsize"}
        Matplotlib setting; its value can be a number or a relative size such as ``"large"``.

    Returns
    -------
    float
        The size in points, relative sizes resolved against the current ``font.size``.
    """
    return float(FontProperties(size=plt.rcParams[key]).get_size_in_points())


TITLE_LINES = 5
"""Number of title lines that a one-column stage figure has room for until its title is fit."""

_UNTITLED_HEIGHTS: WeakKeyDictionary[Figure, tuple[float, bool]] = WeakKeyDictionary()
"""Height in inches of each one-column stage figure without its title, and whether it is shaped.

A shaped figure has at most two panel rows; :func:`_one_column_height` gives it an allowed shape.
"""


def _title_height(lines: int, size: float) -> float:
    """Return the height of a figure title in inches: 1.25 line heights per line, plus 0.15 inches.

    Parameters
    ----------
    lines : int
        Nonnegative number of title lines.
    size : float
        Title font size in points.

    Returns
    -------
    float
        Title height in inches.
    """
    return lines * 1.25 * size / 72.0 + 0.15


def _one_column_height(width: float, needed: float, shaped: bool) -> float:
    """Return the height of a one-column stage figure.

    A shaped figure (at most two panel rows) takes the lowest shape that holds its content, at
    most the 2:1 portrait shape; its constrained layout shrinks the panels to fit. A figure of
    more rows is taller than any shape at 3.4 inches and keeps the height of its content.

    Parameters
    ----------
    width : float
        Figure width in inches, positive.
    needed : float
        Height in inches of the content and the title, positive.
    shaped : bool
        True for a figure of at most two panel rows.

    Returns
    -------
    float
        Figure height in inches.
    """
    if not shaped:
        return needed
    tallest = width / min(SHAPE_RATIOS.values())
    return min(nearest_shape_size(width, needed, minimum_height=needed)[1], tallest)


def _set_stage_title(
    figure: Figure,
    text: str,
    size: float | None = None,
    *,
    fit_height: bool = False,
) -> None:
    """Write the figure title of a stage figure, broken into lines that fit its width.

    Each line breaks after its semicolons, or at spaces, to fit the figure width less a margin,
    so a long decision line stays inside the figure. The font size is set explicitly, so every
    frame keeps it.

    Parameters
    ----------
    figure : Figure
        Stage figure.
    text : str
        Title text with zero or more line breaks.
    size : float | None
        Title font size in points; None reads ``figure.titlesize`` of the current style. An
        animation writes its titles after the style context has ended, so its frame callback
        passes the size that it read when the figure was built.
    fit_height : bool
        True sets the height of a one-column figure from its height without the title plus the
        height of this title (see :func:`_one_column_height`). Only a static figure fits its
        height, once its title is final: the frames of an animation keep one size.
    """
    title_size = _style_size("figure.titlesize") if size is None else size
    title = figure.suptitle(" ", fontsize=title_size)
    renderer = getattr(figure.canvas, "get_renderer", lambda: None)()
    if renderer is None:
        width = 72.0 * figure.get_figwidth() - 12.0
        wrapped = _wrap_to_width(text, width, title_size, TITLE_CHARACTER_WIDTH)
    else:
        # The figure measures each line; a margin of 16 points keeps it off the figure edges.
        width = figure.bbox.width - 16.0 * figure.dpi / 72.0
        wrapped = "\n".join(
            "\n".join(wrap_note(line, title, width)) for line in text.split("\n") if line
        )
    title.set_text(wrapped)
    if fit_height and figure in _UNTITLED_HEIGHTS:
        lines = wrapped.count("\n") + 1
        untitled, shaped = _UNTITLED_HEIGHTS[figure]
        needed = untitled + _title_height(lines, title_size)
        figure.set_figheight(_one_column_height(figure.get_figwidth(), needed, shaped))


def _entry_labels(
    labels: Sequence[str],
    layout: ColumnLayout,
    columns: int = 2,
    counted: Sequence[str] = (),
) -> list[str]:
    """Break long legend entries of a one-column figure into lines.

    Call it inside the style context of the figure, because it reads the legend font size there.

    Parameters
    ----------
    labels : Sequence[str]
        Legend entry texts.
    layout : ColumnLayout
        Print width of the figure; the full width keeps every entry on one line.
    columns : int
        Number of legends or legend columns side by side across the figure width.
    counted : Sequence[str]
        Entries that later get a count appended, such as ``"target kept: 57"``
        (:func:`_count_survivors`); their last line keeps room for five more characters.

    Returns
    -------
    list[str]
        Entry texts. At one column, each text breaks at spaces to fit its share of the figure
        width, less 28 points for the legend symbol, its gap, and the column spacing.
    """
    if _is_full_width(layout):
        return list(labels)
    size = _style_size("legend.fontsize")
    width = 72.0 * layout.width / columns - 28.0
    # Five characters of half the font size each: ": 300".
    count_width = 5 * 0.5 * size
    return [
        _wrap_to_width(
            label,
            width - (count_width if label in counted else 0.0),
            size,
            TITLE_CHARACTER_WIDTH,
        )
        for label in labels
    ]


def _note_placement(
    layout: ColumnLayout,
) -> tuple[tuple[float, ...], tuple[float, ...], bool]:
    """Return the candidate distances of the ring names and stack notes, and the note lines.

    Parameters
    ----------
    layout : ColumnLayout
        Print width of the figure.

    Returns
    -------
    tuple[tuple[float, ...], tuple[float, ...], bool]
        Distances in points from a ring to its name and from a stack to its count note, nearest
        first, and the ``narrow`` option of :func:`_place_note`. One column tries the full-width
        distances at its text scale, then farther ones, and narrow placement.

    Notes
    -----
    :func:`_place_note` tries each distance and keeps the position of the lowest cost. A small
    panel holds its rings, names, and stacks close together, so the free room is often farther
    away than the nearest distances reach. A count note such as ``"1 kept, 2 discarded here"`` is
    about as wide as a one-column panel on two lines; on three lines, or in a free corner of the
    panel, it fits.
    """
    if _is_full_width(layout):
        return (10.0, 18.0, 28.0, 40.0, 55.0), (12.0, 20.0, 28.0, 40.0, 55.0, 75.0), False
    return (7.5, 13.5, 21.0, 30.0), (9.0, 15.0, 21.0, 30.0, 40.0, 55.0), True


_CONNECTOR = PHASE_COLOR
"""Color of the thin lines that join related designs in a stage panel."""


MAX_CONNECTED_GROUPS = 12
"""Largest number of targets (or couples) whose connector lines a stage panel draws."""


def _connector_sample(count: int) -> np.ndarray:
    """Return the indices of the targets or couples whose connector lines are drawn.

    Parameters
    ----------
    count : int
        Nonnegative number of targets (differential evolution) or couples (genetic algorithm).

    Returns
    -------
    np.ndarray
        Every index when ``count`` is at most :data:`MAX_CONNECTED_GROUPS`; otherwise that many
        indices, evenly spaced over ``0 .. count - 1`` (first and last included), in order.
    """
    if count <= MAX_CONNECTED_GROUPS:
        return np.arange(count)
    return np.unique(np.linspace(0, count - 1, MAX_CONNECTED_GROUPS).round().astype(np.int64))


def _connector_note(drawn: int, count: int, name: str, what: str = "lines") -> str:
    """Return the footnote that states a connector sample, or an empty string.

    Parameters
    ----------
    drawn, count : int
        Number of drawn connector groups and of all groups.
    name : str
        Plural name of one group, such as ``"targets"`` or ``"couples"``.
    what : str
        Plural name of the drawn connectors.

    Returns
    -------
    str
        A note such as ``"lines drawn for 12 of 100 targets (evenly spaced by index)"``, or
        ``""`` when every group is drawn.
    """
    if drawn == count:
        return ""
    return f"{what} drawn for {drawn} of {count} {name} (evenly spaced by index)"


def _connector_symbol(options: Mapping[str, Any]) -> Line2D:
    """Return a legend symbol that copies one connector line style.

    Parameters
    ----------
    options : Mapping[str, Any]
        Resolved connector options with ``color``, ``linewidth``, and ``linestyle``.

    Returns
    -------
    Line2D
        Empty line with the connector color and line style, at least 1 point wide, so the key
        stays readable.
    """
    return Line2D(
        [],
        [],
        color=options.get("color", _CONNECTOR),
        linewidth=max(1.0, float(options.get("linewidth", 0.6))),
        linestyle=options.get("linestyle", "-"),
    )


_CONNECTOR_KEYS: WeakKeyDictionary[Line2D, LineCollection] = WeakKeyDictionary()
"""Connector-line collection that each linked legend symbol of :func:`_connector_key` stands for."""


def _connector_key(options: Mapping[str, Any], lines: LineCollection) -> Line2D:
    """Return a legend symbol of one connector set that shows only while its lines can be seen.

    The symbol is never drawn in the panel. It belongs to the axes of ``lines`` and holds one
    segment, so the legend sync treats it as a plotted line; :func:`_show_connector_keys` hides it
    while no line of the set has a visible length. A static legend then drops the entry, and an
    animation fades it.

    Parameters
    ----------
    options : Mapping[str, Any]
        Resolved connector options, as for :func:`_connector_symbol`.
    lines : LineCollection
        Connector set of a panel.

    Returns
    -------
    Line2D
        Legend symbol linked to ``lines``.
    """
    key = _connector_symbol(options)
    key.set_data([0.0, 1.0], [0.0, 0.0])
    key.axes = lines.axes
    _CONNECTOR_KEYS[key] = lines
    return key


def _show_connector_keys(keys: Iterable[Line2D]) -> None:
    """Show each linked connector symbol whose lines have a visible length in their panel.

    A line has a visible length when its end points differ by more than 0.2 % of the shown axis
    range in a plotted coordinate. Parents that coincide, for example, give lines of no length.
    """
    for key in keys:
        lines = _CONNECTOR_KEYS[key]
        axis = lines.axes
        assert axis is not None
        spans = np.array([np.ptp(axis.get_xlim()), np.ptp(axis.get_ylim())])
        key.set_visible(
            any(
                bool(np.any(np.abs(np.diff(np.asarray(segment), axis=0)) > 2e-3 * spans))
                for segment in lines.get_segments()
            )
        )


HIGHLIGHT_COLOR = "#1A1A1A"
"""Ink of the rings and lines that trace one highlighted decision through the stages."""


def _place_inward(note: Annotation, xy: tuple[float, float], *, flip: bool = False) -> None:
    """Point a note at a design and place its text 7 points away, toward the panel center.

    The text side toward the center keeps a note at the right or top edge inside the axes.

    Parameters
    ----------
    note : Annotation
        Note of a stage panel.
    xy : tuple[float, float]
        Design position in data coordinates.
    flip : bool
        True puts the text on the other vertical side, so the notes of neighboring rings
        alternate above and below.
    """
    axis = note.axes
    assert axis is not None
    (x_low, x_high), (y_low, y_high) = axis.get_xlim(), axis.get_ylim()
    right = (xy[0] - x_low) > 0.5 * (x_high - x_low)
    top = ((xy[1] - y_low) > 0.5 * (y_high - y_low)) != flip
    note.xy = xy
    note.set_position((-7.0 if right else 7.0, -7.0 if top else 7.0))
    note.set_horizontalalignment("right" if right else "left")
    note.set_verticalalignment("top" if top else "bottom")


def _panel_note(axis: Axes, *, boxed: bool) -> Annotation:
    """Create one hidden dark note of a stage panel, with a white outline and a thin leader.

    Parameters
    ----------
    axis : Axes
        Stage panel.
    boxed : bool
        True puts the text on a white box, for notes that may lie over markers.

    Returns
    -------
    Annotation
        Hidden note, placed later by :func:`_place_inward`.
    """
    note = axis.annotate(
        "",
        xy=(0.0, 0.0),
        xytext=(7.0, 7.0),
        textcoords="offset points",
        fontsize=text_size("text"),
        color=HIGHLIGHT_COLOR,
        path_effects=[withStroke(linewidth=2.5, foreground="white")],
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0}
        if boxed
        else None,
        # A thin light leader joins each name to its own ring; it is thinner than the grey
        # connector lines, so it does not read as a data line.
        arrowprops={
            "arrowstyle": "-",
            "color": LEADER_COLOR,
            "linewidth": LEADER_WIDTH,
            "shrinkA": 1.0,
            "shrinkB": 6.0,
        },
        zorder=5.0,
        annotation_clip=False,
    )
    note.set_visible(False)
    return note


LEADER_COLOR = PHASE_COLOR
"""Color of the leaders from names and counts to their marks: the grey of the connectors."""

LEADER_WIDTH = 0.4
"""Line width in points of the leaders, below the 0.6 points of the connector lines."""

_OTHER = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
"""Opposite of each text alignment, for the placement search of ring names."""


def _text_extent(note: Annotation, renderer: RendererBase) -> Bbox:
    """Return the display box of the text of a note, without its leader line.

    ``Annotation.get_window_extent`` also covers the leader, which always reaches the ring of the
    note, so it cannot measure the text alone.

    Parameters
    ----------
    note : Annotation
        Note whose position is set.
    renderer : RendererBase
        Renderer of the figure.

    Returns
    -------
    Bbox
        Box of the text alone.
    """
    note.update_positions(renderer)
    return Text.get_window_extent(note, renderer)


HIGHLIGHT_GID = "stage-highlight"
"""Identifier of the rings and squares of a highlighted decision."""

HIGHLIGHT_NAMES = 4
"""Largest number of named rings of a highlighted decision in one panel."""

_CANDIDATES: WeakSet[PathCollection] = WeakSet()
"""Genetic-algorithm candidate marker sets that the zoom of one stage leaves out.

A mutation can move a candidate across the whole domain. The highlighted candidates keep their
squares, so the zoom of the mutation and survivor stages can show the decision of the
highlighted couple and mark the far candidates with edge triangles."""


_DASHED: LineStyleType = (0.0, (2.5, 1.5))
_DOTTED: LineStyleType = (0.0, (1.0, 1.3))

_ROLE_STYLES: dict[str, tuple[str, LineStyleType]] = {
    "target": ("o", "solid"),
    "member": ("o", _DASHED),
    "donor": ("o", _DOTTED),
    "trial": ("s", "solid"),
    "child": ("o", _DOTTED),
    "parent": ("o", _DASHED),
    "candidate": ("s", "solid"),
    "now": ("o", "solid"),
    "next": ("o", _DASHED),
}
"""Marker shape and edge line style of each role of a highlighted ring.

Shape and line style tell the roles apart without the text names: in differential evolution
the target is a solid ring, its donor members dashed rings, the donor a dotted ring, and the
trial a solid square; in the genetic algorithm parents and competing members are dashed rings,
children dotted rings, and candidates solid squares; in particle swarm the particle now is a
solid ring and next a dashed ring."""


def _ring_role(name: str) -> str:
    """Return the role of a highlighted ring from its name.

    Parameters
    ----------
    name : str
        Ring name, such as ``"target 3"``, ``"r1"``, ``"member 2"``, or ``"candidate 1"``.

    Returns
    -------
    str
        A key of :data:`_ROLE_STYLES`; a bare number or a donor index name (``"r1"``) is a
        population member.
    """
    word = name.split(" ")[0]
    if word.isdigit() or (word[:1] == "r" and word[1:].isdigit()):
        return "member"
    return word if word in _ROLE_STYLES else "target"


def _join_names(names: Sequence[str]) -> str:
    """Join different ring names, with numbered names of one role in one plural group.

    A shorter name keeps a crowded group readable: ``["candidate 2", "member 1", "member 2"]``
    gives ``"candidate 2, members 1, 2"``.

    Parameters
    ----------
    names : Sequence[str]
        Different ring names, in ring order.

    Returns
    -------
    str
        The names joined with ``", "``.
    """
    groups: dict[str, list[str]] = {}
    for name in names:
        role, _, number = name.partition(" ")
        if number.isdigit() and role in ("member", "candidate", "child", "parent"):
            groups.setdefault(role, []).append(number)
        else:
            groups.setdefault(name, [])
    parts = []
    for role, numbers in groups.items():
        if len(numbers) > 1:
            plural = "children" if role == "child" else f"{role}s"
            parts.append(f"{plural} {', '.join(numbers)}")
        else:
            parts.append(" ".join((role, *numbers)))
    return ", ".join(parts)


def _signed(value: float) -> str:
    """Return a value as mathtext with its sign and two significant digits, such as ``"$+0.012$"``.

    Parameters
    ----------
    value : float
        Finite value; a zero or nonfinite value gives ``"$0$"``.

    Returns
    -------
    str
        Fixed-point text down to 1e-6 in magnitude, scientific text below. Mathtext draws the
        minus sign as in the tick labels.
    """
    if value == 0.0 or not np.isfinite(value):
        return "$0$"
    digits = max(0, 1 - int(np.floor(np.log10(abs(value)))))
    return f"${value:+.{digits}f}$" if digits <= 6 else f"${value:+.1e}$"


def _role_symbol(axis: Axes, role: str, size: float, line_scale: float = 1.0) -> PathCollection:
    """Return a legend symbol that copies the ring of one role.

    Parameters
    ----------
    axis : Axes
        Panel used to build the symbol; the symbol is removed from it again.
    role : str
        Key of :data:`_ROLE_STYLES`.
    size : float
        Ring area in square points; a square role takes half of it, as in the panels.
    line_scale : float
        Factor on the edge width of 1.3 points.

    Returns
    -------
    PathCollection
        Ring marker outside any axes, with the shape and edge line style of the role.
    """
    marker, linestyle = _ROLE_STYLES[role]
    symbol = axis.scatter(
        [0.0],
        [0.0],
        # A square is drawn at half the ring area, as in the panels.
        s=0.5 * size if marker == "s" else size,
        marker=marker,
        facecolors="none",
        edgecolors=HIGHLIGHT_COLOR,
        linewidths=1.3 * line_scale,
        linestyles=[linestyle],
    )
    symbol.remove()
    return symbol


def _highlight_artists(
    axis: Axes, size: float, line_scale: float = 1.0
) -> tuple[LineCollection, PathCollection, PathCollection, tuple[Annotation, ...]]:
    """Create the empty line and ring artists that trace one highlighted decision in a panel.

    Parameters
    ----------
    axis : Axes
        Stage panel.
    size : float
        Marker area of the population in square points; the rings are larger.
    line_scale : float
        Factor on the widths of the lines (1.4 points), ring edges (1.3 points), and white ring
        halos (3.5 points).

    Returns
    -------
    tuple[LineCollection, PathCollection, PathCollection, tuple[Annotation, ...]]
        Dark connector lines, dark open circles, smaller dark open squares inscribed in the
        circles, and :data:`HIGHLIGHT_NAMES` hidden name notes, all empty and drawn above the
        population.
    """
    lines = LineCollection(
        [], colors=HIGHLIGHT_COLOR, linewidths=1.4 * line_scale, zorder=4.2, gid=HIGHLIGHT_GID
    )
    axis.add_collection(lines)
    # A white halo under each ring keeps it readable over dense markers.
    halo = [withStroke(linewidth=3.5 * line_scale, foreground="white")]
    rings = axis.scatter(
        [],
        [],
        s=3.2 * size,
        facecolors="none",
        edgecolors=HIGHLIGHT_COLOR,
        linewidths=1.3 * line_scale,
        zorder=4.3,
        clip_on=False,
        in_layout=False,
        gid=HIGHLIGHT_GID,
        path_effects=halo,
    )
    rings.set_visible(False)
    # The squares are inscribed in the rings (half the ring area), so a square on its target
    # leaves the target ring visible around it.
    squares = axis.scatter(
        [],
        [],
        s=1.6 * size,
        marker="s",
        facecolors="none",
        edgecolors=HIGHLIGHT_COLOR,
        linewidths=1.3 * line_scale,
        zorder=4.3,
        clip_on=False,
        in_layout=False,
        gid=HIGHLIGHT_GID,
        path_effects=halo,
    )
    squares.set_visible(False)
    # Names take a white text halo, not an opaque box, so they do not cut markers.
    names = tuple(_panel_note(axis, boxed=False) for _ in range(HIGHLIGHT_NAMES))
    return lines, rings, squares, names


def _show_highlight(
    artists: tuple[LineCollection, PathCollection, PathCollection, tuple[Annotation, ...]],
    segments: Sequence[np.ndarray],
    points: np.ndarray,
    first: int,
    second: int,
    names: Sequence[str] = (),
    distances: tuple[float, ...] = (10.0, 18.0, 28.0),
    unnamed_roles: tuple[str, ...] = (),
    narrow: bool = False,
) -> None:
    """Fill the highlight artists of one panel with design rows.

    Each ring takes the shape and line style of its role (:data:`_ROLE_STYLES`). Rings that
    coincide in this projection share one note, so names do not overprint. Each name is placed by
    :func:`_place_note`. A ring on a square (a trial on its target) is drawn larger, so both
    marks stay visible. An empty ring set and unused names stay hidden.

    Parameters
    ----------
    artists : tuple[LineCollection, PathCollection, PathCollection, tuple[Annotation, ...]]
        Lines, circles, squares, and name notes from :func:`_highlight_artists`.
    segments : Sequence[np.ndarray]
        Polylines in all coordinates, each shape (n_points, n_variables).
    points : np.ndarray
        Ringed designs, shape (n_rings, n_variables).
    first, second : int
        Coordinates of the panel.
    names : Sequence[str]
        Names of the first rings, in ring order, such as ``"target 1"`` or ``"6"``; unnamed
        rings are targets.
    distances : tuple[float, ...]
        Candidate distances in points between a ring and its name, nearest first (see
        :func:`_note_placement`).
    unnamed_roles : tuple[str, ...]
        Roles whose rings keep their style but get no note, for a small panel whose rings
        another panel names at the same positions.
    narrow : bool
        True, for the small panels of a one-column figure, lets each name try three lines and
        the panel corners (see :func:`_place_note`).
    """
    lines, rings, squares, notes = artists
    lines.set_segments([segment[:, [first, second]] for segment in segments])
    shown = np.asarray(points, dtype=np.float64).reshape(-1, points.shape[-1])
    # The role of each ring (from its name; unnamed rings are targets) sets its shape and
    # edge line style.
    roles = [
        _ring_role(names[index]) if index < len(names) else "target"
        for index in range(shown.shape[0])
    ]
    is_square = np.array([_ROLE_STYLES[role][0] == "s" for role in roles], dtype=bool)
    axis = rings.axes
    assert axis is not None
    spans = np.array([np.ptp(axis.get_xlim()), np.ptp(axis.get_ylim())])
    figure = axis.get_figure(root=True)
    # Agg-based canvases (every backend that saves images) provide a renderer.
    renderer = None if figure is None else getattr(figure.canvas, "get_renderer", lambda: None)()
    # The equal-aspect box is applied first, so the measured box is the drawn one.
    axis.apply_aspect()
    box = axis.get_window_extent(renderer)
    # The squares take half the ring area (see _highlight_artists).
    ring_area = 2.0 * float(squares.get_sizes()[0])
    ring_radius = 0.5 * float(np.sqrt(ring_area)) * axis.figure.dpi / 72.0
    ring_centers: np.ndarray = (
        axis.transData.transform(shown[:, [first, second]]) if shown.size else np.empty((0, 2))
    )

    def overlap(one: int, other: int) -> bool:
        """Return whether two rings overlap on the page: centers closer than one diameter."""
        return bool(np.hypot(*(ring_centers[one] - ring_centers[other])) < 2.0 * ring_radius)

    # Rings that overlap on the page share one note, so names do not overprint and two leaders
    # do not end at one spot: equal names count ("candidate (times 2)"), different names are
    # listed.
    groups: list[list[int]] = []
    for index in range(min(len(names), shown.shape[0])):
        if roles[index] in unnamed_roles:
            continue
        group = next((members for members in groups if overlap(members[0], index)), None)
        if group is None:
            groups.append([index])
        else:
            group.append(index)
    labels: list[tuple[str, int]] = []
    for members in groups:
        group_names = [names[index] for index in members]
        unique = list(dict.fromkeys(group_names))
        text = (
            rf"{unique[0]} ($\times {len(group_names)}$)"
            if len(unique) == 1 and len(group_names) > 1
            else _join_names(unique)
        )
        if "donor" in group_names and "r1" in names[: shown.shape[0]]:
            # A donor ring on its base member x_r1 hides the step arrow, so the note gives the
            # step from x_r1 to the donor vector in the two panel coordinates.
            donor, base = names.index("donor"), names.index("r1")
            if overlap(donor, base):
                step = shown[donor, [first, second]] - shown[base, [first, second]]
                text = f"r1, donor: step ({_signed(step[0])}, {_signed(step[1])})"
        labels.append((text, members[0]))
    # Each name takes the candidate position of lowest cost (see _place_note). The rings of the
    # panel are obstacles too: a name must not cover another ring.
    placed: list[Bbox] = [
        Bbox.from_extents(x - ring_radius, y - ring_radius, x + ring_radius, y + ring_radius)
        for x, y in ring_centers
    ]
    avoid = _marks_to_avoid(cast(Axes, axis))
    leaders: list[np.ndarray] = []
    for slot, note in enumerate(notes):
        if slot >= len(labels):
            note.set_visible(False)
            continue
        text, index = labels[slot]
        note.set_text(text)
        note.set_visible(True)
        xy = (float(shown[index, first]), float(shown[index, second]))
        _place_inward(note, xy)
        if renderer is not None:
            # Later names avoid this leader too.
            avoid = np.vstack(
                (
                    avoid,
                    _place_note(
                        note, renderer, box, placed, avoid, distances, narrow, leaders=leaders
                    ),
                )
            )
    _set_stage_offsets(rings, shown[~is_square], first, second)
    # A ring on a square (a trial on its target) is drawn larger, so a band of the ring shows
    # around the square corners and both marks stay visible.
    ring_points = shown[~is_square][:, [first, second]]
    square_points = shown[is_square][:, [first, second]]
    on_square = np.array(
        [
            bool(np.any(np.all(np.abs(square_points - point) <= 0.01 * spans, axis=1)))
            for point in ring_points
        ],
        dtype=bool,
    )
    rings.set_sizes(
        np.where(on_square, 2.0 * ring_area, ring_area) if on_square.size else [ring_area]
    )
    rings.set_linestyle(
        [_ROLE_STYLES[role][1] for role, square in zip(roles, is_square, strict=True) if not square]
        or ["solid"]
    )
    _set_stage_offsets(squares, shown[is_square], first, second)


CONNECTOR_WEIGHT = 0.2
"""Cost weight of a grey connector-line point under a note, relative to a marker."""

HIGHLIGHT_LINK_WEIGHT = 4.0
"""Cost weight of a highlight-link point under a note, relative to a marker.

A highlight link traces the decision that the panel shows, such as the parent of a child. A name
on this link hides that decision, so a link point costs more than a marker, and a name takes a
longer leader or a more crowded position before it covers the link.
"""


def _marks_to_avoid(axis: Axes, spacing: float = 4.0) -> np.ndarray:
    """Return display points of the marks that a note should not cover.

    Parameters
    ----------
    axis : Axes
        Stage panel whose marker sets and highlight lines are already set for the frame.
    spacing : float
        Distance in pixels between the points sampled along a line.

    Returns
    -------
    np.ndarray
        Shape (n_points, 3): display coordinates and a weight. Weight 1: the centers of the
        visible markers (rings excluded; they are boxes of their own) and points along the step
        and velocity arrows and the outline of the bounds, whose lines a note would hide. Weight
        :data:`HIGHLIGHT_LINK_WEIGHT`: points along the highlight links. Weight
        :data:`CONNECTOR_WEIGHT`: points along the grey connector lines, which a note may cross
        when no clear position exists.
    """
    points: list[np.ndarray] = []
    weights: list[np.ndarray] = []

    def add(samples: np.ndarray, weight: float) -> None:
        """Append display points, shape (n, 2), with one cost weight."""
        points.append(samples)
        weights.append(np.full(samples.shape[0], weight))

    for collection in axis.collections:
        if (
            isinstance(collection, PathCollection)
            and collection.get_visible()
            and collection.get_gid() != HIGHLIGHT_GID
            and np.asarray(collection.get_offsets()).size
        ):
            add(
                axis.transData.transform(np.asarray(collection.get_offsets(), dtype=np.float64)),
                1.0,
            )
    for collection in axis.collections:
        if isinstance(collection, Quiver) and collection.get_visible():
            # The step arrow of the highlighted design and the velocity arrows, from tail to
            # head, so a note does not sit on an arrow shaft.
            tails = np.asarray(collection.get_offsets(), dtype=np.float64).reshape(-1, 2)
            heads = tails + np.column_stack((collection.U, collection.V))
            for tail, head in zip(tails, heads, strict=True):
                path = axis.transData.transform(np.vstack((tail, head)))
                steps = max(2, int(np.hypot(*(path[1] - path[0])) / spacing) + 1)
                add(path[0] + np.linspace(0.0, 1.0, steps)[:, None] * (path[1] - path[0]), 1.0)
        if isinstance(collection, LineCollection) and collection.get_visible():
            weight = (
                HIGHLIGHT_LINK_WEIGHT if collection.get_gid() == HIGHLIGHT_GID else CONNECTOR_WEIGHT
            )
            for segment in collection.get_segments():
                path = axis.transData.transform(np.asarray(segment, dtype=np.float64))
                for start, stop in pairwise(path):
                    steps = max(2, int(np.hypot(*(stop - start)) / spacing) + 1)
                    add(start + np.linspace(0.0, 1.0, steps)[:, None] * (stop - start), weight)
    for patch in axis.patches:
        if patch.get_gid() == BOUNDS_GID and patch.get_visible():
            corners = patch.get_patch_transform().transform(
                np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
            )
            path = axis.transData.transform(corners)
            for start, stop in pairwise(path):
                steps = max(2, int(np.hypot(*(stop - start)) / spacing) + 1)
                add(start + np.linspace(0.0, 1.0, steps)[:, None] * (stop - start), 1.0)
    if not points:
        return np.empty((0, 3))
    return np.column_stack((np.vstack(points), np.concatenate(weights)))


def _place_note(
    note: Annotation,
    renderer: RendererBase,
    box: Bbox,
    placed: list[Bbox],
    avoid: np.ndarray,
    distances: tuple[float, ...] = (10.0, 18.0, 28.0),
    narrow: bool = False,
    leaders: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Place a note beside its point at the candidate position with the lowest cost.

    At each distance, the candidates are four diagonal positions, two centered positions (straight
    above and below), and four positions beside the vertical through the point. A list note
    (``"a, b"``) is also tried on one line per item, and another note of three or more words on
    two lines. A narrow note also tries three lines, and six positions at the edge of ``box``.

    Parameters
    ----------
    note : Annotation
        Note whose point (``xy``) and inward alignment are set.
    renderer : RendererBase
        Renderer of the figure.
    box : Bbox
        Display box of the panel; the note should stay inside it.
    placed : list[Bbox]
        Display boxes to avoid (rings, names placed before); the box of the note is appended.
    avoid : np.ndarray
        Shape (n_points, 3), display points and weights from :func:`_marks_to_avoid`.
    distances : tuple[float, ...]
        Offsets in points from the point to the text corner. The default keeps the leader shorter
        than about three label heights.
    narrow : bool
        True, for the small panels of a one-column figure, adds the narrower three-line text and
        the corners and edge centers of ``box``, where a crowded panel often has its only free
        room.
    leaders : list[np.ndarray] | None
        Leaders placed before, each shape (2, 2): start and end in display coordinates. The
        leader of the note is appended. None counts no leader crossings.

    Returns
    -------
    np.ndarray
        Shape (n, 3): points along the chosen leader (display coordinates, weight 1), which the
        caller adds to ``avoid``, so a later note does not cover this leader.

    Notes
    -----
    The cost of a position adds, in square pixels:

    - a very large cost for each pixel outside ``box``;
    - a hundred times (a thousand times for a narrow note) the area shared with ``placed``, each
      box widened by one character width, so two names never touch and read as one phrase; in a
      small panel, a leader across a name is the lesser defect;
    - ten times that weight again for the area shared with ``placed`` without the widening, so
      two texts never print over each other;
    - a marker footprint, times its weight, for each point of ``avoid`` under the text box
      widened by a marker radius, so the note does not hide data, touch a marker, or lie on a
      link;
    - a marker footprint for each part of the leader (sampled every 3 pixels, except its first
      12 pixels at the point) inside a box of ``placed``, so a leader does not cross another
      name;
    - a marker footprint for each point of ``avoid`` with weight 1 or more within a marker
      radius of these leader parts, so a leader does not run through a marker or along a link;
    - the overlap weight times one square text height for each crossing with one of
      ``leaders``, so two leaders do not form an X that swaps their names;
    - four marker footprints times the squared excess, in text heights, of a leader longer than
      three text heights, so a long leader does not read as a data line;
    - half the squared leader length, so a near position wins when the costs above are equal,
      and the reader can match the note to its point.
    """
    inward_h, inward_v = note.get_horizontalalignment(), note.get_verticalalignment()
    # (horizontal alignment, vertical alignment, horizontal offset, vertical offset) in points.
    options = [
        (
            horizontal,
            vertical,
            {"left": 1.0, "right": -1.0, "center": 0.0}[horizontal] * side,
            distance if vertical == "bottom" else -distance,
        )
        for distance in distances
        for vertical in (inward_v, _OTHER[inward_v])
        for horizontal, side in (
            (inward_h, distance),
            (_OTHER[inward_h], distance),
            ("center", 0.0),
            (inward_h, 3.0),
            (_OTHER[inward_h], 3.0),
        )
    ]
    one_line = note.get_text()
    texts = [one_line]
    if re.search(r", (?=[A-Za-z])", one_line):
        # A list of names breaks between names, not inside a numbered group such as
        # "members 1, 2" or a pair of numbers.
        texts.append(re.sub(r", (?=[A-Za-z])", ",\n", one_line))
    elif one_line.count(" ") >= 2 and "$" not in one_line:
        # A longer note breaks at the space nearest its middle (math text is never split).
        spaces = [index for index, character in enumerate(one_line) if character == " "]
        middle = min(spaces, key=lambda index: abs(index - len(one_line) / 2))
        texts.append(one_line[:middle] + "\n" + one_line[middle + 1 :])
    if narrow and len(texts) == 2 and "$" not in one_line:
        # A narrow panel also tries three lines: the longest line of the two-line text breaks
        # at the space nearest its middle.
        lines = texts[1].split("\n")
        longest = max(range(len(lines)), key=lambda index: len(lines[index]))
        line = lines[longest]
        spaces = [index for index, character in enumerate(line) if character == " "]
        if spaces:
            middle = min(spaces, key=lambda index: abs(index - len(line) / 2))
            lines[longest] = line[:middle] + "\n" + line[middle + 1 :]
            texts.append("\n".join(lines))
    dpi = note.figure.dpi if note.figure else 72.0
    pixels = float(note.get_fontsize()) * dpi / 72.0
    gap = 0.6 * pixels
    footprint = 5.0 * pixels**2
    # The radius of a population marker (about 2.7 points), so a text does not touch a marker.
    reach = 2.7 * dpi / 72.0
    overlap_weight = 1000.0 if narrow else 100.0
    # Marks and links that a leader must not run through (connector lines may be crossed).
    solid = avoid[avoid[:, 2] >= 1.0, :2]
    # The point of the note in display coordinates (notes use data coordinates for xy).
    axes = note.axes
    assert axes is not None
    point = axes.transData.transform(np.asarray(note.xy, dtype=np.float64))
    if narrow:
        # The text sits 2 pixels inside each corner of the panel box, or centered at its top
        # or bottom edge; the offsets are in points from the point of the note.
        scale = 72.0 / dpi
        edge_x = {"left": box.x0 + 2.0, "center": 0.5 * (box.x0 + box.x1), "right": box.x1 - 2.0}
        options += [
            (
                horizontal,
                vertical,
                (edge_x[horizontal] - point[0]) * scale,
                ((box.y0 + 2.0 if vertical == "bottom" else box.y1 - 2.0) - point[1]) * scale,
            )
            for horizontal in ("left", "center", "right")
            for vertical in ("bottom", "top")
        ]

    def apply(text: str, horizontal: str, vertical: str, x_offset: float, y_offset: float) -> None:
        """Set one candidate text, alignment, and offset in points of the note."""
        note.set_text(text)
        note.set_horizontalalignment(cast(Literal["left", "right", "center"], horizontal))
        note.set_verticalalignment(cast(Literal["top", "bottom"], vertical))
        note.set_position((x_offset, y_offset))

    best: tuple[float, str, str, str, float, float] | None = None
    for text, (horizontal, vertical, x_offset, y_offset) in (
        (text, option) for text in texts for option in options
    ):
        apply(text, horizontal, vertical, x_offset, y_offset)
        extent = _text_extent(note, renderer)
        outside = (
            max(0.0, box.x0 - extent.x0)
            + max(0.0, extent.x1 - box.x1)
            + max(0.0, box.y0 - extent.y0)
            + max(0.0, extent.y1 - box.y1)
        )
        wide = extent.padded(gap)
        shared = sum(
            max(0.0, min(wide.x1, other.x1) - max(wide.x0, other.x0))
            * max(0.0, min(wide.y1, other.y1) - max(wide.y0, other.y0))
            for other in placed
        )
        # Text on text (without the widening) costs ten times more again, so a note moves
        # away from a name before it covers a marker or takes a longer leader.
        collided = sum(
            max(0.0, min(extent.x1, other.x1) - max(extent.x0, other.x0))
            * max(0.0, min(extent.y1, other.y1) - max(extent.y0, other.y0))
            for other in placed
        )
        inside = (
            (avoid[:, 0] >= extent.x0 - reach)
            & (avoid[:, 0] <= extent.x1 + reach)
            & (avoid[:, 1] >= extent.y0 - reach)
            & (avoid[:, 1] <= extent.y1 + reach)
        )
        covered = float(np.sum(avoid[inside, 2]))
        # The leader runs from the point to the nearest point of the text box.
        end = np.clip(point, [extent.x0, extent.y0], [extent.x1, extent.y1])
        length = float(np.hypot(*(end - point)))
        samples = point + np.linspace(0.0, 1.0, max(2, int(length / 3.0) + 1))[:, None] * (
            end - point
        )
        samples = samples[np.hypot(*(samples - point).T) > 12.0]
        crossed = sum(
            int(
                np.count_nonzero(
                    (samples[:, 0] >= other.x0)
                    & (samples[:, 0] <= other.x1)
                    & (samples[:, 1] >= other.y0)
                    & (samples[:, 1] <= other.y1)
                )
            )
            for other in placed
        )
        # The marks within a marker radius of the leader beyond its first 12 pixels, each
        # counted once: the distance of each mark to that part of the leader.
        near_leader = 0
        if length > 12.0 and solid.size:
            start = point + (12.0 / length) * (end - point)
            along = end - start
            fraction = np.clip((solid - start) @ along / float(along @ along), 0.0, 1.0)
            nearest = start + fraction[:, None] * along
            near_leader = int(np.count_nonzero(np.hypot(*(solid - nearest).T) <= reach))
        crossings = sum(
            _segments_cross(point, end, other[0], other[1]) for other in (leaders or [])
        )
        excess = max(0.0, length - 3.0 * pixels) / pixels
        leader = float(np.hypot(x_offset, y_offset)) * dpi / 72.0
        cost = (
            1.0e6 * outside
            + overlap_weight * (shared + 10.0 * collided + pixels**2 * crossings)
            + footprint * (covered + crossed + near_leader + 4.0 * excess**2)
            + 0.5 * leader**2
        )
        if best is None or cost < best[0]:
            best = (cost, text, horizontal, vertical, x_offset, y_offset)
    assert best is not None
    apply(*best[1:])
    extent = _text_extent(note, renderer)
    placed.append(extent)
    end = np.clip(point, [extent.x0, extent.y0], [extent.x1, extent.y1])
    if leaders is not None:
        leaders.append(np.vstack((point, end)))
    steps = max(2, int(float(np.hypot(*(end - point))) / 3.0) + 1)
    leader = point + np.linspace(0.0, 1.0, steps)[:, None] * (end - point)
    return np.column_stack((leader, np.ones(steps)))


def _segments_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    """Return whether the segment from ``a`` to ``b`` properly crosses the one from ``c`` to ``d``.

    Segments that only touch at an end point (two leaders from one ring) do not cross.
    """

    def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        """Return the signed area of the triangle p, q, r (positive for a left turn)."""
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return (side(a, b, c) * side(a, b, d) < 0.0) and (side(c, d, a) * side(c, d, b) < 0.0)


def _flatten_artists(values: Iterable[object]) -> list[Artist]:
    """Return the artists of a panel dictionary once each, in panel order, with tuples unpacked.

    A stack-count note is followed by its end dot.
    """
    flat: list[Artist] = []
    for value in values:
        if isinstance(value, tuple):
            flat.extend(_flatten_artists(value))
        else:
            flat.append(cast(Artist, value))
            if isinstance(value, Annotation) and value in _STACK_DOTS:
                flat.append(_STACK_DOTS[value])
    return flat


STACK_TOLERANCE = 0.005
"""Distance, as a fraction of each plotted range, within which designs count as one stack."""

STACK_FOOTNOTE = (
    "stack counts: n ... here = n designs within 0.5 % of the axis range (or of the bound"
    " range, if shorter) of the most crowded point, in both coordinates"
)
"""Footnote of the stage figures that defines the stack counts once."""

RECOMBINATION_NOTE = (
    "recombination: each trial coordinate comes from the donor vector or from the target;"
    " at least one comes from the donor vector"
)
"""Footnote of the differential-evolution stage figures that states the binomial crossover rule.

The rule explains the target-to-trial links without the recorded crossover mask."""

DONOR_NOTE = r"donor vector: $x_{r1} + F\,(x_{r2} - x_{r3})$, projected onto the bounds"
"""Footnote of the differential-evolution stage figures that states the donor rule.

The projection onto the bounds can change the length and the direction of the step, so the step
arrow, which ends at the recorded donor vector, is not always F times the difference."""

STACK_FOOTNOTE_GID = "stage-stack-footnote"
"""Identifier of the footnote of a stage figure: the contour note and the stack-count note."""

_FOOTNOTE_LINES: WeakKeyDictionary[Figure, tuple[str, str]] = WeakKeyDictionary()
"""Notes (one sentence per line, the contour note first) and stack-count note of each figure.

The lines are not broken to the figure width; :func:`_set_footnote_text` breaks them."""


def _set_footnote_text(figure: Figure, lines: Sequence[str]) -> None:
    """Write the footnote of a population figure, each sentence broken to fit the figure width.

    With a renderer, the figure measures each line (:func:`wrap_note`), so no line passes the
    figure edges. Without one, the character estimate of :func:`_wrap_to_width` breaks them.
    An empty footnote hides and leaves the layout, so the panels take its space.

    Parameters
    ----------
    figure : Figure
        Population figure whose footnote text has the identifier :data:`STACK_FOOTNOTE_GID`.
    lines : Sequence[str]
        Footnote sentences, one per line; empty lines are left out.
    """
    sentences = [line for line in lines if line]
    renderer = getattr(figure.canvas, "get_renderer", lambda: None)()
    for text in figure.findobj(Text):
        if not (isinstance(text, Text) and text.get_gid() == STACK_FOOTNOTE_GID):
            continue
        if renderer is None:
            size = float(text.get_fontsize())
            width = 72.0 * figure.get_figwidth() - 12.0
            broken = [_wrap_to_width(sentence, width, size) for sentence in sentences]
        else:
            # A margin of 16 points keeps the widest line off the figure edges.
            width = figure.bbox.width - 16.0 * figure.dpi / 72.0
            broken = ["\n".join(wrap_note(sentence, text, width)) for sentence in sentences]
        text.set_text("\n".join(broken))
        text.set_visible(bool(broken))
        text.set_in_layout(bool(broken))


def _contour_note(options: Mapping[str, object] | None) -> str:
    """Return the footnote that explains the objective background of a population figure.

    Parameters
    ----------
    options : Mapping[str, object] | None
        Caller contour options. A caller ``cmap`` replaces the default shading, so the note then
        does not state which shade is low.

    Returns
    -------
    str
        The note, such as ``"shaded bands: objective contours, lighter = lower objective"``.
    """
    if options is not None and "cmap" in options:
        return "shaded bands: objective contours"
    return "shaded bands: objective contours, lighter = lower objective"


STACK_NOTE_GID = "stage-stack-note"
"""Identifier of a stack-count note in a stage panel."""


def _fit_stack_footnote(figure: Figure) -> None:
    """Drop the stack-count line from the footnote of a static stage figure that shows no count.

    A footnote without lines hides and leaves the layout, so the panels take its space.
    Animations keep the whole footnote, because a later frame can show a count.

    Parameters
    ----------
    figure : Figure
        Stage figure after its frame update.
    """
    texts = [text for text in figure.findobj(Text) if isinstance(text, Text)]
    shown = any(
        text.get_gid() == STACK_NOTE_GID and text.get_visible() and text.get_text()
        for text in texts
    )
    notes, stack = _FOOTNOTE_LINES.get(figure, ("", ""))
    _set_footnote_text(figure, [*notes.split("\n"), stack if shown else ""])


def _add_footnote(figure: Figure, note: str) -> None:
    """Append a note to the footnote of a population figure, before the stack-count definition.

    The title keeps the method and the highlighted decision only. Notes about how the panels are
    drawn (a connector sample, a zoom, a rule) go to the footnote in its smaller font. A
    one-column figure grows by the added lines, so its panels keep their size.

    Parameters
    ----------
    figure : Figure
        Population figure whose footnote text has the identifier :data:`STACK_FOOTNOTE_GID`.
    note : str
        One or more sentences, one per line; each breaks into lines that fit the figure width.
    """
    size = text_size("note")
    wrapped = _wrap_to_width(note, 72.0 * figure.get_figwidth() - 12.0, size)
    notes, stack = _FOOTNOTE_LINES.get(figure, ("", ""))
    _FOOTNOTE_LINES[figure] = ("\n".join(line for line in (notes, note) if line), stack)
    _set_footnote_text(figure, [*_FOOTNOTE_LINES[figure][0].split("\n"), stack])
    if figure in _UNTITLED_HEIGHTS:
        untitled, shaped = _UNTITLED_HEIGHTS[figure]
        added = (wrapped.count("\n") + 1) * 1.2 * size / 72.0
        _UNTITLED_HEIGHTS[figure] = (untitled + added, shaped)


_STACK_DOTS: WeakKeyDictionary[Annotation, Line2D] = WeakKeyDictionary()
"""End dot of each stack-count note, at the counted point."""


def _stack_text(axis: Axes) -> Annotation:
    """Create the hidden note that counts designs stacked on one point of a panel.

    Parameters
    ----------
    axis : Axes
        Stage panel.

    Returns
    -------
    Annotation
        Hidden dark text with a white outline and a leader that ends in a dot at the counted
        point, placed by :func:`_show_stack`.
    """
    note = axis.annotate(
        "",
        xy=(0.0, 0.0),
        xytext=(30.0, 30.0),
        textcoords="offset points",
        fontsize=text_size("text"),
        color=HIGHLIGHT_COLOR,
        # A white text halo, not a box, so the note covers no marker; a thin leader as for the
        # ring names, with a dark dot at the counted point, so the leader can be followed into a
        # dense cluster.
        path_effects=[withStroke(linewidth=2.5, foreground="white")],
        arrowprops={
            "arrowstyle": "-",
            "color": LEADER_COLOR,
            "linewidth": LEADER_WIDTH,
            "shrinkA": 1.0,
            "shrinkB": 0.0,
        },
        zorder=5.0,
        annotation_clip=False,
        gid=STACK_NOTE_GID,
    )
    note.set_visible(False)
    (dot,) = axis.plot(
        [],
        [],
        linestyle="None",
        marker="o",
        markersize=2.6,
        markerfacecolor=NEUTRAL_COLOR,
        markeredgecolor="white",
        markeredgewidth=0.5,
        zorder=5.0,
        clip_on=False,
        visible=False,
    )
    _STACK_DOTS[note] = dot
    return note


def _show_stack(
    note: Annotation,
    groups: Sequence[tuple[str, np.ndarray]],
    first: int,
    second: int,
    ranges: np.ndarray,
    distances: tuple[float, ...] = (12.0, 20.0, 28.0),
    narrow: bool = False,
) -> None:
    """Count the designs that stack on the most crowded point of a panel.

    The note states how many designs of each named set lie there, for example ``"74 kept, 26
    discarded here"``. It sits a short way from the point, first toward the panel corner with the
    fewest markers, joined to it by a thin leader with a dot at the point. It stays hidden when no
    point holds at least 3 designs and 5 percent of all designs.

    Parameters
    ----------
    note : Annotation
        Note from :func:`_stack_text`.
    groups : Sequence[tuple[str, np.ndarray]]
        Named design sets, each shape (n_designs, n_variables), such as ``("kept", ...)``.
    first, second : int
        Coordinates of the panel.
    ranges : np.ndarray
        Shape (n_variables,), the bound range (upper minus lower bound) of each design variable.
    distances : tuple[float, ...]
        Candidate distances in points between the stack and its note, nearest first (see
        :func:`_note_placement`).
    narrow : bool
        True, for the small panels of a one-column figure, lets the note try three lines and the
        panel corners (see :func:`_place_note`).

    Notes
    -----
    "Here" means within :data:`STACK_TOLERANCE` of the bound range (of the axis range, where the
    axis is zoomed to a shorter range), in both plotted coordinates, of the design with the most
    such neighbors. The count describes this projection: designs that
    coincide here can differ in the other coordinates. A count of neighbors within a distance,
    unlike a count of grid cells, does not split a stack that lies on a cell edge, and it does
    not depend on the panel layout.
    """
    axis = note.axes
    assert axis is not None
    dot = _STACK_DOTS.get(note)
    if dot is not None:
        dot.set_visible(False)
    projected = [
        np.asarray(points, dtype=np.float64).reshape(-1, points.shape[-1])[:, [first, second]]
        for _, points in groups
    ]
    stacked = np.vstack(projected) if projected else np.empty((0, 2))
    if stacked.shape[0] == 0:
        note.set_visible(False)
        return
    # The tolerance is a fraction of the bound range of each plotted coordinate, so a count does
    # not depend on the axis limits; on a zoomed axis (shorter than the bound range) it is a
    # fraction of the axis range, so designs drawn apart are not counted as one stack. The
    # design with the most neighbors within the tolerance on both axes marks the stack.
    spans = np.array([np.ptp(axis.get_xlim()), np.ptp(axis.get_ylim())], dtype=np.float64)
    tolerance = np.maximum(
        STACK_TOLERANCE
        * np.minimum(np.asarray(ranges, dtype=np.float64)[[first, second]], np.abs(spans)),
        np.finfo(float).tiny,
    )
    # Neighbor counts in blocks of rows, so the memory stays bounded (about two million
    # pairs per block) also for large populations; the time grows with the square of the count.
    count = stacked.shape[0]
    block = max(1, 2_000_000 // count)
    neighbors = np.concatenate(
        [
            np.all(
                np.abs(stacked[start : start + block, None, :] - stacked[None, :, :]) <= tolerance,
                axis=2,
            ).sum(axis=1)
            for start in range(0, count, block)
        ]
    )
    best = int(np.argmax(neighbors))
    if neighbors[best] < max(3, 0.05 * stacked.shape[0]):
        note.set_visible(False)
        return
    parts = []
    for (name, _), points in zip(groups, projected, strict=True):
        count = int(np.count_nonzero(np.all(np.abs(points - stacked[best]) <= tolerance, axis=1)))
        if count:
            parts.append(f"{count} {name}")
    center = stacked[np.all(np.abs(stacked - stacked[best]) <= tolerance, axis=1)].mean(axis=0)
    # The count sits in the panel corner with the fewest markers (a corner zone of 65 % of
    # the width and 20 % of the height), joined to the stack by a thin leader, so it covers
    # no marker if any corner is free.
    (x_low, x_high), (y_low, y_high) = axis.get_xlim(), axis.get_ylim()
    markers = np.vstack(
        [
            np.asarray(collection.get_offsets(), dtype=np.float64).reshape(-1, 2)
            for collection in axis.collections
            if isinstance(collection, PathCollection) and collection.get_visible()
        ]
        or [np.empty((0, 2))]
    )
    # Highlighted rings weigh 100 markers: the box must never cover them.
    weights = np.concatenate(
        [
            np.full(
                np.asarray(collection.get_offsets()).reshape(-1, 2).shape[0],
                100.0 if collection.get_gid() == HIGHLIGHT_GID else 1.0,
            )
            for collection in axis.collections
            if isinstance(collection, PathCollection) and collection.get_visible()
        ]
        or [np.empty(0)]
    )
    relative = (markers - [x_low, y_low]) / [x_high - x_low, y_high - y_low]
    corners = []
    for right in (False, True):
        for top in (True, False):
            # The zone is wider than the box usually is, so a mark beside its end counts.
            in_x = relative[:, 0] >= 0.35 if right else relative[:, 0] <= 0.65
            in_y = relative[:, 1] >= 0.80 if top else relative[:, 1] <= 0.20
            corners.append((float(np.sum(weights[in_x & in_y])), right, top))
    _, right, top = min(corners, key=lambda item: item[0])
    # The note sits a short way from the stack, first toward the emptiest corner, at the
    # position that overlaps the ring names and highlighted marks least.
    note.xy = (float(center[0]), float(center[1]))
    note.set_position((16.0 if right else -16.0, 16.0 if top else -16.0))
    note.set_horizontalalignment("left" if right else "right")
    note.set_verticalalignment("bottom" if top else "top")
    note.set_text(", ".join(parts) + " here")
    note.set_visible(True)
    if dot is not None:
        dot.set_data([float(center[0])], [float(center[1])])
        dot.set_visible(True)
    figure = axis.get_figure(root=True)
    renderer = None if figure is None else getattr(figure.canvas, "get_renderer", lambda: None)()
    if renderer is not None:
        obstacles = [
            _text_extent(other, renderer)
            for other in axis.texts
            if isinstance(other, Annotation)
            and other is not note
            and other.get_visible()
            and other.get_text()
        ]
        for collection in axis.collections:
            if isinstance(collection, PathCollection) and collection.get_gid() == HIGHLIGHT_GID:
                radius = 0.5 * float(np.sqrt(collection.get_sizes()[0])) * axis.figure.dpi / 72.0
                for x, y in axis.transData.transform(
                    np.asarray(collection.get_offsets()).reshape(-1, 2)
                ):
                    obstacles.append(
                        Bbox.from_extents(x - radius, y - radius, x + radius, y + radius)
                    )
        axis.apply_aspect()
        # The leaders of the ring names are marks too, so the count does not cover or cross them.
        leaders = [np.empty((0, 3))]
        segments: list[np.ndarray] = []
        for other in axis.texts:
            if (
                isinstance(other, Annotation)
                and other is not note
                and other.get_visible()
                and other.get_text()
                and other.arrow_patch is not None
            ):
                point = axis.transData.transform(np.asarray(other.xy, dtype=np.float64))
                extent = _text_extent(other, renderer)
                end = np.clip(point, [extent.x0, extent.y0], [extent.x1, extent.y1])
                steps = max(2, int(float(np.hypot(*(end - point))) / 3.0) + 1)
                line = point + np.linspace(0.0, 1.0, steps)[:, None] * (end - point)
                leaders.append(np.column_stack((line, np.ones(steps))))
                segments.append(np.vstack((point, end)))
        _place_note(
            note,
            renderer,
            axis.get_window_extent(renderer),
            obstacles,
            np.vstack((_marks_to_avoid(cast(Axes, axis)), *leaders)),
            distances,
            narrow,
            segments,
        )


def _highlight_step(axis: Axes) -> Quiver:
    """Create the empty black arrow of a highlighted step in a panel.

    Parameters
    ----------
    axis : Axes
        Stage panel.

    Returns
    -------
    Quiver
        One zero-length arrow in data units above the population; the frame callback sets its
        start and its displacement.
    """
    return axis.quiver(
        [0.0],
        [0.0],
        [0.0],
        [0.0],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color=HIGHLIGHT_COLOR,
        width=0.010,
        headwidth=3.6,
        headlength=4.2,
        headaxislength=3.8,
        zorder=4.25,
        gid=HIGHLIGHT_GID,
    )


def _set_step(step: Quiver, start: np.ndarray, end: np.ndarray, ring_area: float) -> None:
    """Draw a highlighted step arrow from ``start`` to the edge of the ring at ``end``.

    The head ends at the ring edge, past its white halo, so the ring does not hide the direction.
    A step shorter than the ring radius plus 10 pixels keeps its full length.

    Parameters
    ----------
    step : Quiver
        Arrow from :func:`_highlight_step`.
    start, end : np.ndarray
        Start and end of the step in the panel coordinates, shape (2,).
    ring_area : float
        Area in square points of the ring at ``end``.
    """
    axis = step.axes
    assert axis is not None
    axis.apply_aspect()
    tail, head = axis.transData.transform(np.vstack((start, end)).astype(np.float64))
    length = float(np.hypot(*(head - tail)))
    dpi = axis.figure.dpi
    # The ring radius and half the 3.5-point halo of the rings.
    cut = (0.5 * float(np.sqrt(ring_area)) + 1.75) * dpi / 72.0
    if np.isfinite(length) and length > cut + 10.0:
        end = axis.transData.inverted().transform(head - (head - tail) * cut / length)
    step.set_offsets(np.reshape(start, (1, 2)))
    step.set_UVC([end[0] - start[0]], [end[1] - start[1]])


def _step_symbol(text_scale: float) -> Line2D:
    """Return the legend symbol of a highlighted step arrow, scaled with the legend text."""
    return Line2D(
        [],
        [],
        linestyle="None",
        marker=r"$\rightarrow$",
        markersize=16.0 * text_scale,
        color=HIGHLIGHT_COLOR,
    )


def _highlight_symbol(linestyle: LineStyleType = "solid", linewidth: float = 1.4) -> Line2D:
    """Return a dark legend line that copies the highlight connectors.

    Parameters
    ----------
    linestyle : LineStyleType
        Line style of the connectors.
    linewidth : float
        Line width of the connectors in points.

    Returns
    -------
    Line2D
        Empty line with the highlight color, style, and width.
    """
    return Line2D([], [], color=HIGHLIGHT_COLOR, linewidth=linewidth, linestyle=linestyle)


def _stage_row_legends(
    axes: Sequence[Axes],
    titles: Sequence[str],
    entries: Sequence[tuple[list[Artist], list[str]]],
) -> None:
    """Place the legends of a row of stage panels with equal heights.

    Shorter legends get transparent rows at the end, so the panel tops and the stage names line
    up.

    Parameters
    ----------
    axes : Sequence[Axes]
        Stage panels of the first pair row, in stage order.
    titles : Sequence[str]
        Stage names, the legend headings.
    entries : Sequence[tuple[list[Artist], list[str]]]
        Legend symbols and texts of each panel.
    """
    rows = max(len(handles) for handles, _ in entries)
    for axis, title, (handles, labels) in zip(axes, titles, entries, strict=True):
        padding = rows - len(handles)
        legend = _legend_above(
            axis,
            [
                *handles,
                *(Line2D([], [], linestyle="None", gid=LEGEND_PADDING_GID) for _ in range(padding)),
            ],
            # A padding row holds a full-height text, made transparent, so every row has the
            # same height.
            [*labels, *(["padding"] * padding)],
            title=title,
            max_columns=1,
        )
        if legend is not None and padding:
            for text in legend.get_texts()[-padding:]:
                text.set_alpha(0.0)


def _short_title(title: str) -> str:
    """Return the one-column heading of a stage: without the donor rule, "survivors" shortened."""
    return title.split(": $")[0].replace("survivor selection", "survivors")


_SHARED_LEGENDS: WeakKeyDictionary[
    Figure, tuple[Axes, Sequence[tuple[list[Artist], list[str]]], Sequence[str], ColumnLayout]
] = WeakKeyDictionary()
"""Inputs of the shared stage legend of each one-column figure, for :func:`_show_shown_entries`."""


def _show_shown_entries(figure: Figure) -> None:
    """Rebuild the shared stage legend of a static figure with the entries that the frame shows.

    A static figure lists no symbol without a mark, so the legend explains only what the panels
    draw. Animations keep the legend of all entries.

    Parameters
    ----------
    figure : Figure
        Stage figure after its frame update; a figure without a shared legend is unchanged.
    """
    if figure in _SHARED_LEGENDS:
        _stage_shared_legend(*_SHARED_LEGENDS[figure], shown_only=True)


def _stage_shared_legend(
    axis: Axes,
    entries: Sequence[tuple[list[Artist], list[str]]],
    titles: Sequence[str],
    layout: ColumnLayout,
    *,
    shown_only: bool = False,
) -> None:
    """Place one legend for all stage panels above the grid, in one group per stage.

    A one-column figure has no room for a legend above each stage panel. One legend in two
    columns then holds one group per stage, headed by the stage heading and placed as the panels
    are: stages 1 and 3 in the left column, stages 2 and 4 in the right column. Each entry appears
    once, in the group of the first stage that uses it, so a grey line reads with the stage that
    draws it. The population member, which differential evolution also calls the target vector,
    has one entry.

    Parameters
    ----------
    axis : Axes
        A panel of the grid; the legend goes to its subfigure.
    entries : Sequence[tuple[list[Artist], list[str]]]
        Legend symbols and texts of each stage panel, in stage order (four stages).
    titles : Sequence[str]
        Stage headings, in stage order.
    layout : ColumnLayout
        Print width; a merged entry breaks into lines as :func:`_entry_labels` does.
    shown_only : bool
        True leaves out the entries whose artist shows nothing in the current frame and
        replaces the legend of an earlier call.
    """
    container = axis.get_figure(root=False)
    root = axis.get_figure(root=True)
    assert container is not None and root is not None
    _SHARED_LEGENDS[root] = (axis, entries, titles, layout)
    # A rebuilt legend keeps the current entry texts, such as the survivor counts of the frame
    # ("member kept: 3"), found by the entry name before the colon.
    current: dict[str, str] = {}
    for old in list(container.legends):
        for text in old.get_texts():
            current[" ".join(text.get_text().split(":")[0].split())] = text.get_text()
        old.remove()
    seen: set[str] = set()
    groups: list[list[tuple[Artist, str]]] = []
    for title, (stage_handles, stage_labels) in zip(titles, entries, strict=True):
        group: list[tuple[Artist, str]] = [
            (Line2D([], [], linestyle="None", gid=LEGEND_PADDING_GID), _short_title(title))
        ]
        for handle, label in zip(stage_handles, stage_labels, strict=True):
            if shown_only and not _artist_has_data(handle):
                continue
            if shown_only:
                label = current.get(" ".join(label.split()), label)
            plain = label.replace("\n", " ")
            if plain == "target vector" and "population member" in seen:
                continue
            if plain not in seen:
                seen.add(plain)
                group.append((handle, label))
        groups.append(group)
    if "target vector" in {label for _, stage_labels in entries for label in stage_labels}:
        # One grey ring: every population member is the target vector of its own trial.
        merged = _entry_labels(["population member (target vector)"], layout)[0]
        groups = [
            [(handle, merged if label == "population member" else label) for handle, label in group]
            for group in groups
        ]

    def height(group: Sequence[tuple[Artist, str]]) -> float:
        """Return the height of a group in font sizes: 1.2 per line and 0.5 between entries."""
        return sum(1.2 * (label.count("\n") + 1) + 0.5 for _, label in group)

    padding = 1.7
    columns: list[list[tuple[Artist, str]]] = [[], []]
    # The groups of one panel row start on one legend row: the shorter group gets padding rows.
    for row in range(0, len(groups), 2):
        pair = groups[row : row + 2] + [[]] * (2 - len(groups[row : row + 2]))
        extra = [0, 0]
        while True:
            gap = height(pair[0]) + padding * extra[0] - height(pair[1]) - padding * extra[1]
            shorter = 0 if gap < 0 else 1
            if abs(gap) <= 0.5 * padding or not pair[shorter]:
                break
            extra[shorter] += 1
        for side in (0, 1):
            columns[side] += (
                pair[side]
                + [(Line2D([], [], linestyle="None", gid=LEGEND_PADDING_GID), "padding")]
                * extra[side]
            )
    # Both columns hold one number of entries, so the legend fills them top to bottom.
    rows = max(len(column) for column in columns)
    for column in columns:
        column += [(Line2D([], [], linestyle="None", gid=LEGEND_PADDING_GID), "padding")] * (
            rows - len(column)
        )
    # Padding rows at the end of both columns align nothing; they would leave an empty band
    # between the legend and the panels.
    while all(column and column[-1][1] == "padding" for column in columns):
        for column in columns:
            column.pop()
    ordered = columns[0] + columns[1]
    legend = _figure_legend_above(
        container, [handle for handle, _ in ordered], [label for _, label in ordered], max_columns=2
    )
    headings = {_short_title(title) for title in titles}
    for text in legend.get_texts():
        if text.get_text() == "padding":
            text.set_alpha(0.0)
        elif text.get_text() in headings:
            # An italic heading reads as the title of its group, not as an entry.
            text.set_fontstyle("italic")


def _member(size: float, *, color: object = "#8C8C8C", line_scale: float = 1.0) -> dict[str, Any]:
    """Return the scatter options of a population member: an open circle.

    Parameters
    ----------
    size : float
        Marker area in square points.
    color : object
        Edge color.
    line_scale : float
        Factor on the edge width of 1 point.

    Returns
    -------
    dict[str, object]
        Scatter options.
    """
    return {
        "marker": "o",
        "s": size,
        "facecolors": "none",
        "edgecolors": color,
        "linewidths": 1.0 * line_scale,
    }


def _filled(
    marker: str, size: float, color: str, *, edge: object = "white", line_scale: float = 1.0
) -> dict[str, Any]:
    """Return the scatter options of a filled marker of one series.

    Parameters
    ----------
    marker : str
        Matplotlib marker shape.
    size : float
        Marker area in square points.
    color : str
        Face color.
    edge : object
        Edge color; light item colors take a darker edge.
    line_scale : float
        Factor on the edge width of 0.6 points.

    Returns
    -------
    dict[str, object]
        Scatter options.
    """
    return {
        "marker": marker,
        "s": size,
        "color": color,
        "edgecolors": edge,
        "linewidths": 0.6 * line_scale,
    }


def _fate(marker: str, size: float, *, kept: bool, line_scale: float = 1.0) -> dict[str, Any]:
    """Return the marker of a survivor decision: green filled if kept, red open if discarded.

    Parameters
    ----------
    marker : str
        Shape of the role: a circle for a population member and a triangle for a candidate.
    size : float
        Marker area in square points.
    kept : bool
        True for a design that enters the next population.
    line_scale : float
        Factor on the edge widths (0.6 points kept, 1.3 points discarded).

    Returns
    -------
    dict[str, object]
        Scatter options. The fill repeats the decision, so it survives grayscale.
    """
    if kept:
        # Kept designs lie on top, so discarded neighbors do not hide them.
        return {
            "marker": marker,
            "s": size,
            "color": GOOD_COLOR,
            "edgecolors": "white",
            "linewidths": 0.6 * line_scale,
            "zorder": 3.4,
        }
    return {
        "marker": marker,
        "s": size,
        "facecolors": "none",
        "edgecolors": BAD_COLOR,
        "linewidths": 1.3 * line_scale,
    }


def _resolve_population_stage(
    stage: PopulationStage, frames: Sequence[PopulationIteration]
) -> PopulationStage:
    """Validate a stage request and resolve ``"auto"`` from the first retained record.

    Parameters
    ----------
    stage : PopulationStage
        ``"auto"``, ``"none"``, ``"differential_evolution"``, ``"genetic_algorithm"``, or
        ``"particle_swarm"``, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.
    frames : Sequence[PopulationIteration]
        Nonempty retained generation records.

    Returns
    -------
    PopulationStage
        Resolved stage; ``"auto"`` becomes the stage of the record type, or ``"none"``.

    Raises
    ------
    ValueError
        The stage name is not supported.
    TypeError
        An explicit algorithm stage does not match the record type.
    """
    supported: tuple[PopulationStage, ...] = (
        "auto",
        "none",
        "differential_evolution",
        "genetic_algorithm",
        "particle_swarm",
    )
    stage = parse_choice(stage, supported, name="stage")
    record = frames[0]
    if stage == "auto":
        if isinstance(record, DifferentialEvolutionIteration):
            return "differential_evolution"
        if isinstance(record, GeneticIteration):
            return "genetic_algorithm"
        if isinstance(record, ParticleSwarmIteration):
            return "particle_swarm"
        return "none"
    expected = {
        "differential_evolution": DifferentialEvolutionIteration,
        "genetic_algorithm": GeneticIteration,
        "particle_swarm": ParticleSwarmIteration,
    }
    if stage != "none" and not isinstance(record, expected[stage]):
        raise TypeError(f"the {stage} stage requires a matching population iteration trace.")
    return stage


def _stage_panels(
    result: PopulationOptimizationResult,
    frames: Sequence[PopulationIteration],
    stage: PopulationStage,
    names: tuple[str, ...],
    styles: ProgressStyleOptions,
    *,
    show_contour: bool,
    landscape: _LandscapeSettings,
    include_legend: bool,
    use_design_space_as_axis_limits: bool,
    show_grid: bool | str,
    number_of_rows: int | None,
    number_of_columns: int | None,
    selected_pairs: Sequence[tuple[int, int]] | None = None,
    column: FigureColumn = "full",
) -> tuple[Figure, tuple[Axes, ...], FrameUpdate]:
    """Create the algorithm-stage figure of one population optimizer and its frame callback.

    Differential evolution and the genetic algorithm give each pair a row of four stage panels,
    and a single pair (for example the only pair of two variables) a two-by-two grid; particle
    swarm gives each pair one panel. Without ``selected_pairs``,
    a staged figure shows at most :data:`MAX_STAGE_PAIR_ROWS` pairs and a particle-swarm figure at
    most :data:`MAX_SWARM_PANELS`; the title then names how many pairs it shows.

    The one-column layout has at most two panels side by side. Each pair of a staged figure takes
    a two-by-two grid of its four stages, and a particle-swarm figure at most two columns. Without
    ``selected_pairs``, it shows at most :data:`SINGLE_COLUMN_PANELS` panels. Text, lines, and
    markers take the scales of the layout, and the title, footnote, and long legend
    entries break into lines that fit the width.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result with retained generation records.
    frames : Sequence[PopulationIteration]
        Retained generation records, in history order.
    stage : PopulationStage
        Resolved stage: ``"differential_evolution"``, ``"genetic_algorithm"``, or
        ``"particle_swarm"``.
    names : tuple[str, ...]
        One axis label per design variable.
    styles : ProgressStyleOptions
        Marker, line, arrow, and contour styles.
    show_contour : bool
        True draws objective contours. Contours apply only to two-variable problems.
    landscape : _LandscapeSettings
        Checked contour resolution, cap, batch size, and prepared grid.
    include_legend : bool
        True adds the legends.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits; False uses the observed populations.
    show_grid : bool | str
        Grid switch, or ``"minor"`` for major and minor grid lines.
    number_of_rows, number_of_columns : int | None
        Particle-swarm panel grid; None derives a nearly square grid.
    selected_pairs : Sequence[tuple[int, int]] | None
        Zero-based coordinate pairs to show, or None for the first pairs. The rules are those
        of :func:`~designoptpy.point.plotting.plot_population_progress`.
    column : {"full", "single"}
        Print width. Call the function inside ``figure_style(column=column)``, so that the text
        sizes match.

    Returns
    -------
    tuple[Figure, tuple[Axes, ...], FrameUpdate]
        Figure, panel axes in row order, and the frame callback.

    Raises
    ------
    ValueError
        A grid size is given for a stage other than particle swarm, the grid is too small, a
        one-column particle-swarm grid has more than two columns, ``selected_pairs`` is empty or
        holds a pair that is not two distinct in-range integer coordinates (for example
        ``(0.7, 1)``, ``(True, 2)``, or ``(0, 1, 2)``), ``column`` is not a listed name, or the
        contours need more grid points than the landscape cap. The checks of the grid, the
        pairs, and the column run before the figure exists; the landscape cap is checked before
        the first callback.
    """
    layout = column_layout(column)
    full_width = _is_full_width(layout)
    dimension = result.problem.bounds.dimension
    all_pairs = tuple(combinations(range(dimension), 2))
    cap = MAX_SWARM_PANELS if stage == "particle_swarm" else MAX_STAGE_PAIR_ROWS
    if not full_width:
        # A staged pair fills four panels; a particle-swarm pair one.
        cap = SINGLE_COLUMN_PANELS if stage == "particle_swarm" else SINGLE_COLUMN_PANELS // 4
    if selected_pairs is None:
        pairs = all_pairs[:cap]
        shown = (
            ""
            if len(pairs) == len(all_pairs)
            else f", first {len(pairs)} of {len(all_pairs)} coordinate pairs"
        )
    else:
        # Check the entries before any conversion: ``int(0.7)`` and ``int(True)`` would
        # silently select another pair. A Boolean is an ``int`` subclass, so it is excluded
        # by name. The rule and the message are those of ``plot_objective_value_progress_nd``.
        selected = tuple(selected_pairs)
        if not selected or any(
            len(pair) != 2
            or any(
                isinstance(index, bool)
                or not isinstance(index, (int, np.integer))
                or not 0 <= index < dimension
                for index in pair
            )
            or pair[0] == pair[1]
            for pair in selected
        ):
            raise ValueError(
                "selected_pairs must contain distinct valid zero-based coordinate pairs."
            )
        pairs = tuple((int(first), int(second)) for first, second in selected)
        shown = (
            ""
            if len(pairs) == len(all_pairs)
            else f", {len(pairs)} selected of {len(all_pairs)} coordinate pairs"
        )
    if stage == "particle_swarm":
        if not full_width and number_of_rows is None and number_of_columns is None:
            # One column holds two panels side by side.
            number_of_columns = min(2, len(pairs))
        number_rows, number_columns = _stage_layout(len(pairs), number_of_rows, number_of_columns)
        if not full_width and number_columns > 2:
            # Three or more square panels side by side do not fit 3.4 inches: the constrained
            # layout shrinks them to almost nothing.
            raise ValueError(
                "At one column, the particle-swarm grid has at most two columns; "
                f"got {number_columns}."
            )
        axis_pairs: tuple[tuple[int, int] | None, ...] = tuple(
            pairs[index] if index < len(pairs) else None
            for index in range(number_rows * number_columns)
        )
    else:
        if number_of_rows is not None or number_of_columns is not None:
            raise ValueError(
                "number_of_rows and number_of_columns apply to the particle-swarm stage only."
            )
        # One row of four square stage panels per pair, so the panels read left to right in
        # stage order. A single pair takes a two-by-two grid of larger panels: one row of four
        # would be wider than 2:1. At one column every pair does, one grid below the other.
        if not full_width:
            number_rows, number_columns = 2 * len(pairs), 2
        elif len(pairs) == 1:
            number_rows, number_columns = 2, 2
        else:
            number_rows, number_columns = len(pairs), 4
        axis_pairs = tuple(pairs[index // 4] for index in range(4 * len(pairs)))
    panel_titles = _STAGE_TITLES[stage]
    if not full_width:
        # At one column, the donor-panel heading leaves out the donor rule, which is wider than
        # the panel; the footnote states the rule. "4. survivor selection" is wider than its
        # panel, so it reads "4. survivors".
        panel_titles = tuple(_short_title(title) for title in panel_titles)
    figure, axes = _create_stage_axes(
        result,
        axis_pairs,
        names,
        panel_titles,
        number_rows=number_rows,
        number_columns=number_columns,
        show_contour=show_contour,
        landscape=landscape,
        show_grid=show_grid,
        use_design_space_as_axis_limits=use_design_space_as_axis_limits,
        styles=styles,
        include_legend=include_legend,
        # At one column, the four stage legends would leave the panels little height, so one
        # legend above the grid lists each entry once.
        shared_legend=stage == "particle_swarm" or not full_width,
        layout=layout,
    )
    caption = f"{_STAGE_NAMES[stage]}{shown}"
    if stage == "differential_evolution":
        update = _differential_evolution_stage_update(
            result,
            cast(Sequence[DifferentialEvolutionIteration], frames),
            figure,
            axes,
            pairs,
            styles,
            include_legend,
            caption,
            layout,
        )
    elif stage == "genetic_algorithm":
        update = _genetic_algorithm_stage_update(
            result,
            cast(Sequence[GeneticIteration], frames),
            figure,
            axes,
            pairs,
            styles,
            include_legend,
            caption,
            layout,
        )
    else:
        # Velocity arrows keep their directions only with equal scaling of both coordinates.
        for axis in axes:
            if axis.axison:
                axis.set_aspect("equal", adjustable="box")
        update = _particle_swarm_stage_update(
            result,
            cast(Sequence[ParticleSwarmIteration], frames),
            figure,
            axes,
            pairs,
            styles,
            include_legend,
            caption,
            layout,
        )
    return figure, axes, update


def _stage_layout(
    pair_count: int, number_of_rows: int | None, number_of_columns: int | None
) -> tuple[int, int]:
    """Resolve the subplot grid for one panel per variable pair.

    Without sizes, the grid is nearly square, with ``ceil(sqrt(pair_count))`` rows. Square
    (equal-scaled) panels under a legend band fill a portrait figure better than a landscape
    one, so six panels take three rows of two. With one size, the other one holds every pair.

    Parameters
    ----------
    pair_count : int
        Positive number of panels.
    number_of_rows, number_of_columns : int | None
        Positive grid sizes, or None to derive them.

    Returns
    -------
    tuple[int, int]
        Rows and columns with ``rows * columns >= pair_count``.

    Raises
    ------
    TypeError
        A size is not an integer.
    ValueError
        A size is not positive, or the grid has fewer cells than ``pair_count``.
    """
    for name, value in (
        ("number_of_rows", number_of_rows),
        ("number_of_columns", number_of_columns),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, np.integer))
        ):
            raise TypeError(f"{name} must be an integer when supplied.")
        if value is not None and int(value) < 1:
            raise ValueError(f"{name} must be positive.")
    if number_of_rows is None and number_of_columns is None:
        rows = int(np.ceil(np.sqrt(pair_count)))
        columns = int(np.ceil(pair_count / rows))
    elif number_of_rows is None:
        columns = int(cast(int, number_of_columns))
        rows = int(np.ceil(pair_count / columns))
    elif number_of_columns is None:
        rows = int(number_of_rows)
        columns = int(np.ceil(pair_count / rows))
    else:
        rows, columns = int(number_of_rows), int(number_of_columns)
    if rows * columns < pair_count:
        raise ValueError("the requested subplot grid cannot hold every pair of design variables.")
    return rows, columns


def _create_stage_axes(
    result: PopulationOptimizationResult,
    axis_pairs: Sequence[tuple[int, int] | None],
    names: tuple[str, ...],
    panel_titles: Sequence[str],
    *,
    number_rows: int,
    number_columns: int,
    show_contour: bool,
    landscape: _LandscapeSettings,
    show_grid: bool | str,
    use_design_space_as_axis_limits: bool,
    styles: ProgressStyleOptions,
    include_legend: bool,
    shared_legend: bool = False,
    layout: ColumnLayout = COLUMN_LAYOUTS["full"],
) -> tuple[Figure, tuple[Axes, ...]]:
    """Create, label, and optionally contour every panel of a stage figure.

    Cells without a coordinate pair are hidden. A two-variable problem evaluates one landscape
    grid per distinct pair, and the summed points are checked against the landscape cap before
    the first callback. A prepared grid serves every pair, transposed for the swapped pair.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result that supplies bounds, populations, and the plotted scalar.
    axis_pairs : Sequence[tuple[int, int] | None]
        Coordinate pair of each grid cell in row order; None hides the cell.
    names : tuple[str, ...]
        One axis label per design variable.
    panel_titles : Sequence[str]
        Titles of the first panels; extra panels have no title. With a legend, the legend above
        the panel carries the title instead.
    number_rows, number_columns : int
        Positive grid size.
    show_contour : bool
        True draws objective contours. Contours apply only to two-variable problems.
    landscape : _LandscapeSettings
        Checked contour resolution, cap, batch size, and prepared grid.
    show_grid : bool | str
        Grid switch, or ``"minor"`` for major and minor grid lines.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits; False uses the observed populations.
    styles : ProgressStyleOptions
        Contour style.
    include_legend : bool
        True leaves the panel titles to the legends.
    shared_legend : bool
        True places the panels in one subfigure below the figure title, so that a legend for all
        panels sits between the title and the panels. A figure legend of the root figure would
        overlap the figure title.
    layout : ColumnLayout
        Print width. The full width sizes the figure for its panel grid. The one-column height
        leaves room for a title of :data:`TITLE_LINES` lines until :func:`_set_stage_title` fits
        it.

    Returns
    -------
    tuple[Figure, tuple[Axes, ...]]
        New figure and its axes in row order, including hidden cells.
    """
    # A legend for all panels (particle swarm, and the stages at one column) takes its own band
    # above the panels. The two-by-two stage grid of one pair has a legend above each row, so its
    # rows are taller.
    two_by_two = number_rows == 2 and number_columns == 2 and not shared_legend
    staged = bool(panel_titles)
    untitled: float | None = None
    if _is_full_width(layout):
        # The natural size follows the panel grid; the figure takes the nearest shape, and the
        # constrained layout fits the panels into it.
        size = nearest_shape_size(
            7.6 if two_by_two else max(6.4, 3.6 * number_columns),
            (4.4 if two_by_two else 3.3) * number_rows
            + (2.0 if shared_legend else 1.2)
            # The stage legends above the first row take a band of their own, so the panels
            # keep their size however many entries the legends list.
            + (1.7 if include_legend and not shared_legend and not two_by_two else 0.0)
            # The footnote that defines the stack counts.
            + 0.25,
        )
    else:
        if not staged:
            # Particle swarm at one column: square panels (equal scaling) in one or two
            # columns, below a band for the shared legend.
            panel = (layout.width - 0.3) / number_columns + 0.35
            panels = panel * number_rows + (1.05 if include_legend else 0.0)
        else:
            # Staged figure at one column: each pair takes two rows of two panels, below one
            # legend in two columns for all stages. A row of 2 inches gives each panel about
            # 1.4 inches of width and height, so the stack counts and names of a crowded panel
            # have room to stand apart.
            panels = 2.0 * number_rows + (2.0 if include_legend else 0.0)
        # The two lines of the footnote take 0.3 inches; the title, until its text is known,
        # takes TITLE_LINES lines.
        untitled = panels + 0.3
        size = (
            layout.width,
            untitled + _title_height(TITLE_LINES, _style_size("figure.titlesize")),
        )
    figure = plt.figure(figsize=size)
    if untitled is not None:
        _UNTITLED_HEIGHTS[figure] = (untitled, number_rows <= 2)
    # Every stage figure can count stacked designs; the footnote states once what such a
    # count includes, so each count note stays short. Above it, a figure with an objective
    # background says what the shading shows.
    footnote_size = text_size("note")
    contoured = show_contour and result.problem.bounds.dimension == 2
    lines = (_contour_note(styles.contour) if contoured else "", STACK_FOOTNOTE)
    _FOOTNOTE_LINES[figure] = lines
    figure.supxlabel(" ", fontsize=footnote_size, color=NEUTRAL_COLOR, gid=STACK_FOOTNOTE_GID)
    _set_footnote_text(figure, lines)
    container: Figure | SubFigure = (
        cast(SubFigure, figure.subfigures(1, 1)) if shared_legend else figure
    )
    axes_array = container.subplots(number_rows, number_columns, squeeze=False)
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    contour_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if contoured:
        # One grid per distinct pair; their summed size is checked before the first callback.
        _check_landscape_budget(landscape, len({pair for pair in axis_pairs if pair is not None}))
    observed: np.ndarray | None = None
    if not use_design_space_as_axis_limits:
        # Data limits come from every observed population; the stack is the same for each panel.
        observed = np.vstack(
            (
                result.initial_population,
                result.final_population,
                *(
                    item.population
                    for item in result.history
                    if isinstance(item, PopulationIteration)
                ),
            )
        )
    for index, (axis, pair) in enumerate(zip(axes, axis_pairs, strict=True)):
        if pair is None:
            axis.set_axis_off()
            continue
        first, second = pair
        if index < len(panel_titles) and (not include_legend or shared_legend):
            # A one-column heading can be wider than its panel; centered, it stays inside the
            # figure.
            axis.set_title(panel_titles[index], loc="left" if _is_full_width(layout) else "center")
        if contoured:
            if pair not in contour_cache:
                contour_cache[pair] = _objective_grid(
                    result,
                    first,
                    second,
                    landscape=landscape,
                    use_design_space_limits=True,
                )[:3]
            x_grid, y_grid, objective_grid = contour_cache[pair]
            _plot_objective_contour(
                axis,
                x_grid,
                y_grid,
                objective_grid,
                levels=6,
                options=styles.contour,
                light=True,
            )
        axis.set_xlabel(names[first])
        axis.set_ylabel(names[second])
        if use_design_space_as_axis_limits:
            _set_design_axis_limits(axis, result, first, second)
        else:
            assert observed is not None
            axis.update_datalim(observed[:, [first, second]])
            axis.autoscale_view()
        _set_grid(axis, show_grid)
        if _is_full_width(layout) and staged and include_legend and index < 4:
            # A stage legend can be wider than its panel. Only its height enters the layout:
            # it starts at the left edge of its grid column, so the panels keep their width.
            _place_legend_in_column(axis, (index % number_columns) / number_columns)
        if not _is_full_width(layout) and staged:
            if index % number_columns:
                # The four stages of a pair share both axes. The right panel reads its y values
                # on the left panel of the row, so its y-axis labels give their width to the
                # panels. The label stays set but hidden: the zoom finds variables by label.
                axis.tick_params(labelleft=False)
                axis.yaxis.label.set_visible(False)
            if (index // number_columns) % 2 == 0:
                # The upper row of a pair reads its x values on the row below, so its x-axis
                # labels give their height to the panels.
                axis.tick_params(labelbottom=False)
                axis.xaxis.label.set_visible(False)
    return figure, axes


def _stage_marker_options(
    styles: ProgressStyleOptions,
    defaults: Mapping[str, object],
    override: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Merge the shared, stage-default, and caller marker options in precedence order.

    The order is the base drawing options, ``styles.stage_scatter``, the stage defaults, and the
    caller overrides; a later mapping replaces matching keys. A caller color replaces the face
    and edge colors of the defaults.

    Parameters
    ----------
    styles : ProgressStyleOptions
        Shared stage scatter styles.
    defaults : Mapping[str, object]
        Defaults of the stage.
    override : Mapping[str, object] | None
        Caller overrides.

    Returns
    -------
    dict[str, Any]
        New style dictionary; Matplotlib defines the mixed value types.
    """
    # Designs on a bound stay whole markers instead of half markers cut by the axes. Markers
    # stay out of the layout: an empty collection without clipping has no finite extent.
    merged: dict[str, Any] = {"zorder": 3.0, "clip_on": False, "in_layout": False}
    merged.update(dict(styles.stage_scatter or {}))
    merged.update(dict(defaults))
    # A caller color replaces the open-marker colors, which Matplotlib would keep otherwise.
    if override and ("color" in override or "c" in override):
        for key in ("facecolors", "edgecolors"):
            merged.pop(key, None)
    merged.update(dict(override or {}))
    return merged


def _stage_derived_options(
    base: Mapping[str, Any],
    defaults: Mapping[str, object],
    override: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Derive one stage marker style from an already resolved style.

    A derived default color replaces every inherited face and edge color; a caller color replaces
    the face and edge colors.

    Parameters
    ----------
    base : Mapping[str, Any]
        Resolved style of the related stage.
    defaults : Mapping[str, object]
        Defaults of the derived stage.
    override : Mapping[str, object] | None
        Caller overrides.

    Returns
    -------
    dict[str, Any]
        New merged dictionary; nested style objects stay shared.
    """
    merged = dict(base)
    if "color" in defaults or "facecolors" in defaults:
        for key in ("color", "facecolors", "edgecolors"):
            merged.pop(key, None)
    merged.update(dict(defaults))
    if override and ("color" in override or "c" in override):
        for key in ("facecolors", "edgecolors"):
            merged.pop(key, None)
    merged.update(dict(override or {}))
    return merged


def _count_survivors(axis: Axes, labels: Sequence[str], replaced: np.ndarray) -> None:
    """Append the number of designs of each survivor decision to the survivor legend.

    Each count goes into its legend text, such as ``"target kept: 57"``. A panel without a legend
    stays unchanged. An entry with a zero count has no marker in this generation, but stays
    readable, because the survivor artists are marked with :func:`_mark_counted`. Converged
    designs stack on one point, so the counts state the decisions that markers can hide.

    Parameters
    ----------
    axis : Axes
        Survivor-selection panel of the first pair row.
    labels : Sequence[str]
        Base entry texts in this order: population member replaced, candidate rejected,
        population member kept, candidate accepted.
    replaced : np.ndarray
        Boolean mask, True where the candidate replaces its population member.
    """
    legend = axis.get_legend()
    container = axis.get_figure(root=False)
    if legend is None and container is not None and container.legends:
        # A one-column figure lists the survivor entries in its legend for all panels.
        legend = container.legends[0]
    if legend is None:
        return
    kept_candidates = int(np.count_nonzero(replaced))
    kept_members = int(replaced.size - kept_candidates)
    counts = dict(
        zip(labels, (kept_candidates, kept_members, kept_members, kept_candidates), strict=False)
    )
    # Entries are found by their name, because the legend sync can reorder them.
    for text in legend.get_texts():
        label = text.get_text().split(":")[0]
        # A one-column legend may break an entry into lines.
        name = " ".join(label.split())
        if name in counts:
            # A colon, not parentheses: parentheses make the row taller than the other rows.
            text.set_text(f"{label}: {counts[name]}")


def _marker_area(result: PopulationOptimizationResult) -> float:
    """Return the marker area of a population figure from the population size.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result whose initial population sets the size.

    Returns
    -------
    float
        30 square points for up to 40 members, then smaller down to 8 for large populations,
        so that dense populations stay readable.
    """
    count = result.initial_population.shape[0]
    if count <= 40:
        return 30.0
    return float(max(8.0, 30.0 * np.sqrt(40.0 / count)))


def _stage_scatter(axis: Axes, label: str, options: Mapping[str, Any]) -> PathCollection:
    """Create one empty, hidden, labeled stage scatter that the frame callback fills.

    Parameters
    ----------
    axis : Axes
        Stage panel.
    label : str
        Legend label of the stage role.
    options : Mapping[str, Any]
        Matplotlib scatter properties without the label.

    Returns
    -------
    PathCollection
        New scatter.
    """
    scatter = axis.scatter([], [], label=label, **cast(dict[str, Any], dict(options)))
    # An empty collection stays hidden until a frame gives it positions.
    scatter.set_visible(False)
    return scatter


def _stage_line_collection(
    axis: Axes, styles: ProgressStyleOptions, defaults: Mapping[str, object]
) -> LineCollection:
    """Create one empty, unlabeled connector-line collection of a stage panel.

    Parameters
    ----------
    axis : Axes
        Stage panel that receives the collection.
    styles : ProgressStyleOptions
        ``stage_line`` overrides the defaults.
    defaults : Mapping[str, object]
        Default connector line properties.

    Returns
    -------
    LineCollection
        Empty collection, already added to ``axis``; the frame callback sets its segments.
    """
    collection = LineCollection([], **_artist_options(defaults, styles.stage_line))
    axis.add_collection(collection)
    return collection


def _stage_markers(axis: Axes) -> list[PathCollection]:
    """Return the labeled stage marker scatters of one panel in creation order.

    The legend of a staged panel lists these markers; the unlabeled highlight rings have their
    own legend symbols.

    Parameters
    ----------
    axis : Axes
        Stage panel.

    Returns
    -------
    list[PathCollection]
        Labeled scatters in collection order.
    """
    # Unlabeled sets (the highlight rings) have their own legend symbol.
    return [
        item
        for item in axis.collections
        if isinstance(item, PathCollection) and not str(item.get_label()).startswith("_")
    ]


def _set_stage_offsets(
    artist: PathCollection, points: np.ndarray, first: int, second: int
) -> PathCollection:
    """Set the offsets of one stage scatter to a projection of design rows.

    Parameters
    ----------
    artist : PathCollection
        Scatter to update.
    points : np.ndarray
        Real design rows, shape (n_samples, n_variables), or an empty array to clear the
        scatter.
    first, second : int
        Zero-based coordinates, each below n_variables.

    Returns
    -------
    PathCollection
        The same artist with offsets of shape (n_samples, 2), or (0, 2) for empty input.
    """
    selected = np.asarray(points, dtype=np.float64)
    if selected.size == 0:
        return _set_marker_offsets(artist, np.empty((0, 2), dtype=np.float64))
    return _set_marker_offsets(artist, selected.reshape(-1, selected.shape[-1])[:, [first, second]])


def _differential_evolution_stage_update(
    result: PopulationOptimizationResult,
    frames: Sequence[DifferentialEvolutionIteration],
    figure: Figure,
    axes: Sequence[Axes],
    pairs: Sequence[tuple[int, int]],
    styles: ProgressStyleOptions,
    include_legend: bool,
    caption: str,
    layout: ColumnLayout = COLUMN_LAYOUTS["full"],
) -> FrameUpdate:
    """Create the artists of the differential-evolution stage panels and their frame callback.

    The module docstring explains the stages and the marker roles.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result that supplies the initial population and the bounds.
    frames : Sequence[DifferentialEvolutionIteration]
        Retained generation records, in history order.
    figure : Figure
        Stage figure from :func:`_create_stage_axes`.
    axes : Sequence[Axes]
        Panel axes in row order.
    pairs : Sequence[tuple[int, int]]
        Coordinate pairs of the panels.
    styles : ProgressStyleOptions
        Marker, line, and arrow styles; caller overrides replace the defaults.
    include_legend : bool
        True adds a legend, titled with the stage name, above each panel of the first row.
    caption : str
        Figure title before the iteration number.
    layout : ColumnLayout
        Print width. Marker areas scale with the square of its marker scale, line widths with its
        line scale, and the distances of the names with its text scale.

    Returns
    -------
    FrameUpdate
        Callback ``update(frame) -> artists`` that draws generation ``frames[frame]``.
    """
    # Areas scale with the square of the marker scale (a marker size is a length).
    size = _marker_area(result) * layout.scale**2
    lines_scale = layout.scale
    title_size = _style_size("figure.titlesize")
    name_distances, stack_distances, narrow_notes = _note_placement(layout)
    current_options = _stage_marker_options(
        styles, _member(size, line_scale=lines_scale), styles.current_population
    )
    selected_donor_options = _stage_marker_options(
        styles,
        {
            "marker": "P",
            "s": 1.3 * size,
            "color": item_color(3),
            "edgecolors": "white",
            "linewidths": 0.5 * lines_scale,
        },
        styles.selected_donor if styles.selected_donor is not None else styles.donor_vector,
    )
    donor_options = _stage_marker_options(
        styles,
        _filled(
            "*",
            2.0 * size,
            item_color(2),
            edge=darker_color(item_color(2), 0.6),
            line_scale=lines_scale,
        ),
        styles.donor_vector,
    )
    trial_options = _stage_marker_options(
        styles, _filled("^", 1.2 * size, item_color(0), line_scale=lines_scale), styles.trial_vector
    )
    target_options = _stage_derived_options(current_options, {}, styles.target_vector)
    recombination_donor_options = _stage_derived_options(
        donor_options,
        {"alpha": 0.45},
        styles.recombination_donor,
    )
    population_not_maintained_options = _stage_marker_options(
        styles,
        _fate("o", size, kept=False, line_scale=lines_scale),
        styles.population_not_maintained,
    )
    trial_not_maintained_options = _stage_marker_options(
        styles,
        _fate("^", 1.2 * size, kept=False, line_scale=lines_scale),
        styles.trial_vector_not_maintained,
    )
    kept_target_options = _stage_derived_options(
        current_options, _fate("o", size, kept=True, line_scale=lines_scale), None
    )
    kept_trial_options = _stage_derived_options(
        trial_options,
        _fate("^", 1.2 * size, kept=True, line_scale=lines_scale),
        styles.trial_vector,
    )
    line_defaults = {
        "color": _CONNECTOR,
        "linewidth": 0.6 * lines_scale,
        "linestyle": "-",
        "zorder": 2.0,
    }
    titles = _STAGE_TITLES["differential_evolution"]
    # Survivor entries whose legend text states a count, in the order of _count_survivors.
    counted = ("target replaced", "trial rejected", "target kept", "trial accepted")
    panels: list[dict[str, Any]] = []
    for index in range(len(pairs)):
        selection_axis, donor_axis, recombination_axis, survivor_axis = axes[
            4 * index : 4 * index + 4
        ]
        panel: dict[str, Any] = {
            "selection_lines": _stage_line_collection(selection_axis, styles, line_defaults),
            "selection_population": _stage_scatter(
                selection_axis, "population member", current_options
            ),
            "selection_donors": _stage_scatter(
                selection_axis, "selected donor member", selected_donor_options
            ),
            "donor_lines": _stage_line_collection(donor_axis, styles, line_defaults),
            "donor_population": _stage_scatter(donor_axis, "population member", current_options),
            "donor_selected": _stage_scatter(
                donor_axis, "selected donor member", selected_donor_options
            ),
            "donor_vectors": _stage_scatter(donor_axis, "donor vector", donor_options),
            "recombination_lines": _stage_line_collection(
                recombination_axis, styles, line_defaults
            ),
            "recombination_targets": _stage_scatter(
                recombination_axis, "target vector", target_options
            ),
            "recombination_donors": _stage_scatter(
                recombination_axis, "donor vector", recombination_donor_options
            ),
            "recombination_trials": _stage_scatter(
                recombination_axis, "trial vector", trial_options
            ),
            # The legend pairs the outcomes: the target wins (kept, rejected trial), then the
            # trial wins (replaced target, accepted trial).
            "survivor_population_kept": _stage_scatter(
                survivor_axis, "target kept", kept_target_options
            ),
            "survivor_trial_rejected": _stage_scatter(
                survivor_axis, "trial rejected", trial_not_maintained_options
            ),
            "survivor_population_replaced": _stage_scatter(
                survivor_axis, "target replaced", population_not_maintained_options
            ),
            "survivor_trial_kept": _stage_scatter(
                survivor_axis, "trial accepted", kept_trial_options
            ),
        }
        for stage_index, stage_axis in enumerate(
            (selection_axis, donor_axis, recombination_axis, survivor_axis)
        ):
            panel[f"highlight_{stage_index}"] = _highlight_artists(stage_axis, size, lines_scale)
        # The donor rule of the highlighted target: a black arrow for the step from the base
        # member x_r1 to the projected donor, and a thin dashed line for the difference from
        # x_r3 to x_r2, so the base member and the difference pair read apart.
        panel["donor_step"] = _highlight_step(donor_axis)
        difference_lines = panel["highlight_1"][0]
        difference_lines.set_linestyle(_DASHED)
        difference_lines.set_linewidth(0.9 * lines_scale)
        panel["selection_stack"] = _stack_text(selection_axis)
        panel["survivor_stack"] = _stack_text(survivor_axis)
        # Survivor entries state counts, so they stay readable also for a count of zero.
        for key, artist in panel.items():
            if key.startswith("survivor_") and isinstance(artist, PathCollection):
                _mark_counted(artist)
        if include_legend and index == 0:
            connector = _connector_symbol(_artist_options(line_defaults, styles.stage_line))
            extra = (
                ("donor members, joined",),
                (r"base member $x_{r1}$ to its donor vector",),
                ("target to its trial vector",),
                (),
            )
            entries = [
                (
                    [*_stage_markers(axis), *([connector] * len(lines))],
                    [str(marker.get_label()) for marker in _stage_markers(axis)] + list(lines),
                )
                for axis, lines in zip(
                    (selection_axis, donor_axis, recombination_axis, survivor_axis),
                    extra,
                    strict=True,
                )
            ]
            # Each panel names the roles of its highlighted rings.
            for (handles, labels), roles in zip(
                entries,
                (
                    (
                        ("target", "highlighted target"),
                        ("member", "donor members of the target"),
                        ("links", "highlighted links"),
                    ),
                    (
                        ("donor", "donor vector of the target"),
                        ("step", r"step of the target: $x_{r1}$ to its donor vector"),
                        ("difference", r"difference $x_{r3}$ to $x_{r2}$"),
                    ),
                    (("target", "highlighted target"), ("trial", "trial vector of the target")),
                    (("target", "highlighted target"), ("trial", "trial vector of the target")),
                ),
                strict=True,
            ):
                for role, text in roles:
                    if role == "links":
                        handles.append(_highlight_symbol(linewidth=1.4 * lines_scale))
                    elif role == "step":
                        handles.append(_step_symbol(layout.scale))
                    elif role == "difference":
                        handles.append(_highlight_symbol(_DASHED, 0.9 * lines_scale))
                    else:
                        handles.append(_role_symbol(selection_axis, role, 3.2 * size, lines_scale))
                    labels.append(text)
            # The first stage legend names unavailable objective values of the background.
            for symbol in _unavailable_symbols((selection_axis,)):
                entries[0][0].append(symbol)
                entries[0][1].append(str(symbol.get_label()))
            # At one column, two legends stand side by side; long entries break into lines.
            entries = [
                (handles, _entry_labels(labels, layout, counted=counted))
                for handles, labels in entries
            ]
            if _is_full_width(layout):
                _stage_row_legends(
                    (selection_axis, donor_axis, recombination_axis, survivor_axis),
                    titles,
                    entries,
                )
            else:
                _stage_shared_legend(selection_axis, entries, titles, layout)
        panels.append(panel)
    targets = np.atleast_2d(np.asarray(frames[-1].donor_indices)).shape[0]
    sample_note = _connector_note(_connector_sample(targets).size, targets, "targets")
    if sample_note:
        _add_footnote(figure, sample_note)
    _add_footnote(figure, DONOR_NOTE)
    _add_footnote(figure, RECOMBINATION_NOTE)

    def update(frame: int) -> tuple[Artist, ...]:
        """Fill every panel from the donor indices, trials, and acceptance mask of one record."""
        # Bound range of each variable: the scale of the stack-count tolerance.
        ranges = np.asarray(result.problem.bounds.upper, dtype=np.float64) - np.asarray(
            result.problem.bounds.lower, dtype=np.float64
        )
        record = frames[frame]
        current = _population_start(result, frames, frame)
        donor_indices = np.atleast_2d(np.asarray(record.donor_indices, dtype=np.int64))
        donors = np.asarray(record.donor_vectors, dtype=np.float64)
        trials = np.asarray(record.trial_vectors, dtype=np.float64)
        accepted = np.asarray(record.accepted, dtype=bool).reshape(-1)
        is_donor = np.zeros(current.shape[0], dtype=bool)
        is_donor[np.unique(donor_indices)] = True
        # Connectors of all panels, with P sampled targets, k donor indices per target, and n
        # coordinates:
        # - selection: a closed polygon through the k members that build the donor of each
        #   target, shape (P, k + 1, n);
        # - donor: a line from the base member x_r1 (the first donor index) to the donor vector
        #   of its target, shape (P, 2, n);
        # - recombination: a line from each target to its trial vector, shape (P, 2, n).
        # Large populations draw the connectors of an evenly spaced sample of targets only.
        sample = _connector_sample(donor_indices.shape[0])
        sampled_indices = donor_indices[sample]
        selection_segments = current[np.column_stack((sampled_indices, sampled_indices[:, :1]))]
        donor_segments = np.stack((current[sampled_indices[:, 0]], donors[sample]), axis=1)
        recombination_segments = np.stack((current[sample], trials[sample]), axis=1)
        selected_members = current[is_donor]
        # One target traced through all stages: the first target whose trial was accepted
        # (otherwise the first target), its donor members r1, r2, r3, donor, trial, and
        # survivor. The donor panel draws the difference x_r3 to x_r2 as a line; the step from
        # x_r1 to the donor is the arrow.
        winners = np.flatnonzero(accepted)
        target = int(winners[0]) if winners.size else 0
        members = current[donor_indices[target]]
        highlight: tuple[tuple[list[np.ndarray], np.ndarray], ...] = (
            ([np.vstack((members, members[:1]))], np.vstack((current[target], members))),
            (
                [np.vstack((members[2], members[1]))] if members.shape[0] >= 3 else [],
                np.vstack((members, donors[target : target + 1])),
            ),
            (
                [np.vstack((current[target], trials[target]))],
                np.vstack((current[target], trials[target])),
            ),
            (
                [np.vstack((current[target], trials[target]))],
                np.vstack((current[target], trials[target])),
            ),
        )
        # Every ring says what it marks: the target, its donor members by donor index (the
        # title gives their member numbers), the donor, the trial.
        member_names = [f"r{position + 1}" for position in range(donor_indices.shape[1])]
        names = (
            [f"target {target + 1}", *member_names],
            [*member_names, "donor"],
            ["target", "trial"],
            ["target", "trial"],
        )
        updated: list[Artist] = []
        for panel, (first, second) in zip(panels, pairs, strict=True):
            columns = [first, second]
            panel["selection_lines"].set_segments(selection_segments[:, :, columns])
            panel["donor_lines"].set_segments(donor_segments[:, :, columns])
            _set_stage_offsets(panel["selection_population"], current, first, second)
            _set_stage_offsets(panel["selection_donors"], selected_members, first, second)
            _set_stage_offsets(panel["donor_population"], current, first, second)
            _set_stage_offsets(panel["donor_selected"], selected_members, first, second)
            _set_stage_offsets(panel["donor_vectors"], donors, first, second)
            _set_step(
                panel["donor_step"],
                members[0, [first, second]],
                donors[target, [first, second]],
                3.2 * size,
            )
            panel["recombination_lines"].set_segments(recombination_segments[:, :, columns])
            _set_stage_offsets(panel["recombination_targets"], current, first, second)
            _set_stage_offsets(panel["recombination_donors"], donors, first, second)
            _set_stage_offsets(panel["recombination_trials"], trials, first, second)
            _set_stage_offsets(
                panel["survivor_population_replaced"], current[accepted], first, second
            )
            _set_stage_offsets(panel["survivor_trial_rejected"], trials[~accepted], first, second)
            _set_stage_offsets(panel["survivor_population_kept"], current[~accepted], first, second)
            _set_stage_offsets(panel["survivor_trial_kept"], trials[accepted], first, second)
            # Names and counts come last: they avoid the markers of this generation.
            for stage_index, (segments, rings) in enumerate(highlight):
                _show_highlight(
                    panel[f"highlight_{stage_index}"],
                    segments,
                    rings,
                    first,
                    second,
                    names[stage_index],
                    name_distances,
                    # At one column, the donor panel names the donor only: the first panel
                    # names r1, r2, r3 at the same positions.
                    ("member",) if stage_index == 1 and narrow_notes else (),
                    narrow_notes,
                )
            _show_stack(
                panel["selection_stack"],
                [("members", current)],
                first,
                second,
                ranges,
                stack_distances,
                narrow_notes,
            )
            _show_stack(
                panel["survivor_stack"],
                [
                    ("kept", np.vstack((current[~accepted], trials[accepted]))),
                    ("discarded", np.vstack((current[accepted], trials[~accepted]))),
                ],
                first,
                second,
                ranges,
                stack_distances,
                narrow_notes,
            )
            updated.extend(_flatten_artists(panel.values()))
        # Counts in the survivor legend tell the decision also where markers stack.
        _count_survivors(axes[3], counted, accepted)
        _set_stage_title(
            figure,
            f"{caption}, iteration {record.iteration}, population size {record.population.shape[0]}"
            + f"\nhighlighted: target {target + 1}; donor members "
            + ", ".join(member_names)
            + " = "
            + ", ".join(str(int(index) + 1) for index in donor_indices[target])
            + f"; trial {'accepted' if accepted[target] else 'rejected'}",
            title_size,
        )
        return tuple(updated)

    return update


def _genetic_algorithm_stage_update(
    result: PopulationOptimizationResult,
    frames: Sequence[GeneticIteration],
    figure: Figure,
    axes: Sequence[Axes],
    pairs: Sequence[tuple[int, int]],
    styles: ProgressStyleOptions,
    include_legend: bool,
    caption: str,
    layout: ColumnLayout = COLUMN_LAYOUTS["full"],
) -> FrameUpdate:
    """Create the artists of the genetic-algorithm stage panels and their frame callback.

    The module docstring explains the stages and the marker roles.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result that supplies the initial population and the bounds.
    frames : Sequence[GeneticIteration]
        Retained generation records, in history order.
    figure : Figure
        Stage figure from :func:`_create_stage_axes`.
    axes : Sequence[Axes]
        Panel axes in row order.
    pairs : Sequence[tuple[int, int]]
        Coordinate pairs of the panels.
    styles : ProgressStyleOptions
        Marker, line, and arrow styles; caller overrides replace the defaults.
    include_legend : bool
        True adds a legend, titled with the stage name, above each panel of the first row.
    caption : str
        Figure title before the iteration number.
    layout : ColumnLayout
        Print width, applied as in :func:`_differential_evolution_stage_update`.

    Returns
    -------
    FrameUpdate
        Callback ``update(frame) -> artists`` that draws generation ``frames[frame]``.
    """
    # Areas scale with the square of the marker scale (a marker size is a length).
    size = _marker_area(result) * layout.scale**2
    lines_scale = layout.scale
    title_size = _style_size("figure.titlesize")
    name_distances, stack_distances, narrow_notes = _note_placement(layout)
    current_options = _stage_marker_options(
        styles, _member(size, line_scale=lines_scale), styles.current_population
    )
    parents_options = _stage_marker_options(
        styles,
        {
            "marker": "P",
            "s": 1.3 * size,
            "color": item_color(3),
            "edgecolors": "white",
            "linewidths": 0.5 * lines_scale,
        },
        styles.selection_parents,
    )
    offspring_options = _stage_marker_options(
        styles,
        _filled(
            "*",
            2.0 * size,
            item_color(2),
            edge=darker_color(item_color(2), 0.6),
            line_scale=lines_scale,
        ),
        styles.crossover_offspring,
    )
    mutated_options = _stage_marker_options(
        styles,
        _filled("^", 1.2 * size, item_color(0), line_scale=lines_scale),
        styles.mutation_population_mutated,
    )
    not_contributing_options = _stage_derived_options(
        current_options,
        {"marker": "o", "s": 0.5 * size, "color": PHASE_COLOR, "edgecolors": "none"},
        styles.mutation_population_not_contributing,
    )
    population_not_maintained_options = _stage_marker_options(
        styles,
        _fate("o", size, kept=False, line_scale=lines_scale),
        styles.selection_population_not_maintained,
    )
    mutated_not_maintained_options = _stage_marker_options(
        styles,
        _fate("^", 1.2 * size, kept=False, line_scale=lines_scale),
        styles.selection_mutated_not_maintained,
    )
    kept_population_options = _stage_derived_options(
        current_options, _fate("o", size, kept=True, line_scale=lines_scale), None
    )
    kept_mutation_options = _stage_derived_options(
        mutated_options,
        _fate("^", 1.2 * size, kept=True, line_scale=lines_scale),
        styles.mutation_population_mutated,
    )
    line_defaults = {
        "color": _CONNECTOR,
        "linewidth": 0.6 * lines_scale,
        "linestyle": "-",
        "zorder": 2.0,
    }
    dashed_defaults = {
        "color": _CONNECTOR,
        "linewidth": 0.6 * lines_scale,
        "linestyle": "--",
        "zorder": 2.0,
    }
    titles = _STAGE_TITLES["genetic_algorithm"]
    # Survivor entries whose legend text states a count, in the order of _count_survivors.
    counted = ("member discarded", "candidate discarded", "member kept", "candidate kept")
    panels: list[dict[str, Any]] = []
    connector_keys: list[Line2D] = []
    for index in range(len(pairs)):
        selection_axis, crossover_axis, mutation_axis, survivor_axis = axes[
            4 * index : 4 * index + 4
        ]
        panel: dict[str, Any] = {
            "selection_lines": _stage_line_collection(selection_axis, styles, line_defaults),
            "selection_population": _stage_scatter(
                selection_axis, "population member", current_options
            ),
            "selection_parents": _stage_scatter(selection_axis, "selected parent", parents_options),
            "crossover_lines": _stage_line_collection(crossover_axis, styles, line_defaults),
            "crossover_skipped_lines": _stage_line_collection(
                crossover_axis, styles, dashed_defaults
            ),
            "crossover_population": _stage_scatter(
                crossover_axis, "population member", current_options
            ),
            # The legend keeps the order of the first panel: member, parent, then child.
            "crossover_parents": _stage_scatter(crossover_axis, "selected parent", parents_options),
            "crossover_offspring": _stage_scatter(crossover_axis, "child", offspring_options),
            "mutation_lines": _stage_line_collection(mutation_axis, styles, line_defaults),
            "mutation_population_excluded": _stage_scatter(
                mutation_axis, "member paired with a child", not_contributing_options
            ),
            "mutation_population_included": _stage_scatter(
                mutation_axis, "member kept as candidate", current_options
            ),
            "mutation_offspring": _stage_scatter(mutation_axis, "child", offspring_options),
            "mutation_mutated": _stage_scatter(mutation_axis, "mutated candidate", mutated_options),
            # The legend pairs the outcomes: the member wins (kept, discarded candidate), then
            # the candidate wins (discarded member, kept candidate).
            "survivor_population_kept": _stage_scatter(
                survivor_axis, "member kept", kept_population_options
            ),
            "survivor_mutation_rejected": _stage_scatter(
                survivor_axis, "candidate discarded", mutated_not_maintained_options
            ),
            "survivor_population_replaced": _stage_scatter(
                survivor_axis, "member discarded", population_not_maintained_options
            ),
            "survivor_mutation_kept": _stage_scatter(
                survivor_axis, "candidate kept", kept_mutation_options
            ),
        }
        for stage_index, stage_axis in enumerate(
            (selection_axis, crossover_axis, mutation_axis, survivor_axis)
        ):
            panel[f"highlight_{stage_index}"] = _highlight_artists(stage_axis, size, lines_scale)
        panel["selection_stack"] = _stack_text(selection_axis)
        panel["survivor_stack"] = _stack_text(survivor_axis)
        # Survivor entries state counts, so they stay readable also for a count of zero.
        for key, artist in panel.items():
            if key.startswith("survivor_") and isinstance(artist, PathCollection):
                _mark_counted(artist)
        for key in ("mutation_mutated", "survivor_mutation_rejected", "survivor_mutation_kept"):
            _CANDIDATES.add(panel[key])
        if include_legend and index == 0:
            solid = _artist_options(line_defaults, styles.stage_line)
            dashed = _artist_options(dashed_defaults, styles.stage_line)
            extra: tuple[tuple[tuple[Line2D, str], ...], ...] = (
                (
                    (
                        _connector_key(solid, panel["selection_lines"]),
                        "parents of a couple, joined",
                    ),
                ),
                (
                    (_connector_key(solid, panel["crossover_lines"]), "parent to child to parent"),
                    (
                        _connector_key(dashed, panel["crossover_skipped_lines"]),
                        "couple without crossover",
                    ),
                ),
                (
                    (
                        _connector_key(solid, panel["mutation_lines"]),
                        "child to its mutated candidate",
                    ),
                ),
                (),
            )
            connector_keys.extend(symbol for lines in extra for symbol, _ in lines)
            entries = [
                (
                    [*_stage_markers(axis), *(symbol for symbol, _ in lines)],
                    [str(marker.get_label()) for marker in _stage_markers(axis)]
                    + [text for _, text in lines],
                )
                for axis, lines in zip(
                    (selection_axis, crossover_axis, mutation_axis, survivor_axis),
                    extra,
                    strict=True,
                )
            ]
            for (handles, labels), roles in zip(
                entries,
                (
                    (("member", "highlighted parents"), ("links", "highlighted links")),
                    (("child", "children of the highlighted couple"),),
                    (("candidate", "candidates of the highlighted couple"),),
                    (
                        ("candidate", "candidates of the highlighted couple"),
                        ("member", "competing members"),
                    ),
                ),
                strict=True,
            ):
                for role, text in roles:
                    handles.append(
                        _highlight_symbol(linewidth=1.4 * lines_scale)
                        if role == "links"
                        else _role_symbol(selection_axis, role, 3.2 * size, lines_scale)
                    )
                    labels.append(text)
            # The first stage legend names unavailable objective values of the background.
            for symbol in _unavailable_symbols((selection_axis,)):
                entries[0][0].append(symbol)
                entries[0][1].append(str(symbol.get_label()))
            # At one column, two legends stand side by side; long entries break into lines.
            entries = [
                (handles, _entry_labels(labels, layout, counted=counted))
                for handles, labels in entries
            ]
            if _is_full_width(layout):
                _stage_row_legends(
                    (selection_axis, crossover_axis, mutation_axis, survivor_axis),
                    titles,
                    entries,
                )
            else:
                _stage_shared_legend(selection_axis, entries, titles, layout)
        panels.append(panel)
    couple_count = np.atleast_2d(np.asarray(frames[-1].parent_indices)).shape[0]
    sample_note = _connector_note(_connector_sample(couple_count).size, couple_count, "couples")
    if sample_note:
        _add_footnote(figure, sample_note)

    def update(frame: int) -> tuple[Artist, ...]:
        """Fill every panel from the parents and the crossover, mutation, and survivor masks."""
        # Bound range of each variable: the scale of the stack-count tolerance.
        ranges = np.asarray(result.problem.bounds.upper, dtype=np.float64) - np.asarray(
            result.problem.bounds.lower, dtype=np.float64
        )
        record = frames[frame]
        current = _population_start(result, frames, frame)
        parent_indices = np.atleast_2d(np.asarray(record.parent_indices, dtype=np.int64))
        offspring = np.asarray(record.offspring, dtype=np.float64)
        mutated = np.asarray(record.mutated, dtype=np.float64)
        is_offspring = np.asarray(record.crossover_is_offspring, dtype=bool).reshape(-1)
        is_mutated = np.asarray(record.mutation_is_mutated, dtype=bool).reshape(-1)
        use_new = np.asarray(record.survivor_is_new, dtype=bool).reshape(-1)
        is_parent = np.zeros(current.shape[0], dtype=bool)
        is_parent[np.unique(parent_indices)] = True
        # Connectors of all panels, with C couples and n coordinates. Couple c holds the parents
        # of offspring rows 2c and 2c + 1; only couples with both offspring rows are drawn.
        # - selection: a line between the two parents of each couple, shape (C, 2, n);
        # - crossover: for a couple that crossed over, a path parent 0 -> child -> parent 1 for
        #   each of its two children, in couple order and then child order, shape (2 * C', 3, n);
        # - skipped crossover: a line between the parents of a couple that did not cross over;
        # - mutation: a line from each mutated offspring to its mutated design, shape (M, 2, n).
        # Large populations draw the connectors of an evenly spaced sample of couples only;
        # the mutation lines belong to the children of those couples.
        sample = _connector_sample(parent_indices.shape[0])
        selection_segments = current[parent_indices[sample]]
        couples = min(parent_indices.shape[0], offspring.shape[0] // 2)
        complete = sample[sample < couples]
        couple_parents = current[parent_indices[complete]]
        # The explicit coordinate count keeps the reshape defined when no couple is complete.
        children = offspring[: 2 * couples].reshape(couples, 2, current.shape[1])[complete]
        crossed = is_offspring[: 2 * couples : 2][complete]
        crossover_segments = np.stack(
            (
                np.broadcast_to(couple_parents[:, :1, :], children.shape),
                children,
                np.broadcast_to(couple_parents[:, 1:, :], children.shape),
            ),
            axis=2,
        )[crossed].reshape(-1, 3, current.shape[1])
        skipped_segments = couple_parents[~crossed]
        drawn_children = np.zeros(offspring.shape[0], dtype=bool)
        if sample.size == parent_indices.shape[0]:
            drawn_children[:] = True
        else:
            drawn_children[np.concatenate((2 * complete, 2 * complete + 1))] = True
        mutation_rows = is_mutated & drawn_children
        mutation_segments = np.stack((offspring[mutation_rows], mutated[mutation_rows]), axis=1)
        parents = current[is_parent]
        # One couple traced through all stages: the first complete couple that crossed over
        # (otherwise the first couple), its two children, their mutations, and the survivors.
        all_crossed = is_offspring[: 2 * couples : 2]
        crossed_couples = np.flatnonzero(all_crossed)
        couple = int(crossed_couples[0]) if crossed_couples.size else 0
        couple_rows = parent_indices[couple] if parent_indices.size else np.empty(0, dtype=int)
        children_rows = (
            np.arange(2 * couple, 2 * couple + 2) if couple < couples else np.empty(0, dtype=int)
        )
        couple_parents = current[couple_rows]
        # Each highlighted candidate competes with the population member of its row; a line
        # joins the two, and both carry rings, so the decision between them is visible.
        survivor_links = [np.vstack((mutated[row], current[row])) for row in children_rows]
        survivors = np.vstack(
            [mutated[children_rows], current[children_rows]]
            if children_rows.size
            else [np.empty((0, current.shape[1]))]
        )
        highlight: tuple[tuple[list[np.ndarray], np.ndarray], ...] = (
            ([couple_parents] if couple_rows.size == 2 else [], couple_parents),
            (
                [
                    np.vstack((couple_parents[0], offspring[row], couple_parents[1]))
                    for row in children_rows
                ]
                if couple_rows.size == 2
                else [],
                offspring[children_rows],
            ),
            (
                [np.vstack((offspring[row], mutated[row])) for row in children_rows],
                mutated[children_rows],
            ),
            (survivor_links, survivors),
        )
        names = (
            [f"parent {int(row) + 1}" for row in couple_rows],
            [f"child {index + 1}" for index in range(children_rows.size)],
            [f"candidate {index + 1}" for index in range(children_rows.size)],
            [
                *(f"candidate {index + 1}" for index in range(children_rows.size)),
                *(f"member {int(row) + 1}" for row in children_rows),
            ],
        )
        updated: list[Artist] = []
        for panel, (first, second) in zip(panels, pairs, strict=True):
            columns = [first, second]
            panel["selection_lines"].set_segments(selection_segments[:, :, columns])
            panel["crossover_lines"].set_segments(crossover_segments[:, :, columns])
            panel["crossover_skipped_lines"].set_segments(skipped_segments[:, :, columns])
            panel["mutation_lines"].set_segments(mutation_segments[:, :, columns])
            _set_stage_offsets(panel["selection_population"], current, first, second)
            _set_stage_offsets(panel["selection_parents"], parents, first, second)
            _set_stage_offsets(panel["crossover_population"], current, first, second)
            _set_stage_offsets(panel["crossover_offspring"], offspring[is_offspring], first, second)
            _set_stage_offsets(panel["crossover_parents"], parents, first, second)
            _set_stage_offsets(
                panel["mutation_population_excluded"], current[is_offspring], first, second
            )
            _set_stage_offsets(
                panel["mutation_population_included"], current[~is_offspring], first, second
            )
            _set_stage_offsets(panel["mutation_offspring"], offspring[is_offspring], first, second)
            _set_stage_offsets(panel["mutation_mutated"], mutated, first, second)
            _set_stage_offsets(
                panel["survivor_population_replaced"], current[use_new], first, second
            )
            _set_stage_offsets(
                panel["survivor_mutation_rejected"], mutated[~use_new], first, second
            )
            _set_stage_offsets(panel["survivor_population_kept"], current[~use_new], first, second)
            _set_stage_offsets(panel["survivor_mutation_kept"], mutated[use_new], first, second)
            # Names and counts come last: they avoid the markers of this generation. A small
            # survivor panel with the window of the mutation panel leaves its candidates to the
            # names of the mutation panel, at the same positions, so its own names fit.
            mutation_axis = panel["highlight_2"][1].axes
            survivor_axis = panel["highlight_3"][1].axes
            shared_window = (
                narrow_notes
                and mutation_axis is not None
                and survivor_axis is not None
                and mutation_axis.get_xlim() == survivor_axis.get_xlim()
                and mutation_axis.get_ylim() == survivor_axis.get_ylim()
            )
            for stage_index, (segments, rings) in enumerate(highlight):
                _show_highlight(
                    panel[f"highlight_{stage_index}"],
                    segments,
                    rings,
                    first,
                    second,
                    names[stage_index],
                    name_distances,
                    ("candidate",) if stage_index == 3 and shared_window else (),
                    narrow_notes,
                )
            _show_stack(
                panel["selection_stack"],
                [("members", current)],
                first,
                second,
                ranges,
                stack_distances,
                narrow_notes,
            )
            _show_stack(
                panel["survivor_stack"],
                [
                    ("kept", np.vstack((current[~use_new], mutated[use_new]))),
                    ("discarded", np.vstack((current[use_new], mutated[~use_new]))),
                ],
                first,
                second,
                ranges,
                stack_distances,
                narrow_notes,
            )
            updated.extend(_flatten_artists(panel.values()))
        # A connector entry shows only while its lines have a visible length.
        _show_connector_keys(connector_keys)
        # Counts in the survivor legend tell the decision also where markers stack.
        _count_survivors(axes[3], counted, use_new)
        _set_stage_title(
            figure,
            f"{caption}, iteration {record.iteration}, population size {record.population.shape[0]}"
            + (
                f"\nhighlighted: couple {couple + 1} (members "
                + " and ".join(str(int(row) + 1) for row in couple_rows)
                + "); "
                + ", ".join(
                    f"candidate {index + 1} vs member {int(row) + 1}: "
                    + ("won" if use_new[row] else "lost")
                    for index, row in enumerate(children_rows)
                )
                if couple_rows.size
                else ""
            ),
            title_size,
        )
        return tuple(updated)

    return update


def _particle_swarm_stage_update(
    result: PopulationOptimizationResult,
    frames: Sequence[ParticleSwarmIteration],
    figure: Figure,
    axes: Sequence[Axes],
    pairs: Sequence[tuple[int, int]],
    styles: ProgressStyleOptions,
    include_legend: bool,
    caption: str,
    layout: ColumnLayout = COLUMN_LAYOUTS["full"],
) -> FrameUpdate:
    """Create the artists of the particle-swarm panels and their frame callback.

    The module docstring explains the panels and the marker roles. The velocity arrows use
    design units, so each arrow shows its recorded displacement.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result that supplies the initial population and the bounds.
    frames : Sequence[ParticleSwarmIteration]
        Retained generation records, in history order.
    figure : Figure
        Stage figure from :func:`_create_stage_axes`.
    axes : Sequence[Axes]
        Panel axes in row order.
    pairs : Sequence[tuple[int, int]]
        Coordinate pairs of the panels.
    styles : ProgressStyleOptions
        Marker, line, and arrow styles; caller overrides replace the defaults.
    include_legend : bool
        True adds one legend for all panels at the top of the figure.
    caption : str
        Figure title before the iteration number.
    layout : ColumnLayout
        Print width, applied as in :func:`_differential_evolution_stage_update`.

    Returns
    -------
    FrameUpdate
        Callback ``update(frame) -> artists`` that draws generation ``frames[frame]``.
    """
    # Areas scale with the square of the marker scale (a marker size is a length).
    size = _marker_area(result) * layout.scale**2
    lines_scale = layout.scale
    title_size = _style_size("figure.titlesize")
    name_distances, stack_distances, narrow_notes = _note_placement(layout)
    current_options = _stage_marker_options(
        styles, _member(size, line_scale=lines_scale), styles.current_population
    )
    next_options = _stage_marker_options(
        styles,
        _filled("o", 0.8 * size, item_color(0), line_scale=lines_scale),
        styles.next_population,
    )
    individual_best_options = _stage_marker_options(
        styles,
        {
            "marker": "P",
            "s": 1.1 * size,
            "color": item_color(3),
            "edgecolors": "white",
            "linewidths": 0.5 * lines_scale,
        },
        styles.individual_best_position,
    )
    global_best_options = _stage_marker_options(
        styles,
        _filled(
            "*",
            4.0 * size,
            item_color(2),
            edge=darker_color(item_color(2), 0.55),
            line_scale=lines_scale,
        )
        # Above the highlight rings (4.3), so a ring around the traced particle never hides the
        # star.
        | {"zorder": 4.35},
        styles.global_best_position,
    )
    velocity_options = _artist_options(
        {
            "color": NEUTRAL_COLOR,
            "width": 0.005,
            "headwidth": 4.5,
            "headlength": 5.5,
            "headaxislength": 5.0,
            "alpha": 0.85,
            "zorder": 2.5,
        },
        styles.velocities,
    )
    count = result.initial_population.shape[0]
    # A large swarm draws the velocity arrows of an evenly spaced sample of particles only,
    # as the connector lines of the other stage figures; markers still show every particle.
    arrow_rows = _connector_sample(count)
    panels: list[dict[str, Any]] = []
    for index in range(len(pairs)):
        axis = axes[index]
        quiver = axis.quiver(
            np.zeros(arrow_rows.size),
            np.zeros(arrow_rows.size),
            np.zeros(arrow_rows.size),
            np.zeros(arrow_rows.size),
            angles="xy",
            scale_units="xy",
            scale=1.0,
            **cast(dict[str, Any], dict(velocity_options)),
        )
        panel: dict[str, Any] = {
            "individual_best": _stage_scatter(
                axis, "Individual Best Position", individual_best_options
            ),
            "global_best": _stage_scatter(axis, "Global Best Position", global_best_options),
            "current_population": _stage_scatter(axis, "Current Population", current_options),
            "next_population": _stage_scatter(axis, "Next Population", next_options),
            "velocities": quiver,
            "highlight": _highlight_artists(axis, size, lines_scale),
            # The step of the highlighted particle, from now to next: a black arrow, the
            # defining move of the swarm update.
            "highlight_step": _highlight_step(axis),
            "stack": _stack_text(axis),
        }
        # The pulls are thin and dashed, so the thick step arrow stands out from them.
        pull_lines = panel["highlight"][0]
        pull_lines.set_linestyle(_DASHED)
        pull_lines.set_linewidth(0.9 * lines_scale)
        if include_legend and index == 0:
            # The legend lists the swarm before its attraction targets.
            # A line stands in for the velocity arrows. Every panel shows the same five
            # roles, so one legend spans the top of the figure.
            # The shared legend names unavailable objective values of the background.
            unavailable = _unavailable_symbols((axis,))
            velocity_legend = Line2D(
                [],
                [],
                linestyle="None",
                marker=r"$\rightarrow$",
                markersize=14.0 * layout.scale,
                color=velocity_options.get("color", NEUTRAL_COLOR),
            )
            _figure_legend_above(
                axis.get_figure(root=False) or figure,
                [
                    panel["current_population"],
                    panel["next_population"],
                    panel["individual_best"],
                    panel["global_best"],
                    velocity_legend,
                    _role_symbol(axis, "now", 3.2 * size, lines_scale),
                    _role_symbol(axis, "next", 3.2 * size, lines_scale),
                    _step_symbol(layout.scale),
                    _highlight_symbol(_DASHED, 0.9 * lines_scale),
                    *unavailable,
                ],
                _entry_labels(
                    [
                        "current swarm",
                        "next swarm",
                        "personal best position",
                        "global best position",
                        "velocity (displacement)",
                        "highlighted particle now",
                        "highlighted particle next",
                        "step of the highlighted particle",
                        "links to its personal and global best positions",
                        *(str(symbol.get_label()) for symbol in unavailable),
                    ],
                    layout,
                ),
                # Two columns: the five base marks, then the four marks of the highlighted
                # particle, so each column is one group.
                max_columns=2,
            )
        panels.append(panel)
    sample_note = _connector_note(arrow_rows.size, count, "particles", "velocity arrows")
    if sample_note:
        _add_footnote(figure, sample_note)

    def update(frame: int) -> tuple[Artist, ...]:
        """Fill every panel from the positions, best positions, and velocities of one record."""
        # Bound range of each variable: the scale of the stack-count tolerance.
        ranges = np.asarray(result.problem.bounds.upper, dtype=np.float64) - np.asarray(
            result.problem.bounds.lower, dtype=np.float64
        )
        record = frames[frame]
        current = _population_start(result, frames, frame)
        personal_best = record.starting_personal_best_positions
        global_best = np.asarray(record.starting_global_best_position, dtype=np.float64).reshape(
            1, -1
        )
        following = np.asarray(record.population, dtype=np.float64)
        velocities = np.asarray(record.velocities, dtype=np.float64)
        # One particle traced: the one with the largest velocity, with lines from its current
        # position to its personal best and to the global best (the two pulls of the update).
        particle = int(np.argmax(np.linalg.norm(velocities, axis=1))) if velocities.size else 0
        pulls = [
            np.vstack((current[particle], personal_best[particle])),
            np.vstack((current[particle], global_best[0])),
        ]
        rings = np.vstack((current[particle], following[particle]))
        updated: list[Artist] = []
        for panel, (first, second) in zip(panels, pairs, strict=True):
            _set_step(
                panel["highlight_step"],
                current[particle, [first, second]],
                following[particle, [first, second]],
                3.2 * size,
            )
            _set_stage_offsets(panel["individual_best"], personal_best, first, second)
            _set_stage_offsets(panel["global_best"], global_best, first, second)
            _set_stage_offsets(panel["current_population"], current, first, second)
            _set_stage_offsets(panel["next_population"], following, first, second)
            quiver = panel["velocities"]
            quiver.set_offsets(current[arrow_rows][:, [first, second]])
            quiver.set_UVC(velocities[arrow_rows, first], velocities[arrow_rows, second])
            # Names and counts come last: they avoid the markers of this generation.
            _show_highlight(
                panel["highlight"],
                pulls,
                rings,
                first,
                second,
                ["now", "next"],
                name_distances,
                narrow=narrow_notes,
            )
            _show_stack(
                panel["stack"],
                [("next positions", following)],
                first,
                second,
                ranges,
                stack_distances,
                narrow_notes,
            )
            updated.extend(_flatten_artists(panel.values()))
        _set_stage_title(
            figure,
            f"{caption}, iteration {record.iteration}, population size {following.shape[0]}"
            + f"\nhighlighted: particle {particle + 1} (largest velocity magnitude)",
            title_size,
        )
        return tuple(updated)

    return update
