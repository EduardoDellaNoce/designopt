# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw the recorded stages of population optimization algorithms.

:func:`~designoptpy.point.plotting.plot_population_progress` selects these views with its
``stage`` option. Each view projects the recorded evidence of one generation onto pairs of
design coordinates. It draws saved decisions, so it never reruns a random operator.

Differential evolution. The selection polygon joins the random members used for a donor.
Adaptive records show the pairs in the random differences instead.
In the mutation panel, dashed lines show the differences. The arrow runs from the base to the
projected donor. Binomial crossover takes each trial coordinate from the donor or the target.
The current-to-rand strategy takes the entire donor. Survivor selection keeps either the
target or its trial. For strategy adaptation (SaDE), the title gives the highlighted strategy.
With retained controls, it also gives the mutation factor F and either the crossover probability
CR or the attraction factor K. See :mod:`designoptpy.point.methods.differential_evolution`.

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
draw as one dot. Stack notes count the designs at each crowded position. The densest
neighborhoods take priority. Each design contributes to at most one count per panel.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations, pairwise
from typing import Any, Literal, NamedTuple, cast
from weakref import WeakKeyDictionary, WeakSet

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import is_color_like, to_rgba
from matplotlib.figure import Figure, SubFigure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.quiver import Quiver
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox, ScaledTranslation
from matplotlib.typing import ColorType, LineStyleType

from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import wrap_note
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    COLUMN_LAYOUTS,
    GOLDEN_RATIO,
    GOOD_COLOR,
    ISO_RATIO,
    NEUTRAL_COLOR,
    NOTE_LINE_SPACING,
    PHASE_COLOR,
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
    _LEGEND_SOURCES,
    BOUNDS_GID,
    LEGEND_PADDING_GID,
    PopulationStage,
    ProgressStyleOptions,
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

# Entries follow DifferentialEvolutionIteration.strategy_indices. A SaDE record holds five
# random indices per row, even when its strategy uses only the first three or four.
_SADE_STRATEGIES = (
    ("DE/rand/1/bin", 3, r"$v=p_{r1}+F(p_{r2}-p_{r3})$"),
    (
        "DE/rand-to-best/2/bin",
        4,
        r"$v=p_{t}+F[(p_{b}-p_{t})+(p_{r1}-p_{r2})+(p_{r3}-p_{r4})]$",
    ),
    ("DE/rand/2/bin", 5, r"$v=p_{r1}+F[(p_{r2}-p_{r3})+(p_{r4}-p_{r5})]$"),
    ("DE/current-to-rand/1", 3, r"$v=p_{t}+K(p_{r1}-p_{t})+F(p_{r2}-p_{r3})$"),
)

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
"""Number of title lines that a stage figure has room for until its title is fit."""

_UNTITLED_HEIGHTS: WeakKeyDictionary[Figure, tuple[float, bool]] = WeakKeyDictionary()
"""Height in inches of the content of each stage figure without its title, and whether the
height limit of :func:`_stage_height` applies."""


def _title_height(lines: int, size: float) -> float:
    """Return the height of a figure title in inches, including its bottom margin.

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
    return lines * 1.4 * size / 72.0 + 0.15


def _stage_height(width: float, needed: float, limited: bool) -> float:
    """Return the height of a stage figure: the height of its content, at most sqrt(2) widths.

    A stage figure has the print width of its column. More panels make it taller, up to the
    ISO 216 portrait shape; past it, the constrained layout shrinks the panels to fit. The one
    exception is a staged figure (genetic algorithm, differential evolution): its four stage
    legends and panels need about 1.6 widths at full width and 2.5 at one column. At sqrt(2)
    widths the panels shrink under the legends, to about 1.2 inches at full width and to strips
    at one column, so the figure takes the tall-figure shape of its content
    (:func:`~designoptpy.core.plotting.style.nearest_shape_size`): the golden portrait at full
    width, and the height of its content at one column. Content up to 5 % above the golden
    portrait (a three-line title) tightens to it: the panels give up that height.

    Parameters
    ----------
    width : float
        Figure width in inches, positive.
    needed : float
        Height in inches of the content and the title, positive.
    limited : bool
        False for a staged figure, which takes the tall-figure shape of its content.

    Returns
    -------
    float
        Figure height in inches: ``min(needed, sqrt(2) * width)``, or the tall-figure height.
    """
    if limited:
        return min(needed, ISO_RATIO * width)
    if needed <= 1.05 * GOLDEN_RATIO * width:
        needed = min(needed, GOLDEN_RATIO * width)
    return nearest_shape_size(width, needed, minimum_height=needed)[1]


def _set_stage_title(
    figure: Figure,
    text: str,
    size: float | None = None,
    *,
    fit_height: bool = False,
) -> Text:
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
        True sets the figure height from its height without the title plus the height of this
        title (see :func:`_stage_height`). Only a static figure fits its height, once its title
        is final: the frames of an animation keep one size.

    Returns
    -------
    Text
        The wrapped title, ready for measurement.
    """
    title_size = _style_size("figure.titlesize") if size is None else size
    title = figure.suptitle(" ", fontsize=title_size, linespacing=1.4)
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
        untitled, limited = _UNTITLED_HEIGHTS[figure]
        needed = untitled + _title_height(lines, title_size)
        figure.set_figheight(_stage_height(figure.get_figwidth(), needed, limited))
    return title


def _entry_labels(
    labels: Sequence[str],
    layout: ColumnLayout,
    columns: int = 2,
    counted: Sequence[str] = (),
) -> list[str]:
    """Break long legend entries into lines that fit their share of the figure width.

    Call it inside the style context of the figure, because it reads the legend font size there.

    Parameters
    ----------
    labels : Sequence[str]
        Legend entry texts.
    layout : ColumnLayout
        Print width of the figure.
    columns : int
        Number of legends or legend columns side by side across the figure width.
    counted : Sequence[str]
        Entries that later get a count appended, such as ``"target kept: 57"``
        (:func:`_count_survivors`); their last line keeps room for five more characters.

    Returns
    -------
    list[str]
        Entry texts. Each text breaks at spaces to fit its share of the figure width, less 34
        points for the legend symbol, its gap, the column spacing, and a margin for the
        estimated text width.
    """
    size = _style_size("legend.fontsize")
    width = 72.0 * layout.width / columns - 34.0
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


def _note_placement(layout: ColumnLayout) -> tuple[tuple[float, ...], bool]:
    """Return the label distances and the ``narrow`` option of :func:`_place_labels`.

    Parameters
    ----------
    layout : ColumnLayout
        Print width of the figure.

    Returns
    -------
    tuple[tuple[float, ...], bool]
        Distances in points from a ring or stack to its label, nearest first, and True for the
        small panels of a one-column figure, whose labels also try three lines.
    """
    if _is_full_width(layout):
        return (6.0, 10.0, 15.0, 22.0, 30.0, 40.0, 52.0), False
    return (4.5, 7.5, 11.0, 16.0, 22.0, 30.0, 40.0), True


def _place_panel_labels(
    axes: Iterable[Axes], distances: tuple[float, ...], narrow: bool
) -> list[Annotation]:
    """Place the ring names and the stack count of each stage panel in one step.

    Parameters
    ----------
    axes : Iterable[Axes]
        Stage panels whose markers, rings, links, names, and counts are set for the frame.
    distances : tuple[float, ...]
        Label distances in points, nearest first, from :func:`_note_placement`.
    narrow : bool
        True for the small panels of a one-column figure.

    Returns
    -------
    list[Annotation]
        Names and counts without a free position, from :func:`_place_labels`.
    """
    failed: list[Annotation] = []
    for axis in axes:
        notes = _panel_labels(axis)
        if notes:
            failed += _place_labels(notes, _panel_obstacles(axis, narrow), distances, narrow)
    return failed


def _panel_labels(axis: Axes) -> list[Annotation]:
    """Return the visible ring names and stack count of a stage panel."""
    return [
        text
        for text in axis.texts
        if isinstance(text, Annotation)
        and text.get_gid() in (NAME_GID, STACK_NOTE_GID)
        and text.get_visible()
        and text.get_text()
    ]


def _move_crowded_names(figure: Figure, column: FigureColumn) -> None:
    """Move each ring name and stack count without a free position out of its panel.

    A static stage figure calls this after its last placement. A name without a free position
    would cover a mark or a link, so it hides, and the stage legend of its panel carries it
    instead, such as ``"competing members 1, 2"``. A longer entry can move the panels, so every
    label is placed again in the new layout. Then a stack count without a free position hides,
    and the footnote identifies the stack by its stage and coordinates;
    the dot stays at the counted point. A panel without its own legend, such as a
    particle-swarm panel, keeps every name and count.

    Parameters
    ----------
    figure : Figure
        Static stage figure, with the names placed in the final panel geometry.
    column : FigureColumn
        Print width of the figure.
    """
    layout = column_layout(column)
    distances, narrow = _note_placement(layout)
    for axis in figure.axes:
        legend = axis.get_legend()
        source = None if legend is None else _LEGEND_SOURCES.get(legend)
        if legend is None or source is None:
            continue
        # A name joins the entry whose ring has the shape and line style of its own ring.
        entries = [
            (_ROLE_STYLES[_RING_SYMBOL_ROLES[handle]], text)
            for handle, text in zip(source[0], legend.get_texts(), strict=False)
            if isinstance(handle, Artist) and handle in _RING_SYMBOL_ROLES
        ]
        notes = _panel_labels(axis)
        if not entries or not notes:
            continue

        def entries_of(
            note: Annotation, entries: Sequence[tuple[tuple[str, LineStyleType], Text]] = entries
        ) -> list[tuple[Text, str]]:
            """Return each name of a note with the legend entry of its ring style.

            A note of overlapping rings, such as ``"candidate 2, members 1, 2"``, gives one pair
            per ring. A note with a name without an entry gives no pairs, so it stays.
            """
            if note.get_gid() != NAME_GID:
                return []
            pairs = []
            for name in _split_names(" ".join(note.get_text().split())):
                # A detached list of random row names cannot identify the endpoints
                # of the highlighted differences. Keep their best local placement.
                if note.axes in _ADAPTIVE_MEMBERS and _ring_role(name) == "member":
                    return []
                style = _ROLE_STYLES[_ring_role(name)]
                entry = next((text for shape, text in entries if shape == style), None)
                if entry is None:
                    return []
                pairs.append((entry, name))
            return pairs

        # When one name of a role has no free position, every name of that role moves, so the
        # entry names all of them ("candidates 1, 2 of ...") and not one of two equal symbols.
        crowded = {
            entry
            for note in _place_labels(notes, _panel_obstacles(axis, narrow), distances, narrow)
            for entry, _ in entries_of(note)
        }
        moved: dict[Text, list[str]] = {}
        for note in notes:
            pairs = entries_of(note)
            if any(entry in crowded for entry, _ in pairs):
                for entry, name in pairs:
                    moved.setdefault(entry, []).append(name)
                note.set_visible(False)
        # At one column, the longer entry breaks into lines again to fit its share of the width.
        # At full width, an entry that would widen the legend breaks at the space nearest its
        # middle. A role word and its numbers ("candidates 1, 2") never break.
        longest = max(len(" ".join(text.get_text().split())) for text in legend.get_texts())
        for entry, names in moved.items():
            base = " ".join(entry.get_text().split())
            # A NUL character holds the place of each space that must not break.
            text = re.sub(r"(\w,?) (?=\d)", "\\1\x00", _named_entry(base, _join_names(names)))
            if not _is_full_width(layout):
                text = _entry_labels([text], layout)[0]
            elif len(text) > longest and " " in text:
                spaces = [index for index, character in enumerate(text) if character == " "]
                middle = min(spaces, key=lambda index: abs(index - len(text) / 2))
                text = text[:middle] + "\n" + text[middle + 1 :]
            entry.set_text(text.replace("\x00", " "))
    figure.draw_without_rendering()
    counts = []
    for note in _place_panel_labels(figure.axes, distances, narrow):
        legend = None if note.axes is None else note.axes.get_legend()
        if note.get_gid() == STACK_NOTE_GID and legend is not None:
            stage = legend.get_title().get_text().split(".")[0]
            count = " ".join(note.get_text().split()).removesuffix(" here")
            x, y = note.xy
            counts.append(f"stage {stage} at ({x:.4g}, {y:.4g}): {count}")
            note.set_visible(False)
    if counts:
        footnote, stack = _FOOTNOTE_LINES.get(figure, ("", ""))
        _set_footnote_text(figure, [*footnote.split("\n"), stack, "; ".join(counts)])
        figure.draw_without_rendering()
        _place_panel_labels(figure.axes, distances, narrow)
    # The four stage headings are legend titles. Subscripts and descenders change their
    # baselines even with equal row counts. Lift the shorter legends by the measured gap.
    panels = figure.axes[:4]
    if len(panels) == 4:
        width = _row_panels(panels[0])
        for start in range(0, len(panels), width):
            headings = [
                (legend, legend.get_title().get_transform().transform((0, 0))[1])
                for axis in panels[start : start + width]
                if (legend := axis.get_legend()) is not None and legend.get_title().get_text()
            ]
            if len(headings) < 2:
                continue
            top = max(y for _, y in headings)
            for legend, y in headings:
                shift = ScaledTranslation(0, (top - y) / figure.dpi, figure.dpi_scale_trans)
                legend.set_bbox_to_anchor(legend.get_bbox_to_anchor(), transform=shift)


def _named_entry(entry: str, name: str) -> str:
    """Return a legend entry with the ring names that its panel could not place.

    The numbers follow the word of the entry that names the role of the ring, in the number of
    the names: ``"competing members"`` and ``"members 1, 2"`` give ``"competing members 1, 2"``,
    and ``"candidates of the highlighted couple"`` and ``"candidate 2"`` give ``"candidate 2 of
    the highlighted couple"``. An entry without such a word takes the names in parentheses.
    """
    if name == entry:
        return entry
    word, _, numbers = name.partition(" ")
    words = entry.split(" ")
    if numbers:
        for index, other in enumerate(words):
            if _singular(other) == _singular(word):
                words[index] = f"{word} {numbers}"
                return " ".join(words)
    return f"{entry} ({name})"


def _split_names(text: str) -> list[str]:
    """Return the ring names of a shared note, one per ring, such as ``"member 1"``.

    ``"candidate 2, members 1, 2"`` gives ``["candidate 2", "member 1", "member 2"]``. A text
    that is not a list of numbered ring names, such as a donor step label, stays whole.
    """
    names = []
    for part in re.split(r", (?=[A-Za-z])", text):
        if re.fullmatch(r"r\d+|best|target(?: \d+)?", part):
            names.append(part)
            continue
        word, _, numbers = part.partition(" ")
        role = _singular(word)
        if role not in ("member", "candidate", "child", "parent") or not numbers:
            return [text]
        names += [f"{role} {number}" for number in numbers.split(", ")]
    return names


def _singular(word: str) -> str:
    """Return the singular of a ring role word, such as ``"child"`` for ``"children"``."""
    return "child" if word == "children" else word.removesuffix("s")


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
        Hidden note, placed later by :func:`_place_labels`.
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
        # A thin dark leader joins each name to its own ring; it is thinner than the grey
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
        gid=NAME_GID,
    )
    note.set_visible(False)
    return note


NAME_GID = "stage-ring-name"
"""Identifier of the names of highlighted rings."""

LEADER_COLOR = NEUTRAL_COLOR
"""Color of the leaders from names and counts to their marks: the dark grey of the notes, because
a light grey leader vanishes on the contour fill."""

LEADER_WIDTH = 0.5
"""Line width in points of the leaders, below the 0.6 points of the grey connector lines."""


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
"""Default number of named rings of a highlighted decision in one panel."""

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
    if word == "best" or word.isdigit() or (word[:1] == "r" and word[1:].isdigit()):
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
        Ring area in square points; a square role takes :data:`SQUARE_AREA_RATIO` of it, as in
        the panels.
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
        s=SQUARE_AREA_RATIO * size if marker == "s" else size,
        marker=marker,
        facecolors="none",
        edgecolors=HIGHLIGHT_COLOR,
        linewidths=1.3 * line_scale,
        linestyles=[linestyle],
    )
    symbol.remove()
    _RING_SYMBOL_ROLES[symbol] = role
    return symbol


_RING_SYMBOL_ROLES: WeakKeyDictionary[Artist, str] = WeakKeyDictionary()
"""Ring role of each legend symbol of :func:`_role_symbol`, so a ring name can join its entry."""

_ADAPTIVE_MEMBERS: WeakSet[Axes] = WeakSet()
"""Panels where the numbered equation terms must stay next to the corresponding members."""


SQUARE_AREA_RATIO = 0.7
"""Area of a highlight square as a fraction of the ring area. The square keeps a clear band
around the marker inside it, so the class of the followed design stays readable."""


def _highlight_artists(
    axis: Axes, size: float, line_scale: float = 1.0, *, name_count: int = HIGHLIGHT_NAMES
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
    name_count : int
        Number of label slots for the largest highlighted group in this panel.

    Returns
    -------
    tuple[LineCollection, PathCollection, PathCollection, tuple[Annotation, ...]]
        Dark connector lines, dark open circles, smaller dark open squares (see
        :data:`SQUARE_AREA_RATIO`), and the hidden name notes, all empty
        and drawn above the population.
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
    # The squares have no halo: a white halo would cover the marker inside a square, the design
    # that the reader follows.
    squares = axis.scatter(
        [],
        [],
        s=SQUARE_AREA_RATIO * 3.2 * size,
        marker="s",
        facecolors="none",
        edgecolors=HIGHLIGHT_COLOR,
        linewidths=1.3 * line_scale,
        zorder=4.3,
        clip_on=False,
        in_layout=False,
        gid=HIGHLIGHT_GID,
    )
    squares.set_visible(False)
    # Names take a white text halo, not an opaque box, so they do not cut markers.
    names = tuple(_panel_note(axis, boxed=False) for _ in range(name_count))
    if axis in _ADAPTIVE_MEMBERS:
        # Narrow panels use smaller rings. End each leader at the visible outline.
        for note in names:
            if note.arrow_patch is not None:
                note.arrow_patch.shrinkB = 0.5 * (np.sqrt(3.2 * size) + 1.3 * line_scale)
    return lines, rings, squares, names


def _show_highlight(
    artists: tuple[LineCollection, PathCollection, PathCollection, tuple[Annotation, ...]],
    segments: Sequence[np.ndarray],
    points: np.ndarray,
    first: int,
    second: int,
    names: Sequence[str] = (),
    trials: np.ndarray | None = None,
) -> None:
    """Fill the highlight artists of one panel with design rows.

    Each ring takes the shape and line style of its role (:data:`_ROLE_STYLES`). Rings that
    coincide in this projection share one note, so names do not overprint. The names point at
    their rings; :func:`_place_panel_labels` places them. A ring on a square (a trial on its
    target) is drawn larger, so both marks stay visible. An empty ring set and unused names stay
    hidden.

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
    trials : np.ndarray or None
        Trial positions to check for other trials under the highlighted square.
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
    # The equal-aspect box is applied first, so the page positions are the drawn ones.
    axis.apply_aspect()
    # The squares take SQUARE_AREA_RATIO of the ring area (see _highlight_artists).
    ring_area = float(squares.get_sizes()[0]) / SQUARE_AREA_RATIO
    ring_radius = 0.5 * float(np.sqrt(ring_area)) * axis.figure.dpi / 72.0
    ring_centers: np.ndarray = (
        axis.transData.transform(shown[:, [first, second]]) if shown.size else np.empty((0, 2))
    )

    if "trial" in names and segments:
        # Stop the target-to-trial link at the two outlines. A line through the
        # center of an open marker would obscure the survivor decision.
        target, trial = ring_centers[0], ring_centers[-1]
        delta = trial - target
        length = float(np.hypot(*delta))
        if length > 2 * ring_radius:
            offset = delta * (ring_radius / length)
            lines.set_segments(
                [axis.transData.inverted().transform([target + offset, trial - offset])]
            )
        else:
            lines.set_segments([])

    def overlap(one: int, other: int) -> bool:
        """Return whether two highlighted designs need one shared label."""
        # Separate nearby members when their centers can still take distinct leaders.
        distance = np.hypot(*(ring_centers[one] - ring_centers[other]))
        if axis in _ADAPTIVE_MEMBERS and roles[one] == roles[other] == "member":
            return bool(distance < ring_radius)
        return bool(distance < 2.0 * ring_radius)

    # Rings that overlap on the page share one note, so names do not overprint and two leaders
    # do not end at one spot: equal names count ("candidate (times 2)"), different names are
    # listed.
    groups: list[list[int]] = []
    for index in range(min(len(names), shown.shape[0])):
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
        if (
            axis in _ADAPTIVE_MEMBERS
            and unique == ["donor", "trial"]
            and np.array_equal(shown[members[0]], shown[members[1]])
        ):
            text = "trial"
        if "donor" in group_names and "r1" in names[: shown.shape[0]]:
            # Only strategies with a target base include it in the donor panel.
            donor = names.index("donor")
            base = names.index("target") if "target" in names else names.index("r1")
            if overlap(donor, base):
                step = shown[donor, [first, second]] - shown[base, [first, second]]
                text = f"{text}: step ({_signed(step[0])}, {_signed(step[1])})"
        if trials is not None and unique == ["trial"]:
            # A second triangle inside the square can look like one accepted trial.
            centers = axis.transData.transform(trials[:, [first, second]])
            distance = np.linalg.norm(centers - ring_centers[members[0]], axis=1)
            nearby = np.count_nonzero((distance > 0) & (distance < ring_radius))
            if nearby:
                text = f"trial + {nearby} nearby"
        labels.append((text, members[0]))
    for slot, note in enumerate(notes):
        if slot >= len(labels):
            note.set_visible(False)
            continue
        text, index = labels[slot]
        note.set_text(text)
        note.set_visible(True)
        note.xy = (float(shown[index, first]), float(shown[index, second]))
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
        np.where(on_square, 2.5 * ring_area, ring_area) if on_square.size else [ring_area]
    )
    rings.set_linestyle(
        [_ROLE_STYLES[role][1] for role, square in zip(roles, is_square, strict=True) if not square]
        or ["solid"]
    )
    _set_stage_offsets(squares, shown[is_square], first, second)


LABEL_INSET = 3.0
"""Distance in points that a name or count keeps from the axes edges and the edge triangles."""

LABEL_GAP = 0.6
"""Clear space between two labels, in font sizes, so two names never read as one phrase."""

_SAMPLE_SPACING = 3.0
"""Distance in pixels between the points sampled along a line obstacle."""

LEADER_CLEARANCE = 3.0
"""Distance in points from a text box to the start of its leader.

Matplotlib clips the leader 2 points outside the text (half of its 4-point pad) and then
shortens it by ``shrinkA`` (1 point).
"""


class _Obstacles(NamedTuple):
    """Display-space obstacles of the labels of one panel, in pixels.

    Attributes
    ----------
    marks : np.ndarray
        Shape (n, 3): center x, center y, and radius of each drawn marker.
    rings : np.ndarray
        Shape (n, 3): center and radius of each highlight ring or square.
    lines : np.ndarray
        Shape (n, 2): points along the lines that a label must not cover: highlight links,
        arrows, and the bounds outline.
    soft : np.ndarray
        Shape (n, 2): points along the grey connector lines. A label covers them only when no
        position is free of them.
    links : np.ndarray
        Shape (n, 4): start x, start y, end x, and end y of each straight piece of the highlight
        links and arrows. A leader must not cross them, also inside the rings of its point.
        Empty by default.
    """

    marks: np.ndarray
    rings: np.ndarray
    lines: np.ndarray
    soft: np.ndarray
    links: np.ndarray = np.empty((0, 4))


def _line_samples(path: np.ndarray) -> np.ndarray:
    """Return points every :data:`_SAMPLE_SPACING` pixels along a display polyline, shape (n, 2)."""
    samples = [np.empty((0, 2))]
    for start, stop in pairwise(np.asarray(path, dtype=np.float64).reshape(-1, 2)):
        if np.all(np.isfinite(start)) and np.all(np.isfinite(stop)):
            steps = max(2, int(np.hypot(*(stop - start)) / _SAMPLE_SPACING) + 1)
            samples.append(start + np.linspace(0.0, 1.0, steps)[:, None] * (stop - start))
    return np.vstack(samples)


def _marker_circles(axis: Axes, collection: PathCollection) -> np.ndarray:
    """Return the display centers and outer radii of the markers of a set, shape (n, 3)."""
    offsets = np.asarray(collection.get_offsets(), dtype=np.float64).reshape(-1, 2)
    sizes = np.asarray(collection.get_sizes(), dtype=np.float64)
    paths = collection.get_paths()
    if offsets.shape[0] == 0 or sizes.size == 0 or not paths:
        return np.empty((0, 3))
    # The marker path has unit size; its farthest vertex gives the outer radius (0.5 for a
    # circle, 0.71 for a square).
    reach = float(np.max(np.hypot(*np.asarray(paths[0].vertices).T)))
    radii = reach * np.sqrt(np.resize(sizes, offsets.shape[0])) * axis.figure.dpi / 72.0
    return np.column_stack((axis.transData.transform(offsets), radii))


def _panel_obstacles(axis: Axes, narrow: bool) -> _Obstacles:
    """Collect the obstacles of the labels of a stage panel from its visible artists."""
    marks, rings = [np.empty((0, 3))], [np.empty((0, 3))]
    lines, soft = [np.empty((0, 2))], [np.empty((0, 2))]
    links = [np.empty((0, 4))]
    for collection in axis.collections:
        if not collection.get_visible():
            continue
        if isinstance(collection, PathCollection):
            circles = _marker_circles(axis, collection)
            (rings if collection.get_gid() == HIGHLIGHT_GID else marks).append(circles)
        elif isinstance(collection, Quiver):
            # The step arrow of the highlighted design and the velocity arrows, tail to head.
            tails = np.asarray(collection.get_offsets(), dtype=np.float64).reshape(-1, 2)
            heads = tails + np.column_stack((collection.U, collection.V))
            for tail, head in zip(tails, heads, strict=True):
                path = axis.transData.transform(np.vstack((tail, head)))
                lines.append(_line_samples(path))
                links.append(path.reshape(1, 4))
        elif isinstance(collection, LineCollection):
            highlight = collection.get_gid() == HIGHLIGHT_GID
            for segment in collection.get_segments():
                path = axis.transData.transform(np.asarray(segment, dtype=np.float64))
                (lines if highlight else soft).append(_line_samples(path))
                if highlight:
                    links.append(np.hstack((path[:-1], path[1:])))
    for patch in axis.patches:
        if patch.get_gid() == BOUNDS_GID and patch.get_visible():
            corners = patch.get_patch_transform().transform(
                np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
            )
            (soft if narrow and axis in _ADAPTIVE_MEMBERS else lines).append(
                _line_samples(axis.transData.transform(corners))
            )
    return _Obstacles(
        np.vstack(marks), np.vstack(rings), np.vstack(lines), np.vstack(soft), np.vstack(links)
    )


def _text_variants(text: str, narrow: bool) -> list[str]:
    """Return a label text on one line and its line-broken forms, fewest lines first.

    A list of names breaks between names, not inside a numbered group such as "members 1, 2".
    Another text of three or more words breaks at the space nearest its middle; math text is
    never split. ``narrow`` adds a three-line form, for the small panels of a one-column figure.
    """
    texts = [text]
    if text.startswith("trial + "):
        texts.append(text.replace(" + ", "\n+ "))
    elif re.search(r", (?=[A-Za-z])", text):
        texts.append(re.sub(r", (?=[A-Za-z])", ",\n", text))
    elif text.count(" ") >= 2 and "$" not in text:
        spaces = [index for index, character in enumerate(text) if character == " "]
        middle = min(spaces, key=lambda index: abs(index - len(text) / 2))
        texts.append(text[:middle] + "\n" + text[middle + 1 :])
    if narrow and len(texts) == 2 and "$" not in text:
        lines = texts[1].split("\n")
        longest = max(range(len(lines)), key=lambda index: len(lines[index]))
        line = lines[longest]
        spaces = [index for index, character in enumerate(line) if character == " "]
        if spaces:
            middle = min(spaces, key=lambda index: abs(index - len(line) / 2))
            lines[longest] = line[:middle] + "\n" + line[middle + 1 :]
            texts.append("\n".join(lines))
    return texts


def _label_candidates(
    point: np.ndarray, sizes: Sequence[tuple[float, float]], distances: np.ndarray, area: Bbox
) -> np.ndarray:
    """Return candidate text boxes of one label, shape (n, 6): x0, y0, x1, y1, text form, priority.

    Priority zero marks nearby positions. One marks the grid. Adaptive panels use two
    for positions that could suggest a different ring.
    Around the point, at each distance: right, left, above, below, the four diagonals, and four
    places above or below beside the vertical through the point. Then a grid over the whole
    area, one text height apart, for a crowded panel whose only free room is farther away.
    """
    rows: list[tuple[float, float, float, float, float, float]] = []
    px, py = float(point[0]), float(point[1])
    for form, (width, height) in enumerate(sizes):
        # Slide labels inward only if both margins fit. A narrow swarm panel needs
        # centered labels to avoid pushing its neighbor out of the layout.
        centered = px - 0.5 * width
        if area.width > width + 2.0 * height:
            centered = max(area.x0 + height, min(centered, area.x1 - height - width))
        corners: list[tuple[float, float]] = []
        for distance in distances:
            diagonal = np.sqrt(0.5) * distance
            corners += [
                (px + distance, py - 0.5 * height),
                (px - distance - width, py - 0.5 * height),
                (centered, py + distance),
                (centered, py - distance - height),
                (px + diagonal, py + diagonal),
                (px - diagonal - width, py + diagonal),
                (px + diagonal, py - diagonal - height),
                (px - diagonal - width, py - diagonal - height),
                (px + 2.0, py + distance),
                (px - 2.0 - width, py + distance),
                (px + 2.0, py - distance - height),
                (px - 2.0 - width, py - distance - height),
            ]
        rows += [(x, y, x + width, y + height, float(form), 0.0) for x, y in corners]
        if area.width > width and area.height > height:
            columns = max(2, int((area.width - width) / height) + 1)
            lines = max(2, int((area.height - height) / height) + 1)
            rows += [
                (x, y, x + width, y + height, float(form), 1.0)
                for x in np.linspace(area.x0, area.x1 - width, columns)
                for y in np.linspace(area.y0, area.y1 - height, lines)
            ]
    return np.array(rows, dtype=np.float64)


def _leader_ends(boxes: np.ndarray, point: np.ndarray, clearance: float) -> np.ndarray:
    """Return where Matplotlib starts the leader of each text box, shape (n, 2).

    Matplotlib draws the leader of a note with an ``arrowstyle`` from the text center toward
    the point, and starts it ``clearance`` pixels outside the text box (see
    :data:`LEADER_CLEARANCE`). A point within that margin gets no leader: its end is the point.
    """
    center = 0.5 * (boxes[:, :2] + boxes[:, 2:4])
    half = 0.5 * (boxes[:, 2:4] - boxes[:, :2]) + clearance
    along = point - center
    reach = np.min(half / np.maximum(np.abs(along), 1e-12), axis=1)
    return np.asarray(center + np.minimum(reach, 1.0)[:, None] * along)


def _segment_distances(starts: np.ndarray, ends: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return the distance of each point to each segment, shape (n_segments, n_points)."""
    along = ends - starts
    length2 = np.maximum(np.sum(along**2, axis=1), 1e-12)
    offset = points[None, :, :] - starts[:, None, :]
    t = np.clip(np.einsum("nmk,nk->nm", offset, along) / length2[:, None], 0.0, 1.0)
    nearest = starts[:, None, :] + t[:, :, None] * along[:, None, :]
    return np.asarray(np.hypot(*(points[None, :, :] - nearest).transpose(2, 0, 1)))


def _segments_enter_box(starts: np.ndarray, ends: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Return whether each segment passes through its box ``[x0, y0, x1, y1]`` (Liang-Barsky).

    The segments, shape (n, 2) each end, and the boxes, shape (4,) or (n, 4), broadcast.
    """
    shape = np.broadcast_shapes(starts.shape[:-1], np.shape(box)[:-1])
    low, high = np.zeros(shape), np.ones(shape)
    along = ends - starts
    for axis_index, (lower, upper) in enumerate(
        ((box[..., 0], box[..., 2]), (box[..., 1], box[..., 3]))
    ):
        step = along[:, axis_index]
        start = starts[:, axis_index]
        flat = np.abs(step) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = np.where(flat, -np.inf, (lower - start) / step)
            t1 = np.where(flat, np.inf, (upper - start) / step)
        enter, leave = np.minimum(t0, t1), np.maximum(t0, t1)
        outside = flat & ((start < lower) | (start > upper))
        low = np.where(outside, 2.0, np.maximum(low, enter))
        high = np.minimum(high, leave)
    return low < high


def _cross_segment(
    starts: np.ndarray, ends: np.ndarray, c: np.ndarray, d: np.ndarray
) -> np.ndarray:
    """Return whether each segment properly crosses the segment from ``c`` to ``d``."""

    def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Return the signed area of the triangles p, q, r (positive for a left turn)."""
        return np.asarray(
            (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
            - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
        )

    return np.asarray(
        (side(starts, ends, c) * side(starts, ends, d) < 0.0)
        & (side(c, d, starts) * side(c, d, ends) < 0.0)
    )


def _label_costs(
    boxes: np.ndarray,
    point: np.ndarray,
    obstacles: _Obstacles,
    area: Bbox,
    placed: Sequence[np.ndarray],
    leaders: Sequence[np.ndarray],
    pixels: float,
    clearance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the conflicts and the ranking score of each candidate box of one label.

    The conflicts count what the label must not touch (see :func:`_place_labels`); zero means a
    free position. The score is the leader length, plus half a text height per covered point of
    a grey connector and per extra text line.
    """
    x0, y0, x1, y1 = (boxes[:, k : k + 1] for k in range(4))
    pad = 0.15 * pixels
    outside = (
        np.maximum(area.x0 - x0, 0.0)
        + np.maximum(x1 - area.x1, 0.0)
        + np.maximum(area.y0 - y0, 0.0)
        + np.maximum(y1 - area.y1, 0.0)
    )[:, 0]

    def circles_under(circles: np.ndarray, margin: float = pad) -> np.ndarray:
        """Count the circles that the text box, widened by its halo, touches."""
        if circles.shape[0] == 0:
            return np.zeros(boxes.shape[0])
        cx, cy, radius = circles[:, 0], circles[:, 1], circles[:, 2]
        dx = np.maximum(np.maximum(x0 - cx, 0.0), cx - x1)
        dy = np.maximum(np.maximum(y0 - cy, 0.0), cy - y1)
        return np.asarray(np.count_nonzero(dx**2 + dy**2 < (radius + margin) ** 2, axis=1))

    def points_under(points: np.ndarray) -> np.ndarray:
        """Count the line points under the text box widened by its halo."""
        if points.shape[0] == 0:
            return np.zeros(boxes.shape[0])
        x, y = points[:, 0], points[:, 1]
        return np.asarray(
            np.count_nonzero(
                (x >= x0 - pad) & (x <= x1 + pad) & (y >= y0 - pad) & (y <= y1 + pad), axis=1
            )
        )

    gap = LABEL_GAP * pixels
    labels = np.zeros(boxes.shape[0])
    for other in placed:
        labels += (np.minimum(x1 + gap, other[2]) > np.maximum(x0 - gap, other[0]))[:, 0] & (
            np.minimum(y1 + gap, other[3]) > np.maximum(y0 - gap, other[1])
        )[:, 0]
    # The marks and rings that cover the point belong to it: a leader starts beyond them.
    own = [
        circles[np.hypot(*(circles[:, :2] - point).T) < circles[:, 2]]
        for circles in (obstacles.marks, obstacles.rings)
    ]
    reaches = [float(np.max(np.hypot(*(c[:, :2] - point).T) + c[:, 2])) for c in own if c.size]
    skip = max([2.0 * pad, *reaches])
    ends = _leader_ends(boxes, point, clearance)
    lengths = np.hypot(*(ends - point).T)
    # Conflict weights rank the positions of a label without a free position: text on text
    # first, then text on a ring, a leader through a label or ring, crossing leaders, text on a
    # marker, text on a line, a leader across a marker, and last a thin leader across a line.
    # An earlier leader through the text, widened by its halo, counts as a leader through a
    # label. The exact segment test also finds a leader that passes a corner of the text.
    padded = np.column_stack((x0 - pad, y0 - pad, x1 + pad, y1 + pad))
    for other in leaders:
        labels += 0.2 * _segments_enter_box(other[0:1], other[1:2], padded)
    text = (
        1000.0 * (outside + labels)
        + 300.0 * circles_under(obstacles.rings)
        + 50.0 * circles_under(obstacles.marks)
        + 20.0 * points_under(obstacles.lines)
    )
    score = lengths + 0.5 * pixels * (points_under(obstacles.soft) + boxes[:, 4])
    # A note next to a different marker can look like its label, even without overlap.
    other_marks = obstacles.marks[np.hypot(*(obstacles.marks[:, :2] - point).T) >= skip]
    score += pixels * circles_under(other_marks, 0.6 * pixels)
    # The leaders are checked only where the text is free; without a free text, the 64 best
    # positions are checked, and the others count as blocked.
    checked = text == 0.0
    if not np.any(checked):
        checked[np.argsort(text * 1.0e6 + score)[:64]] = True
    long = checked & (lengths > skip + 1.0)
    starts = point + (skip / np.maximum(lengths, 1e-12))[:, None] * (ends - point)
    leader = np.where(checked, 0.0, 1.0e5)
    # A highlight link that passes the point inside its rings is not a mark of the point: the
    # whole drawn leader must not cross it. A link that ends at the point does not cross.
    for link in obstacles.links:
        leader += 10.0 * (checked & _cross_segment(point[None, :], ends, link[:2], link[2:]))
    if np.any(long):
        s, e = starts[long], ends[long]
        hits = np.zeros(s.shape[0])
        for circles, weight in ((obstacles.marks, 30.0), (obstacles.rings, 200.0)):
            circles = circles[np.hypot(*(circles[:, :2] - point).T) >= skip]
            if circles.shape[0]:
                hits += weight * np.count_nonzero(
                    _segment_distances(s, e, circles[:, :2]) < circles[:, 2] + 0.5, axis=1
                )
        if obstacles.lines.shape[0]:
            # Line points lie one sample spacing apart, so a crossing leader passes within half
            # a spacing of one of them.
            hits += 10.0 * np.count_nonzero(
                _segment_distances(s, e, obstacles.lines) < 0.5 * _SAMPLE_SPACING + 0.5, axis=1
            )
        for box in placed:
            hits += 200.0 * _segments_enter_box(s, e, box)
        for other in leaders:
            hits += 150.0 * _cross_segment(s, e, other[0], other[1])
        leader[long] = hits
    return text + leader, score


def _place_labels(
    notes: Sequence[Annotation],
    obstacles: _Obstacles,
    distances: Sequence[float],
    narrow: bool = False,
) -> list[Annotation]:
    """Place the names and counts of one panel together, each at a free position near its point.

    Parameters
    ----------
    notes : Sequence[Annotation]
        Visible notes of one axes, with their text and point (``xy``) set, in priority order.
    obstacles : _Obstacles
        Marks and lines in display pixels that a label must not cover.
    distances : Sequence[float]
        Distances in points from a point to its text, nearest first; a grid over the panel
        follows them.
    narrow : bool
        True, for the small panels of a one-column figure, adds a three-line form of each text.

    Returns
    -------
    list[Annotation]
        Notes without a free position; each takes its position of fewest conflicts.

    Notes
    -----
    A position is free when the text box, widened by its white halo, lies inside the axes
    (:data:`LABEL_INSET` from each edge), keeps :data:`LABEL_GAP` from every other label, and
    covers no marker, ring, highlight link, arrow, or bounds outline; and when its leader, beyond
    the marks of its own point, crosses no marker, ring, highlight link, label, or leader. Free
    positions rank by leader length. Covered grey connectors and extra text lines add to it.
    Adaptive donor labels can cover grey connectors to stay near their equation terms.
    Narrow adaptive panels also allow a one-point inset and text over the bounds.
    The labels are placed one by one. When a label finds no free position, it moves to the front
    and the placement starts again, so the most constrained label chooses first.
    """
    if not notes:
        return []
    axes = notes[0].axes
    figure = None if axes is None else axes.get_figure(root=True)
    renderer = None if figure is None else getattr(figure.canvas, "get_renderer", lambda: None)()
    if axes is None or figure is None or renderer is None:
        return []
    axes.apply_aspect()
    scale = figure.dpi / 72.0
    inset = (1.0 if narrow and axes in _ADAPTIVE_MEMBERS else LABEL_INSET) * scale
    clearance = LEADER_CLEARANCE * scale
    box = axes.get_window_extent(renderer)
    area = Bbox.from_extents(box.x0 + inset, box.y0 + inset, box.x1 - inset, box.y1 - inset)
    steps = np.asarray(distances, dtype=np.float64) * scale

    def near_area(points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Keep the obstacles that reach the area of the axes."""
        reach = margin + (points[:, 2] if points.shape[1] == 3 else 0.0)
        return np.asarray(
            points[
                (points[:, 0] >= box.x0 - reach)
                & (points[:, 0] <= box.x1 + reach)
                & (points[:, 1] >= box.y0 - reach)
                & (points[:, 1] <= box.y1 + reach)
            ]
        )

    obstacles = obstacles._replace(
        marks=near_area(obstacles.marks, 2.0),
        rings=near_area(obstacles.rings, 2.0),
        lines=near_area(obstacles.lines, 2.0),
        # Short leaders help identify which endpoints enter the donor equation.
        soft=obstacles.soft[:0] if axes in _ADAPTIVE_MEMBERS else near_area(obstacles.soft, 2.0),
    )
    labels = []
    for note in notes:
        texts = _text_variants(note.get_text(), narrow)
        sizes = []
        for text in texts:
            note.set_text(text)
            note.set_horizontalalignment("left")
            note.set_verticalalignment("bottom")
            extent = _text_extent(note, renderer)
            sizes.append((extent.width, extent.height))
        point = axes.transData.transform(np.asarray(note.xy, dtype=np.float64))
        candidates = _label_candidates(point, sizes, steps, area)
        if axes in _ADAPTIVE_MEMBERS:
            # Keep horizontal labels beside members close to the top or bottom edge.
            edge = inset if _ring_role(texts[0]) == "member" else LABEL_INSET * scale
            dy = np.maximum(0, box.y0 + edge - candidates[:, 1]) - np.maximum(
                0, candidates[:, 3] - (box.y1 - edge)
            )
            candidates[:, [1, 3]] += dy[:, None]
            # Prefer a name beside its own ring over one beside a different ring.
            centers = (candidates[:, :2] + candidates[:, 2:4]) / 2
            own = np.hypot(*(centers - point).T)
            for ring in obstacles.rings:
                if np.any(ring[:2] != point):
                    nearer = np.hypot(*(centers - ring[:2]).T) < own + scale
                    candidates[nearer, 5] = 2.0
        labels.append((note, texts, point, candidates, float(note.get_fontsize()) * scale))

    def attempt(order: list[int]) -> tuple[int, float, list[tuple[int, int]], list[int]]:
        """Place the labels in ``order``; return the failures, total score, choices, and failed."""
        placed: list[np.ndarray] = []
        leaders: list[np.ndarray] = []
        extra = obstacles
        total, chosen = 0.0, []
        failed: list[int] = []
        for index in order:
            _, _, point, candidates, pixels = labels[index]
            # The positions near the point come first; the grid over the panel only when none
            # of them is free.
            near = np.flatnonzero(candidates[:, 5] == 0.0)
            if not near.size:
                near = np.arange(len(candidates))
            conflicts, score = _label_costs(
                candidates[near], point, extra, area, placed, leaders, pixels, clearance
            )
            costs = conflicts * 1.0e6 + score
            best = int(near[np.argmin(costs)])
            if np.min(conflicts) > 0.0:
                conflicts, score = _label_costs(
                    candidates, point, extra, area, placed, leaders, pixels, clearance
                )
                # If only the grid has room, prefer a label closer to its own ring.
                score += np.where(candidates[:, 5] == 2.0, area.width + area.height, 0.0)
                costs = conflicts * 1.0e6 + score
                best = int(np.argmin(costs))
            # A label nearer another ring can identify the wrong outcome.
            # When available, the legend can carry that name instead.
            if np.min(conflicts) > 0.0 or candidates[best, 5] == 2.0:
                failed.append(index)
            total += float(np.min(costs))
            chosen.append((index, best))
            placed.append(candidates[best, :4])
            end = _leader_ends(candidates[best : best + 1], point, clearance)[0]
            leaders.append(np.vstack((point, end)))
            # Later labels do not cover this leader.
            extra = extra._replace(
                lines=np.vstack((extra.lines, _line_samples(np.vstack((point, end)))))
            )
        return len(failed), total, chosen, failed

    order = list(range(len(labels)))
    best_result = current = attempt(order)
    for _ in range(len(labels) - 1):
        failed_index = current[3][0] if current[3] else None
        if failed_index is None or order[0] == failed_index:
            break
        order = [failed_index, *(index for index in order if index != failed_index)]
        current = attempt(order)
        if (current[0], current[1]) < (best_result[0], best_result[1]):
            best_result = current
    for index, best in best_result[2]:
        note, texts, point, candidates, pixels = labels[index]
        x0, y0, x1, _, form, _ = candidates[best]
        # Text left of the point aligns right, text across the point centers, so the lines of
        # a multi-line label justify toward the point.
        if x1 <= point[0] + 1.0:
            horizontal, anchor = "right", x1
        elif x0 >= point[0] - 1.0:
            horizontal, anchor = "left", x0
        else:
            horizontal, anchor = "center", 0.5 * (x0 + x1)
        note.set_text(texts[int(form)])
        note.set_horizontalalignment(cast(Literal["left", "right", "center"], horizontal))
        note.set_verticalalignment("bottom")
        note.set_position(((anchor - point[0]) / scale, (y0 - point[1]) / scale))
        if axes in _ADAPTIVE_MEMBERS and note.get_gid() == NAME_GID and note.arrow_patch:
            # Matplotlib draws an untrimmed leader if it cannot shorten it at the ring.
            # An adjacent label needs no leader through the outcome marker.
            end = _leader_ends(candidates[best : best + 1], point, clearance)[0]
            # Keep short leaders for equation terms among several similar rings.
            center = 0.5 * (candidates[best, :2] + candidates[best, 2:4])
            reach = np.hypot(*(center - point)) + 0.5 * pixels
            # A donor and a trial can share a center. Only a different point competes.
            crowded = any(
                np.any(ring[:2] != point) and np.hypot(*(ring[:2] - center)) < reach
                for ring in obstacles.rings
            )
            note.arrow_patch.shrinkA = 0.0 if crowded else 1.0
            minimum = 1.0 if narrow or crowded else 2.0
            note.arrow_patch.set_visible(
                np.hypot(*(end - point)) > (note.arrow_patch.shrinkB + minimum) * scale
            )
    return [labels[index][0] for index in best_result[3]]


def _flatten_artists(values: Iterable[object]) -> list[Artist]:
    """Return the artists of a panel dictionary once each, in panel order, with tuples unpacked.

    A stack-count note is followed by its end dot.
    """
    flat: list[Artist] = []
    for value in values:
        if isinstance(value, (tuple, list)):
            flat.extend(_flatten_artists(value))
        else:
            flat.append(cast(Artist, value))
            if isinstance(value, Annotation) and value in _STACK_DOTS:
                flat.append(_STACK_DOTS[value])
    return flat


STACK_TOLERANCE = 0.005
"""Distance, as a fraction of each plotted range, within which designs count as one stack."""

STACK_FOOTNOTE = (
    "Stacks group designs within 0.5 % of each axis range or bound range, whichever is shorter."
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

ONE_BAND_NOTE = "no contour line in the zoomed views: each lies inside one objective band"
"""Contour line of a zoomed population figure whose panels each show one band of the shading."""

_FOOTNOTE_LINES: WeakKeyDictionary[Figure, tuple[str, str]] = WeakKeyDictionary()
"""Notes (one sentence per line, the contour note last) and stack-count note of each figure.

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
    drawn (a connector sample, a zoom, a rule) go to the footnote in its smaller font. The
    figure grows by the added lines, up to its height limit (:func:`_stage_height`).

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
    # The contour line explains the background, so it follows the notes about the marks.
    lines = [line for line in notes.split("\n") if line]
    contour = [line for line in lines if line.startswith(("shaded bands", ONE_BAND_NOTE))]
    rest = [line for line in lines if line not in contour]
    _FOOTNOTE_LINES[figure] = ("\n".join([*rest, note, *contour]), stack)
    _set_footnote_text(figure, [*_FOOTNOTE_LINES[figure][0].split("\n"), stack])
    if figure in _UNTITLED_HEIGHTS:
        untitled, limited = _UNTITLED_HEIGHTS[figure]
        added = (wrapped.count("\n") + 1) * 1.2 * size / 72.0
        _UNTITLED_HEIGHTS[figure] = (untitled + added, limited)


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
            "shrinkB": 3.0,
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
        # A stack at a selected parent keeps its plus visible above the leader dot.
        zorder=2.5,
        clip_on=False,
        visible=False,
    )
    _STACK_DOTS[note] = dot
    return note


def _show_stack(
    notes: list[Annotation],
    groups: Sequence[tuple[str, np.ndarray]],
    first: int,
    second: int,
    ranges: np.ndarray,
) -> None:
    """Count disjoint stacks in order of decreasing neighborhood size.

    The note states how many designs of each named set lie there, for example ``"74 kept, 26
    discarded here"``. A thin leader with a dot at the point joins it to the stack;
    :func:`_place_panel_labels` places it.

    Parameters
    ----------
    notes : list[Annotation]
        Reusable notes from :func:`_stack_text`, initially one per panel.
    groups : Sequence[tuple[str, np.ndarray]]
        Named design sets, each shape (n_designs, n_variables), such as ``("kept", ...)``.
    first, second : int
        Coordinates of the panel.
    ranges : np.ndarray
        Shape (n_variables,), the bound range (upper minus lower bound) of each design variable.

    Notes
    -----
    The count describes this projection. Designs that
    coincide here can differ in the other coordinates. A count of neighbors within a distance,
    unlike a count of grid cells, does not split a stack that lies on a cell edge, and it does
    not depend on the panel layout.
    """
    axis = notes[0].axes
    assert isinstance(axis, Axes)
    for note in notes:
        note.set_visible(False)
        _STACK_DOTS[note].set_visible(False)
    projected = [
        np.asarray(points, dtype=np.float64).reshape(-1, points.shape[-1])[:, [first, second]]
        for _, points in groups
    ]
    stacked = np.vstack(projected) if projected else np.empty((0, 2))
    if stacked.shape[0] == 0:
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
    threshold = max(3, 0.05 * count)
    available = np.ones(count, dtype=bool)
    boundaries = np.cumsum([len(points) for points in projected])[:-1]
    used = 0
    for best in np.argsort(-neighbors, kind="stable"):
        if neighbors[best] < threshold:
            break
        if not available[best]:
            continue
        members = available & np.all(np.abs(stacked - stacked[best]) <= tolerance, axis=1)
        if np.count_nonzero(members) < threshold:
            continue
        available[members] = False
        parts = []
        for (name, _), mask in zip(groups, np.split(members, boundaries), strict=True):
            number = np.count_nonzero(mask)
            if number:
                parts.append(f"{number} {_singular(name) if number == 1 else name}")
        center = stacked[members].mean(axis=0)
        if used == len(notes):
            notes.append(_stack_text(axis))
        note = notes[used]
        used += 1
        note.xy = (float(center[0]), float(center[1]))
        note.set_text(", ".join(parts) + " here")
        note.set_visible(True)
        dot = _STACK_DOTS[note]
        dot.set_data([float(center[0])], [float(center[1])])
        dot.set_visible(True)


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
    layout: ColumnLayout,
) -> None:
    """Place a legend above each stage panel, with about equal heights along each panel row.

    Shorter legends get transparent one-line rows at the end, so the panel tops and the stage
    names line up. The stages of one pair stand in one row of four or in two rows of two, and
    each row aligns its own legends. A row of four has narrow panels, so its legends take the
    short stage names of :func:`_short_title`.

    Parameters
    ----------
    axes : Sequence[Axes]
        Stage panels of the first pair, in stage order.
    titles : Sequence[str]
        Stage names, the legend headings.
    entries : Sequence[tuple[list[Artist], list[str]]]
        Legend symbols and texts of each panel.
    layout : ColumnLayout
        Print width.
    """
    per_row = _row_panels(axes[0])
    if per_row > 2 or not _is_full_width(layout):
        titles = [_short_title(title) for title in titles]
    rows = [range(start, min(start + per_row, len(axes))) for start in range(0, len(axes), per_row)]

    def height(labels: Sequence[str]) -> float:
        """Return the height of legend entries in font sizes: 1.2 per line and 0.5 between."""
        return sum(1.2 * (label.count("\n") + 1) + 0.5 for label in labels)

    for row in rows:
        tallest = max(height(entries[index][1]) for index in row)
        for index in row:
            handles, labels = entries[index]
            # Each padding row of one line adds 1.7 font sizes.
            padding = round((tallest - height(labels)) / 1.7)
            legend = _legend_above(
                axes[index],
                [
                    *handles,
                    *(
                        Line2D([], [], linestyle="None", gid=LEGEND_PADDING_GID)
                        for _ in range(padding)
                    ),
                ],
                # A padding row holds a full-height text, made transparent, so every row has the
                # same height.
                [*labels, *(["padding"] * padding)],
                title=titles[index],
                max_columns=1,
            )
            if legend is not None and padding:
                for text in legend.get_texts()[-padding:]:
                    text.set_alpha(0.0)


def _row_panels(axis: Axes) -> int:
    """Return the number of panels in a row of the grid of a stage panel."""
    spec = axis.get_subplotspec()
    return 1 if spec is None else spec.get_gridspec().ncols


def _short_title(title: str) -> str:
    """Return the heading of a narrow stage panel: without the donor rule."""
    return title.split(": $")[0]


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
    animate: bool,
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
    animate : bool
        True reserves space for the titles of all adaptive trials.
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
    sade = (
        isinstance(frames[0], DifferentialEvolutionIteration)
        and frames[0].strategy_indices is not None
    )
    if not full_width or number_columns > 2 or sade:
        # A narrow panel (one column, or a row of four) has a donor-panel heading without the
        # donor rule, which is wider than the panel. SaDE changes the rule between targets.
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
        # The particle-swarm panels share one legend; each stage panel has its own.
        shared_legend=stage == "particle_swarm",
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
            animate=animate,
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
        Print width, the figure width. The height leaves room for a title of
        :data:`TITLE_LINES` lines until :func:`_set_stage_title` fits it.

    Returns
    -------
    tuple[Figure, tuple[Axes, ...]]
        New figure and its axes in row order, including hidden cells.
    """
    # The figure has the print width of its column; its height follows the panel rows, up to
    # the limit of _stage_height. A legend for all panels (particle swarm) takes its own band
    # above the panels. The stage legends stand above their panels: above each row of two
    # panels (one pair), or above the one row of four panels of the first pair.
    staged = bool(panel_titles)
    full = _is_full_width(layout)
    if not staged:
        # Square panels (equal scaling) of at most 4 inches, below the shared legend band.
        panel = min((layout.width - 0.3) / number_columns, 4.0) + 0.35
        panels = panel * number_rows + ((1.3 if full else 1.05) if include_legend else 0.0)
    elif number_columns == 2:
        # Two rows of two stage panels per pair. A row of 2 inches at one column gives each
        # panel about 1.4 inches of width and height, so the stack counts and names of a
        # crowded panel have room to stand apart; the legends of a row take 1.3 inches more.
        row = 2.9 if full else 2.0
        panels = (row + ((1.5 if full else 1.3) if include_legend else 0.0)) * number_rows
    else:
        # One row of four stage panels per pair, below one band of the stage legends.
        panels = 2.1 * number_rows + (2.5 if include_legend else 0.0)
    # The two lines of the footnote take 0.3 inches; the title, until its text is known,
    # takes TITLE_LINES lines.
    untitled = panels + 0.3
    limited = not staged
    title = _title_height(TITLE_LINES, _style_size("figure.titlesize"))
    figure = plt.figure(
        figsize=(layout.width, _stage_height(layout.width, untitled + title, limited))
    )
    _UNTITLED_HEIGHTS[figure] = (untitled, limited)
    # Every stage figure can count stacked designs; the footnote states once what such a
    # count includes, so each count note stays short. Above it, a figure with an objective
    # background says what the shading shows.
    footnote_size = text_size("note")
    contoured = show_contour and result.problem.bounds.dimension == 2
    lines = (_contour_note(styles.contour) if contoured else "", STACK_FOOTNOTE)
    _FOOTNOTE_LINES[figure] = lines
    figure.supxlabel(
        " ",
        fontsize=footnote_size,
        color=NEUTRAL_COLOR,
        linespacing=NOTE_LINE_SPACING,
        gid=STACK_FOOTNOTE_GID,
    )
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
        if staged and include_legend and index < 4:
            # A stage legend can be wider than its panel. Only its height enters the layout:
            # it starts at the left edge of its grid column, so the panels keep their width.
            _place_legend_in_column(axis, (index % number_columns) / number_columns)
        if not _is_full_width(layout) and staged and index % number_columns:
            # The four stages of a pair share both axes. The right panel reads its y values on
            # the left panel of the row, so its y-axis labels give their width to the panels.
            # The label stays set but hidden: the zoom finds variables by label.
            axis.tick_params(labelleft=False)
            axis.yaxis.label.set_visible(False)
    return figure, axes


# Scatter options that set a marker color, with their Matplotlib aliases. Matplotlib rejects
# ``c`` beside ``color``.
_COLOR_KEYS = ("c", "color", "facecolors", "facecolor", "fc", "edgecolors", "edgecolor", "ec")
_FACE_KEYS = ("c", "color", "facecolors", "facecolor", "fc")
_EDGE_KEYS = ("edgecolors", "edgecolor", "ec")


def _stage_marker_options(
    styles: ProgressStyleOptions,
    defaults: Mapping[str, object],
    override: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Merge the shared, stage-default, and caller marker options in precedence order.

    The order is the base drawing options, ``styles.stage_scatter``, the stage defaults, and the
    caller overrides; a later mapping replaces matching keys. A caller face color (``c``,
    ``color``, or a ``facecolor`` alias) replaces every color of the defaults.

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
    # A caller color replaces every default color. Matplotlib would keep the open-marker colors,
    # and it rejects ``c`` beside ``color``.
    if override and any(key in override for key in _FACE_KEYS):
        for key in _COLOR_KEYS:
            merged.pop(key, None)
    merged.update(dict(override or {}))
    return merged


def _stage_derived_options(
    base: Mapping[str, Any],
    defaults: Mapping[str, object],
    override: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Derive one stage marker style from an already resolved style.

    A derived default face color replaces every inherited color; a caller face color (``c``,
    ``color``, or a ``facecolor`` alias) replaces every color.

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
    if any(key in defaults for key in _FACE_KEYS):
        for key in _COLOR_KEYS:
            merged.pop(key, None)
    merged.update(dict(defaults))
    if override and any(key in override for key in _FACE_KEYS):
        for key in _COLOR_KEYS:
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


def _trial_sources(record: DifferentialEvolutionIteration, target: int) -> str:
    """Read the recorded crossover choices even where both sources have equal values."""
    mask = record.recombination_mask[target]
    if mask.size == 2:
        first, second = ("donor" if value else "target" for value in mask)
        return rf"Trial $x_1$ from {first}, $x_2$ from {second}"
    if np.all(mask):
        return "Trial takes every coordinate from the donor."
    if not np.any(mask):
        return "Trial takes every coordinate from the target."
    donor = ", ".join(str(int(i) + 1) for i in np.flatnonzero(mask))
    return f"Trial coordinates from the donor: {donor}. The others come from the target."


def _adaptive_de_title(
    caption: str,
    record: DifferentialEvolutionIteration,
    target: int,
    strategy: int,
    narrow: bool,
) -> str:
    """Describe the highlighted trial using its recorded controls and crossover mask."""
    controls = record.adaptation
    sade = record.strategy_indices is not None
    method = "SaDE" if sade else "jDE"
    if not narrow:
        method = f"{caption} ({method})"
    elif "," in caption:
        method += caption[caption.index(",") :]
    name, count, rule = _SADE_STRATEGIES[strategy]
    outcome = "accepted" if record.accepted[target] else "rejected"
    title = [
        f"{method}, iteration {record.iteration}, {len(record.population)} members",
        f"Target t = {target + 1}   {name}   trial {outcome}",
    ]
    rows = record.donor_indices[target, :count]
    sources = "   ".join(f"r{i} = {row + 1}" for i, row in enumerate(rows, 1))
    if strategy == 1 and record.starting_best_index is not None:
        sources += f"   best b = {record.starting_best_index + 1}"
    title.append(sources)
    if controls is not None:
        parameters = [f"F = {controls.mutation_factors[target]:.3g}"]
        if strategy != 3:
            parameters.append(f"CR = {controls.crossover_probabilities[target]:.3g}")
        elif controls.attraction_factors is not None:
            parameters.append(f"K = {controls.attraction_factors[target]:.3g}")
        if controls.strategy_probabilities is not None:
            probability = controls.strategy_probabilities[strategy]
            parameters.insert(0, f"Strategy probability = {probability:.3g}")
        elif not sade:
            parameters.append(
                "F and CR kept for the next iteration"
                if record.accepted[target]
                else "Trial controls discarded"
            )
        title.append("   ".join(parameters))
    title.append(rule)
    if strategy == 3:
        title.append("Trial = donor (no crossover)")
    else:
        title.append(_trial_sources(record, target))
    return "\n".join(title)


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
    *,
    animate: bool,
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
    animate : bool
        True fits the fixed animation layout to the tallest adaptive trial title.

    Returns
    -------
    FrameUpdate
        Callback ``update(frame) -> artists`` that draws generation ``frames[frame]``.
    """
    # Areas scale with the square of the marker scale (a marker size is a length).
    size = _marker_area(result) * layout.scale**2
    lines_scale = layout.scale
    title_size = _style_size("figure.titlesize")
    label_distances, narrow_notes = _note_placement(layout)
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
    # The faded donor keeps the hue of the resolved donor style at 45 % opacity. Its edge keeps
    # full opacity, so it stays visible on a dark band. Per-point colors fade as a whole.
    donor_color = next((donor_options[key] for key in _FACE_KEYS if key in donor_options), None)
    donor_edge = next((donor_options[key] for key in _EDGE_KEYS if key in donor_options), None)
    faded_donor: dict[str, object] = (
        {
            "color": to_rgba(cast(ColorType, donor_color), 0.45),
            "edgecolors": donor_color if donor_edge is None else donor_edge,
        }
        # An open donor ("none" face) fades as a whole, so it keeps no fill.
        if is_color_like(donor_color) and str(donor_color).lower() != "none"
        else {"alpha": 0.45}
    )
    recombination_donor_options = _stage_derived_options(
        donor_options, faded_donor, styles.recombination_donor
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
    sade = frames[0].strategy_indices is not None
    first_controls = frames[0].adaptation
    adaptive = sade or (
        first_controls is not None and first_controls.member_mutation_factors is not None
    )
    # The animation freezes its layout after the first draw. Measure titles alone
    # because later controls and equations can wrap onto more lines.
    layout_title = None
    if adaptive and animate:
        tallest = 0.0
        renderer = getattr(figure.canvas, "get_renderer", lambda: None)()
        for item in frames:
            row = int(np.argmax(item.accepted))
            method = 0 if item.strategy_indices is None else int(item.strategy_indices[row])
            text = _adaptive_de_title(caption, item, row, method, narrow_notes)
            artist = _set_stage_title(figure, text, title_size)
            height = (
                artist.get_window_extent(renderer).height
                if renderer is not None
                else _title_height(artist.get_text().count("\n") + 1, title_size)
            )
            if height > tallest:
                tallest = height
                layout_title = text

    # Leave space for leaders between two nearby members in a single-column figure.
    ring_size = size * 0.7 if adaptive and narrow_notes else size
    titles = _STAGE_TITLES["differential_evolution"]
    if adaptive:
        titles = tuple(_short_title(title) for title in titles)
    # Survivor entries whose legend text states a count, in the order of _count_survivors.
    counted = ("target replaced", "trial rejected", "target kept", "trial accepted")
    panels: list[dict[str, Any]] = []
    guide_keys: list[Line2D] = []
    guide_style = {"color": HIGHLIGHT_COLOR, "linewidth": 0.9 * lines_scale, "linestyle": _DASHED}
    for index in range(len(pairs)):
        selection_axis, donor_axis, recombination_axis, survivor_axis = axes[
            4 * index : 4 * index + 4
        ]
        if adaptive:
            _ADAPTIVE_MEMBERS.update(
                (selection_axis, donor_axis, recombination_axis, survivor_axis)
            )
        panel: dict[str, Any] = {
            "selection_lines": _stage_line_collection(selection_axis, styles, line_defaults),
            "selection_population": _stage_scatter(
                selection_axis, "population member", current_options
            ),
            "selection_donors": _stage_scatter(
                selection_axis,
                "sampled member" if adaptive else "selected donor member",
                selected_donor_options,
            ),
            "donor_lines": _stage_line_collection(donor_axis, styles, line_defaults),
            "donor_population": _stage_scatter(donor_axis, "population member", current_options),
            "donor_selected": _stage_scatter(
                donor_axis,
                "sampled member" if adaptive else "selected donor member",
                selected_donor_options,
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
            # Rand-to-best can show target, best, four random members and donor together.
            panel[f"highlight_{stage_index}"] = _highlight_artists(
                stage_axis,
                ring_size,
                lines_scale,
                name_count=7 if sade and stage_index < 2 else HIGHLIGHT_NAMES,
            )
            if adaptive and narrow_notes and stage_index >= 2:
                # The white stroke would fill the narrow gap between the outcome
                # marker and the ring, or hide the link to the adjacent trial.
                panel[f"highlight_{stage_index}"][1].set_path_effects([])
        # The arrow shows the projected step. Dashed lines show the unscaled differences.
        panel["donor_step"] = _highlight_step(donor_axis)
        difference_lines = panel["highlight_1"][0]
        difference_lines.set_linestyle(_DASHED)
        difference_lines.set_linewidth(0.9 * lines_scale)
        guide = LineCollection([], **guide_style, zorder=2.8, gid=HIGHLIGHT_GID)
        recombination_axis.add_collection(guide)
        panel["donor_guide"] = guide
        panel["selection_stack"] = [_stack_text(selection_axis)]
        panel["donor_stack"] = [_stack_text(donor_axis)]
        panel["trial_stack"] = [_stack_text(recombination_axis)]
        panel["survivor_stack"] = [_stack_text(survivor_axis)]
        # Survivor entries state counts, so they stay readable also for a count of zero.
        for key, artist in panel.items():
            if key.startswith("survivor_") and isinstance(artist, PathCollection):
                _mark_counted(artist)
        if include_legend and index == 0:
            connector = _connector_symbol(_artist_options(line_defaults, styles.stage_line))
            extra = (
                ("random pairs" if adaptive else "donor members, joined",),
                ("base to donor" if adaptive else r"base member $x_{r1}$ to its donor vector",),
                ("crossover link" if adaptive else "target to its trial vector",),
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
            panel_roles: tuple[tuple[tuple[str, str], ...], ...]
            if adaptive:
                # The legend covers the highlighted trials across all displayed frames.
                highlighted = {
                    int(frame.strategy_indices[np.argmax(frame.accepted)])
                    if frame.strategy_indices is not None
                    else 0
                    for frame in frames
                }
                target_base = (("target", "target base"),) if highlighted & {1, 3} else ()
                crossover = (("links", "highlighted crossover"),) if highlighted != {3} else ()
                panel_roles = (
                    (
                        ("target", "target"),
                        ("member", "donor members"),
                        ("links", "selected random pairs"),
                    ),
                    (
                        *target_base,
                        ("member", "donor members"),
                        ("donor", "donor"),
                        ("step", "projected step"),
                        ("difference", "unscaled differences"),
                    ),
                    (
                        ("target", "target"),
                        ("donor", "donor"),
                        ("trial", "trial"),
                        *crossover,
                    ),
                    (("target", "target"), ("trial", "trial"), ("links", "target to trial")),
                )
            else:
                panel_roles = (
                    (
                        ("target", "highlighted target"),
                        ("member", "donor members of the target"),
                        ("links", "members for this target"),
                    ),
                    (
                        ("donor", "donor vector of the target"),
                        (
                            "step",
                            r"step of the target: $x_{r1}$ to its donor vector",
                        ),
                        (
                            "difference",
                            r"difference $x_{r3}$ to $x_{r2}$",
                        ),
                    ),
                    (
                        ("target", "highlighted target"),
                        ("donor", "highlighted donor"),
                        ("trial", "highlighted trial"),
                        ("links", "target to trial"),
                    ),
                    (
                        ("target", "highlighted target"),
                        ("trial", "highlighted trial"),
                        ("links", "competing target and trial"),
                    ),
                )
            for (handles, labels), roles in zip(entries, panel_roles, strict=True):
                for role, text in roles:
                    if role == "links":
                        handles.append(_highlight_symbol(linewidth=1.4 * lines_scale))
                    elif role == "step":
                        handles.append(_step_symbol(layout.scale))
                    elif role == "difference":
                        handles.append(_highlight_symbol(_DASHED, 0.9 * lines_scale))
                    else:
                        handles.append(
                            _role_symbol(selection_axis, role, 3.2 * ring_size, lines_scale)
                        )
                    labels.append(text)
            guide_key = _connector_key(guide_style, guide)
            guide_keys.append(guide_key)
            entries[2][0].append(guide_key)
            entries[2][1].append("donor to trial")
            # The first stage legend names unavailable objective values of the background.
            for symbol in _unavailable_symbols((selection_axis,)):
                entries[0][0].append(symbol)
                entries[0][1].append(str(symbol.get_label()))
            # The legends of a panel row stand side by side; long entries break into lines.
            entries = [
                (handles, _entry_labels(labels, layout, _row_panels(selection_axis), counted))
                for handles, labels in entries
            ]
            _stage_row_legends(
                (selection_axis, donor_axis, recombination_axis, survivor_axis),
                titles,
                entries,
                layout,
            )
        panels.append(panel)
    targets = np.atleast_2d(np.asarray(frames[-1].donor_indices)).shape[0]
    sample_note = _connector_note(_connector_sample(targets).size, targets, "targets")
    if sample_note:
        _add_footnote(figure, sample_note)
    if adaptive:
        _add_footnote(
            figure,
            r"$p_i$ is member $i$. The donor is $v$ projected onto the domain.",
        )
        if sade:
            _add_footnote(
                figure,
                "Only current-to-rand skips binomial crossover.",
            )
    else:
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
        # A difference pair joins random members. The best member is selected by rank.
        sample = _connector_sample(donor_indices.shape[0])
        strategies = record.strategy_indices
        counts = np.full(len(current), donor_indices.shape[1])
        bases = donor_indices[:, 0].copy()
        crossover_rows = sample
        if strategies is not None:
            counts = np.array([count for _, count, _ in _SADE_STRATEGIES])[strategies]
            from_target = (strategies == 1) | (strategies == 3)
            bases[from_target] = np.flatnonzero(from_target)
            crossover_rows = sample[strategies[sample] != 3]
        active = np.arange(donor_indices.shape[1]) < counts[:, None]
        selected_members = current[np.unique(donor_indices[active])]
        if adaptive:
            # Four random members form two pairs. Three or five start with an unpaired row.
            selection_segments = [
                current[donor_indices[i, j : j + 2]]
                for i in sample
                for j in range(0 if counts[i] == 4 else 1, counts[i], 2)
            ]
        else:
            selection_segments = [
                current[np.append(donor_indices[i], donor_indices[i, 0])] for i in sample
            ]
        donor_segments = np.stack((current[bases[sample]], donors[sample]), axis=1)
        recombination_segments = np.stack((current[crossover_rows], trials[crossover_rows]), axis=1)

        # Trace the first accepted trial, or the first target if all trials were rejected.
        winners = np.flatnonzero(accepted)
        target = int(winners[0]) if winners.size else 0
        strategy = 0 if strategies is None else int(strategies[target])
        indices = donor_indices[target, : counts[target]]
        members = current[indices]
        member_names = [f"r{position + 1}" for position in range(len(indices))]
        x = current[target]
        selection_points = np.vstack((x, members))
        # The adaptive heading already identifies the target row.
        target_name = "target" if adaptive and narrow_notes else f"target {target + 1}"
        selection_names = [target_name, *member_names]
        donor_points = members
        donor_names = member_names
        if strategy == 1:
            if record.starting_best_index is None:
                raise ValueError("DE/rand-to-best/2/bin requires starting_best_index.")
            best = current[record.starting_best_index]
            selection_points = np.vstack((selection_points, best))
            selection_names.append("best")
            donor_points = np.vstack((x, members, best))
            donor_names = ["target", *member_names, "best"]
            differences = [np.vstack((x, best)), members[[1, 0]], members[[3, 2]]]
        else:
            differences = [members[[2, 1]]]
            if strategy == 2:
                differences.append(members[[4, 3]])
            elif strategy == 3:
                donor_points = np.vstack((x, members))
                donor_names = ["target", *member_names]
                differences.insert(0, np.vstack((x, members[0])))
        comparison = np.vstack((x, trials[target]))
        crossover_points = np.vstack((x, donors[target], trials[target]))
        crossover_names = ["target", "donor", "trial"]
        if adaptive:
            selected_links = differences[1:] if strategy in (1, 3) else differences
        else:
            selected_links = [np.vstack((members, members[:1]))]
        highlight: tuple[tuple[list[np.ndarray], np.ndarray], ...] = (
            (selected_links, selection_points),
            (differences, np.vstack((donor_points, donors[target]))),
            ([] if strategy == 3 else [comparison], crossover_points),
            ([comparison], comparison),
        )
        names = (
            selection_names,
            [*donor_names, "donor"],
            crossover_names,
            ["target", "trial"],
        )
        updated: list[Artist] = []
        for panel, (first, second) in zip(panels, pairs, strict=True):
            columns = [first, second]
            panel["selection_lines"].set_segments([path[:, columns] for path in selection_segments])
            panel["donor_lines"].set_segments(donor_segments[:, :, columns])
            _set_stage_offsets(panel["selection_population"], current, first, second)
            _set_stage_offsets(panel["selection_donors"], selected_members, first, second)
            _set_stage_offsets(panel["donor_population"], current, first, second)
            _set_stage_offsets(panel["donor_selected"], selected_members, first, second)
            _set_stage_offsets(panel["donor_vectors"], donors, first, second)
            _set_step(
                panel["donor_step"],
                current[bases[target], columns],
                donors[target, [first, second]],
                3.2 * ring_size,
            )
            panel["recombination_lines"].set_segments(recombination_segments[:, :, columns])
            sources = record.recombination_mask[target, columns]
            panel["donor_guide"].set_segments(
                [crossover_points[1:, columns]] if sources[0] != sources[1] else []
            )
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
                    trials if stage_index >= 2 else None,
                )
                if (
                    adaptive
                    and narrow_notes
                    and stage_index >= 2
                    and include_legend
                    and len(pairs) == 1
                ):
                    # Each symbol in these panels has a unique legend entry. At one
                    # column, a second label can obscure the adjacent survivor mark.
                    for note in panel[f"highlight_{stage_index}"][3]:
                        note.set_visible(False)
            _show_stack(
                panel["selection_stack"],
                [("members", current)],
                first,
                second,
                ranges,
            )
            _show_stack(
                panel["donor_stack"],
                [("members", current), ("donors", donors)],
                first,
                second,
                ranges,
            )
            _show_stack(
                panel["trial_stack"],
                [("targets", current), ("donors", donors), ("trials", trials)],
                first,
                second,
                ranges,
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
            )
            # Names and counts are placed together, after every mark of the frame is set.
            flat = _flatten_artists(panel.values())
            _place_panel_labels(
                dict.fromkeys(artist.axes for artist in flat if isinstance(artist.axes, Axes)),
                label_distances,
                narrow_notes,
            )
            updated.extend(flat)
        _show_connector_keys(guide_keys)
        if len(pairs) > 1 and guide_keys:
            guide_keys[0].set_visible(any(panel["donor_guide"].get_segments() for panel in panels))
        # Counts in the survivor legend tell the decision also where markers stack.
        _count_survivors(axes[3], counted, accepted)
        controls = record.adaptation
        title = f"{caption}, iteration {record.iteration}, population size {len(current)}"
        outcome = "accepted" if accepted[target] else "rejected"
        numbers = ", ".join(str(int(index) + 1) for index in indices)
        if layout_title is not None and figure.get_constrained_layout():
            # The controller redraws the requested frame as soon as it fixes the axes.
            title = layout_title
        elif adaptive:
            title = _adaptive_de_title(caption, record, target, strategy, narrow_notes)
        elif controls is None:
            title += (
                f"\nhighlighted: target {target + 1}; donor members "
                + ", ".join(member_names)
                + f" = {numbers}; trial {outcome}"
            )
        else:
            name, _, _ = _SADE_STRATEGIES[strategy]
            title += f"\nTarget {target + 1}   {name}   trial {outcome}"
            title += f"\nr1 to r{len(indices)} = {numbers}"
            title += f"   F = {controls.mutation_factors[target]:.3g}"
            title += f"   CR = {controls.crossover_probabilities[target]:.3g}"
        if not adaptive:
            title += "\n" + _trial_sources(record, target)
        _set_stage_title(figure, title, title_size)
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
    label_distances, narrow_notes = _note_placement(layout)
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
            4.0 * size,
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
    # A star extends beyond an ordinary highlight ring.
    child_ring_size = 1.6 * size
    candidate_key = (
        "candidate (on star if unchanged)"
        if isinstance(offspring_options.get("marker"), str) and offspring_options["marker"] == "*"
        else "candidate after mutation"
    )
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
            "mutation_mutated": _stage_scatter(mutation_axis, candidate_key, mutated_options),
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
            ring_size = child_ring_size if stage_axis is crossover_axis else size
            panel[f"highlight_{stage_index}"] = _highlight_artists(
                stage_axis, ring_size, lines_scale
            )
        panel["selection_stack"] = [_stack_text(selection_axis)]
        panel["crossover_stack"] = [_stack_text(crossover_axis)]
        panel["mutation_stack"] = [_stack_text(mutation_axis)]
        panel["survivor_stack"] = [_stack_text(survivor_axis)]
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
                    (("member", "highlighted parents"), ("links", "selected couple")),
                    (("child", "highlighted children"), ("links", "parents to children")),
                    (("candidate", "highlighted candidates"), ("links", "child to candidate")),
                    (
                        ("candidate", "highlighted candidates"),
                        ("member", "competing members"),
                        ("links", "candidate to competitor"),
                    ),
                ),
                strict=True,
            ):
                for role, text in roles:
                    handles.append(
                        _highlight_symbol(linewidth=1.4 * lines_scale)
                        if role == "links"
                        else _role_symbol(
                            selection_axis,
                            role,
                            3.2 * (child_ring_size if role == "child" else size),
                            lines_scale,
                        )
                    )
                    labels.append(text)
            # The first stage legend names unavailable objective values of the background.
            for symbol in _unavailable_symbols((selection_axis,)):
                entries[0][0].append(symbol)
                entries[0][1].append(str(symbol.get_label()))
            # The legends of a panel row stand side by side; long entries break into lines.
            entries = [
                (handles, _entry_labels(labels, layout, _row_panels(selection_axis), counted))
                for handles, labels in entries
            ]
            _stage_row_legends(
                (selection_axis, crossover_axis, mutation_axis, survivor_axis),
                titles,
                entries,
                layout,
            )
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
            [
                f"candidate {index + 1}"
                + (" (unchanged)" if np.array_equal(offspring[row], mutated[row]) else "")
                for index, row in enumerate(children_rows)
            ],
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
            # Names and counts come last: they avoid the markers of this generation.
            for stage_index, (segments, rings) in enumerate(highlight):
                _show_highlight(
                    panel[f"highlight_{stage_index}"],
                    segments,
                    rings,
                    first,
                    second,
                    names[stage_index],
                )
            _show_stack(
                panel["selection_stack"],
                [("members", current)],
                first,
                second,
                ranges,
            )
            _show_stack(
                panel["crossover_stack"],
                [("members", current), ("children", offspring[is_offspring])],
                first,
                second,
                ranges,
            )
            _show_stack(
                panel["mutation_stack"],
                [
                    ("members", current),
                    ("children", offspring[is_offspring]),
                    ("candidates", mutated),
                ],
                first,
                second,
                ranges,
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
            )
            # Names and counts are placed together, after every mark of the frame is set.
            flat = _flatten_artists(panel.values())
            _place_panel_labels(
                dict.fromkeys(artist.axes for artist in flat if isinstance(artist.axes, Axes)),
                label_distances,
                narrow_notes,
            )
            updated.extend(flat)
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
    label_distances, narrow_notes = _note_placement(layout)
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
            "stack": [_stack_text(axis)],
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
            )
            _show_stack(
                panel["stack"],
                [("next positions", following)],
                first,
                second,
                ranges,
            )
            # Names and counts are placed together, after every mark of the frame is set.
            flat = _flatten_artists(panel.values())
            _place_panel_labels(
                dict.fromkeys(artist.axes for artist in flat if isinstance(artist.axes, Axes)),
                label_distances,
                narrow_notes,
            )
            updated.extend(flat)
        _set_stage_title(
            figure,
            f"{caption}, iteration {record.iteration}, population size {following.shape[0]}"
            + f"\nhighlighted: particle {particle + 1} (largest velocity magnitude)",
            title_size,
        )
        return tuple(updated)

    return update
