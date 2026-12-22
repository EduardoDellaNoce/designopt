# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare region samplers and extend Halton and Sobol sequences in a unit square.

Problem: draw ``number_samples`` points from each of three two-dimensional regions with
several sampling methods and compare how the points cover the region.

Assumptions: the three regions, in this order, are

- ``box``: the whole box ``[-2, 1] x [-2, 3]``;
- ``outside-circle``: the points of ``[0, 6]^2`` at a distance of at least 2 from
  ``[3, 3]``;
- ``corner``: the points of ``[0, 6]^2`` with ``x1 >= 2`` and ``x2 >= 2``, but not both
  ``x1 >= 2.1`` and ``x2 >= 2.1``, an L-shaped strip of width 0.1.

One random generator draws every sample, region by region, in the method order random,
Latin hypercube, hit-and-run. The full factorial grid needs no random draw and is made for
the box only, because a grid cannot follow a region criterion.

Theory: full factorial levels give every combination of equally spaced coordinate values.
A Latin hypercube divides each coordinate into ``number_samples`` equal intervals (strata)
and puts one value in each stratum before rejection. Rejection sampling discards proposals
outside the region, so a constrained Latin batch can lose the global stratification.
Hit-and-run is a Markov chain: each next point depends on the current one, so neighboring
samples can stay dependent. Burn-in discards the first transitions, and thinning keeps one
state per group of transitions. The library default thinning keeps the state of each group
that lies farthest from the rows already returned (max-distance thinning), which spreads the
returned rows. Neither burn-in nor thinning proves uniform or independent samples.

The smallest distance between two rows is a simple coverage cue: a grid or a stratified
design keeps it larger than independent random rows do. A chain can return close neighbors,
unless its thinning spreads the rows.

The sequence figure compares two consecutive blocks of ``number_samples`` points.
Circles mark the first block. Triangles add the next block without moving the circles.
Each heading reports the range of cell counts before and after the extension.
For example, the first 64 Sobol points fill each cell of an eight-by-eight grid once.
The next 64 fill each cell once more. This balance depends on the grid and block size.

A call of :func:`run`, and also direct execution, prints for each region and method the row
count and the smallest distance between two returned rows, and the level count of the full
factorial grid. It records this console output in a new
``RESULTS/sampling_methods/<timestamp>`` folder below the current folder and saves one figure
per region, ``sampling_box.png``, ``sampling_outside_circle.png``, and ``sampling_corner.png``.
It also saves the sequence comparison as ``sampling_sequences.png``.
Then it shows the figures and waits until their windows close. ``results_folder=None``, or the
script option ``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, shows
no window. ``keep_figures=True`` keeps the figures open after the call for interactive
inspection. The three hit-and-run chains take most of the run time.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from scipy.spatial.distance import pdist

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.sampling import (
    HitAndRunOptions,
    full_factorial_sample,
    latin_hypercube_sample,
    point_hit_and_run_sample,
    random_sample,
)
from designoptpy.core.validation import validate_integer

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def outside_circle(samples: FloatArray) -> BoolArray:
    """Return whether each row lies at a distance of at least 2 from ``[3, 3]``.

    Parameters
    ----------
    samples : numpy.ndarray of shape (n_samples, 2)
        Finite design rows.

    Returns
    -------
    numpy.ndarray of bool, shape (n_samples,)
        True where ``norm(x - [3, 3]) >= 2``: on or outside the circle.
    """
    return np.asarray(np.linalg.norm(samples - 3.0, axis=1) >= 2.0, dtype=np.bool_)


def narrow_corner(samples: FloatArray) -> BoolArray:
    """Return whether each row lies in the L-shaped strip of width 0.1 at ``[2, 2]``.

    Parameters
    ----------
    samples : numpy.ndarray of shape (n_samples, 2)
        Finite design rows.

    Returns
    -------
    numpy.ndarray of bool, shape (n_samples,)
        True where ``x1 >= 2`` and ``x2 >= 2``, but not both ``x1 >= 2.1`` and ``x2 >= 2.1``.
    """
    corner = (samples[:, 0] >= 2.0) & (samples[:, 1] >= 2.0)
    inner = (samples[:, 0] >= 2.1) & (samples[:, 1] >= 2.1)
    return np.asarray(corner & ~inner, dtype=np.bool_)


REGIONS: Final[tuple[tuple[str, Box, Callable[[FloatArray], BoolArray] | None], ...]] = (
    ("box", Box(np.array([-2.0, -2.0]), np.array([1.0, 3.0])), None),
    ("outside-circle", Box(np.array([0.0, 0.0]), np.array([6.0, 6.0])), outside_circle),
    ("corner", Box(np.array([0.0, 0.0]), np.array([6.0, 6.0])), narrow_corner),
)
"""Name, bounds, and criterion of each region, in run order; ``None`` accepts the whole box."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RegionSamples(ImmutableArrayRecord):
    """Samples of one region from each sampling method.

    Attributes
    ----------
    name : str
        Region name: ``"box"``, ``"outside-circle"``, or ``"corner"``.
    bounds : Box
        Bounds of the region.
    random : numpy.ndarray of shape (number_samples, 2)
        Uniform rejection samples, accepted rows in draw order.
    latin_hypercube : numpy.ndarray of shape (number_samples, 2)
        Latin-hypercube rejection samples.
    hit_and_run : numpy.ndarray of shape (number_samples, 2)
        Thinned states of the hit-and-run chain.
    full_factorial : numpy.ndarray of shape (number_samples, 2) or None
        Full factorial grid with ``sqrt(number_samples)`` levels per coordinate, the first
        coordinate varying fastest, for ``"box"``; None for the other regions.
    """

    name: str
    bounds: Box
    random: FloatArray
    latin_hypercube: FloatArray
    hit_and_run: FloatArray
    full_factorial: FloatArray | None


def run(
    *,
    rng: np.random.Generator | int | None = 4,
    number_samples: int = 64,
    burn_in_steps: int = 100,
    thinning_steps: tuple[int, int, int] = (10, 20, 30),
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[RegionSamples, ...]:
    """Sample the three regions, print coverage cues, and illustrate sequence extension.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None, default=4
        Random generator, integer seed, or None for fresh operating-system entropy.
        ``numpy.random.default_rng`` converts it once and every method draws from it, region
        by region. A supplied generator advances. NumPy's global random state is never used.
    number_samples : int, default=64
        Rows per method and region; a positive perfect square, so that the full factorial
        grid has ``sqrt(number_samples)`` levels per coordinate.
    burn_in_steps : int, default=100
        Discarded initial transitions of each hit-and-run chain; a nonnegative integer.
    thinning_steps : tuple of three int, default=(10, 20, 30)
        Transitions between two returned hit-and-run rows, one positive integer per region in
        the order box, outside-circle, corner. Any sequence of exactly three integers works.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/sampling_methods/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the figures
        listed in the module docstring.
        None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``pyplot.show()``. With ``results_folder=None`` and both options
        False, the call draws no figure.

    Returns
    -------
    tuple of RegionSamples
        One record per region, in the order box, outside-circle, corner.

    Raises
    ------
    TypeError
        If a count is not an integer, ``thinning_steps`` is not a sequence, ``rng`` is not a
        generator, a seed, or None, or ``show_figures`` or ``keep_figures`` is not a Boolean.
    ValueError
        If ``number_samples`` is not a positive perfect square, ``burn_in_steps`` is
        negative, ``thinning_steps`` does not hold exactly three positive integers, or
        ``rng`` is an invalid seed. These checks run before the run folder is created.
    RuntimeError
        If a sampler finds no feasible row within its limits.

    Notes
    -----
    Every sampler uses its library defaults for the other settings: rejection batches of
    ``number_samples`` proposals, and a hit-and-run chain with max-distance thinning. A
    figure that fails to draw or save is closed before the error propagates.
    """
    number_samples = validate_integer(number_samples, "number_samples", minimum=1)
    if math.isqrt(number_samples) ** 2 != number_samples:
        raise ValueError(
            "number_samples must be a perfect square for the two-dimensional full factorial grid"
        )
    burn_in_steps = validate_integer(burn_in_steps, "burn_in_steps", minimum=0)
    thinning = _thinning_steps(thinning_steps)
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    generator = np.random.default_rng(rng)
    regions: list[RegionSamples] = []
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("sampling_methods", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        for (name, bounds, criterion), steps in zip(REGIONS, thinning, strict=True):
            print(f"Region {name}:", flush=True)
            random_rows = random_sample(
                bounds, number_samples, rng=generator, region_criterion=criterion
            )
            _print_cue("random", random_rows)
            latin_rows = latin_hypercube_sample(
                bounds, number_samples, rng=generator, region_criterion=criterion
            )
            _print_cue("Latin hypercube", latin_rows)
            chain_rows = point_hit_and_run_sample(
                bounds,
                number_samples,
                rng=generator,
                region_criterion=criterion,
                options=HitAndRunOptions(burn_in_steps=burn_in_steps, thinning_steps=steps),
            )
            _print_cue("hit-and-run", chain_rows)
            grid_rows = None
            if criterion is None:
                grid_rows = full_factorial_sample(bounds, number_samples)
                _print_cue("full factorial", grid_rows)
                print(
                    f"  full factorial levels per coordinate: {math.isqrt(number_samples)}",
                    flush=True,
                )
            regions.append(
                RegionSamples(
                    name=name,
                    bounds=bounds,
                    random=random_rows,
                    latin_hypercube=latin_rows,
                    hit_and_run=chain_rows,
                    full_factorial=grid_rows,
                )
            )
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style

            # plt.ioff() keeps an interactive session from showing a figure before the show
            # step. figure_style() gives the figures the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    for region in regions:
                        figure = plt.figure(figsize=figure_size("square"))
                        figures.append(figure)
                        _draw_region(figure.subplots(), region)
                        if archive is not None:
                            assert archive.path is not None
                            stem = region.name.replace("-", "_")
                            save_figure(figure, archive.path / f"sampling_{stem}.png")
                    width, _ = figure_size("iso_landscape")
                    # Two square panels share the width. Reserve room for the key and titles.
                    figure = plt.figure(figsize=(width, width / 2 + 1.44))
                    figures.append(figure)
                    _draw_sequences(figure, number_samples)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "sampling_sequences.png")
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return tuple(regions)


def _thinning_steps(value: object) -> tuple[int, int, int]:
    """Return the three hit-and-run thinning steps (box, outside-circle, corner) as integers.

    Raises
    ------
    TypeError
        If ``value`` is a string or not a sequence, or an entry is not an integer.
    ValueError
        If ``value`` does not hold exactly three entries, or an entry is below 1.
    """
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("thinning_steps must be a sequence of three positive integers")
    if len(value) != len(REGIONS):
        raise ValueError(
            f"thinning_steps must hold exactly three positive integers; received {len(value)}"
        )
    box, outside, corner = (validate_integer(step, "thinning_steps", minimum=1) for step in value)
    return box, outside, corner


def _print_cue(method: str, rows: FloatArray) -> None:
    """Print the row count and the smallest distance between two rows of one method.

    With fewer than two rows, the distance is printed as unavailable.
    """
    smallest = f"{float(np.min(pdist(rows))):.4f}" if rows.shape[0] > 1 else "unavailable"
    print(
        f"  {method:16s} {rows.shape[0]:4d} rows, smallest distance between rows {smallest}",
        flush=True,
    )


def _draw_region(axes: Axes, region: RegionSamples) -> None:
    """Draw the samples of every method and the region boundary on ``axes``.

    No sample is good or bad here, so the methods take the item colors, not the good and bad
    colors. A light item color gets a darker marker edge, so it stays visible on white. The box
    region has no boundary line, because its boundary is the axes frame.
    """
    from designoptpy.core.plotting.style import (
        NEUTRAL_COLOR,
        darker_color,
        is_light_color,
        item_color,
    )

    series = (
        ("random", region.random, "o"),
        ("Latin hypercube", region.latin_hypercube, "s"),
        ("hit-and-run", region.hit_and_run, "D"),
        ("full factorial", region.full_factorial, "^"),
    )
    for index, (label, rows, marker) in enumerate(series):
        if rows is None:
            continue
        color = item_color(index)
        axes.plot(
            rows[:, 0],
            rows[:, 1],
            linestyle="none",
            marker=marker,
            markersize=5,
            color=color,
            markeredgecolor=darker_color(color) if is_light_color(color) else color,
            label=label,
        )
    if region.name == "outside-circle":
        angles = np.linspace(0.0, 2.0 * np.pi, 361)
        outline = np.column_stack((3.0 + 2.0 * np.cos(angles), 3.0 + 2.0 * np.sin(angles)))
    elif region.name == "corner":
        outline = np.array(
            [[2, 2], [6, 2], [6, 2.1], [2.1, 2.1], [2.1, 6], [2, 6], [2, 2]], dtype=np.float64
        )
    else:
        outline = None
    if outline is not None:
        axes.plot(
            outline[:, 0],
            outline[:, 1],
            linestyle="--",
            linewidth=1.2,
            color=NEUTRAL_COLOR,
            label="region boundary",
        )
    axes.set_xlim(region.bounds.lower[0], region.bounds.upper[0])
    axes.set_ylim(region.bounds.lower[1], region.bounds.upper[1])
    axes.set_aspect("equal")
    axes.grid(True)
    axes.set_xlabel("$x_{1}$")
    axes.set_ylabel("$x_{2}$")
    # The legend sits below the axes, so it covers no sample.
    axes.figure.legend(loc="outside lower center", ncols=2)
    axes.set_title(f"Sampling methods: region {region.name}")


def _draw_sequences(figure: Figure, count: int) -> None:
    """Compare two consecutive blocks on the same unit grid."""
    from designoptpy.core.plotting.style import item_color
    from designoptpy.core.sampling import halton_sample, sobol_sample

    side = math.isqrt(count)
    # Limit the grid density so the lines stay distinct for large samples.
    divisions = min(side, 16)
    grid = np.linspace(0.0, 1.0, divisions + 1)
    box = Box(np.zeros(2), np.ones(2))
    panels = figure.subplots(1, 2, sharey=True)
    figure.set_layout_engine("compressed")
    size = min(6.5, max(3.8, 38 / side))

    def occupancy(rows: FloatArray) -> str:
        """Return the range of counts over the displayed cells."""
        bins, _, _ = np.histogram2d(rows[:, 0], rows[:, 1], bins=(grid, grid))
        low, high = int(bins.min()), int(bins.max())
        return str(low) if low == high else f"{low} to {high}"

    for axes, name, sample in zip(
        panels, ("Halton", "Sobol"), (halton_sample, sobol_sample), strict=True
    ):
        first = sample(box, count)
        added = sample(box, count, start_index=count)
        points = np.vstack((first, added))
        axes.set_title(
            f"{name} points per cell\n"
            f"Before {occupancy(first)}  $\\mid$  After {occupancy(points)}",
            fontsize=10.5,
            linespacing=1.4,
            pad=8,
        )
        axes.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
        axes.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        axes.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        axes.grid(False)
        axes.vlines(grid, 0, 1, color="#A6B4C3", lw=0.7)
        axes.hlines(grid, 0, 1, color="#A6B4C3", lw=0.7)
        axes.set_xlabel("$x_1$")
        axes.plot(
            *first.T,
            "o",
            color=item_color(0),
            ms=size * 1.10,
            markeredgewidth=0,
            clip_on=False,
            zorder=3,
            label=f"First {count} (fixed)",
        )
        axes.plot(
            *added.T,
            "^",
            color=item_color(3),
            ms=size * 1.12,
            markerfacecolor="none",
            markeredgewidth=1,
            clip_on=False,
            zorder=4,
            label=f"Next {count} ({2 * count} total)",
        )
    panels[0].set_ylabel("$x_2$")
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=2,
        markerscale=min(1.15, 6 / size),
        labelspacing=0.8,
        fontsize=10.5,
        title_fontsize=10.5,
        title="Use the cell above or right of a line, and upper right at a crossing.",
    )
    figure.suptitle(
        f"Doubling from {count} to {2 * count} points ({divisions} $\\times$ {divisions} grid)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare region samplers and extend Halton and Sobol sequences. "
            "Record the run below RESULTS in the current folder and show the figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
