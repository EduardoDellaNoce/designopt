# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compute how much of a ball a product of equal component balls keeps, by dimension.

Run from designoptpy with ``python examples/research_studies/component_ball_volume_fraction.py``.

Problem. A component solution space is a Cartesian product of component regions: each
component region limits its own group of design variables. Suppose that the complete solution
space is a ball of radius ``R`` in ``d`` dimensions. Split the ``d`` variables into ``c``
components of equal dimension ``k = d / c``. The study computes the largest volume fraction of
the ball that a product of ``c`` equal component balls inside it can keep, for every dimension
``d`` up to ``maximum_dimension`` and every admissible component count ``c`` (a divisor of
``d``).

Model. Each component is a ball of radius ``R / sqrt(c)`` in ``k`` dimensions. The product lies
inside the complete ball: a point ``(y_1, ..., y_c)`` with ``|y_j| <= R / sqrt(c)`` for every
component has ``|y|^2 = |y_1|^2 + ... + |y_c|^2 <= c * R^2 / c = R^2``. The volume of the
``n``-dimensional ball of radius ``R`` is ``V_n(R) = pi^(n/2) / Gamma(n/2 + 1) * R^n``. The
volume fraction is

    f(d, c) = V_k(R / sqrt(c))^c / V_d(R) = V_k(1)^c * c^(-d/2) / V_d(1).

The radius cancels, because the numerator and the denominator both scale with ``R^d``. The
study therefore has no radius input. One component (``c = 1``) keeps the whole ball,
``f = 1``. With ``c = d``, each component is an interval and the product is the inscribed cube
of side ``2R / sqrt(d)``, the box. The two-component case has the closed form
``f(d, 2) = Gamma(d/2 + 1) / (Gamma(d/4 + 1)^2 * 2^(d/2))``.

The functions evaluate the volumes in log space,
``ln V_n(1) = (n/2) ln(pi) - ln Gamma(n/2 + 1)``, with :func:`math.lgamma`, because the Gamma
function overflows a float near ``n = 340``.

Conclusion for component SSO: for each dimension, the fraction falls as the number of
components grows, and it falls fast with the dimension. More components (smaller component
dimensions) keep less of a round complete solution space; the box (one-dimensional
components, ``c = d``) keeps the least. For ``d = 36``, two components keep about 19 percent
of the ball and the box keeps about ``5e-11``. A ball is a model shape: a solution space of a
real problem need not be round, so these numbers illustrate the trend, not a property of
every problem.

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints
one line per dimension: the number of admissible component counts, the two-component fraction
(blank for an odd dimension), the box fraction, and the ratio of the complete ball to the box.
It records the console output in a new ``RESULTS/component_ball_volume_fraction/<timestamp>``
folder below the current folder and saves the figures ``volume_fraction.png`` (the fraction of
each component count over the dimension) and ``volume_ratio_to_box.png`` (the same volumes
divided by the box volume), and ``Results.json``, the settings and the printed values. Then
it shows the figures and waits until their windows close. ``results_folder=None``, or the
script option ``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, opens
no window.

Interactive path. Import the module and evaluate one fraction or the table:

>>> from examples.research_studies.component_ball_volume_fraction import (
...     component_volume_fraction,
... )
>>> round(component_volume_fraction(4, 2), 12)
0.5

Then call ``run(maximum_dimension=12, results_folder=None, show_figures=False)`` and inspect
``fraction`` and ``ratio_to_smallest`` of the returned record.
"""

from __future__ import annotations

import argparse
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Largest accepted ``maximum_dimension``. Up to this dimension, the box fraction, the smallest
#: fraction of each dimension, is a normal positive float, so every ratio keeps full precision.
MAXIMUM_TABLE_DIMENSION: Final = 981


def unit_ball_log_volume(dimension: int) -> float:
    """Return the natural logarithm of the volume of the unit ball in ``dimension`` dimensions.

    Parameters
    ----------
    dimension : int
        Dimension ``n`` of the ball; an integer of at least 1.

    Returns
    -------
    float
        ``ln V_n(1) = (n/2) ln(pi) - ln Gamma(n/2 + 1)``. For example, ``n = 2`` gives
        ``ln(pi)`` and ``n = 3`` gives ``ln(4 pi / 3)``. The value is finite for every accepted
        dimension; it is negative from ``n = 13`` on, where the unit ball volume falls below 1.

    Raises
    ------
    TypeError
        If ``dimension`` is not an integer (a Boolean or a float is not accepted).
    ValueError
        If ``dimension`` is below 1.

    Notes
    -----
    The volume of the ``n``-dimensional ball of radius ``R`` is
    ``V_n(R) = pi^(n/2) / Gamma(n/2 + 1) * R^n``. The logarithm avoids the overflow of the Gamma
    function, which exceeds the float range near ``n = 340``. :func:`math.lgamma` evaluates
    ``ln Gamma`` directly.
    """
    dimension = validate_integer(dimension, "dimension", minimum=1)
    return 0.5 * dimension * math.log(math.pi) - math.lgamma(0.5 * dimension + 1.0)


def component_volume_fraction(dimension: int, n_components: int) -> float:
    """Return the volume fraction of a ball that a product of equal component balls keeps.

    The ``dimension`` variables are split into ``n_components`` components of equal dimension
    ``k = dimension / n_components``. Each component is a ball of radius ``R / sqrt(c)``, so
    the product lies inside the complete ball of radius ``R``.

    Parameters
    ----------
    dimension : int
        Dimension ``d`` of the complete ball; an integer of at least 1.
    n_components : int
        Number of components ``c``; an integer in ``[1, dimension]`` that divides
        ``dimension``.

    Returns
    -------
    float
        ``f(d, c) = exp(c * ln V_k(1) - (d/2) ln c - ln V_d(1))`` in ``(0, 1]`` while the
        result is representable; exactly 1.0 for ``n_components == 1``. The fraction falls
        fastest for the box, ``n_components == dimension``: the box fraction is a normal float
        up to ``dimension = 981`` (``3.36e-308``), subnormal from 982 (``1.63e-308``, below the
        smallest normal float ``2.23e-308``), and 0.0 from 1031.

    Raises
    ------
    TypeError
        If ``dimension`` or ``n_components`` is not an integer.
    ValueError
        If ``dimension`` is below 1, ``n_components`` lies outside ``[1, dimension]``, or
        ``n_components`` does not divide ``dimension``.

    Notes
    -----
    The fraction is ``V_k(R / sqrt(c))^c / V_d(R) = V_k(1)^c * c^(-d/2) / V_d(1)``; the radius
    ``R`` cancels. Log-space evaluation keeps the relative error below ``3e-14`` for
    ``dimension <= 72`` and below ``6e-13`` for ``dimension <= 981``, measured against
    40-digit arithmetic.
    """
    dimension = validate_integer(dimension, "dimension", minimum=1)
    n_components = validate_integer(n_components, "n_components", minimum=1)
    if n_components > dimension:
        raise ValueError(
            "n_components must lie in [1, dimension]; "
            f"received dimension {dimension} and n_components {n_components}"
        )
    if dimension % n_components != 0:
        raise ValueError(
            "n_components must divide dimension; "
            f"received dimension {dimension} and n_components {n_components}"
        )
    if n_components == 1:
        return 1.0
    component_dimension = dimension // n_components
    log_fraction = (
        n_components * unit_ball_log_volume(component_dimension)
        - 0.5 * dimension * math.log(n_components)
        - unit_ball_log_volume(dimension)
    )
    return math.exp(log_fraction)


def volume_fraction_table(maximum_dimension: int) -> FloatArray:
    """Return the volume fraction of every admissible component count and dimension.

    Parameters
    ----------
    maximum_dimension : int
        Largest dimension ``m``; an integer in ``[1, 981]``.

    Returns
    -------
    FloatArray
        Fractions of shape ``(m, m)``. Row ``c - 1`` belongs to the component count ``c`` and
        column ``d - 1`` to the dimension ``d``. Entry ``[c - 1, d - 1]`` is
        :func:`component_volume_fraction` ``(d, c)`` where ``c`` divides ``d``, and NaN
        elsewhere (also for ``c > d``).

    Raises
    ------
    TypeError
        If ``maximum_dimension`` is not an integer.
    ValueError
        If ``maximum_dimension`` lies outside ``[1, 981]``.

    Notes
    -----
    The limit 981 keeps the box fraction ``f(d, d)``, the smallest entry of each column, a
    normal positive float. The table holds about ``m ln m`` finite entries.
    """
    maximum_dimension = _checked_maximum_dimension(maximum_dimension)
    fraction = np.full((maximum_dimension, maximum_dimension), np.nan)
    for n_components in range(1, maximum_dimension + 1):
        for dimension in range(n_components, maximum_dimension + 1, n_components):
            fraction[n_components - 1, dimension - 1] = component_volume_fraction(
                dimension, n_components
            )
    return fraction


def _checked_maximum_dimension(maximum_dimension: int) -> int:
    """Return ``maximum_dimension`` after the input checks.

    Parameters
    ----------
    maximum_dimension : int
        Candidate largest dimension.

    Returns
    -------
    int
        The validated value in ``[1, 981]``.

    Raises
    ------
    TypeError
        If ``maximum_dimension`` is not an integer.
    ValueError
        If ``maximum_dimension`` lies outside ``[1, 981]``.
    """
    maximum_dimension = validate_integer(maximum_dimension, "maximum_dimension", minimum=1)
    if maximum_dimension > MAXIMUM_TABLE_DIMENSION:
        raise ValueError(
            f"maximum_dimension must be at most {MAXIMUM_TABLE_DIMENSION}; "
            f"received {maximum_dimension}"
        )
    return maximum_dimension


@dataclass(frozen=True, slots=True, eq=False)
class BallVolumeFractionStudy(ImmutableArrayRecord):
    """Store the volume fractions of one study.

    Attributes
    ----------
    dimensions : IntArray
        Dimensions ``1, ..., m`` of shape ``(m,)``.
    fraction : FloatArray
        Fractions of shape ``(m, m)``, as :func:`volume_fraction_table`: row ``c - 1`` is the
        component count ``c``, column ``d - 1`` the dimension ``d``; NaN where ``c`` does not
        divide ``d``.
    ratio_to_smallest : FloatArray
        Shape ``(m, m)``: each fraction divided by the smallest fraction of its column, which
        is the box fraction ``f(d, d)``. It equals ``V_c / V_box``, the volume of the product of
        ``c`` component balls over the volume of the box. NaN where ``fraction`` is NaN.
    """

    dimensions: IntArray
    fraction: FloatArray
    ratio_to_smallest: FloatArray


def run(
    *,
    maximum_dimension: int = 36,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> BallVolumeFractionStudy:
    """Compute the fraction table, print one line per dimension, and draw two figures.

    Parameters
    ----------
    maximum_dimension : int, default=36
        Largest dimension of the table and of the figures; an integer in ``[1, 981]``.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/component_ball_volume_fraction/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, the figures
        ``volume_fraction.png`` and ``volume_ratio_to_box.png``, and ``Results.json`` with the
        settings and the printed values of each dimension. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both
        options False, the call draws no figure.

    Returns
    -------
    BallVolumeFractionStudy
        Dimensions, the fraction table, and the ratios to the box.

    Raises
    ------
    TypeError
        If ``maximum_dimension`` is not an integer, or ``show_figures`` or ``keep_figures`` is
        not a Boolean.
    ValueError
        If ``maximum_dimension`` lies outside ``[1, 981]``. These checks run before the run
        folder is created.

    Notes
    -----
    The box fraction is the smallest fraction of every dimension, because the fraction falls
    strictly with the component count over the divisors of each dimension (checked
    numerically for every accepted dimension, up to 981). ``ratio_to_smallest`` is therefore
    the volume ratio to the box, and its box entries are exactly 1. Each figure draws one line
    per component count ``c`` over its admissible dimensions, colored by ``c`` from light to
    dark blue, with a colorbar for ``c`` when ``maximum_dimension >= 2``. A figure that fails
    to draw or save is closed before the error propagates.
    """
    maximum_dimension = _checked_maximum_dimension(maximum_dimension)
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("component_ball_volume_fraction", results_folder=Path(results_folder))
    ) as archive:
        started = time.perf_counter()
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        fraction = volume_fraction_table(maximum_dimension)
        ratio = fraction / np.nanmin(fraction, axis=0)
        study = BallVolumeFractionStudy(
            dimensions=np.arange(1, maximum_dimension + 1, dtype=np.int64),
            fraction=fraction,
            ratio_to_smallest=ratio,
        )
        rows = _dimension_rows(study)
        _print_rows(rows)
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style

            # plt.ioff() keeps an interactive session from showing the figures before the
            # show step. figure_style() gives the figures the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    for stem, values, marker, size, label in (
                        (
                            "volume_fraction",
                            study.fraction,
                            "*",
                            4.0,
                            r"volume fraction $V_{c}/V_{\mathrm{ball}}$",
                        ),
                        (
                            "volume_ratio_to_box",
                            study.ratio_to_smallest,
                            ".",
                            8.0,
                            r"volume ratio to the box $V_{c}/V_{\mathrm{box}}$",
                        ),
                    ):
                        figure = plt.figure(figsize=figure_size("landscape"))
                        figures.append(figure)
                        _draw_series(
                            figure.subplots(),
                            values,
                            marker=marker,
                            marker_size=size,
                            y_label=label,
                        )
                        if archive is not None:
                            assert archive.path is not None
                            save_figure(figure, archive.path / f"{stem}.png")
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="component_ball_volume_fraction",
                elapsed_seconds=elapsed,
                settings={"maximum_dimension": maximum_dimension},
                results={"dimensions": rows},
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return study


def _dimension_rows(study: BallVolumeFractionStudy) -> list[dict[str, int | float | None]]:
    """Return the printed values of each dimension.

    Parameters
    ----------
    study : BallVolumeFractionStudy
        Computed study.

    Returns
    -------
    list of dict
        One mapping per dimension ``d`` with ``dimension``, ``admissible_counts`` (the number
        of divisors of ``d``), ``two_component_fraction`` (``f(d, 2)``, None for an odd ``d``),
        ``box_fraction`` (``f(d, d)``), and ``ball_to_box_ratio`` (``1 / f(d, d)``, the volume
        of the complete ball over the volume of the box).
    """
    rows: list[dict[str, int | float | None]] = []
    for dimension in study.dimensions:
        d = int(dimension)
        column = study.fraction[:, d - 1]
        box = float(column[d - 1])
        rows.append(
            {
                "dimension": d,
                "admissible_counts": int(np.count_nonzero(np.isfinite(column))),
                "two_component_fraction": float(column[1]) if d % 2 == 0 else None,
                "box_fraction": box,
                "ball_to_box_ratio": 1.0 / box,
            }
        )
    return rows


def _print_rows(rows: list[dict[str, int | float | None]]) -> None:
    """Print one line per dimension.

    Parameters
    ----------
    rows : list of dict
        Values of :func:`_dimension_rows`.

    Returns
    -------
    None
        No return value. The function prints to standard output with ``flush=True``.
    """
    print("   d  counts       f(d, 2)       f(d, d)  V_ball/V_box", flush=True)
    for row in rows:
        two = row["two_component_fraction"]
        print(
            f"{row['dimension']:4d}  {row['admissible_counts']:6d}  "
            f"{'' if two is None else f'{two:.6g}':>12}  {row['box_fraction']:12.6g}  "
            f"{row['ball_to_box_ratio']:12.6g}",
            flush=True,
        )


def _draw_series(
    axes: Axes, values: FloatArray, *, marker: str, marker_size: float, y_label: str
) -> None:
    """Draw one line per component count over its admissible dimensions.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style.
    values : FloatArray
        Table of shape ``(m, m)`` with NaN at inadmissible entries; row ``c - 1`` is drawn as
        the series of the component count ``c``.
    marker : str
        Matplotlib marker of the series.
    marker_size : float
        Marker size in points.
    y_label : str
        Label of the logarithmic y-axis.

    Returns
    -------
    None
        The function adds the series, the colorbar, the axis labels, and the grid.

    Notes
    -----
    A component count is a quantity of one sign, so the series take the magnitude colormap:
    light blue for ``c = 1`` to dark blue for ``c = m``. A colorbar replaces a legend of ``m``
    entries, which would cover the data. A single series (``m = 1``) takes the dark end and
    needs no colorbar.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    from designoptpy.core.plotting.style import MAGNITUDE_COLORMAP

    maximum_dimension = values.shape[0]
    dimensions = np.arange(1, maximum_dimension + 1)
    for n_components in range(1, maximum_dimension + 1):
        row = values[n_components - 1]
        admissible = np.isfinite(row)
        position = 1.0 if maximum_dimension == 1 else (n_components - 1) / (maximum_dimension - 1)
        axes.plot(
            dimensions[admissible],
            row[admissible],
            marker=marker,
            markersize=marker_size,
            linewidth=1.5,
            color=MAGNITUDE_COLORMAP(position),
        )
    if maximum_dimension >= 2:
        mappable = ScalarMappable(
            norm=Normalize(1.0, float(maximum_dimension)), cmap=MAGNITUDE_COLORMAP
        )
        axes.figure.colorbar(mappable, ax=axes, label="number of components $c$")
        axes.set_xlim(1.0, float(maximum_dimension))
    axes.set_yscale("log")
    axes.set_xlabel("dimension $d$")
    axes.set_ylabel(y_label)
    axes.minorticks_on()
    axes.grid(True, which="both", alpha=0.3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compute the ball volume fraction that a product of component balls keeps, record "
            "the run below RESULTS in the current folder, and show the figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
