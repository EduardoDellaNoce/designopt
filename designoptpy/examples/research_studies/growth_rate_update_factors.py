# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare the growth-rate update factors of the three adaptive growth policies.

Run from designoptpy with ``python examples/research_studies/growth_rate_update_factors.py``.

Problem. With adaptive growth, an SSO search changes its growth rate after each batch of
samples. It multiplies the rate by a factor that depends on the observed purity ``p`` (the
fraction of acceptable samples) and the target purity ``t``. A factor above 1 makes the
region grow faster in the next iteration; a factor below 1 makes it grow slower. Purity above
the target increases the rate, and purity below the target decreases it. Every policy gives
the factor 1 at ``p = t``. The study draws the factor of each policy over the purity.

The three policies of :mod:`designoptpy.sso`, with the growth exponent ``e``:

- linear, :func:`~designoptpy.sso.growth_rate_adaptation_linear`: ``p / t``. It ignores
  ``e``.
- volume, :func:`~designoptpy.sso.growth_rate_adaptation_volume`:
  ``((1 - t) p / ((1 - p) t))^(1/e)``. The ratio ``p / (1 - p)`` compares accepted and
  rejected volume; the root translates a volume change into a growth-rate change.
- volume conservative, :func:`~designoptpy.sso.growth_rate_adaptation_volume_conservative`:
  ``((1 - t) / (1 - p))^(1/e)``. It omits the ratio ``p / t``.

The policies compute the exponent ``e = d - (d - m) a`` from the number of design variables
``d``, the minimum growth exponent ``m``, and the estimated acceptable fraction ``a`` of the
added volume. The study calls the library policies with ``a = 0``, so ``e = d``; it passes the
growth exponent as the dimension argument and gets exactly the factors of that exponent. A
larger exponent makes every factor closer to 1.

Comparison. For ``t < p < 1``, the conservative factor increases the rate less than the volume
factor. For ``0 < p < t``, it decreases the rate less. The volume factors grow without bound as
``p`` approaches 1, so the purity grid ``k / number_points`` stops below ``p = 1``. At ``p = 0``,
outside the documented policy domain ``(0, 1)``, the volume factor is 0 and the conservative
factor is ``(1 - t)^(1/e)``: 0.3, 0.669, and 0.875 for ``e = 1, 3, 9`` and ``t = 0.7``.

The figure does not show three clips of the optimizer. Before the policy call, the purity is
clipped to ``[minimum_purity_for_adaptation, maximum_purity_for_adaptation]`` (default
``[0.001, 0.999]``). The factor is clipped to ``[minimum_growth_factor, maximum_growth_factor]``
(default ``[0.2, 1.5]``), and the new rate to ``[minimum_growth_rate, maximum_growth_rate]``
(default ``[0.0, 0.2]``), all options of :class:`designoptpy.sso.CommonSsoOptions`. With the
defaults, every factor of the figure above 1.5 is applied as 1.5, and every factor below 0.2
as 0.2. See also the example ``simple_examples/growth_and_measure_alternatives.py``: it runs
the policies inside complete box searches, where these clips apply.

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints
a table of the linear factor and, per exponent, the volume and conservative factors at the
purities 0.1, 0.5, ``t``, and 0.9. It records the console output in a new
``RESULTS/growth_rate_update_factors/<timestamp>`` folder below the current folder and saves
the figures ``growth_factor_volume_versus_linear.png`` (the volume factors beside the linear
factor) and ``growth_factor_all_policies.png`` (all three policies), and ``Results.json``, the
settings and the printed table. Then it shows the figures and waits until their windows close.
``results_folder=None``, or the script option ``--no-save``, writes no file.
``show_figures=False``, or ``--no-show``, opens no window.

Interactive path. Import the module and change the target or the exponents:

>>> from examples.research_studies.growth_rate_update_factors import run
>>> curves = run(target_purity=0.5, results_folder=None, show_figures=False)  # doctest: +SKIP

Each row of ``curves.volume`` belongs to one entry of ``curves.growth_exponents``.
"""

from __future__ import annotations

import argparse
import math
import numbers
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    growth_rate_adaptation_linear,
    growth_rate_adaptation_volume,
    growth_rate_adaptation_volume_conservative,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True, eq=False)
class GrowthFactorCurves(ImmutableArrayRecord):
    """Store the growth-rate factors of the three policies over the purity grid.

    Attributes
    ----------
    purity : FloatArray
        Purity grid of shape ``(n_points,)``: ``k / n_points`` for ``k = 0, ..., n_points - 1``,
        so in ``[0, 1)``.
    target_purity : float
        Target purity ``t`` in ``(0, 1)``.
    growth_exponents : tuple of int
        Growth exponents ``e``, one per row of ``volume`` and ``volume_conservative``.
    linear : FloatArray
        Linear factors ``p / t`` of shape ``(n_points,)``.
    volume : FloatArray
        Volume factors of shape ``(n_exponents, n_points)``.
    volume_conservative : FloatArray
        Conservative volume factors of shape ``(n_exponents, n_points)``.
    """

    purity: FloatArray
    target_purity: float
    growth_exponents: tuple[int, ...]
    linear: FloatArray
    volume: FloatArray
    volume_conservative: FloatArray


def _checked_real(value: object, name: str) -> float:
    """Return a finite real input as a float.

    Parameters
    ----------
    value : object
        Candidate value.
    name : str
        Keyword name for the error messages.

    Returns
    -------
    float
        The checked value.

    Raises
    ------
    TypeError
        If ``value`` is not a real number (a Boolean is not a number here).
    ValueError
        If ``value`` is NaN or infinite.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number; received {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; received {number!r}")
    return number


def run(
    *,
    target_purity: float = 0.7,
    growth_exponents: Sequence[int] = (1, 3, 9),
    number_points: int = 10_000,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> GrowthFactorCurves:
    """Evaluate the three growth policies over the purity grid, print a table, and draw them.

    The function calls the library policies for each grid purity as a Python float, with the
    acceptable fraction of the added volume ``a = 0`` and the growth exponent as the
    dimension argument, so the policy exponent equals the growth exponent.

    Parameters
    ----------
    target_purity : float, default=0.7
        Target purity ``t``; a finite real number in ``(0, 1)``.
    growth_exponents : Sequence[int], default=(1, 3, 9)
        Growth exponents ``e``; a nonempty sequence of integers of at least 1.
    number_points : int, default=10000
        Number of grid purities ``k / number_points``; an integer of at least 2.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/growth_rate_update_factors/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, the figures
        ``growth_factor_volume_versus_linear.png`` and ``growth_factor_all_policies.png``, and
        ``Results.json`` with the settings and the printed table. None writes no file.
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
    GrowthFactorCurves
        The purity grid and the factors of the three policies.

    Raises
    ------
    TypeError
        If ``target_purity`` is not a real number, ``growth_exponents`` is not a sequence of
        integers, ``number_points`` is not an integer, or ``show_figures`` or ``keep_figures``
        is not a Boolean.
    ValueError
        If ``target_purity`` is not finite or lies outside ``(0, 1)``, ``growth_exponents`` is
        empty or holds an exponent below 1, or ``number_points`` is below 2. These checks run
        before the run folder is created.

    Notes
    -----
    The grid excludes ``p = 1``, where the volume formulas divide by zero. The printed table
    uses the purities 0.1, 0.5, ``t``, and 0.9, without repeats. Every factor at ``p = t`` is
    1. The figures show the factors in ``[0, 2]``; the volume factors leave that range near
    ``p = 1``. A figure that fails to draw or save is closed before the error propagates.
    """
    target = _checked_real(target_purity, "target_purity")
    if not 0.0 < target < 1.0:
        raise ValueError(f"target_purity must lie in (0, 1); received {target!r}")
    if isinstance(growth_exponents, (str, bytes)) or not isinstance(growth_exponents, Sequence):
        raise TypeError(
            "growth_exponents must be a sequence of integers; "
            f"received {type(growth_exponents).__name__}"
        )
    exponents = tuple(
        validate_integer(exponent, "growth_exponents entries", minimum=1)
        for exponent in growth_exponents
    )
    if not exponents:
        raise ValueError("growth_exponents must not be empty")
    number_points = validate_integer(number_points, "number_points", minimum=2)
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("growth_rate_update_factors", results_folder=Path(results_folder))
    ) as archive:
        started = time.perf_counter()
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        purity = np.arange(number_points, dtype=np.float64) / number_points
        linear = np.array([growth_rate_adaptation_linear(p, target, 1, 0.0) for p in purity])
        volume = np.array(
            [
                [growth_rate_adaptation_volume(p, target, exponent, 0.0) for p in purity]
                for exponent in exponents
            ]
        )
        conservative = np.array(
            [
                [
                    growth_rate_adaptation_volume_conservative(p, target, exponent, 0.0)
                    for p in purity
                ]
                for exponent in exponents
            ]
        )
        curves = GrowthFactorCurves(
            purity=purity,
            target_purity=target,
            growth_exponents=exponents,
            linear=linear,
            volume=volume,
            volume_conservative=conservative,
        )
        table = _factor_table(target, exponents)
        _print_table(table, exponents)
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
                    for stem, include_conservative in (
                        ("growth_factor_volume_versus_linear", False),
                        ("growth_factor_all_policies", True),
                    ):
                        figure = plt.figure(figsize=figure_size("landscape"))
                        figures.append(figure)
                        _draw_factors(
                            figure.subplots(), curves, include_conservative=include_conservative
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
                run_name="growth_rate_update_factors",
                elapsed_seconds=elapsed,
                settings={
                    "target_purity": target,
                    "growth_exponents": list(exponents),
                    "number_points": number_points,
                },
                results={"table": table},
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return curves


def _factor_table(
    target_purity: float, exponents: tuple[int, ...]
) -> list[dict[str, float | list[float]]]:
    """Return the factors of the three policies at the printed purities.

    Parameters
    ----------
    target_purity : float
        Target purity ``t`` in ``(0, 1)``.
    exponents : tuple of int
        Growth exponents, each at least 1.

    Returns
    -------
    list of dict
        One mapping per purity of 0.1, 0.5, ``t``, and 0.9, in this order and without
        repeats: ``purity``, ``linear``, and the lists ``volume`` and ``volume_conservative``
        with one factor per exponent.
    """
    purities: list[float] = []
    for purity in (0.1, 0.5, target_purity, 0.9):
        if purity not in purities:
            purities.append(purity)
    return [
        {
            "purity": purity,
            "linear": growth_rate_adaptation_linear(purity, target_purity, 1, 0.0),
            "volume": [
                growth_rate_adaptation_volume(purity, target_purity, exponent, 0.0)
                for exponent in exponents
            ],
            "volume_conservative": [
                growth_rate_adaptation_volume_conservative(purity, target_purity, exponent, 0.0)
                for exponent in exponents
            ],
        }
        for purity in purities
    ]


def _print_table(table: list[dict[str, float | list[float]]], exponents: tuple[int, ...]) -> None:
    """Print the factor table, one line per purity.

    Parameters
    ----------
    table : list of dict
        Rows of :func:`_factor_table`.
    exponents : tuple of int
        Growth exponents of the rows.

    Returns
    -------
    None
        No return value. The function prints to standard output with ``flush=True``.
    """
    exponent_text = ", ".join(str(exponent) for exponent in exponents)
    print(
        f"Growth-rate factors (purity p; volume and conservative per exponent e = {exponent_text})",
        flush=True,
    )
    print("       p     linear  volume ...  |  volume conservative ...", flush=True)
    for row in table:
        volume = row["volume"]
        conservative = row["volume_conservative"]
        assert isinstance(volume, list) and isinstance(conservative, list)
        print(
            f"{row['purity']:8.4g}  {row['linear']:9.6f}  "
            + " ".join(f"{value:9.6f}" for value in volume)
            + "  |  "
            + " ".join(f"{value:9.6f}" for value in conservative),
            flush=True,
        )


def _draw_factors(axes: Axes, curves: GrowthFactorCurves, *, include_conservative: bool) -> None:
    """Draw the factors of the policies over the purity, with the reference lines.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style.
    curves : GrowthFactorCurves
        Factors to draw.
    include_conservative : bool
        Also draw the conservative volume factors.

    Returns
    -------
    None
        The function adds the curves, the reference lines, the axis labels, the legend, and the
        grid.

    Notes
    -----
    The line style names the policy: solid for volume, dash-dot for volume conservative, and
    dashed grey for linear. The color and the marker name the exponent, so the curves stay apart
    in grayscale print. A light item color draws its line in a darker shade. The thin dashed
    line marks the factor 1 (no change), and the dotted line the target purity.
    """
    from designoptpy.core.plotting.style import (
        NEUTRAL_COLOR,
        darker_color,
        is_light_color,
        item_color,
    )

    markers = ("o", "s", "^", "D")
    mark_every = max(1, curves.purity.size // 10)
    for index, exponent in enumerate(curves.growth_exponents):
        color = item_color(index)
        line_color = darker_color(color, 0.75) if is_light_color(color) else color
        style = {
            "color": line_color,
            "linewidth": 2.0,
            "marker": markers[index % len(markers)],
            "markersize": 4,
            "markevery": mark_every,
        }
        axes.plot(
            curves.purity,
            curves.volume[index],
            linestyle="-",
            label=f"volume, $e = {exponent}$",
            **style,  # type: ignore[arg-type]
        )
        if include_conservative:
            axes.plot(
                curves.purity,
                curves.volume_conservative[index],
                linestyle="-.",
                label=f"volume conservative, $e = {exponent}$",
                **style,  # type: ignore[arg-type]
            )
    axes.plot(
        curves.purity,
        curves.linear,
        linestyle="--",
        linewidth=2.0,
        color=NEUTRAL_COLOR,
        label="linear",
    )
    axes.axhline(1.0, linestyle="--", linewidth=0.8, color=NEUTRAL_COLOR)
    axes.axvline(
        curves.target_purity,
        linestyle=":",
        linewidth=1.5,
        color=NEUTRAL_COLOR,
        label=f"target purity $t = {curves.target_purity:g}$",
    )
    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 2.0)
    axes.set_xlabel("purity $p$")
    axes.set_ylabel("growth-rate factor $g_{i}/g_{i-1}$")
    axes.legend(loc="upper left", fontsize="small")
    axes.minorticks_on()
    axes.grid(True, which="both", alpha=0.3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare the growth-rate factors of the three adaptive growth policies, record the "
            "run below RESULTS in the current folder, and show the figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
