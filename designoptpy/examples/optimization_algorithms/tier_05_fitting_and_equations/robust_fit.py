# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how Huber loss limits the effect of one large observation error.

Run from ``designoptpy``::

    python examples/optimization_algorithms/tier_05_fitting_and_equations/robust_fit.py

Nine observations start on the line ``y = x + 3``. We raise the last value by 12.
Gauss-Newton fits ``y = a x + b`` to all nine observations twice. Only the loss changes.
The left panel compares the fitted slopes with the original slope of one.

The residual r is the fitted value minus the observation. The bars beside the
shifted observation show its absolute residual for each fit. Each observation
adds a term f(r) to the cost. The right panel shows the magnitude of its derivative
with respect to r. Ordinary least squares gives ``abs(r)``. Huber gives
``min(abs(r), C)``, where C is the loss scale.
Each diamond uses the residual of the shifted observation at the corresponding fit.
Its contribution to the slope gradient is the signed derivative times x.
See :mod:`designoptpy.point.least_squares` for the weighted model.

The script saves the figure and console output in ``RESULTS/robust_fit/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the residuals in a Python session started in ``designoptpy``::

    from examples.optimization_algorithms.tier_05_fitting_and_equations import (
        robust_fit as lesson,
    )

    fits = lesson.run(results_folder=None, keep_figures=True)
    for loss, fit in fits.items():
        print(loss, fit.final_residuals)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    GaussNewtonOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
    gauss_newton,
)


def _draw(
    figure: Figure,
    x: FloatArray,
    observations: FloatArray,
    fits: dict[str, LeastSquaresResult],
    scale: float,
) -> None:
    """Compare fitted lines and locate the shifted observation on each loss derivative."""
    data, derivative = figure.subplots(1, 2)
    figure.suptitle("Huber loss limits the effect of one shifted observation", fontsize=18)
    for axes, title, caption in (
        (
            data,
            "Both fits use all nine observations",
            r"Eight follow the original line $y = x + 3$",
        ),
        (
            derivative,
            "Derivative of one cost term $f(r)$",
            "Diamonds mark the shifted observation",
        ),
    ):
        axes.set_title(title, pad=32)
        axes.text(0.5, 1.04, caption, transform=axes.transAxes, ha="center", color="#354861")
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0)
        axes.grid(color="#e0e5eb", linewidth=0.8, alpha=1.0)
        axes.set_axisbelow(True)

    data.set(xlim=(-0.3, 10.0), ylim=(0, 24), xticks=range(9), yticks=range(0, 25, 4))
    data.set_xlabel("Input $x$")
    data.set_ylabel("Response $y$")
    ink = "#12283d"
    data.plot(x, x + 3.0, color="#657588", linewidth=1.2)
    data.annotate(
        "Original line, slope 1",
        xy=(5.5, 8.5),
        xytext=(5.5, 3.3),
        ha="center",
        color="#47576a",
        arrowprops={"arrowstyle": "-", "color": "#657588"},
    )
    data.scatter(x[:-1], observations[:-1], s=48, color=ink, edgecolors="white", zorder=3)
    data.scatter(x[-1], observations[-1], s=70, color=ink, marker="D", zorder=3)
    data.annotate(
        "Raised by 12",
        xy=(x[-1], observations[-1]),
        xytext=(-14, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=ink,
    )

    derivative.set(xlim=(0, 12.5), ylim=(0, 12.5), xticks=range(0, 13, 2), yticks=range(0, 13, 2))
    derivative.set_xlabel("Absolute residual $|r|$")
    derivative.set_ylabel("Absolute cost derivative $|df/dr|$")
    derivative.annotate(
        f"Huber scale\n$C = {scale:g}$",
        xy=(scale, scale),
        xytext=(8, 78),
        textcoords="offset points",
        ha="center",
        color=ink,
        arrowprops={"arrowstyle": "->", "color": ink, "relpos": (0.5, 0.0)},
    )
    residual = np.array([0.0, scale, 12.0])
    for loss, label, color, style in (
        ("linear", "Ordinary", TOL_BRIGHT["blue"], "--"),
        ("huber", "Huber", TOL_BRIGHT["purple"], "-"),
    ):
        fit = fits[loss]
        slope, intercept = fit.point
        line = slope * x + intercept
        data.plot(x, line, color=color, linestyle=style, linewidth=2.4)
        ordinary = loss == "linear"
        name = "Ordinary least squares" if ordinary else label
        data.annotate(
            f"{name}, slope {slope:.2f}",
            xy=(x[-1], line[-1]),
            xytext=(-8, 10) if ordinary else (56, -36),
            textcoords="offset points",
            ha="right",
            va="bottom" if ordinary else "top",
            color=color,
            arrowprops=None if ordinary else {"arrowstyle": "-", "color": color, "relpos": (1, 1)},
            bbox={"fc": "white", "ec": "none", "pad": 1.0},
        )

        # Offset the two spans so they show both residuals at the same input.
        assert fit.final_residuals is not None
        error = abs(fit.final_residuals[-1])
        bar = x[-1] + (0.44 if ordinary else 1.48)
        data.plot(
            [x[-1] if ordinary else x[-1] + 0.44, bar, bar, x[-1]],
            [observations[-1], observations[-1], line[-1], line[-1]],
            color=color,
            linewidth=1.3,
            linestyle=style,
            zorder=2 if ordinary else 1,
        )
        data.text(
            bar,
            (observations[-1] + line[-1]) / 2.0,
            rf"$|r|={error:.2f}$",
            rotation=90,
            color=color,
            ha="center",
            va="center",
            bbox={"fc": "white", "ec": "none", "pad": 2.0},
        )

        magnitude = residual if ordinary else np.minimum(residual, scale)
        # Draw the dashes over the solid line where the losses agree.
        derivative.plot(
            residual,
            magnitude,
            color=color,
            linestyle=style,
            linewidth=2.4,
            zorder=2 if ordinary else 1,
        )
        value = error if ordinary else min(error, scale)
        derivative.scatter(error, value, s=70, color=color, marker="D", zorder=3)
        derivative.annotate(
            f"{name}\n({error:.2f}, {value:.2f})",
            xy=(error, value),
            xytext=(-10, 10),
            textcoords="offset points",
            ha="right",
            va="bottom",
            color=color,
            bbox={"fc": "white", "ec": "none", "pad": 1.0},
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[str, LeastSquaresResult]:
    """Fit one set of observations with ordinary least squares and Huber loss.

    Parameters
    ----------
    results_folder : str, Path or None, default="RESULTS"
        Parent of the run folder. None writes no files.
    show_figures : bool, default=True
        Show the figure after recording the run.
    keep_figures : bool, default=False
        Leave the figure open for inspection and return without waiting.

    Returns
    -------
    dict[str, LeastSquaresResult]
        Fits under "linear" and "huber". Each point contains the slope and intercept.

    Raises
    ------
    ArithmeticError
        A fit fails the solver's stationarity test.
    """
    x = np.arange(9.0)
    observations = x + 3.0
    observations[-1] += 12.0
    scale = 1.0
    matrix = np.column_stack((x, np.ones_like(x)))
    problem = LeastSquaresProblem(
        residual=lambda points: points @ matrix.T - observations,
        initial_design=np.zeros(2),
        jacobian=lambda point: matrix,
    )
    fits: dict[str, LeastSquaresResult] = {}
    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("robust_fit", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print("The original line is y = x + 3. At x = 8, the observation changes from 11 to 23.")
        print(f"The Huber scale is {scale:g}. Both fits start with zero slope and intercept.")
        for loss in ("linear", "huber"):
            options = GaussNewtonOptions(loss=loss, loss_scale=scale)
            fit = gauss_newton(problem, options=options)
            if not fit.success:
                raise ArithmeticError(f"The {loss} fit stopped with {fit.status}. {fit.message}")
            fits[loss] = fit
            name = "Ordinary" if loss == "linear" else "Huber"
            slope, intercept = fit.point
            print(
                f"{name:8}  y = {slope:.4f} x + {intercept:.4f}    "
                f"Residuals with magnitude above {scale:g} = {fit.outlier_count} of {x.size}."
            )
        print("These counts depend on the fit. Only one observation was changed.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(11.6, 6.0))
                try:
                    _draw(figure, x, observations, fits, scale)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "robust_fit.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare ordinary least squares with Huber loss.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
