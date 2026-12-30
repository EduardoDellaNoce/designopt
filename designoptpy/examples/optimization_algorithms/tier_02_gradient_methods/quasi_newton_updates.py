# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See what one step tells two quasi-Newton methods about curvature.

Run from ``designoptpy``::

    python examples/optimization_algorithms/tier_02_gradient_methods/quasi_newton_updates.py

The Davidon-Fletcher-Powell (DFP) and Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates
start from the same inverse Hessian estimate H = I. For the quadratic
``f(x) = (x1 - x2)**2 / 3 + x2**2 / 2``, a step s = (1, 1) changes the gradient by y = (0, 1).
Both updates reproduce the observed step. The secant equation ``H @ y = s`` fixes the second column
of H. Symmetry fixes the lower-left entry. The upper-left entry remains free.
See :mod:`designoptpy.point.methods.quasi_newton` for the two update formulas.

The left panel shows the same level of each quadratic model in step coordinates d.
The ellipse ``d.T @ inv(H) @ d = 1`` passes through s for both updates because ``s @ y = 1``.
Its normal there is parallel to y. The right panel asks which step would change the
gradient by z = (1, 0). Each prediction ``H @ z`` reads the first column. The exact step
for this quadratic is (2.5, 1). Its midpoint position depends on this choice of quadratic.

The script prints the predictions and saves the console output and figure in
``RESULTS/quasi_newton_updates/<timestamp>``. Use ``--no-save`` to skip recording.
Use ``--no-show`` to suppress the window.

Try a different gradient change in a Python session started in ``designoptpy``::

    from examples.optimization_algorithms.tier_02_gradient_methods import (
        quasi_newton_updates as lesson,
    )

    models = lesson.run(results_folder=None, keep_figures=True)
    for name, H in models.items():
        print(name, H @ [1, 1])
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
from designoptpy.point import bfgs_inverse_update, dfp_inverse_update


def _pair(vector: FloatArray) -> str:
    """Format a pair of components for the figure."""
    return f"({vector[0]:g}, {vector[1]:g})"


def _draw(
    figure: Figure, models: dict[str, FloatArray], change: FloatArray, probe: FloatArray
) -> None:
    """Draw model contours and step predictions with equal units on both axes."""
    observed, predicted = figure.subplots(1, 2)
    figure.suptitle(
        "One observed step $s$, one gradient change $y$, two inverse Hessian estimates $H$",
        fontsize=18,
    )
    for axes, title, caption in (
        (
            observed,
            f"Both updates reproduce $s$ for the observed $y = {_pair(change)}$",
            r"Model contours $d^{\!\mathrm{T}} H^{-1} d = 1$",
        ),
        (
            predicted,
            f"Predictions differ for the orthogonal change $z = {_pair(probe)}$",
            r"Predicted steps $d = H z$",
        ),
    ):
        axes.set_title(title, pad=32)
        axes.text(0.5, 1.04, caption, transform=axes.transAxes, ha="center", color="#354861")
    observed.set(xlim=(-2, 2), ylim=(-1.4, 1.4), xticks=range(-2, 3), yticks=range(-1, 2))
    predicted.set(xlim=(-0.4, 3.6), ylim=(-0.8, 2), xticks=range(4), yticks=range(3))
    for axes in (observed, predicted):
        axes.set_aspect("equal")
        axes.set_xlabel(r"Step component $d_1$")
        axes.set_ylabel(r"Step component $d_2$")
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0)
        axes.grid(color="#e0e5eb", linewidth=0.8, alpha=1.0)
        axes.set_axisbelow(True)
        axes.axhline(0, color="#a6b1c0", linewidth=1)
        axes.axvline(0, color="#a6b1c0", linewidth=1)

    # If H = L L.T, then d = L u gives d.T inv(H) d = 1 for every unit vector u.
    angles = np.linspace(0.0, 2.0 * np.pi, 361)
    circle = np.vstack((np.cos(angles), np.sin(angles)))
    styles = {
        "Initial": ("#526174", "--"),
        "DFP": (TOL_BRIGHT["blue"], "-"),
        "BFGS": (TOL_BRIGHT["purple"], "-."),
    }
    for name, matrix in models.items():
        color, style = styles[name]
        ellipse = np.linalg.cholesky(matrix) @ circle
        key = "Initial $H_0$" if name == "Initial" else name
        observed.plot(*ellipse, color=color, linestyle=style, linewidth=2.2, label=key)
        tip = matrix @ probe
        predicted.annotate(
            "",
            xy=(tip[0], tip[1]),
            xytext=(0, 0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 2.4,
                "shrinkA": 0,
                "shrinkB": 0,
                "joinstyle": "miter",
            },
        )
        initial = name == "Initial"
        predicted.annotate(
            f"{key}\n${_pair(tip)}$",
            xy=(tip[0], tip[1]),
            xytext=(0, -9 if initial else 9),
            textcoords="offset points",
            ha="center",
            va="top" if initial else "bottom",
            color=color,
            bbox={"fc": "white", "ec": "none", "pad": 1.0},
        )

    prior = models["Initial"] @ change
    shared = models["DFP"] @ change
    observed.plot(*prior, marker="o", color=styles["Initial"][0], markersize=6)
    observed.plot(*shared, marker="o", color="#12283d", markersize=7)
    for point, label, color in (
        (prior, f"$H_0 y = {_pair(prior)}$", styles["Initial"][0]),
        (
            shared,
            r"$H_{\mathrm{DFP}} y = H_{\mathrm{BFGS}} y = s = " + _pair(shared) + "$",
            "#12283d",
        ),
    ):
        observed.annotate(
            label,
            xy=(point[0], point[1]),
            xytext=(-4, 17) if point is prior else (0, 9),
            textcoords="offset points",
            ha="right" if point is prior else "center",
            color=color,
            bbox={"fc": "white", "ec": "none", "pad": 1.0},
        )
    observed.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3, handlelength=3, frameon=False
    )
    # The quadratic in the lesson has this constant Hessian.
    hessian = np.array([[2 / 3, -2 / 3], [-2 / 3, 5 / 3]])
    exact = np.linalg.solve(hessian, probe)
    predicted.plot(
        *exact,
        marker="D",
        color="#12283d",
        linestyle="none",
        label=f"Exact step for this quadratic ${_pair(exact)}$",
    )
    predicted.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[str, FloatArray]:
    """Compare two updates of the identity matrix for the same step and gradient change.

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
    dict[str, FloatArray]
        Inverse Hessian estimates of shape (2, 2) under "Initial", "DFP" and "BFGS".

    Raises
    ------
    ArithmeticError
        An update skips the observation or fails the secant equation.
    """
    initial = np.eye(2)
    step = np.array([1.0, 1.0])
    change = np.array([0.0, 1.0])
    probe = np.array([1.0, 0.0])
    models = {"Initial": initial}
    for name, update in (("DFP", dfp_inverse_update), ("BFGS", bfgs_inverse_update)):
        matrix, applied = update(initial, step, change)
        if not applied or not np.allclose(matrix @ change, step):
            raise ArithmeticError(f"{name} did not reproduce the observed step.")
        models[name] = matrix

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("quasi_newton_updates", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"The observed step s = {step} changed the gradient by y = {change}.")
        print(f"Which step would change it by z = {probe}?")
        for name, matrix in models.items():
            print(f"{name:7}  H y = {matrix @ change}    H z = {matrix @ probe}")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(11, 5.7))
                try:
                    _draw(figure, models, change, probe)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "quasi_newton_updates.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two inverse Hessian updates.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
