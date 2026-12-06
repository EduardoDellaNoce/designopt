# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare polynomial and Gaussian-process regression on one response.

Both surrogates learn the same observations of the oscillatory quadratic
``x**2 + 0.1 * sin(8 * x)`` at evenly spaced designs in ``[-1, 1]``. The validation designs are
the midpoints between adjacent training designs, so the validation uses points absent from
training. A polynomial model fits coefficients of the variables raised to integer powers. A
Gaussian process predicts from the covariance between observed and queried designs. Its length
scale sets how far apart two designs can be and still have correlated responses.

The default Gaussian-process fit has two stages. First, it compares five kernel families and four
trend (mean-basis) families by 5-fold cross-validation and keeps the pair with the smallest
held-out error. Second, it fits the continuous settings of that pair by maximizing the marginal
likelihood of the data. The marginal likelihood can have several local optima; the
``optimizer_starts`` option adds starting points at extra cost. This lesson fixes one pair
instead: the squared-exponential kernel and the constant trend (``kernel_candidates=None`` and
``basis_candidates=None``). Only the second stage runs, so the lesson makes one fit instead of
101. The reason is the small sample. Four folds withhold two of the nine designs each and
the fifth withholds one, which leaves gaps of 0.5 in an oscillation with a period of about
0.79. The held-out error then favors the quadratic trend, and the final fit treats the
oscillation as noise: its validation root-mean-square error (RMSE) is about 0.073, close to
the polynomial. The fixed pair follows the oscillation, with an RMSE of about 0.009. To see the
default selection, pass ``gaussian_model=GaussianProcessSurrogate()``; ``selected_kernel`` and
``selected_basis`` report the chosen families.

A call of :func:`run`, and also direct execution, prints the validation RMSE of both models,
the reference RMSE of a constant prediction, and the fitted Gaussian-process settings. The RMSE
is ``sqrt(mean((prediction - truth) ** 2))``, in the units of the response. The constant
prediction of the training mean ignores the design. Its RMSE, about 0.31 here, is the reference
that a useful surrogate must clearly beat. The run then draws one figure with two panels. The
upper panel shows the Gaussian-process prediction with its band of two standard deviations and
the training points (the library view ``plot_surrogate_sections``), the polynomial prediction,
and the true response. The lower panel shows each prediction minus the true response, so the
small Gaussian-process errors are visible, with the band of two predicted standard deviations
around zero. The run records the console output and the figure in a new
``RESULTS/surrogate_regression/<timestamp>`` folder below the current folder. The script option
``--no-save`` writes no file, and ``--no-show`` opens no figure window.

Read tutorials 01 and 02 first. Tutorial 03 continues with surrogate models: it trains a
surrogate of a three-variable distance by two-stage active learning and checks its labels.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.surrogate import GaussianProcessSurrogate, PolynomialSurrogate

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def true_response(designs: FloatArray) -> FloatArray:
    """Return the known response that the surrogates learn.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, 1)
        One design coordinate per row, normally in ``[-1, 1]``.

    Returns
    -------
    ndarray of shape (n_samples, 1)
        ``x**2 + 0.1 * sin(8 * x)``: a quadratic trend with a small oscillation.
    """
    return designs**2 + 0.1 * np.sin(8.0 * designs)


def run(
    *,
    number_training_samples: int = 9,
    polynomial_degree: int = 4,
    gaussian_model: GaussianProcessSurrogate | None = None,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[str, float]:
    """Fit both surrogates to :func:`true_response`, print and return their validation errors.

    The function draws the figure that the module docstring describes. With
    ``results_folder=None`` and both figure options false, it draws no figure. A figure that
    fails to draw or save is closed before the error propagates.

    Parameters
    ----------
    number_training_samples : int, default=9
        At least two evenly spaced training designs in ``[-1, 1]``.
        The validation grid has one midpoint between each adjacent training pair.
    polynomial_degree : int, default=4
        Nonnegative maximum total degree of the fitted polynomial.
    gaussian_model : GaussianProcessSurrogate or None, default=None
        Gaussian-process settings to fit. The supplied object is fitted in place. None
        fixes the squared-exponential kernel and the constant trend.
        ``GaussianProcessSurrogate()`` selects the full family search.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/surrogate_regression/<timestamp>``. A relative path starts
        at the current folder. The run folder holds ``Console Output.txt``, a copy of the
        console output, and the figure as ``figure.png``, a Portable Network Graphics (PNG)
        file. None writes no file.
    show_figures : bool, default=True
        Show the figure in a window after the run folder closes. Without ``keep_figures``,
        the call waits until the user closes the window, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns, for further interaction.
        With ``show_figures``, the window opens and the call returns without waiting.
        Without ``show_figures``, nothing is displayed until the caller calls
        ``matplotlib.pyplot.show()``.

    Returns
    -------
    dict[str, float]
        Root-mean-square validation error (RMSE) under the keys ``"polynomial"`` and
        ``"gaussian_process"``. Lower values indicate better predictions on this validation
        grid, which gives the same result on every run. ``"constant_prediction"`` holds the
        reference RMSE of predicting the training mean everywhere.
        ``"gaussian_process_length_scale"`` holds the fitted length scale in standardized
        input units. ``"gaussian_process_noise"`` holds the fitted observation-noise
        standard deviation in response units.

    Raises
    ------
    ValueError
        If number_training_samples is not an integer of at least two. The check runs before
        the run folder is created, so an invalid count writes no file.
    """
    if (
        isinstance(number_training_samples, bool)
        or not isinstance(number_training_samples, int)
        or number_training_samples < 2
    ):
        raise ValueError("number_training_samples must be an integer of at least two")
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("surrogate_regression", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        training = np.linspace(-1.0, 1.0, number_training_samples)[:, None]
        measures = true_response(training)
        validation = (training[:-1] + training[1:]) / 2.0
        truth = true_response(validation)
        polynomial = PolynomialSurrogate(polynomial_degree).fit(training, measures)
        # One fixed family: the default "squared_exponential" kernel and "constant" trend.
        if gaussian_model is None:
            gaussian_model = GaussianProcessSurrogate(kernel_candidates=None, basis_candidates=None)
        gaussian = gaussian_model.fit(training, measures)
        polynomial_prediction = polynomial.predict(validation).mean
        gaussian_prediction = gaussian.predict(validation).mean
        # Each output has its own fitted settings; this lesson has one output.
        length_scale = gaussian.fitted_length_scale
        noise = gaussian.fitted_noise_standard_deviation
        if length_scale is None or noise is None:
            raise RuntimeError("the fitted Gaussian process must report its covariance settings")
        errors = {
            "polynomial": float(np.sqrt(np.mean((polynomial_prediction - truth) ** 2))),
            "gaussian_process": float(np.sqrt(np.mean((gaussian_prediction - truth) ** 2))),
            "constant_prediction": float(np.sqrt(np.mean((np.mean(measures) - truth) ** 2))),
            "gaussian_process_length_scale": float(length_scale[0, 0]),
            "gaussian_process_noise": float(noise[0]),
        }
        print(f"polynomial RMSE:       {errors['polynomial']:.4f}")
        print(f"Gaussian-process RMSE: {errors['gaussian_process']:.4f}")
        print(f"constant-prediction RMSE (reference): {errors['constant_prediction']:.4f}")
        print(
            f"Gaussian-process length scale {errors['gaussian_process_length_scale']:.3g} "
            f"(standardized input units), noise standard deviation "
            f"{errors['gaussian_process_noise']:.3g} (response units)"
        )

        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt
            from matplotlib.colors import to_rgba
            from matplotlib.layout_engine import ConstrainedLayoutEngine
            from matplotlib.ticker import StrMethodFormatter

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import (
                NEUTRAL_COLOR,
                figure_size,
                figure_style,
                item_color,
            )
            from designoptpy.surrogate.plotting import plot_surrogate_sections

            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff():
                # The library view draws on a pyplot figure, so plt.show() can display it.
                figure = plot_surrogate_sections(gaussian)
                try:
                    # The library view draws one prediction line, its uncertainty band and the
                    # training points (in this order), and a legend above the axes.
                    axes = figure.axes[0]
                    (gaussian_line,) = axes.get_lines()
                    band, training_points = axes.collections
                    gaussian_line.set_label("Gaussian-process prediction")
                    # The legend defines the band, above the subtitles that use the word.
                    band.set_label("$\\pm 2$ standard deviations (band)")
                    # A thinner prediction line and a darker band keep the band visible where
                    # the prediction and the true response lie on top of it.
                    gaussian_line.set_linewidth(1.2)
                    band.set_facecolor((*to_rgba(gaussian_line.get_color())[:3], 0.35))
                    grid = np.linspace(-1.0, 1.0, 200)[:, None]
                    # An artist keeps the font and sizes active when it is created, so the added
                    # lines and the new legend use the library style (figure_style). Grey marks
                    # a reference; the item colors tell models apart without a good/bad meaning.
                    with plt.rc_context(figure_style()):
                        # The true response lies on top, so it stays visible where the
                        # Gaussian-process prediction follows it closely.
                        (true_line,) = axes.plot(
                            grid[:, 0],
                            true_response(grid)[:, 0],
                            color=NEUTRAL_COLOR,
                            # Short dashes with equal gaps let the prediction show through.
                            linestyle=(0, (3.0, 3.0)),
                            linewidth=1.2,
                            zorder=4,
                            label="true response",
                        )
                        (polynomial_line,) = axes.plot(
                            grid[:, 0],
                            polynomial.predict(grid).mean[:, 0],
                            color=item_color(3),
                            linestyle="-.",
                            label="polynomial prediction",
                        )
                        # A second panel shows each prediction minus the true response. The
                        # Gaussian-process errors are too small to see as a gap between two
                        # curves, but they are visible next to the polynomial errors here.
                        # The upper panel, the main view, is twice as high as the error panel.
                        layout = figure.add_gridspec(2, 1, height_ratios=[2.0, 1.0])
                        axes.set_subplotspec(layout[0])
                        error_axes = figure.add_subplot(layout[1], sharex=axes)
                        truth_on_grid = true_response(grid)[:, 0]
                        error_axes.axhline(0.0, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0)
                        # The band of two predicted standard deviations around zero shows
                        # whether each Gaussian-process error lies within its own uncertainty.
                        grid_prediction = gaussian.predict(grid)
                        # The lower band lies about zero, not about the prediction: a dotted
                        # edge sets it apart, and the subtitle of the error panel says so.
                        # The upper band is too narrow to see here; the subtitle of the upper
                        # panel gives its largest half-width.
                        error_band = None
                        if grid_prediction.standard_deviation is not None:
                            half_width = 2.0 * grid_prediction.standard_deviation[:, 0]
                            error_band = error_axes.fill_between(
                                grid[:, 0],
                                -half_width,
                                half_width,
                                facecolor=band.get_facecolor(),
                                # An explicit edge color: the upper band loses its edge when
                                # it is too narrow to show, but this dotted edge must stay.
                                edgecolor=(*to_rgba(gaussian_line.get_color())[:3], 0.6),
                                linewidth=0.8,
                                linestyle=":",
                            )
                        error_axes.plot(
                            grid[:, 0],
                            grid_prediction.mean[:, 0] - truth_on_grid,
                            color=gaussian_line.get_color(),
                        )
                        error_axes.plot(
                            grid[:, 0],
                            polynomial.predict(grid).mean[:, 0] - truth_on_grid,
                            color=item_color(3),
                            linestyle="-.",
                        )
                        error_axes.set_ylabel("error")
                        # The tick labels of the library panel have no trailing zeros; the
                        # added panel uses the same format, as mathematical text. A format
                        # string, unlike a lambda, keeps the figure picklable.
                        error_axes.yaxis.set_major_formatter(StrMethodFormatter("${x:g}$"))
                        error_axes.set_title(
                            "error = prediction $-$ true response"
                            + ("" if error_band is None else "; band centered on 0"),
                            fontsize=10.0,
                            color=NEUTRAL_COLOR,
                        )
                        error_axes.set_xlabel(axes.get_xlabel())
                        axes.set_xlabel("")
                        axes.tick_params(labelbottom=False)
                        figure.set_size_inches(figure_size("golden_landscape"))
                        figure.align_ylabels()
                        # Replace the library legend with one that also names the added lines.
                        for legend in list(figure.legends):
                            legend.remove()
                        # Smaller vertical layout pads keep the legend close to the panels.
                        engine = figure.get_layout_engine()
                        if isinstance(engine, ConstrainedLayoutEngine):
                            engine.set(h_pad=0.04)
                        # Reading order, column by column: the data and the truth, the
                        # Gaussian process with its band, then the polynomial.
                        figure.legend(
                            handles=[
                                training_points,
                                true_line,
                                gaussian_line,
                                *([] if error_band is None else [band]),
                                polynomial_line,
                            ],
                            loc="outside upper center",
                            ncols=3,
                            frameon=False,
                            borderpad=0.1,
                            columnspacing=1.0,
                        )
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "figure.png")
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    plt.close(figure)
                    raise
            figures.append(figure)
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare polynomial and Gaussian-process regression, record the run below RESULTS "
            "in the current folder, and show its figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
