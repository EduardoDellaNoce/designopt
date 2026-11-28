# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Cross-validate an affine model of noisy data and draw the data, fold, and section views.

Problem. The lesson draws 100 Latin hypercube designs in the box with the lower bounds
``[10, 20, 30]`` and the upper bounds ``[20, 30, 40]``. A Latin hypercube divides each variable
range into 100 equal intervals and places one coordinate in each interval. Two affine responses
with uniform noise follow:

- ``f_1 = 100 + 1 x_1 + 2 x_2 + 3 x_3 + 10 (u_1 - 0.5)``;
- ``f_2 = 200 + 4 x_1 + 5 x_2 + 6 x_3 + 20 (u_2 - 0.5)``;

with ``u_1`` and ``u_2`` uniform on ``[0, 1)``. The noise is therefore uniform on ``[-5, 5]``
for ``f_1`` and on ``[-10, 10]`` for ``f_2``. An affine response is a weighted sum of the
design coordinates plus a constant. The true coefficient array :data:`TRUE_COEFFICIENTS` has the
rows intercept, ``x_1``, ``x_2``, ``x_3`` and one column per measure.

Model. :func:`designoptpy.surrogate.cross_validate` fits an affine
:class:`designoptpy.surrogate.LinearSurrogate` in five-fold cross-validation with a random fold
assignment, and then refits it on all rows. Cross-validation holds out one fold at a time: the
model of a fold is fitted without the fold's rows and predicts them. These held-out predictions
compare the model with observations that its fit did not see, so they estimate its performance on
unseen observations.

Expected magnitudes. The share of the response variance that the model can explain is the
R-squared value. For ``f_1`` the signal variance is ``(1 + 4 + 9) * 100 / 12 = 116.7`` and the
noise variance is ``100 / 12 = 8.3``, so R-squared is about 0.93. For ``f_2`` the values are
``641.7`` and ``33.3``, so R-squared is about 0.95. The slope standard error is about 0.1 for
``f_1`` and 0.2 for ``f_2``. The intercept is poorly determined: the designs lie far from the
origin, so a small slope change moves the intercept a lot. The lesson prints the fitted
intercepts but does not compare them with the true values.

Figures (each through the library plotter with its defaults):

- ``data_scatter``: a scatter matrix of every pair of the five data columns ``x_1, x_2, x_3,
  f_1, f_2``, upper triangle only: no pair appears twice, and no column is plotted against
  itself (10 panels). A scatter matrix shows associations, not causes.
- ``cross_validation_predictions``: one panel per measure and fold (10 panels, at most three per
  row, each measure starting a new row). A panel plots the observed values of the fold's
  held-out rows (horizontal) against their held-out predictions (vertical), with the reference
  line ``y = x``. The title holds the fold number and the fold's R-squared and root-mean-square
  error (RMSE).
- ``model_sections``: one panel per measure and design variable. A section varies one design
  variable over its training range while the others stay at their training means, and draws the
  predicted measure. A section does not show interactions away from that point. The linear model
  reports no prediction uncertainty, so no band is drawn.

A call of :func:`run`, and also direct execution, prints the data model, a fold table with the
held-out RMSE and R-squared of each measure, the out-of-fold metrics of all rows, and the
fitted and true coefficients of the all-rows model. It records this console output and the
three figures as PNG files in a new ``RESULTS/surrogate_cross_validation_plots/<timestamp>``
folder below the current folder. Then it shows the figures in windows. ``results_folder=None``,
or the script option ``--no-save``, writes no file. ``show_figures=False``, or the script option
``--no-show``, opens no window.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.sampling import latin_hypercube_sample
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate import CrossValidationResult, LinearSurrogate, cross_validate

if TYPE_CHECKING:
    from matplotlib.figure import Figure

TRUE_COEFFICIENTS: Final[FloatArray] = np.array(
    [[100.0, 200.0], [1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
)
"""True affine coefficients: row 0 the intercepts, rows 1 to 3 the slopes of ``x_1`` to
``x_3``; one column per measure."""

NOISE_WIDTHS: Final[FloatArray] = np.array([10.0, 20.0])
"""Width of the uniform noise interval of each measure: ``[-5, 5]`` and ``[-10, 10]``."""

_NUMBER_FOLDS: Final = 5


@dataclass(frozen=True, slots=True, eq=False)
class CrossValidationPlotsResult(ImmutableArrayRecord):
    """Store the data of the lesson and its cross-validation record.

    Attributes
    ----------
    design_samples : ndarray of shape (number_samples, 3)
        Latin hypercube designs in ``[10, 20] x [20, 30] x [30, 40]``, one per row.
    measures : ndarray of shape (number_samples, 2)
        Noisy affine responses ``f_1`` and ``f_2``, one row per design.
    cross_validation : CrossValidationResult
        Five-fold cross-validation record: held-out predictions, the zero-based fold of each
        row, the out-of-fold and per-fold metrics, and the all-rows model in ``model``.
    """

    design_samples: FloatArray
    measures: FloatArray
    cross_validation: CrossValidationResult


def run(
    *,
    number_samples: int = 100,
    interpolation_points: int = 100,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> CrossValidationPlotsResult:
    """Generate the noisy affine data, cross-validate a linear model, print and draw the results.

    The function draws the designs with
    :func:`designoptpy.core.sampling.latin_hypercube_sample` and then the noise with
    ``generator.random((number_samples, 2))``. It runs five-fold cross-validation of
    :class:`designoptpy.surrogate.LinearSurrogate` with shuffled folds from the same generator.
    It prints the fold table, the out-of-fold metrics, and the coefficient table, and draws the
    three figures of the module description.

    Parameters
    ----------
    number_samples : int, default=100
        Number of designs, an integer of at least 10. Each of the five training folds then
        holds at least 8 rows for the 4 coefficients.
    interpolation_points : int, default=100
        Number of points of each section line, an integer of at least 2. It changes the plot
        resolution, not the fit.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the random generator of the designs, the noise, and the fold assignment,
        converted once by ``numpy.random.default_rng``. An integer seed gives a reproducible
        run, a Generator is used directly and advances, and None draws fresh operating-system
        entropy.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/surrogate_cross_validation_plots/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output, and the figures
        ``data_scatter.png``, ``cross_validation_predictions.png``, and ``model_sections.png``,
        Portable Network Graphics (PNG) files. None writes no file.
    show_figures : bool, default=True
        Show the figures in windows after the run folder closes. Without ``keep_figures``,
        the call waits until the user closes the windows, and then closes the figures.
    keep_figures : bool, default=False
        Leave the figures open in pyplot after the call returns, for further interaction.
        With ``show_figures``, the windows open and the call returns without waiting.
        Without ``show_figures``, nothing is displayed until the caller calls
        ``matplotlib.pyplot.show()``.

    Returns
    -------
    CrossValidationPlotsResult
        The designs, the measures, and the cross-validation record with the all-rows model.

    Raises
    ------
    TypeError
        If a count is not an integer, if ``show_figures`` or ``keep_figures`` is not a Boolean,
        or if ``rng`` is not a Generator, an integer seed, or None. A Boolean is not an integer.
    ValueError
        If a count lies below its minimum, or if ``rng`` is a negative integer seed. The checks
        run before the run folder is created, so an invalid input writes no file.
    RuntimeError
        If the cross-validation record holds no all-rows linear model. This cannot occur with
        the default all-rows refit of :func:`designoptpy.surrogate.cross_validate`.

    Notes
    -----
    Every fitted slope lies within about 1 of its true value: the slope standard errors are
    about 0.1 (``f_1``) and 0.2 (``f_2``). The fold assignment, the designs, and the noise
    depend on the generator, so the printed values change with ``rng``.
    With ``results_folder=None`` and both figure options false, no figure is drawn.
    A figure that fails to draw or save is closed before the error propagates.
    """
    number_samples = validate_integer(number_samples, "number_samples", minimum=10)
    interpolation_points = validate_integer(interpolation_points, "interpolation_points", minimum=2)
    if not isinstance(show_figures, bool):
        raise TypeError("show_figures must be a Boolean")
    if not isinstance(keep_figures, bool):
        raise TypeError("keep_figures must be a Boolean")
    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("surrogate_cross_validation_plots", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        design_box = Box(np.array([10.0, 20.0, 30.0]), np.array([20.0, 30.0, 40.0]))
        designs = latin_hypercube_sample(design_box, number_samples, rng=generator)
        noise = NOISE_WIDTHS * (generator.random((number_samples, 2)) - 0.5)
        measures = designs @ TRUE_COEFFICIENTS[1:] + TRUE_COEFFICIENTS[0] + noise
        print(
            f"Data: {number_samples} Latin hypercube designs in [10, 20] x [20, 30] x [30, 40]; "
            "f1 = 100 + 1 x1 + 2 x2 + 3 x3 + noise on [-5, 5], "
            "f2 = 200 + 4 x1 + 5 x2 + 6 x3 + noise on [-10, 10].",
            flush=True,
        )

        # Five shuffled folds; every row is predicted once by the model of the fold that held
        # it out. Then the model is refitted on all rows.
        cross_validation = cross_validate(
            LinearSurrogate,
            designs,
            measures,
            data_validation_partition=_NUMBER_FOLDS,
            rng=generator,
        )
        fold_rows = np.bincount(cross_validation.fold_index, minlength=_NUMBER_FOLDS)
        print("Held-out metrics of each fold:", flush=True)
        print(
            f"  {'fold':>4}  {'rows':>4}  {'RMSE f1':>8}  {'R^2 f1':>7}  {'RMSE f2':>8}  "
            f"{'R^2 f2':>7}",
            flush=True,
        )
        for fold, metrics in enumerate(cross_validation.fold_metrics):
            print(
                f"  {fold + 1:>4}  {fold_rows[fold]:>4}  {metrics.rmse[0]:>8.3f}  "
                f"{metrics.r_squared[0]:>7.3f}  {metrics.rmse[1]:>8.3f}  "
                f"{metrics.r_squared[1]:>7.3f}",
                flush=True,
            )
        overall = cross_validation.metrics
        print(
            f"Out-of-fold metrics of all {number_samples} rows: "
            f"f1 RMSE {overall.rmse[0]:.3f}, R^2 {overall.r_squared[0]:.3f}; "
            f"f2 RMSE {overall.rmse[1]:.3f}, R^2 {overall.r_squared[1]:.3f}",
            flush=True,
        )

        model = cross_validation.model
        if not isinstance(model, LinearSurrogate) or model.coefficients is None:
            raise RuntimeError("cross_validate must return the fitted all-rows linear model")
        coefficients = model.coefficients
        print("Coefficients of the all-rows model:", flush=True)
        print(
            f"  {'term':<10}{'f1 fitted':>11}{'f1 true':>9}{'f2 fitted':>11}{'f2 true':>9}",
            flush=True,
        )
        for term, fitted, true in zip(
            ("intercept", "x1", "x2", "x3"), coefficients, TRUE_COEFFICIENTS, strict=True
        ):
            print(
                f"  {term:<10}{fitted[0]:>11.3f}{true[0]:>9.0f}{fitted[1]:>11.3f}{true[1]:>9.0f}",
                flush=True,
            )
        slope_error = float(np.max(np.abs(coefficients[1:] - TRUE_COEFFICIENTS[1:])))
        print(
            f"Largest slope error {slope_error:.3f}. The intercept is poorly determined, because "
            "the designs lie far from the origin: a small slope change moves it a lot.",
            flush=True,
        )

        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.surrogate.plotting import (
                plot_cross_validation_predictions,
                plot_data_scatter_full,
                plot_surrogate_sections,
            )

            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            # The library views create their own pyplot figures with the library style.
            with plt.ioff():
                try:
                    # Every pair of the five data columns, upper triangle only.
                    figures.append(plot_data_scatter_full(designs, measures))
                    # One panel per measure and fold with the fold's R-squared and RMSE.
                    figures.append(
                        plot_cross_validation_predictions(cross_validation, panels="per-fold")
                    )
                    # One panel per measure and design variable through the training means.
                    figures.append(
                        plot_surrogate_sections(model, interpolation_points=interpolation_points)
                    )
                    if archive is not None:
                        assert archive.path is not None
                        for stem, figure in zip(
                            ("data_scatter", "cross_validation_predictions", "model_sections"),
                            figures,
                            strict=True,
                        ):
                            save_figure(figure, archive.path / f"{stem}.png")
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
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
    return CrossValidationPlotsResult(designs, measures, cross_validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Cross-validate an affine model of noisy data, record the run below RESULTS in the "
            "current folder, and show the data, fold, and section views."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure windows")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display its INFO records.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
