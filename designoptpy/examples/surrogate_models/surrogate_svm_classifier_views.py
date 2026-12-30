# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit support vector machine classifiers to a circle and a sphere and draw their boundaries.

Problem. The lesson draws ``number_samples`` designs uniformly in ``[-1, 1]^2`` and labels a
design True when ``x_1^2 + x_2^2 <= 0.5``: inside a circle of radius ``sqrt(0.5)``, about 0.707.
It then draws ``number_samples`` designs uniformly in ``[-1, 1]^3`` from the same generator and
labels a design True when ``x_1^2 + x_2^2 + x_3^2 <= 0.6``: inside a sphere of radius
``sqrt(0.6)``, about 0.775. For each case it fits a two-class support vector machine (SVM) with
:func:`designoptpy.surrogate.train_svm_classifier` and reports its training accuracy, the
fraction of training designs whose predicted label equals the true label.

Model. The classifier uses a radial basis function (RBF) kernel, also called a Gaussian kernel,
``exp(-gamma ||u - v||^2)``, on standardized designs. The lesson fixes the box constraint
``C = 1`` and the kernel scale 1, that is ``gamma = 1 / 1^2 = 1`` in standardized units, and runs
no hyperparameter search. The trainer weights the two classes equally. It also standardizes each
design column with the class-weighted mean and standard deviation.

Theory. An SVM computes a signed score for each design. The sign of the score selects the class,
so the zero-score level set is the decision boundary. The RBF kernel lets the boundary curve
around a region such as a circle or a sphere. Support vectors are the training designs with
nonzero weight in the score; only they determine the boundary. The plotters sample the score on a
grid over the training range and extract its zero level: a contour in 2-D (201 points per axis),
an isosurface in 3-D (41 points per axis). The grid resolution limits how closely the drawn
boundary follows the fitted score. Training accuracy measures the fit to the training designs
only. It does not validate predictions for new designs. A finite random sample can contain only
one class, and a two-class fit then cannot run. The lesson checks for this case before it starts
and raises an error. With 150 samples about 36 percent of the 2-D designs and 30 percent of the
3-D designs are positive, so a one-class sample is rare: the seeds 0 to 999 all gave both
classes in both cases at 20 samples, the smallest allowed count.

A call of :func:`run`, and also direct execution, prints for each case the sample count, the
number of positive designs (inside the circle or sphere), the number of support vectors, and the
training accuracy. It records this console output and two figures in a new
``RESULTS/surrogate_svm_classifier_views/<timestamp>`` folder below the current folder:

- ``svm_classifier_2d.png``: the 2-D training designs (accepted designs inside the circle as
  green circles, rejected designs as red crosses), the support vectors as dark grey rings, and
  the decision boundary with the two predicted sides shaded, with equal axis scales;
- ``svm_classifier_3d.png``: the same for the 3-D case, with the decision isosurface, in the
  library view (elevation 24 degrees, azimuth -55 degrees). Markers behind the surface recede.
  Where the accepted region reaches the training range, a grey cap closes it.

Each figure reads from the top: the title, a legend in two columns that names the marks and
counts the designs of each group, and the axes.

Then it shows the figures in windows. ``results_folder=None``, or the script option
``--no-save``, writes no file. ``show_figures=False``, or the script option ``--no-show``, opens
no window.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate import SklearnSvmClassifier, train_svm_classifier

if TYPE_CHECKING:
    from matplotlib.figure import Figure

CIRCLE_SQUARED_RADIUS: Final = 0.5
"""Squared radius of the circle that holds the positive 2-D designs."""

SPHERE_SQUARED_RADIUS: Final = 0.6
"""Squared radius of the sphere that holds the positive 3-D designs."""


@dataclass(frozen=True, slots=True, eq=False)
class SvmClassifierViewsResult(ImmutableArrayRecord):
    """Store both fitted classifiers, their training data, and their training accuracies.

    Attributes
    ----------
    model_2d, model_3d : SklearnSvmClassifier
        The fitted classifiers of the circle and the sphere case. ``support_vectors_`` holds
        the support vectors in design coordinates. Kept as the fitted objects, not copied.
    designs_2d : ndarray of shape (number_samples, 2)
        Training designs of the circle case, uniform in ``[-1, 1]^2``.
    labels_2d : ndarray of bool, shape (number_samples,)
        True inside the circle ``x_1^2 + x_2^2 <= 0.5``.
    designs_3d : ndarray of shape (number_samples, 3)
        Training designs of the sphere case, uniform in ``[-1, 1]^3``.
    labels_3d : ndarray of bool, shape (number_samples,)
        True inside the sphere ``x_1^2 + x_2^2 + x_3^2 <= 0.6``.
    accuracy_2d, accuracy_3d : float
        Training accuracy of each classifier, in ``[0, 1]``: the fraction of training designs
        whose predicted label equals the true label.
    """

    model_2d: SklearnSvmClassifier = field(metadata={"immutable": "opaque"})
    model_3d: SklearnSvmClassifier = field(metadata={"immutable": "opaque"})
    designs_2d: FloatArray
    labels_2d: BoolArray
    designs_3d: FloatArray
    labels_3d: BoolArray
    accuracy_2d: float
    accuracy_3d: float


def run(
    *,
    number_samples: int = 150,
    rng: np.random.Generator | int | None = 7,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SvmClassifierViewsResult:
    """Fit the circle and the sphere classifiers, print their accuracies, and draw both views.

    One generator draws the 2-D designs first, with ``generator.uniform(-1, 1, size=(n, 2))``,
    and then the 3-D designs, with ``generator.uniform(-1, 1, size=(n, 3))``. With
    ``results_folder=None`` and both figure options false, the function draws no figure. A
    figure that fails to draw or save is closed before the error propagates.

    Parameters
    ----------
    number_samples : int, default=150
        Number of training designs of each case, an integer of at least 20.
    rng : numpy.random.Generator, int, or None, default=7
        Source of the random generator of both design samples, converted once by
        ``numpy.random.default_rng``. An integer seed gives a reproducible run, a Generator is
        used directly and advances, and None draws fresh operating-system entropy.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/surrogate_svm_classifier_views/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output, and the figures
        ``svm_classifier_2d.png`` and ``svm_classifier_3d.png``, Portable Network Graphics
        (PNG) files. None writes no file.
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
    SvmClassifierViewsResult
        Both classifiers, their training designs and labels, and their training accuracies.

    Raises
    ------
    TypeError
        If ``number_samples`` is not an integer, if ``show_figures`` or ``keep_figures`` is not
        a Boolean, or if ``rng`` is not a Generator, an integer seed, or None. A Boolean is not
        an integer.
    ValueError
        If ``number_samples`` is less than 20, if ``rng`` is a negative integer seed, or if a
        sample holds only one class. The checks, and the two sample draws, run before the run
        folder is created, so an invalid input writes no file.
    """
    number_samples = validate_integer(number_samples, "number_samples", minimum=20)
    if not isinstance(show_figures, bool):
        raise TypeError("show_figures must be a Boolean")
    if not isinstance(keep_figures, bool):
        raise TypeError("keep_figures must be a Boolean")
    generator = np.random.default_rng(rng)
    designs_2d = generator.uniform(-1.0, 1.0, size=(number_samples, 2))
    labels_2d = np.sum(designs_2d**2, axis=1) <= CIRCLE_SQUARED_RADIUS
    designs_3d = generator.uniform(-1.0, 1.0, size=(number_samples, 3))
    labels_3d = np.sum(designs_3d**2, axis=1) <= SPHERE_SQUARED_RADIUS
    # Without both classes the trainer fits a one-class model, which is a different lesson.
    for case, labels in (("2-D", labels_2d), ("3-D", labels_3d)):
        if labels.all() or not labels.any():
            raise ValueError(
                f"the {case} sample holds only one class; increase number_samples or change rng"
            )

    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("surrogate_svm_classifier_views", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        # Kernel scale 1 means gamma = 1 / 1**2 = 1 in standardized units. Fixed values need
        # hyperparameter_trials=None, which turns the random search off.
        options = {"C": 1.0, "gamma": 1.0}
        model_2d = train_svm_classifier(
            designs_2d, labels_2d, two_class_options=options, hyperparameter_trials=None
        )
        model_3d = train_svm_classifier(
            designs_3d, labels_3d, two_class_options=options, hyperparameter_trials=None
        )
        accuracy_2d = float(np.mean(model_2d.predict(designs_2d).labels == labels_2d))
        accuracy_3d = float(np.mean(model_3d.predict(designs_3d).labels == labels_3d))
        for case, model, labels, accuracy in (
            ("2-D circle", model_2d, labels_2d, accuracy_2d),
            ("3-D sphere", model_3d, labels_3d, accuracy_3d),
        ):
            print(
                f"{case}: {labels.size} designs, {int(np.count_nonzero(labels))} inside, "
                f"{model.support_vectors_.shape[0]} support vectors, "
                f"training accuracy {accuracy:.3f}",
                flush=True,
            )
        print(
            "Training accuracy measures the fit to the training designs only; it does not "
            "validate predictions for new designs.",
            flush=True,
        )

        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            from matplotlib.ticker import MultipleLocator

            from designoptpy.core.plotting.figures import ExactDecimalFormatter, save_figure
            from designoptpy.core.plotting.style import figure_style
            from designoptpy.surrogate.classifier_plotting import (
                plot_classifier_decision_boundary_2d,
                plot_classifier_decision_boundary_3d,
                plot_classifier_training_data_2d,
                plot_classifier_training_data_3d,
            )

            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            # figure_style() gives the figures the font, sizes, and layout of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    # pyplot registers the figures, so plt.show() can display them in windows.
                    # A square figure with the legend in two columns above the square axes:
                    # lines and regions on the left, design marks on the right.
                    figure_2d = plt.figure(figsize=(6.4, 6.4))
                    figures.append(figure_2d)
                    axes_2d = figure_2d.subplots()
                    # Training designs and support vectors first, then the zero-score contour
                    # on a 201-by-201 grid over the training range. The shaded sides show the
                    # predicted class of each design: green accepted, hatched red rejected.
                    plot_classifier_training_data_2d(axes_2d, model_2d, designs_2d, labels_2d)
                    plot_classifier_decision_boundary_2d(
                        axes_2d, model_2d, designs_2d, show_predicted_sides=True
                    )
                    axes_2d.set_aspect("equal")
                    for coordinate_axis in (axes_2d.xaxis, axes_2d.yaxis):
                        coordinate_axis.set_major_locator(MultipleLocator(0.5))
                        # One decimal count per axis ("-1.0, -0.5, 0.0"), as mathematical text
                        # (the text font has no minus sign).
                        coordinate_axis.set_major_formatter(
                            ExactDecimalFormatter(useOffset=False, useMathText=True)
                        )
                    axes_2d.set_xlabel("$x_{1}$")
                    axes_2d.set_ylabel("$x_{2}$")
                    # The training marks come first in the axes, then the boundary and the
                    # region keys. A legend fills its columns from the top, so the regions
                    # take the left column and the marks the right one. The figure title is
                    # the legend title, so the title, the legend, and the axes stack in this
                    # order (a figure title would share the top edge with the legend).
                    handles, _ = axes_2d.get_legend_handles_labels()
                    figure_2d.legend(
                        handles=[*handles[3:], *handles[:3]],
                        loc="outside upper center",
                        ncols=2,
                        frameon=False,
                        columnspacing=0.6,
                        handlelength=1.6,
                        title="SVM classifier in 2-D",
                        title_fontproperties={"size": 12.0},
                    )
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure_2d, archive.path / "svm_classifier_2d.png")

                    figure_3d = plt.figure(figsize=(6.4, 6.4))
                    figures.append(figure_3d)
                    axes_3d = figure_3d.add_subplot(projection="3d")
                    # At most five ticks per axis keep the tick labels of the square view apart.
                    axes_3d.locator_params(nbins=4)
                    # The isosurface on a 41-per-axis grid first; the plotter sets the library
                    # view. The training markers then recede where the surface hides them.
                    plot_classifier_decision_boundary_3d(axes_3d, model_3d, designs_3d)
                    plot_classifier_training_data_3d(axes_3d, model_3d, designs_3d, labels_3d)
                    # The labels of the two floor axes sit further out than the default, so
                    # they stay clear of the tick labels at the shared bottom corner.
                    axes_3d.set_xlabel("$x_{1}$", labelpad=10.0)
                    axes_3d.set_ylabel("$x_{2}$", labelpad=10.0)
                    axes_3d.set_zlabel("$x_{3}$")
                    # A slightly larger box fills the square cell below the legend; the moved
                    # floor labels stay inside the figure.
                    axes_3d.set_box_aspect(None, zoom=1.05)
                    # The legend of the 2-D view: the surface and its cap at the training
                    # range on the left, the design marks and then the depth key ("behind the
                    # decision boundary", when a marker is hidden) on the right. Empty entries
                    # fill the left column. The figure title is the legend title, as in 2-D.
                    handles, labels = axes_3d.get_legend_handles_labels()
                    surfaces = ("decision boundary", "accepted region cut")
                    left = [
                        h for h, t in zip(handles, labels, strict=True) if t.startswith(surfaces)
                    ]
                    right = [
                        h
                        for h, t in zip(handles, labels, strict=True)
                        if not t.startswith(surfaces)
                    ]
                    left += [Line2D([], [], linestyle="none", label=" ")] * (len(right) - len(left))
                    figure_3d.legend(
                        handles=[*left, *right],
                        loc="outside upper center",
                        ncols=2,
                        frameon=False,
                        columnspacing=0.6,
                        handlelength=1.6,
                        title="SVM classifier in 3-D",
                        title_fontproperties={"size": 12.0},
                    )
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure_3d, archive.path / "svm_classifier_3d.png")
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
    return SvmClassifierViewsResult(
        model_2d,
        model_3d,
        designs_2d,
        labels_2d,
        designs_3d,
        labels_3d,
        accuracy_2d,
        accuracy_3d,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Fit SVM classifiers to a circle and a sphere, record the run below RESULTS in "
            "the current folder, and show the two classifier views."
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
