# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 03: learn a surrogate of a hollow sphere in two active-learning stages.

The problem. Three design variables lie in ``[-6, 6]``. The system function is the distance
``d = |x|`` of a design from the origin, the system function idea of tutorial 01. A design
is good when ``2 <= d <= 5`` (both limits included), so the good designs fill a hollow
sphere. A surrogate, an approximate model learned from evaluated designs, predicts the
distance. The lesson asks how well the surrogate labels designs as good or bad.

The two stages:

1. Active learning from 10 random initial designs (the top-down point-prediction workflow).
2. A boundary-band refit: a new model of the same class is fitted only to the first-stage
   designs near a limit (``designoptpy.surrogate.select_boundary_band``). Active learning
   then resumes from the refitted model.

Independent random validation designs then check the first-stage model and the final model
on the same designs.

A call of :func:`run`, and also direct execution, prints one line per stage, the refit
selection, and the validation error rates of both models. It records the console output in a
new ``RESULTS/tutorial_03_surrogate_model/<timestamp>`` folder below the current folder,
saves the figures ``training_data.png`` (the final training designs and the two limit
spheres) and ``incorrect_predictions.png`` (the wrong labels of both models in a 3-D view
and in the slice ``|x3| <= 0.5``), writes ``Results.json`` (the settings, the stage counts,
the refit selection, and the validation rates and error counts in one strict JSON file), and
then shows the figures. ``results_folder=None``, or the script option ``--no-save``, writes no
file.

Theory, in six parts:

1. Active learning. A learner evaluates a few designs, fits a model, and asks the model where
   to evaluate next. The rule that ranks the candidate designs is the acquisition. This
   lesson samples near the predicted boundaries (boundary sampling), where a label changes,
   because only there can a small model error flip a label. Sampling far from the evaluated
   designs is exploration; this lesson uses none.
2. A small exact example. The observations ``(0, 0)``, ``(1, 1)``, and ``(2, 4)`` determine
   the quadratic ``yhat = x**2``. On ``0 <= x <= 2`` the requirement ``y <= 2`` then has the
   predicted boundary ``x = sqrt(2)``, and at ``x = 1.5`` the prediction 2.25 violates the
   requirement. The distance ``|x|`` is not a polynomial, so no quadratic follows it
   everywhere. The quadratic ``q* = 10/7 + |x|**2 / 7`` still equals the distance on both
   spheres (``q*(2) = 2`` and ``q*(5) = 5``), and it increases with ``|x|``, so it labels
   every design correctly.
3. The boundary refit. Least squares gives every design the same weight, also the far initial
   designs. ``q*`` has large residuals far from the spheres (``q*(8) = 74/7``, about 10.57,
   at ``|x| = 8``), so a fit to all designs prefers another quadratic whose outer predicted
   boundary lies too far out. The refit keeps only the designs whose absolute deficit
   ``min(|d - 2|, |d - 5|) / 3`` is at most a band: a weighted least-squares fit with weight
   one inside the band and zero outside, a *local fit*. Near the spheres ``q*`` has small
   residuals, so the refit moves toward it. A quadratic in three variables has 10
   coefficients, so the refit keeps at least 20 designs; when the band holds fewer, it takes
   the 20 designs nearest to a limit. The second stage then samples near the corrected
   boundaries, which keeps the fit local. Limits: a wide band admits far designs again, and a
   transform of the measure (for example the squared distance against the limits 4 and 25)
   would need knowledge of the system function, which the refit does not need. The one-call
   alternative is a training weight function that weights the rows near a limit at every
   fit (``train_top_down_mapping(training_weight_function=...)``); this lesson keeps two
   explicit stages, because they show each part of the mechanism.
4. Model choice. The quadratic polynomial has a fixed shape and one least-squares solve per
   fit, so it is fast. The feedforward neural network has a flexible shape and an iterative
   fit; ``neural_network_surrogate`` also searches its settings (hyperparameters) at every
   fit, 50 random settings each scored by 5-fold cross-validation, so it is much slower.
5. Other models. A Gaussian process also predicts a standard deviation. That is a
   model-based uncertainty, not an error bound.
6. Validation. A holdout set is a set of designs that training did not use. A false positive
   is a design predicted good but truly bad; a false negative is predicted bad but truly
   good. The false-positive rate divides by the truly bad designs and the false-negative rate
   by the truly good ones, so each is a conditional rate; a rate of an empty class is
   unavailable (NaN), not zero. Both models are checked on the same designs, so their
   difference is not sampling luck. The 3-D view hides depth. The slice view shows the
   distance of each error from its circle; at ``|x3| = 0.5`` a sphere of radius ``r`` crosses
   the slice at the in-plane radius ``sqrt(r**2 - 0.25)``, up to 0.064 smaller than ``r``, so
   an error can lie slightly inside its circle.

Limits: a completed training run does not certify accuracy. A larger validation set makes the
error estimate more precise; it does not make the model better. The same seed repeats every
result.

Measured with the default call (seed 4) on one development computer: stage 1 evaluated 36
designs, and 19 of them lie in the band 0.1, so the refit uses the 20 designs nearest to a
limit (largest absolute deficit 0.115). Stage 2 added 26 designs, so the final model fits
46 designs. The validation error rate fell from 0.0796 (first stage) to 0.0053 (final
model). Without figures, the run took between 3 s and 14 s on one development computer,
depending on its load.

Interactive path (from a Python session started in ``designoptpy``)::

    from examples.tutorials.tutorial_03_surrogate_model import run
    import numpy as np

    result = run()
    result.first_stage_validation.error_rate, result.validation.error_rate
    result.model.predict(np.array([[3.0, 0.0, 0.0]])).mean
    result.validation.designs[result.validation.false_positive]
    result.training[0].measures[~result.boundary_refit.is_selected]  # left-out distances
    run(iterations=10, validation_sample_count=10_000)
    run(surrogate_model="feedforward-network", iterations=1, boundary_band=None)

Start the network with one iteration and without the refit: a default network run fits it up
to 42 times, and each fit searches its settings.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np

from designoptpy.core import CallableMapping
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.evaluation import measure_to_deficit
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.metrics import classification_metrics, confusion_matrix
from designoptpy.core.sampling import random_sample
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate import (
    BoundaryBandSelection,
    PolynomialSurrogate,
    SurrogateModel,
    TopDownActiveLearningResult,
    neural_network_surrogate,
    select_boundary_band,
    train_top_down_mapping,
)

if TYPE_CHECKING or __package__:
    from ._lesson_records import seed_record
else:
    from _lesson_records import seed_record

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.axes3d import Axes3D

#: Lower bounds of the three design variables.
DESIGN_LOWER: Final = np.full(3, -6.0)
#: Upper bounds of the three design variables.
DESIGN_UPPER: Final = np.full(3, 6.0)
#: Smallest good distance from the origin: the inner sphere.
LOWER_LIMIT: Final = 2.0
#: Largest good distance from the origin: the outer sphere.
UPPER_LIMIT: Final = 5.0
#: Smallest number of designs of the boundary refit, twice the 10 quadratic coefficients.
MINIMUM_REFIT_DESIGNS: Final = 20
#: Half-width of the slice ``|x3| <= 0.5`` of the error views.
SLICE_HALF_WIDTH: Final = 0.5

type SurrogateModelName = Literal["quadratic", "feedforward-network"]

#: Model factory and its keywords for each model name. The quadratic is the total-degree-2
#: polynomial (10 coefficients); the network searches its settings at every fit.
SURROGATE_MODELS: Final[
    Mapping[SurrogateModelName, tuple[Callable[..., SurrogateModel], Mapping[str, object]]]
] = {
    "quadratic": (PolynomialSurrogate, {"degree": 2}),
    "feedforward-network": (neural_network_surrogate, {}),
}


def distance_from_center(designs: FloatArray) -> FloatArray:
    """Return the distance of each design from the origin, the system function of the lesson.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, 3)
        Finite real designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples, 1)
        Euclidean norms ``|x|``, nonnegative. One column: the single performance measure.
    """
    return np.linalg.norm(designs, axis=1, keepdims=True)


@dataclass(frozen=True, slots=True, eq=False)
class LabelValidation(ImmutableArrayRecord):
    """Compare the true and the predicted labels of one model on validation designs.

    A label is True for a good design (``2 <= distance <= 5``).

    Attributes
    ----------
    designs : ndarray of shape (n_validation, 3)
        Validation designs.
    true_measure, predicted_measure : ndarray of shape (n_validation,)
        True distance and predicted mean distance of each design.
    true_label, predicted_label : ndarray of bool, shape (n_validation,)
        True for a good design, from the true and the predicted distance.
    false_positive : ndarray of bool, shape (n_validation,)
        Predicted good, truly bad.
    false_negative : ndarray of bool, shape (n_validation,)
        Predicted bad, truly good.
    sample_count : int
        Number of validation designs.
    error_rate : float
        Fraction of wrong labels, ``count(false_positive | false_negative) / sample_count``,
        in ``[0, 1]``.
    false_positive_rate : float
        False positives divided by the truly bad designs, in ``[0, 1]``. NaN without a truly
        bad design: the rate is unavailable, not zero.
    false_negative_rate : float
        False negatives divided by the truly good designs, in ``[0, 1]``. NaN without a
        truly good design.
    """

    designs: FloatArray
    true_measure: FloatArray
    predicted_measure: FloatArray
    true_label: BoolArray
    predicted_label: BoolArray
    false_positive: BoolArray
    false_negative: BoolArray
    sample_count: int
    error_rate: float
    false_positive_rate: float
    false_negative_rate: float


@dataclass(frozen=True, slots=True, eq=False)
class SurrogateLessonResult(ImmutableArrayRecord):
    """Store the models, the training stages, the refit selection, and the validation.

    Attributes
    ----------
    model : SurrogateModel
        Final model: the second-stage model with a refit, otherwise the first-stage model
        (the same object).
    first_stage_model : SurrogateModel
        Model fitted to all first-stage designs.
    boundary_refit : BoundaryBandSelection or None
        Selection of the first-stage designs that the refit used, one entry per first-stage
        training design. None without a refit (``boundary_band=None``).
    training : tuple of TopDownActiveLearningResult
        One active-learning result per stage, in stage order.
    evaluation_count : int
        Designs evaluated with the system function in all stages together.
    validation : LabelValidation
        Validation of the final model.
    first_stage_validation : LabelValidation
        Validation of the first-stage model on the same designs. With one stage it is the
        same record as ``validation``.
    elapsed_seconds : float
        Wall-clock time of the run after the input checks, through the figure saving.
    """

    model: SurrogateModel = field(metadata={"immutable": "opaque"})
    first_stage_model: SurrogateModel = field(metadata={"immutable": "opaque"})
    boundary_refit: BoundaryBandSelection | None
    training: tuple[TopDownActiveLearningResult, ...]
    evaluation_count: int
    validation: LabelValidation
    first_stage_validation: LabelValidation
    elapsed_seconds: float


def validate_labels(
    model: SurrogateModel, designs: FloatArray, true_measure: FloatArray
) -> LabelValidation:
    """Predict the label of each validation design and compare it with its true label.

    Parameters
    ----------
    model : SurrogateModel
        Fitted surrogate of the distance; its ``predict(designs).mean`` has one column.
    designs : ndarray of shape (n_validation, 3)
        Validation designs, at least one.
    true_measure : ndarray of shape (n_validation,)
        True distance of each design.

    Returns
    -------
    LabelValidation
        Labels, error masks, the exact error rate, and the two conditional rates.

    Raises
    ------
    ValueError
        If a predicted mean is NaN (``measure_to_deficit`` rejects it).

    Notes
    -----
    Both measures pass through the same deficit conversion with the limits 2 and 5, and a
    deficit at or below zero is a good label. The masks come from ``confusion_matrix`` with
    the good label as the positive class, and the two rates from ``classification_metrics``.
    The error rate is the exact count ratio.
    """
    predicted_measure = model.predict(designs).mean[:, 0]
    true_deficit, _ = measure_to_deficit(true_measure[:, None], LOWER_LIMIT, UPPER_LIMIT)
    predicted_deficit, _ = measure_to_deficit(predicted_measure[:, None], LOWER_LIMIT, UPPER_LIMIT)
    true_label = true_deficit[:, 0] <= 0.0
    predicted_label = predicted_deficit[:, 0] <= 0.0
    masks = confusion_matrix(true_label, predicted_label)
    rates = classification_metrics(true_label, predicted_label)
    sample_count = int(designs.shape[0])
    errors = int(np.count_nonzero(masks.false_positive | masks.false_negative))
    return LabelValidation(
        designs=designs,
        true_measure=true_measure,
        predicted_measure=predicted_measure,
        true_label=true_label,
        predicted_label=predicted_label,
        false_positive=masks.false_positive,
        false_negative=masks.false_negative,
        sample_count=sample_count,
        error_rate=errors / sample_count,
        false_positive_rate=rates.false_positive_rate,
        false_negative_rate=rates.false_negative_rate,
    )


def _draw_limit_spheres(axes: Axes3D) -> None:
    """Draw the two limit spheres as translucent neutral surfaces on 3-D axes.

    Parameters
    ----------
    axes : Axes3D
        Three-dimensional axes, changed in place.

    Returns
    -------
    None
        The function adds two surfaces, sets the limits ``[-6, 6]`` and an equal aspect on
        all three axes, and labels the axes.

    Notes
    -----
    The spheres are requirement limits, references without a good or bad meaning, so they are
    neutral grey with opacity 0.1 and no edges. Call it inside ``figure_style()``.
    """
    from designoptpy.core.plotting.geometry import plot_sphere_3d
    from designoptpy.core.plotting.style import NEUTRAL_COLOR

    for radius in (LOWER_LIMIT, UPPER_LIMIT):
        plot_sphere_3d(
            axes,
            np.zeros(3),
            radius,
            number_points=40,
            color=NEUTRAL_COLOR,
            alpha=0.1,
            linewidth=0.0,
            label=f"boundary r = {radius:g}",
        )
    axes.set_xlim(-6.0, 6.0)
    axes.set_ylim(-6.0, 6.0)
    axes.set_zlim(-6.0, 6.0)
    axes.set_box_aspect((1.0, 1.0, 1.0))
    axes.set_xlabel("$x_1$")
    axes.set_ylabel("$x_2$")
    axes.set_zlabel("$x_3$")
    axes.minorticks_on()


def _draw_training_data(
    final_stage: TopDownActiveLearningResult,
    left_out: FloatArray | None,
    evaluation_count: int,
) -> Figure:
    """Draw the training designs of the final model and the designs that the refit left out.

    Parameters
    ----------
    final_stage : TopDownActiveLearningResult
        Result of the last stage; its ``design_samples`` and ``measures`` are the training
        rows of the final model.
    left_out : ndarray of shape (n_left_out, 3) or None
        First-stage designs that the refit did not select. None or zero rows draw no such
        group.
    evaluation_count : int
        Designs evaluated in all stages, for the title.

    Returns
    -------
    Figure
        A pyplot figure with one 3-D axes. The caller saves, shows, and closes it. The
        figure is closed when drawing fails.

    Notes
    -----
    A training design is good when its measured distance meets ``2 <= d <= 5``: a green dot.
    A bad design is a red cross, so it stays apart also without color. Call it inside
    ``figure_style()``.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, NEUTRAL_COLOR, figure_size

    figure = plt.figure(figsize=figure_size("square"))
    try:
        axes = cast("Axes3D", figure.add_subplot(projection="3d"))
        # At most five ticks per axis keep the tick labels of the square view apart.
        axes.locator_params(nbins=4)
        _draw_limit_spheres(axes)
        designs = final_stage.design_samples
        distance = final_stage.measures[:, 0]
        good = (distance >= LOWER_LIMIT) & (distance <= UPPER_LIMIT)
        axes.scatter(
            designs[good, 0],
            designs[good, 1],
            designs[good, 2],
            s=14,
            color=GOOD_COLOR,
            depthshade=False,
            label="good, in the final fit",
        )
        axes.scatter(
            designs[~good, 0],
            designs[~good, 1],
            designs[~good, 2],
            s=18,
            color=BAD_COLOR,
            marker="x",
            depthshade=False,
            label="bad, in the final fit",
        )
        if left_out is not None and left_out.shape[0]:
            axes.scatter(
                left_out[:, 0],
                left_out[:, 1],
                left_out[:, 2],
                s=10,
                facecolors="none",
                edgecolors=NEUTRAL_COLOR,
                depthshade=False,
                label="not in the final fit",
            )
        axes.set_title(
            f"Surrogate modeling: active learning,\n{evaluation_count} evaluated designs; "
            "training data"
        )
        # The legend sits below the axes at the right, so it hides no tick label.
        figure.legend(loc="outside lower right", ncols=2, frameon=False)
    except BaseException:
        # A figure that fails to draw does not stay open.
        plt.close(figure)
        raise
    return figure


def _draw_incorrect_predictions(panels: list[tuple[LabelValidation, str]]) -> Figure:
    """Draw the wrong labels of each validated model in a 3-D view and in a slice.

    Parameters
    ----------
    panels : list of (LabelValidation, str)
        One validation record and its title per column, from left to right. All records hold
        the same validation designs.

    Returns
    -------
    Figure
        A pyplot figure with two rows and one column per record. The caller saves, shows,
        and closes it. The figure is closed when drawing fails.

    Notes
    -----
    The top row shows every false positive (cyan dots) and false negative (purple triangles)
    with the limit spheres. The 3-D view hides depth, so the bottom row shows the validation
    designs with ``|x3| <= 0.5`` with the circles ``r = 2`` and ``r = 5``: there the distance
    of an error from its circle is visible. The error colors carry no good or bad meaning.
    Call it inside ``figure_style()``.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.style import NEUTRAL_COLOR, item_color

    columns = len(panels)
    figure = plt.figure(figsize=(6.4 * columns, 9.6))
    try:
        angles = np.linspace(0.0, 2.0 * np.pi, 361)
        unit_circle = np.column_stack((np.cos(angles), np.sin(angles)))
        # A NaN row between the two circles breaks the one line into two circles.
        circles = np.vstack(
            (LOWER_LIMIT * unit_circle, np.full((1, 2), np.nan), UPPER_LIMIT * unit_circle)
        )
        for index, (record, title) in enumerate(panels):
            designs = record.designs
            view = cast("Axes3D", figure.add_subplot(2, columns, index + 1, projection="3d"))
            _draw_limit_spheres(view)
            positive, negative = designs[record.false_positive], designs[record.false_negative]
            view.scatter(
                positive[:, 0],
                positive[:, 1],
                positive[:, 2],
                s=4,
                color=item_color(1),
                depthshade=False,
                label="false positive",
            )
            view.scatter(
                negative[:, 0],
                negative[:, 1],
                negative[:, 2],
                s=8,
                color=item_color(3),
                marker="^",
                depthshade=False,
                label="false negative",
            )
            view.set_title(f"{title}\nprediction error rate: {100.0 * record.error_rate:g}%")
            # The upper left corner of the default 3-D view is free of designs and tick labels.
            view.legend(loc="upper left", frameon=False)

            section = figure.add_subplot(2, columns, columns + index + 1)
            in_slice = np.abs(designs[:, 2]) <= SLICE_HALF_WIDTH
            section.plot(
                circles[:, 0],
                circles[:, 1],
                color=NEUTRAL_COLOR,
                linewidth=1.0,
                label="r = 2 and r = 5",
            )
            positive = designs[record.false_positive & in_slice]
            negative = designs[record.false_negative & in_slice]
            section.scatter(
                positive[:, 0],
                positive[:, 1],
                s=6,
                color=item_color(1),
                label=f"false positive ({positive.shape[0]})",
            )
            section.scatter(
                negative[:, 0],
                negative[:, 1],
                s=10,
                color=item_color(3),
                marker="^",
                label=f"false negative ({negative.shape[0]})",
            )
            section.set_xlim(-6.0, 6.0)
            section.set_ylim(-6.0, 6.0)
            section.set_aspect("equal")
            section.set_xlabel("$x_1$")
            section.set_ylabel("$x_2$")
            section.set_title(
                rf"slice $|x_3| \leq {SLICE_HALF_WIDTH:g}$: "
                f"{np.count_nonzero(in_slice)} of {record.sample_count} validation designs"
            )
            section.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, frameon=False)
    except BaseException:
        # A figure that fails to draw does not stay open.
        plt.close(figure)
        raise
    return figure


def _check_band(boundary_band: float | None) -> float | None:
    """Return the checked boundary band, or None for a run without a refit.

    Parameters
    ----------
    boundary_band : float or None
        Candidate band; None skips the refit and the second stage.

    Returns
    -------
    float or None
        The band as a float, or None.

    Raises
    ------
    TypeError
        If the band is a Boolean or not a real number.
    ValueError
        If the band is not finite or not positive.
    """
    if boundary_band is None:
        return None
    if isinstance(boundary_band, (bool, np.bool_)) or not isinstance(
        boundary_band, (int, float, np.integer, np.floating)
    ):
        raise TypeError("boundary_band must be a real number or None")
    band = float(boundary_band)
    if not np.isfinite(band) or band <= 0.0:
        raise ValueError("boundary_band must be positive and finite")
    return band


def run(
    *,
    rng: np.random.Generator | int | None = 4,
    surrogate_model: SurrogateModelName = "quadratic",
    iterations: int = 20,
    candidate_count: int = 100_000,
    boundary_band: float | None = 0.1,
    validation_sample_count: int = 100_000,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SurrogateLessonResult:
    """Train a hollow-sphere surrogate in two stages and validate its labels.

    Stage 1 runs top-down active learning from 10 random initial designs. Each round requests
    designs near both limits together, and every third round requests the upper and the lower
    limit separately, so stage 1 evaluates ``10 + iterations + iterations // 3`` designs: 36
    by default, 23 with 10 iterations, 11 with 1. With a band, a new model of the same class
    is fitted to the first-stage designs selected by ``select_boundary_band``, and stage 2
    resumes active learning from it for ``iterations + iterations // 3`` more designs. Each
    second-stage update fits the selected and the new designs together. The validation
    designs are drawn after training and checked against both models.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None, default=4
        Random generator of the whole lesson, integer seed, or None for fresh entropy. It is
        converted once with ``numpy.random.default_rng``. A supplied generator advances.
        The draws come in this order: the stage 1 initial designs and candidates, the stage 2
        candidates, and then the validation designs.
    surrogate_model : {"quadratic", "feedforward-network"}, default="quadratic"
        Model class of both stages. ``"quadratic"`` is ``PolynomialSurrogate(degree=2)``, the
        total-degree-2 polynomial with 10 coefficients. ``"feedforward-network"`` is
        ``neural_network_surrogate()``, a multilayer perceptron whose settings are searched
        at every fit (50 random settings, 5-fold cross-validation); it is much slower.
        Names follow the choice-name rule of :mod:`designoptpy.core.choices`.
    iterations : int, default=20
        Positive iteration limit of each active-learning stage.
    candidate_count : int, default=100000
        Positive number of random candidate designs of each acquisition request.
    boundary_band : float or None, default=0.1
        Positive finite band of the boundary refit, in absolute-deficit units (a fraction
        of the limit span 3). None skips the refit and the second stage, so the final model
        is the first-stage model.
    validation_sample_count : int, default=100000
        Positive number of uniform validation designs in ``[-6, 6]**3``.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_03_surrogate_model/<timestamp>``. A relative path starts
        at the current folder. The run folder holds ``Console Output.txt``, a copy of the
        console output, the figures ``training_data.png`` and
        ``incorrect_predictions.png``, Portable Network Graphics (PNG) files, and
        ``Results.json``, the settings, the stage counts, the refit selection, and both
        validation summaries. None writes no file. Source files are never copied.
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
    SurrogateLessonResult
        Final and first-stage models, the refit selection, one training result per stage,
        the evaluation count, both validations, and the elapsed time.

    Raises
    ------
    ValueError
        If ``surrogate_model`` is not one of the two names, if a count is below one, or if
        ``boundary_band`` is not positive and finite.
    TypeError
        If a count is not an integer, or ``boundary_band`` is a Boolean or not a number.

    Notes
    -----
    Every input is checked before the run folder is created, so an invalid input writes no
    file. With ``results_folder=None`` and both figure options false, no figure is drawn
    and Matplotlib is not imported. A figure that fails to draw or save is closed before the
    error propagates. The module docstring explains the theory and quotes the numbers of the
    default run.
    """
    surrogate_model = parse_choice(
        surrogate_model, ("quadratic", "feedforward-network"), name="surrogate_model"
    )
    iterations = validate_integer(iterations, "iterations", minimum=1)
    candidate_count = validate_integer(candidate_count, "candidate_count", minimum=1)
    validation_sample_count = validate_integer(
        validation_sample_count, "validation_sample_count", minimum=1
    )
    band = _check_band(boundary_band)
    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_03_surrogate_model", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        start = time.perf_counter()
        # Step 1: one model class for both stages. The factory keywords keep the recorded
        # route options of both stages equal.
        factory, options = SURROGATE_MODELS[surrogate_model]
        mapping = CallableMapping(distance_from_center)

        # Step 2: active learning from random initial designs. The point-prediction route
        # ranks a random candidate pool near the predicted boundaries.
        print("First stage: active learning from random initial designs.", flush=True)
        first = train_top_down_mapping(
            mapping,
            DESIGN_LOWER,
            DESIGN_UPPER,
            LOWER_LIMIT,
            UPPER_LIMIT,
            model_type="point-prediction",
            model_factory=factory,
            model_options=options,
            iterations=iterations,
            point_candidate_count=candidate_count,
            rng=generator,
        )
        # The model is None only without initial designs, which cannot occur here.
        if first.model is None:
            raise RuntimeError("the first stage must return a fitted model")
        first_model = first.model
        training = [first]
        model = first_model
        selection: BoundaryBandSelection | None = None

        # Step 3: the boundary refit. A new model of the same class fits only the
        # first-stage designs near a limit (a local fit); active learning resumes from it.
        if band is not None:
            deficits, _ = measure_to_deficit(first.measures, LOWER_LIMIT, UPPER_LIMIT)
            selection = select_boundary_band(
                deficits, band=band, minimum_count=MINIMUM_REFIT_DESIGNS
            )
            largest = (
                "unavailable"
                if selection.largest_deficit is None
                else f"{selection.largest_deficit:.3g}"
            )
            print(
                f"Boundary refit: {selection.design_count} of {first.design_samples.shape[0]} "
                f"first-stage designs, largest absolute deficit {largest} (band {band:g}).",
                flush=True,
            )
            if selection.is_widened:
                print(
                    f"Fewer than {MINIMUM_REFIT_DESIGNS} designs lie in the band, so the refit "
                    f"uses the {selection.design_count} designs nearest to a limit.",
                    flush=True,
                )
            refit = factory(**options).fit(
                first.design_samples[selection.is_selected],
                first.measures[selection.is_selected],
            )
            print("Second stage: active learning from the refitted model.", flush=True)
            # With initial_model, the workflow evaluates no initial design. Each update
            # fits the selected designs and the new designs together.
            second = train_top_down_mapping(
                mapping,
                DESIGN_LOWER,
                DESIGN_UPPER,
                LOWER_LIMIT,
                UPPER_LIMIT,
                model_type="point-prediction",
                model_factory=factory,
                model_options=options,
                initial_model=refit,
                iterations=iterations,
                point_candidate_count=candidate_count,
                rng=generator,
            )
            if second.model is None:
                raise RuntimeError("the second stage must return a fitted model")
            training.append(second)
            model = second.model

        # Step 4: the cost is every design evaluated with the system function.
        evaluation_count = sum(stage.evaluated_rows for stage in training)

        # Step 5: independent validation designs, drawn after training, check both models
        # on the same designs.
        validation_designs = random_sample(
            Box(DESIGN_LOWER, DESIGN_UPPER), validation_sample_count, rng=generator
        )
        true_measure = distance_from_center(validation_designs)[:, 0]
        validation = validate_labels(model, validation_designs, true_measure)
        first_stage_validation = (
            validation
            if model is first_model
            else validate_labels(first_model, validation_designs, true_measure)
        )
        first_rows = first.design_samples.shape[0]
        final_rows = training[-1].design_samples.shape[0]
        print(f"Validation with {validation_sample_count} independent designs:", flush=True)
        rows = [("Final model, fit to", final_rows, validation)]
        if selection is not None:
            rows.insert(0, ("First stage, fit to all", first_rows, first_stage_validation))
        for label, count, record in rows:
            print(
                f"  {label} {count} designs: error rate {record.error_rate:.4f}, "
                f"false-positive rate {record.false_positive_rate:.4f}, "
                f"false-negative rate {record.false_negative_rate:.4f}",
                flush=True,
            )

        # Step 6: the figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_style

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            # figure_style() gives the figures the font, sizes, and layout of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figures.append(
                        _draw_training_data(
                            training[-1],
                            None
                            if selection is None
                            else first.design_samples[~selection.is_selected],
                            evaluation_count,
                        )
                    )
                    panels = [
                        (
                            validation,
                            f"Final model, fit to {final_rows} of {evaluation_count} designs",
                        )
                    ]
                    if selection is not None:
                        panels.insert(
                            0,
                            (
                                first_stage_validation,
                                f"First stage, fit to all {first_rows} designs",
                            ),
                        )
                    figures.append(_draw_incorrect_predictions(panels))
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figures[0], archive.path / "training_data.png")
                        save_figure(figures[1], archive.path / "incorrect_predictions.png")
                except BaseException:
                    # Figures that fail to draw or save do not stay open.
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed_seconds = time.perf_counter() - start
        print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)
        # Step 7: the results file of a saved run. A NaN rate of an empty class is written
        # as unavailable. The validation designs and predictions stay in the returned record.
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="tutorial_03_surrogate_model",
                elapsed_seconds=elapsed_seconds,
                settings={
                    "seed": seed_record(rng),
                    "surrogate_model": surrogate_model,
                    "iterations": iterations,
                    "candidate_count": candidate_count,
                    "boundary_band": band,
                    "validation_sample_count": validation_sample_count,
                },
                results={
                    "evaluation_count": evaluation_count,
                    "stages": [
                        {
                            "evaluated_rows": stage.evaluated_rows,
                            "training_rows": int(stage.design_samples.shape[0]),
                        }
                        for stage in training
                    ],
                    "boundary_refit": (
                        None
                        if selection is None
                        else {
                            "band": selection.band,
                            "minimum_count": selection.minimum_count,
                            "design_count": selection.design_count,
                            "largest_deficit": selection.largest_deficit,
                            "is_widened": selection.is_widened,
                            "is_selected": selection.is_selected.tolist(),
                            "absolute_deficit": selection.absolute_deficit.tolist(),
                        }
                    ),
                    **{
                        name: {
                            "sample_count": record.sample_count,
                            "error_rate": record.error_rate,
                            "false_positive_rate": (
                                None
                                if math.isnan(record.false_positive_rate)
                                else record.false_positive_rate
                            ),
                            "false_negative_rate": (
                                None
                                if math.isnan(record.false_negative_rate)
                                else record.false_negative_rate
                            ),
                            "false_positive_count": int(np.count_nonzero(record.false_positive)),
                            "false_negative_count": int(np.count_nonzero(record.false_negative)),
                        }
                        for name, record in (
                            ("first_stage_validation", first_stage_validation),
                            ("validation", validation),
                        )
                    },
                },
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return SurrogateLessonResult(
        model=model,
        first_stage_model=first_model,
        boundary_refit=selection,
        training=tuple(training),
        evaluation_count=evaluation_count,
        validation=validation,
        first_stage_validation=first_stage_validation,
        elapsed_seconds=elapsed_seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run Tutorial 03, record it below RESULTS in the current folder, and show its figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure files"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure windows")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers.
    # Display the INFO records of each active-learning round while the stages run.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
