# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Train four surrogates of a hollow sphere and validate them on one shared set of designs.

The design variables are ``x_1``, ``x_2``, and ``x_3``. A design is good when its distance from
a center lies between an inner and an outer radius, both included; the good designs fill a
hollow sphere. A surrogate is a cheap model trained on a few evaluated designs that predicts
the response of new designs. The study trains four surrogates with the same number of
training designs:

- top-down active learning: a regression model of the distance that samples near the limits;
- a Latin hypercube: the same regression model on space-filling designs;
- Bayesian uncertainty: a Gaussian-process regression model that samples where it is most
  uncertain;
- SVM active learning: a support vector machine (SVM) classifier that predicts the labels
  directly and samples near its decision boundary.

A regression model predicts the distance, and the two radii classify the prediction. Every
model then predicts the labels of the same independent validation designs. A false positive
is a bad design predicted good; a false negative is a good design predicted bad.

A call of :func:`run`, and also direct execution, prints the run folder, the validation good
fraction, one line per method with its error fraction, and the elapsed time. It records a new
``RESULTS/hollow_sphere_surrogate_comparison/<timestamp>`` folder below the current folder with
``Console Output.txt``, three figures per method, ``<method>_training.png``,
``<method>_errors.png``, and ``<method>_boundary.png``, and ``Results.json``, the settings with
the training count, stop reason, and validation errors of each method, and then shows the 12
figures.
``results_folder=None``, or the script option ``--no-save``, writes no file; ``--no-show`` opens
no window.

The default study is long (a few minutes): 18 top-down iterations and 100,000 validation
designs. ``FAST_FIRST_RUN`` (script option ``--fast-first-run``) runs 4 iterations, 2,000
validation designs, and 41 grid points per axis for the boundary figures. Interactive path::

    from examples.simple_examples.hollow_sphere_surrogate_comparison import FAST_FIRST_RUN, run

    study = run(**FAST_FIRST_RUN, results_folder=None)
    study.validations["top-down"].error_fraction
    study.validations["svm-active"].error_fraction
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.metrics import confusion_matrix
from designoptpy.core.sampling import copy_generator, latin_hypercube_sample, random_sample
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate import (
    BayesianUncertaintyResult,
    CascadeForwardSurrogate,
    GaussianProcessSurrogate,
    SklearnSvmClassifier,
    SurrogateModel,
    SvmActiveLearningResult,
    TopDownActiveLearningResult,
    classify_designs,
    train_bayesian_uncertainty,
    train_svm_active,
    train_top_down_mapping,
)
from designoptpy.surrogate.top_down import TopDownModelType

if TYPE_CHECKING:
    # Matplotlib loads only when a run draws figures (see run).
    from matplotlib.figure import Figure

if TYPE_CHECKING or __package__:
    from .geometric_models import distance_to_centers
else:
    from geometric_models import distance_to_centers

type SurrogateMethod = Literal["top-down", "latin-hypercube", "bayesian-uncertainty", "svm-active"]

#: The exact names of the four methods, in run and report order.
SURROGATE_METHODS: Final[tuple[SurrogateMethod, ...]] = (
    "top-down",
    "latin-hypercube",
    "bayesian-uncertainty",
    "svm-active",
)

#: The method table: the label of each method. The figure files start with the method name.
_LABELS: Final[Mapping[SurrogateMethod, str]] = {
    "top-down": "top-down active learning",
    "latin-hypercube": "Latin hypercube",
    "bayesian-uncertainty": "Bayesian uncertainty",
    "svm-active": "SVM active learning",
}

#: The two model families of ``train_top_down_mapping``, for the input check.
_MODEL_TYPES: Final[tuple[TopDownModelType, ...]] = ("gaussian", "point-prediction")


class SurrogateStudySettings(TypedDict, total=False):
    """Name the keywords of :func:`run` that a fast first run changes.

    Attributes
    ----------
    top_down_iterations : int
        Iterations of top-down active learning; they set the training count of every method.
    validation_samples : int
        Number of validation designs.
    interpolation_points : int
        Grid points per axis of the boundary figures.
    """

    top_down_iterations: int
    validation_samples: int
    interpolation_points: int


#: Small settings of a fast first run. Fewer iterations usually increase the error fractions,
#: and fewer validation designs widen their standard errors.
FAST_FIRST_RUN: Final[SurrogateStudySettings] = {
    "top_down_iterations": 4,
    "validation_samples": 2_000,
    "interpolation_points": 41,
}


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SurrogateValidation(ImmutableArrayRecord):
    """Store the predicted labels and the errors of one trained model.

    Attributes
    ----------
    method : SurrogateMethod
        Training method of the model.
    training_designs : FloatArray
        Training designs ``(n_train, 3)``.
    training_labels : BoolArray
        Label of each training design ``(n_train,)``: true for a good design. A regression
        method classifies its training distances with the radii; the SVM keeps its labels.
    predicted_labels : BoolArray
        Predicted label of each validation design ``(n_validation,)``; row ``k`` belongs to
        ``validation_designs[k]`` of the study.
    false_positive : BoolArray
        Bad validation designs predicted good ``(n_validation,)``.
    false_negative : BoolArray
        Good validation designs predicted bad ``(n_validation,)``.
    error_fraction : float
        Fraction of validation designs with a wrong label, in ``[0, 1]``.
    """

    method: SurrogateMethod
    training_designs: FloatArray
    training_labels: BoolArray
    predicted_labels: BoolArray
    false_positive: BoolArray
    false_negative: BoolArray
    error_fraction: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HollowSphereSurrogateStudy(ImmutableArrayRecord):
    """Store the four trainings, the shared validation designs, and the validations.

    Attributes
    ----------
    top_down : TopDownActiveLearningResult
        Result of top-down active learning.
    latin_hypercube_designs : FloatArray
        Latin hypercube training designs ``(n_train, 3)``.
    latin_hypercube_distances : FloatArray
        Distances of the Latin hypercube designs ``(n_train, 1)``.
    latin_hypercube_model : SurrogateModel
        Regression model fitted to the Latin hypercube designs.
    bayesian_uncertainty : BayesianUncertaintyResult
        Result of Bayesian uncertainty sampling.
    svm_active : SvmActiveLearningResult
        Result of SVM active learning.
    validation_designs : FloatArray
        Validation designs ``(n_validation, 3)``, shared by all methods.
    validation_distances : FloatArray
        Distance of each validation design ``(n_validation,)``, evaluated once.
    validation_labels : BoolArray
        True label of each validation design ``(n_validation,)``.
    validations : Mapping[SurrogateMethod, SurrogateValidation]
        Validation of each method, in ``SURROGATE_METHODS`` order.
    elapsed_seconds : float
        Wall-clock time of the run after the input checks, including the figures, measured
        with ``time.perf_counter``.
    """

    top_down: TopDownActiveLearningResult
    latin_hypercube_designs: FloatArray
    latin_hypercube_distances: FloatArray
    latin_hypercube_model: SurrogateModel
    bayesian_uncertainty: BayesianUncertaintyResult
    svm_active: SvmActiveLearningResult
    validation_designs: FloatArray
    validation_distances: FloatArray
    validation_labels: BoolArray
    validations: Mapping[SurrogateMethod, SurrogateValidation]
    elapsed_seconds: float


def _radius(value: float, name: str, *, allow_zero: bool) -> float:
    """Return a radius as a finite float that is positive, or nonnegative with ``allow_zero``.

    Parameters
    ----------
    value : float
        Candidate radius.
    name : str
        Argument name for the error text.
    allow_zero : bool
        Accept zero.

    Returns
    -------
    float
        The radius.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is not finite, negative, or zero without ``allow_zero``.
    """
    message = f"{name} must be a {'nonnegative' if allow_zero else 'positive'} finite number"
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(message)
    radius = float(value)
    if not math.isfinite(radius) or radius < 0.0 or (radius == 0.0 and not allow_zero):
        raise ValueError(message)
    return radius


def _cadence(value: int | float | None, name: str) -> int | float | None:
    """Return a top-down cadence: a positive integer, infinity, or ``None``.

    Parameters
    ----------
    value : int, float, or None
        Candidate cadence.
    name : str
        Argument name for the error text.

    Returns
    -------
    int, float, or None
        The cadence; ``math.inf`` and ``None`` keep their value.

    Raises
    ------
    TypeError
        If ``value`` is not an integer, infinity, or ``None``.
    ValueError
        If ``value`` is an integer below one.
    """
    if value is None or (isinstance(value, float) and value == math.inf):
        return value
    return validate_integer(value, name, minimum=1)


def _validate(
    method: SurrogateMethod,
    predicted_labels: ArrayLike,
    training_designs: FloatArray,
    training_labels: ArrayLike,
    validation_labels: BoolArray,
) -> SurrogateValidation:
    """Compare the predicted labels of one model with the true labels of the validation designs.

    Parameters
    ----------
    method : SurrogateMethod
        Training method of the model.
    predicted_labels : array_like
        Predicted label of each validation design, Boolean or 0/1.
    training_designs : FloatArray
        Training designs of the model.
    training_labels : array_like
        Label of each training design.
    validation_labels : BoolArray
        True label of each validation design.

    Returns
    -------
    SurrogateValidation
        The masks of the false positives and false negatives and the error fraction
        ``(false positives + false negatives) / n_validation``.
    """
    matrix = confusion_matrix(validation_labels, predicted_labels)
    count = validation_labels.shape[0]
    return SurrogateValidation(
        method=method,
        training_designs=training_designs,
        training_labels=np.asarray(training_labels, dtype=bool),
        predicted_labels=np.asarray(predicted_labels, dtype=bool),
        false_positive=matrix.false_positive,
        false_negative=matrix.false_negative,
        error_fraction=(matrix.false_positive_count + matrix.false_negative_count) / count,
    )


def run(
    *,
    center: ArrayLike = (3.0, 0.0, 0.0),
    inner_radius: float = 1.0,
    outer_radius: float = 3.0,
    design_space: Box | None = None,
    top_down_iterations: int = 18,
    max_evaluations: int | None = None,
    number_initial_evaluations: int = 6,
    individual_limit_cadence: int | float | None = 2,
    pure_exploration_cadence: int | float | None = 5,
    model_type: TopDownModelType = "gaussian",
    batch_size: int = 10,
    validation_samples: int = 100_000,
    interpolation_points: int = 100,
    rng: np.random.Generator | int | None = 4,
    validation_rng: np.random.Generator | int | None = 104_729,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> HollowSphereSurrogateStudy:
    """Train four surrogates of a hollow sphere, validate them, and draw their figures.

    The function checks every input, then opens the run folder. It draws and evaluates the
    validation designs once, trains top-down active learning, takes its training count ``n``,
    and trains the Latin hypercube, Bayesian uncertainty, and SVM active learning methods with
    ``n`` training designs each. It validates every model on the shared designs, prints one
    line per method, draws three figures per method, and prints the elapsed time.

    Parameters
    ----------
    center : array_like, default=(3.0, 0.0, 0.0)
        Three finite real coordinates of the sphere center.
    inner_radius : float, default=1.0
        Nonnegative finite inner radius, at most ``outer_radius``. Zero gives a solid ball
        that includes its center; the figures then draw no inner sphere.
    outer_radius : float, default=3.0
        Positive finite outer radius.
    design_space : Box or None, default=None
        Three-dimensional design space. ``None`` uses ``[-6, 6]`` for every coordinate.
    top_down_iterations : int, default=18
        Nonnegative number of top-down iterations.
    max_evaluations : int or None, default=None
        Positive cap on the evaluated designs of each active method; ``None`` sets no cap.
    number_initial_evaluations : int, default=6
        Positive number of initial designs of each active method.
    individual_limit_cadence : int, float, or None, default=2
        Top-down limit sampling: a positive integer ``k`` samples each limit separately every
        ``k``-th iteration and both limits jointly otherwise; ``math.inf`` always samples them
        jointly; ``None`` turns all limit sampling off.
    pure_exploration_cadence : int, float, or None, default=5
        Top-down exploration: a positive integer ``k`` samples between and beyond the limits
        every ``k``-th iteration; ``math.inf`` or ``None`` never does.
    model_type : {"gaussian", "point-prediction"}, default="gaussian"
        Model family of top-down active learning and of the Latin hypercube model.
    batch_size : int, default=10
        Positive number of candidates of each Bayesian uncertainty iteration.
    validation_samples : int, default=100000
        Positive number of uniform validation designs.
    interpolation_points : int, default=100
        Grid points per axis of the boundary figures, at least two. It changes only the
        figures.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the training start generator: a Generator, an integer seed, or None for
        fresh operating-system entropy. Each method receives its own copy, so a supplied
        generator does not advance.
    validation_rng : numpy.random.Generator, int, or None, default=104729
        Source of the separate validation generator. A supplied generator advances. NumPy's
        global random state stays unchanged.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/hollow_sphere_surrogate_comparison/<timestamp>``
        run folder. A relative path starts at the current folder. The run folder holds
        ``Console Output.txt``, the 12 figures as PNG files, and ``Results.json``, the settings
        with the training count, stop reason, and validation errors of each method. None
        writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then closes the figures.
    keep_figures : bool, default=False
        Leave the figures open in pyplot after the call returns. With ``show_figures``, the
        windows open and the call returns without waiting.

    Returns
    -------
    HollowSphereSurrogateStudy
        The four trainings, the validation designs with their distances and labels, and the
        validation of each method.

    Raises
    ------
    ValueError
        If an input is outside its domain, for example ``inner_radius > outer_radius`` or an
        unknown ``model_type``. Every check runs before the run folder is created.
    TypeError
        If an input has the wrong type, for example a float count.
    RuntimeError
        If a training method returns no model (the message names its stop reason), or SVM
        active learning returns a classifier without decision scores. The run folder then
        keeps the console log.

    Notes
    -----
    Surrogates. A regression surrogate predicts the distance; the radii classify the
    prediction, inclusively. A classifier predicts the labels directly.

    Training methods. Top-down active learning samples near the two limits and, at the cadence
    of pure exploration, between and beyond them. The Latin hypercube divides each coordinate
    into ``n`` equal intervals and places one design in each, with the top-down training count
    ``n``; it fits a new model of the top-down family with default options. Bayesian
    uncertainty evaluates the most uncertain novel candidate of each batch: a known design
    cannot win the selection. SVM active learning trains a classifier and samples near its
    decision boundary. The Bayesian and SVM methods run ``max(0, n - number_initial_evaluations)``
    iterations. ``model_type="point-prediction"`` usually works with the line-search samplers
    of ``train_top_down_mapping`` (``sampling_limits_function=sample_limit_line_search`` and
    ``sampling_exploration_function=sample_exploration_line_search``), which this study does
    not expose.

    Random streams. Each training method receives a copy of one start generator, so the three
    active methods start from the same initial designs, and a change of one method cannot
    change the designs of another. The validation generator is separate, so
    ``validation_samples`` never changes the training.

    Validation. The validation designs are independent of the training. Their distances are
    evaluated once and shared, so every method meets the same truth. The error fraction ``e``
    is an estimate with the binomial standard error ``sqrt(e (1 - e) / n_validation)``: near
    ``e = 0.05`` about 0.0007 with 100,000 designs and about 0.0022 with 10,000.

    Limits. A smaller budget usually increases the error fraction. Validation cannot replace
    missing training evidence, so a method without a model stops the run. The default study
    is long (see ``examples/README.md``, "Relative run times"). Top-down active learning and
    Bayesian uncertainty take most of its search time. The boundary figures add
    ``6 * interpolation_points ** 3`` regression predictions (two levels for each of three
    models) and ``interpolation_points ** 3`` classifier scores.
    """
    # Input checks: an invalid input raises before the run folder exists.
    center_row = as_float_array(center, name="center").reshape(1, -1)
    if center_row.shape != (1, 3) or not np.all(np.isfinite(center_row)):
        raise ValueError("center must hold three finite values")
    inner_radius = _radius(inner_radius, "inner_radius", allow_zero=True)
    outer_radius = _radius(outer_radius, "outer_radius", allow_zero=False)
    if inner_radius > outer_radius:
        raise ValueError("inner_radius must not exceed outer_radius")
    if design_space is None:
        design_space = Box(np.full(3, -6.0), np.full(3, 6.0))
    elif not isinstance(design_space, Box):
        raise TypeError("design_space must be a Box or None")
    if design_space.dimension != 3:
        raise ValueError("design_space must have three coordinates")
    top_down_iterations = validate_integer(top_down_iterations, "top_down_iterations", minimum=0)
    if max_evaluations is not None:
        max_evaluations = validate_integer(max_evaluations, "max_evaluations", minimum=1)
    number_initial_evaluations = validate_integer(
        number_initial_evaluations, "number_initial_evaluations", minimum=1
    )
    batch_size = validate_integer(batch_size, "batch_size", minimum=1)
    validation_samples = validate_integer(validation_samples, "validation_samples", minimum=1)
    interpolation_points = validate_integer(interpolation_points, "interpolation_points", minimum=2)
    individual_limit_cadence = _cadence(individual_limit_cadence, "individual_limit_cadence")
    pure_exploration_cadence = _cadence(pure_exploration_cadence, "pure_exploration_cadence")
    if model_type not in _MODEL_TYPES:
        raise ValueError("model_type must be one of: gaussian, point-prediction")
    for name, flag in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a bool")
    validation = np.random.default_rng(validation_rng)
    start = np.random.default_rng(rng)

    started = time.perf_counter()
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("hollow_sphere_surrogate_comparison", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        # Step 1: the shell model, one distance column from the center.
        def shell_distance(designs: FloatArray) -> FloatArray:
            """Return the distance of each design from the sphere center.

            Parameters
            ----------
            designs : FloatArray
                Finite real design matrix of shape ``(n_samples, 3)``, one design per row.

            Returns
            -------
            FloatArray
                ``(n_samples, 1)`` matrix of Euclidean distances ``||x - center||``.
            """
            return distance_to_centers(designs, center_row)

        # Step 2: the validation designs, evaluated once and shared by every method.
        validation_designs = random_sample(design_space, validation_samples, rng=validation)
        validation_distances = shell_distance(validation_designs)[:, 0]
        validation_labels = classify_designs(validation_distances, inner_radius, outer_radius)
        print(
            f"Validation designs: {validation_samples}; good fraction "
            f"{float(np.mean(validation_labels)):.4f}.",
            flush=True,
        )

        # Steps 3 and 4: top-down active learning with its own copy of the start generator.
        # Its training count sets the count of the other methods. Step 8 for each method:
        # validation cannot replace missing training evidence.
        top_down = train_top_down_mapping(
            shell_distance,
            design_space.lower,
            design_space.upper,
            lower_limits=inner_radius,
            upper_limits=outer_radius,
            model_type=model_type,
            iterations=top_down_iterations,
            number_initial_evaluations=number_initial_evaluations,
            individual_limit_cadence=individual_limit_cadence,
            pure_exploration_cadence=pure_exploration_cadence,
            max_evaluations=max_evaluations,
            rng=copy_generator(start),
        )
        if top_down.model is None:
            raise RuntimeError(f"{_LABELS['top-down']} returned no model ({top_down.stop_reason})")
        n_train = top_down.design_samples.shape[0]

        # Step 5: a Latin hypercube with the same count and a new model of the same family.
        latin_hypercube_designs = latin_hypercube_sample(
            design_space, n_train, rng=copy_generator(start)
        )
        latin_hypercube_distances = shell_distance(latin_hypercube_designs)
        latin_hypercube_model: SurrogateModel = (
            GaussianProcessSurrogate() if model_type == "gaussian" else CascadeForwardSurrogate()
        ).fit(latin_hypercube_designs, latin_hypercube_distances)

        # Steps 6 and 7: Bayesian uncertainty and SVM active learning, up to the same count.
        active_iterations = max(0, n_train - number_initial_evaluations)
        bayesian = train_bayesian_uncertainty(
            shell_distance,
            design_space,
            iterations=active_iterations,
            number_initial_evaluations=number_initial_evaluations,
            batch_size=batch_size,
            max_evaluations=max_evaluations,
            rng=copy_generator(start),
        )
        if bayesian.model is None:
            raise RuntimeError(
                f"{_LABELS['bayesian-uncertainty']} returned no model ({bayesian.stop_reason})"
            )
        svm = train_svm_active(
            shell_distance,
            design_space,
            inner_radius,
            outer_radius,
            iterations=active_iterations,
            number_initial_evaluations=number_initial_evaluations,
            max_evaluations=max_evaluations,
            rng=copy_generator(start),
        )
        if svm.model is None:
            raise RuntimeError(f"{_LABELS['svm-active']} returned no model ({svm.stop_reason})")
        if not isinstance(svm.model, SklearnSvmClassifier):
            raise RuntimeError(f"{_LABELS['svm-active']} returned no classifier with scores")

        # Step 9: validate each model on the shared designs. A regression model predicts the
        # distance, and the radii classify the prediction; the classifier predicts labels.
        regressions: dict[SurrogateMethod, tuple[SurrogateModel, FloatArray, FloatArray]] = {
            "top-down": (top_down.model, top_down.design_samples, top_down.measures[:, 0]),
            "latin-hypercube": (
                latin_hypercube_model,
                latin_hypercube_designs,
                latin_hypercube_distances[:, 0],
            ),
            "bayesian-uncertainty": (
                bayesian.model,
                bayesian.design_samples,
                bayesian.measures[:, 0],
            ),
        }
        validations: dict[SurrogateMethod, SurrogateValidation] = {}
        for method, (model, designs, distances) in regressions.items():
            predicted = classify_designs(
                model.predict(validation_designs).mean[:, 0], inner_radius, outer_radius
            )
            training_labels = classify_designs(distances, inner_radius, outer_radius)
            validations[method] = _validate(
                method, predicted, designs, training_labels, validation_labels
            )
        validations["svm-active"] = _validate(
            "svm-active",
            svm.model.predict(validation_designs).labels,
            svm.design_samples,
            svm.labels,
            validation_labels,
        )
        for method, result in validations.items():
            error = result.error_fraction
            label = _LABELS[method]
            print(
                f"{label[0].upper()}{label[1:]}: {result.training_designs.shape[0]} training "
                f"designs, error fraction {error:.4g} (standard error "
                f"{math.sqrt(error * (1.0 - error) / validation_samples):.2g}), "
                f"{int(np.count_nonzero(result.false_positive))} false positives, "
                f"{int(np.count_nonzero(result.false_negative))} false negatives.",
                flush=True,
            )

        # Step 10: three figures per method, drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            figures = _draw_figures(
                center=center_row[0],
                inner_radius=inner_radius,
                outer_radius=outer_radius,
                models={method: model for method, (model, _, _) in regressions.items()},
                classifier=svm.model,
                validation_designs=validation_designs,
                validations=validations,
                interpolation_points=interpolation_points,
                folder=None if archive is None else archive.path,
            )

        elapsed_seconds = time.perf_counter() - started
        print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            # The results file is the last file of the run: the settings and the summary of each
            # method. The returned record keeps the designs, the models, and the label masks.
            stop_reasons: dict[SurrogateMethod, str | None] = {
                "top-down": top_down.stop_reason.value,
                "latin-hypercube": None,
                "bayesian-uncertainty": bayesian.stop_reason.value,
                "svm-active": svm.stop_reason.value,
            }
            write_run_results(
                archive.path,
                run_name="hollow_sphere_surrogate_comparison",
                elapsed_seconds=elapsed_seconds,
                settings={
                    "center": center_row[0].tolist(),
                    "inner_radius": inner_radius,
                    "outer_radius": outer_radius,
                    "design_space": {
                        "lower": design_space.lower.tolist(),
                        "upper": design_space.upper.tolist(),
                    },
                    "top_down_iterations": top_down_iterations,
                    "max_evaluations": max_evaluations,
                    "number_initial_evaluations": number_initial_evaluations,
                    "individual_limit_cadence": individual_limit_cadence,
                    "pure_exploration_cadence": pure_exploration_cadence,
                    "model_type": model_type,
                    "batch_size": batch_size,
                    "validation_samples": validation_samples,
                    "interpolation_points": interpolation_points,
                    "seed": (
                        int(rng)
                        if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                        else None
                    ),
                    "validation_seed": (
                        int(validation_rng)
                        if isinstance(validation_rng, (int, np.integer))
                        and not isinstance(validation_rng, bool)
                        else None
                    ),
                },
                results={
                    "validation_good_fraction": float(np.mean(validation_labels)),
                    "methods": {
                        method: {
                            "training_designs": int(result.training_designs.shape[0]),
                            "stop_reason": stop_reasons[method],
                            "error_fraction": result.error_fraction,
                            "false_positives": int(np.count_nonzero(result.false_positive)),
                            "false_negatives": int(np.count_nonzero(result.false_negative)),
                        }
                        for method, result in validations.items()
                    },
                },
            )
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return HollowSphereSurrogateStudy(
        top_down=top_down,
        latin_hypercube_designs=latin_hypercube_designs,
        latin_hypercube_distances=latin_hypercube_distances,
        latin_hypercube_model=latin_hypercube_model,
        bayesian_uncertainty=bayesian,
        svm_active=svm,
        validation_designs=validation_designs,
        validation_distances=validation_distances,
        validation_labels=validation_labels,
        validations=validations,
        elapsed_seconds=elapsed_seconds,
    )


def _draw_figures(
    *,
    center: FloatArray,
    inner_radius: float,
    outer_radius: float,
    models: Mapping[SurrogateMethod, SurrogateModel],
    classifier: SklearnSvmClassifier,
    validation_designs: FloatArray,
    validations: Mapping[SurrogateMethod, SurrogateValidation],
    interpolation_points: int,
    folder: Path | None,
) -> list[Figure]:
    """Draw and save the training, error, and boundary figures of every method.

    Parameters
    ----------
    center : FloatArray
        Sphere center ``(3,)``.
    inner_radius, outer_radius : float
        Radii of the hollow sphere. A zero inner radius draws no inner sphere.
    models : Mapping[SurrogateMethod, SurrogateModel]
        Regression model of each regression method.
    classifier : SklearnSvmClassifier
        Classifier of SVM active learning.
    validation_designs : FloatArray
        Shared validation designs ``(n_validation, 3)``.
    validations : Mapping[SurrogateMethod, SurrogateValidation]
        Validation of each method, in method order.
    interpolation_points : int
        Grid points per axis of the boundary figures.
    folder : Path or None
        Run folder that receives ``<method>_training.png``, ``<method>_errors.png``, and
        ``<method>_boundary.png``. ``None`` saves nothing.

    Returns
    -------
    list of Figure
        The 12 pyplot figures, three per method in method order.

    Raises
    ------
    Exception
        Any error of drawing or saving. The figures of this call are closed first.

    Notes
    -----
    Green circles mark good training designs and red crosses bad ones. Two item colors with two
    marker shapes mark the false positives and the false negatives, which are not good or bad
    designs but prediction errors. The real spheres are grey references. The boundary grids
    span the training designs of each model.
    """
    # Matplotlib and the plotting views load only when a figure is drawn.
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting import plot_sphere_3d
    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.core.plotting.style import (
        BAD_COLOR,
        GOOD_COLOR,
        NEUTRAL_COLOR,
        PHASE_COLOR,
        figure_size,
        figure_style,
        item_color,
    )
    from designoptpy.surrogate.boundary_plotting import plot_surrogate_boundary
    from designoptpy.surrogate.classifier_plotting import plot_classifier_decision_boundary_3d

    figures: list[Figure] = []
    # Interactive mode (plt.ion()) would display each pyplot figure when it is created.
    # plt.ioff() turns it off here and restores it on exit. figure_style() gives the figures
    # the font, sizes, and layout of the library views.
    with plt.ioff(), plt.rc_context(figure_style()):
        try:
            for method, result in validations.items():
                label = _LABELS[method]
                for kind in ("training", "errors", "boundary"):
                    figure = plt.figure(figsize=figure_size("square"))
                    figures.append(figure)
                    axes = figure.add_subplot(projection="3d")
                    # At most five ticks per axis keep the tick labels of the square view apart.
                    axes.locator_params(nbins=4)
                    # The real spheres; the inner one is a point, not a sphere, at radius 0.
                    prefix = "real " if kind == "boundary" else ""
                    if inner_radius > 0.0:
                        plot_sphere_3d(
                            axes,
                            center,
                            inner_radius,
                            color=NEUTRAL_COLOR,
                            alpha=0.15,
                            label=f"{prefix}inner boundary",
                        )
                    plot_sphere_3d(
                        axes,
                        center,
                        outer_radius,
                        color=PHASE_COLOR,
                        alpha=0.1,
                        label=f"{prefix}outer boundary",
                    )
                    if kind == "training":
                        designs, good = result.training_designs, result.training_labels
                        for mask, color, marker, text in (
                            (good, GOOD_COLOR, "o", "good design"),
                            (~good, BAD_COLOR, "x", "bad design"),
                        ):
                            # A category without a design has no legend entry.
                            if np.any(mask):
                                axes.scatter(
                                    *designs[mask].T, color=color, marker=marker, label=text
                                )
                        title = f"{label}: {designs.shape[0]} training designs"
                    elif kind == "errors":
                        for mask, color, marker, text in (
                            (
                                result.false_positive,
                                item_color(1),
                                "^",
                                "false positive (bad design predicted good)",
                            ),
                            (
                                result.false_negative,
                                item_color(3),
                                "v",
                                "false negative (good design predicted bad)",
                            ),
                        ):
                            # A category without a design has no legend entry.
                            if np.any(mask):
                                axes.scatter(
                                    *validation_designs[mask].T,
                                    color=color,
                                    marker=marker,
                                    s=6,
                                    label=text,
                                )
                        title = f"{label}: error fraction {100.0 * result.error_fraction:.3g} %"
                    elif method == "svm-active":
                        plot_classifier_decision_boundary_3d(
                            axes,
                            classifier,
                            result.training_designs,
                            resolution=interpolation_points,
                            facecolor=item_color(3),
                            alpha=0.3,
                            label="predicted good-design boundary",
                        )
                        title = f"{label}: predicted boundary"
                    else:
                        for level, color, text in (
                            (inner_radius, item_color(0), "predicted inner boundary"),
                            (outer_radius, item_color(1), "predicted outer boundary"),
                        ):
                            plot_surrogate_boundary(
                                axes,
                                models[method],
                                level,
                                interpolation_points=interpolation_points,
                                color=color,
                                alpha=0.3,
                                label=text,
                            )
                        title = f"{label}: predicted boundary"
                    axes.set_xlabel("$x_1$")
                    axes.set_ylabel("$x_2$")
                    axes.set_zlabel("$x_3$")
                    # Box sides in proportion to the data ranges give the three axes one scale, as
                    # set_aspect("equal") does. The zoom of 0.85 keeps the 3-D axis labels, which
                    # Matplotlib leaves out of the layout, inside the square figure.
                    axes.set_box_aspect(
                        np.ptp([axes.get_xlim(), axes.get_ylim(), axes.get_zlim()], axis=1),
                        zoom=0.85,
                    )
                    axes.set_title(title)
                    figure.legend(loc="outside upper center", ncols=1, frameon=False)
                    if folder is not None:
                        save_figure(figure, folder / f"{method}_{kind}.png")
        except BaseException:
            # A figure that fails to draw or save does not stay open.
            for figure in figures:
                plt.close(figure)
            raise
    return figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Train and validate four surrogates of a hollow sphere, record the run below "
            "RESULTS in the current folder, and show the figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run 4 top-down iterations and 2,000 validation designs instead of the full study",
    )
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the trainings run.
    logging.basicConfig(level=logging.INFO)
    run(
        **(FAST_FIRST_RUN if arguments.fast_first_run else {}),
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
