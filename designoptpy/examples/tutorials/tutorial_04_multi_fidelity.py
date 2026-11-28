# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 04: compare box searches with the true model, a surrogate, and both together.

The problem. Three design variables lie in ``[-6, 6]``. The system function is the distance
``d = |x|`` of a design from the origin, the system function idea of tutorial 01. A design
is good when ``d <= 5``, so the good designs fill a ball. The largest axis-aligned box in the
ball is the cube whose corners lie on the sphere: half-width ``5 / sqrt(3)`` (about 2.887),
side ``10 / sqrt(3)`` (about 5.774), and volume ``(10 / sqrt(3))**3`` (about 192.45). It is
the analytical reference of every returned box.

The steps:

1. Train a surrogate of the distance: active learning near the limit ``d = 5`` (default), or
   one Latin hypercube sample.
2. Calibrate an uncertainty threshold of the surrogate with true-model checks
   (``find_uncertainty_score``).
3. Build three evaluators: high fidelity (the true model), low fidelity (the surrogate only),
   and multi-fidelity (the surrogate, with the uncertain rows replaced by true-model rows).
4. Run box Solution Space Optimization (SSO) from ``[3, 0, 0]`` with each evaluator, with the
   same options and the same random state.
5. Count the true-model evaluations of each method, and compare each box with the
   analytical cube on new uniform validation designs.

A call of :func:`run`, and also direct execution, prints one line as each stage starts, the
cost table, and the comparison table. It records the console output in a new
``RESULTS/tutorial_04_multi_fidelity/<timestamp>`` folder below the current folder, saves the
figures ``boxes.png`` (the three boxes, the sphere, and the cube in 3-D) and
``projections.png`` (their outlines in the three coordinate planes), writes ``Results.json``
(the settings, the cost counts, the calibration, the three search records, and the comparison
rows in one strict JSON file), and then shows the figures. ``results_folder=None``, or the
script option ``--no-save``, writes no file. The default run
trains with one million candidates per acquisition, so it takes some time;
``run(**FAST_FIRST_RUN)`` and the script option ``--fast-first-run`` run short settings.

Theory, in eight parts:

1. Evaluators. An evaluator turns designs into requirement deficits; a deficit at or below
   zero satisfies the requirement. High fidelity is the expensive true model. Low fidelity is
   the cheap surrogate. Multi-fidelity evaluation predicts every row with the surrogate and
   replaces the selected rows with true-model rows (``MultiFidelityEvaluator``). A small
   worked example of the selection rule: with the approximate model ``0.9 * |x|**2``, the
   requirement ``|x|**2 <= 1``, and the score threshold 0.15, the far design ``[2, 0]`` keeps
   its approximate deficit ``0.9 * 4 - 1 = 2.6`` with the correct label, while the boundary
   design ``[1.02, 0]``, whose approximate deficit lies inside the threshold, is corrected.
2. Calibration. ``find_uncertainty_score`` draws candidate designs in a region, sorts them by
   their absolute predicted score, checks evenly spaced ranks with the true model, and
   returns the largest absolute predicted score of a checked design with a wrong label: the
   threshold. The threshold depends on the largest wrong-label score, not on the number of
   wrong labels. The default region is the box around the good training designs, extended
   toward the nearest bad ones. The design space ``[-6, 6]**3`` as the region checks every
   place that the searches can sample, but it puts fewer candidates near the boundary, so
   calibration can observe fewer errors and return a smaller threshold. A smaller threshold
   sends fewer queries to high fidelity: it saves evaluations but leaves more uncertain
   predictions unchecked. When calibration observes no error, the threshold is unavailable,
   and the conservative policy sends every query to high fidelity.
3. Common random numbers. The three searches start from the same random-generator state, so
   they draw the same numbers as long as they make the same decisions. Their differences then
   come from the evaluators, not from sampling luck. The validation draws continue the
   generator of the multi-fidelity search after all searches, so they cannot change them.
4. Costs. A true-model evaluation is one design row sent to the distance function by a
   method. The high-fidelity search evaluates every design of its run:
   ``2 * iterations * number_samples = 2 * 30 * 100 = 6000`` by default. The low-fidelity
   search costs only its training: ``10 + 30 = 40`` designs. The multi-fidelity search costs
   training, calibration, and the replaced predictions. The validation designs are a check of
   the result and never count as a cost. Each search result also counts its evaluated rows
   (``operation_summary.total_evaluations``), but that total counts the rows sent to the
   search's own evaluator. Only for the high-fidelity search are they true-model rows, so the
   lesson counts the true-model rows itself with a counting true model.
5. Comparison. A box larger than the analytical cube must contain bad designs, so a larger box
   is not a better box. The sampled purity, the fraction of good validation designs, is a
   check whose evaluations are not a method cost.
6. A linear surrogate (``surrogate_degree=1``) cannot follow the curved boundary. The
   surrogate-only box can then shrink strongly, calibration observes errors, and
   multi-fidelity evaluation recovers a box near the high-fidelity box, but it needs many more
   true-model evaluations; its total can exceed the high-fidelity run.
7. Training methods. Active learning gathers designs where the labels change. A Latin
   hypercube fills the space evenly, with one design per interval of each coordinate, but it
   puts most designs far from the boundary. The default counts match (40 = 10 + 30), but the
   training draws other random numbers, so the searches start from another state, and one
   seed does not separate the method effect from sampling variation.
8. Surrogate models. A polynomial of total degree ``p`` in three variables has
   ``(p + 1)(p + 2)(p + 3) / 6`` coefficients: 10 for ``p = 2`` and 4 for ``p = 1``. The
   cascade-forward network has one hidden layer of 10 neurons, and every layer also receives
   the inputs (cascade connections), so it holds a linear map of the inputs plus 10 nonlinear
   neurons. Its iterative weight training from random initial weights (L-BFGS-B) is much
   slower than a polynomial fit.

Limits: an error-free calibration does not prove the untested predictions. The selection
policy decides the savings and the remaining risk.

Measured with the default call (seed 4) on one development computer: training evaluated 40
designs; calibration observed 45 wrong labels in 500 checked designs and returned the score
threshold 0.167. The high-fidelity box has the volume ratio 1.12 and the sampled purity 0.9989
(6000 true-model evaluations). The low-fidelity box has the ratio 1.54 and the purity 0.974
(40 evaluations). The multi-fidelity box has the ratio 1.21 and the purity 0.9977 (1512
evaluations: 40 + 500 + 972 replaced predictions). All three searches ended with
``consolidation-complete``. The run took about 25 s without figures on a loaded computer,
most of it in the active learning with one million candidates per acquisition.

Interactive path (from a Python session started in ``designoptpy``)::

    from examples.tutorials.tutorial_04_multi_fidelity import FAST_FIRST_RUN, run
    import numpy as np
    from designoptpy.core.geometry import Box

    result = run(**FAST_FIRST_RUN)
    result.reference_comparison
    result.multi_fidelity.termination_reason
    result.surrogate.predict(np.array([[3.0, 0.0, 0.0]])).mean
    run(surrogate_degree=1)
    run(training_method="latin-hypercube")
    run(calibration_region=Box(np.full(3, -6.0), np.full(3, 6.0)))
    run(surrogate_model="cascade-forward-network")
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, TypedDict, cast

import numpy as np

from designoptpy.core import CallableMapping
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import copy_generator, latin_hypercube_sample
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    FastForwardEvaluator,
    MappingEvaluator,
    MultiFidelityEvaluator,
    estimate_solution_space_purity,
    optimize_box,
    score_threshold_decision,
)
from designoptpy.surrogate import (
    CascadeForwardSurrogate,
    PolynomialSurrogate,
    SurrogateModel,
    TopDownActiveLearningResult,
    UncertaintyScoreSearchResult,
    find_uncertainty_score,
    train_top_down_mapping,
)

if TYPE_CHECKING or __package__:
    from ._lesson_records import bounds_record, box_search_record, seed_record
else:
    from _lesson_records import bounds_record, box_search_record, seed_record

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.axes3d import Axes3D

#: Lower bounds of the three design variables.
DESIGN_LOWER: Final = np.full(3, -6.0)
#: Upper bounds of the three design variables.
DESIGN_UPPER: Final = np.full(3, 6.0)
#: Largest good distance from the origin: the radius of the ball.
UPPER_LIMIT: Final = 5.0
#: Starting design of every box search.
INITIAL_DESIGN: Final = np.array([3.0, 0.0, 0.0])
#: Half-width of the largest cube in the ball: its corner lies on the sphere.
ANALYTICAL_HALF_WIDTH: Final = UPPER_LIMIT / np.sqrt(3.0)

type SurrogateModelName = Literal["polynomial", "cascade-forward-network"]
type TrainingMethod = Literal["active-learning", "latin-hypercube"]


class _FastFirstRun(TypedDict, total=False):
    """Keywords of the short first run of :func:`run`; an empty mapping keeps the defaults."""

    iterations: int
    candidate_count: int
    validation_sample_count: int


#: Short settings for a first run: 5 iterations of training and of each search phase,
#: 100000 candidates per acquisition, and 10000 validation designs per box. Smaller settings
#: reduce work and can change solution quality.
FAST_FIRST_RUN: Final[_FastFirstRun] = {
    "iterations": 5,
    "candidate_count": 100_000,
    "validation_sample_count": 10_000,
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


@dataclass
class TrueModelCounter:
    """Count the design rows that a method sends to the expensive true model.

    Calling the counter returns the distances of the designs and adds their row count to
    ``rows``. The lesson passes this counter to training, calibration, and the searches, and
    reads the change of ``rows`` around each stage as the cost of that stage. Validation uses
    the uncounted :func:`distance_from_center`, because validation checks a result and is not
    a method cost.

    Attributes
    ----------
    rows : int, default=0
        Number of design rows evaluated so far.
    """

    rows: int = 0

    def __call__(self, designs: FloatArray) -> FloatArray:
        """Return the distances of the designs and count their rows.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, 3)
            Finite real designs, one per row.

        Returns
        -------
        ndarray of shape (n_samples, 1)
            Distances from the origin.
        """
        self.rows += int(designs.shape[0])
        return distance_from_center(designs)


@dataclass(frozen=True, slots=True, eq=False)
class ReferenceComparison(ImmutableArrayRecord):
    """Compare one returned box with the analytical cube on new validation designs.

    Attributes
    ----------
    name : str
        ``"High fidelity"``, ``"Low fidelity"``, or ``"Multi-fidelity"``.
    volume : float
        Product of the box widths, nonnegative. A zero-width box has volume 0.
    reference_volume : float
        Volume of the analytical cube, ``(10 / sqrt(3))**3``.
    volume_ratio : float
        ``volume / reference_volume``. A ratio above 1 proves that the box holds bad designs.
    purity : float or None
        Fraction of the validation designs in the box that are good, in ``[0, 1]``
        (``SolutionSpacePurityEstimate.empirical_purity``). None when no validation design
        entered the box.
    purity_interval : tuple of float or None
        95 percent Wilson interval of the purity
        (``SolutionSpacePurityEstimate.purity_interval``), or None like ``purity``.
    validation_sample_count : int
        Number of uniform validation designs drawn in the box.
    """

    name: str
    volume: float
    reference_volume: float
    volume_ratio: float
    purity: float | None
    purity_interval: tuple[float, float] | None
    validation_sample_count: int


@dataclass(frozen=True, slots=True, eq=False)
class MultiFidelityLessonResult(ImmutableArrayRecord):
    """Store the surrogate, the calibration, the three searches, their costs, and the checks.

    Every cost counts true-model rows (``TrueModelCounter``). Validation rows never count.

    Attributes
    ----------
    surrogate : SurrogateModel
        Trained surrogate of the distance.
    surrogate_degree : int or None
        Total degree of the polynomial surrogate; None for the network.
    training_designs : ndarray of shape (n_training, 3)
        Designs that the surrogate fitted.
    training_measures : ndarray of shape (n_training, 1)
        Their true distances.
    active_learning : TopDownActiveLearningResult or None
        Active-learning record; None for the Latin hypercube.
    score_threshold : float or None
        Calibrated score threshold; None when calibration observed no error.
    calibration : UncertaintyScoreSearchResult
        Calibration evidence: status, checked rows, error count, and checked batches.
    high_fidelity, low_fidelity, multi_fidelity : BoxOptimizationResult
        The three box searches.
    analytical_box : Box
        The largest cube in the ball.
    training_evaluations : int
        True-model rows of the training.
    calibration_evaluations : int
        True-model rows of the calibration; equals ``calibration.tested_rows``.
    high_fidelity_evaluations : int
        True-model rows of the high-fidelity search.
    replaced_evaluations : int
        Rows that the multi-fidelity search sent to the true model.
    multi_fidelity_evaluations : int
        ``training_evaluations + calibration_evaluations + replaced_evaluations``.
    reference_comparison : tuple of ReferenceComparison
        One row per box: high fidelity, low fidelity, and multi-fidelity, in this order.
    elapsed_seconds : float
        Wall-clock time of the run after the input checks, through the figure saving.
    """

    surrogate: SurrogateModel = field(metadata={"immutable": "opaque"})
    surrogate_degree: int | None
    training_designs: FloatArray
    training_measures: FloatArray
    active_learning: TopDownActiveLearningResult | None
    score_threshold: float | None
    calibration: UncertaintyScoreSearchResult
    high_fidelity: BoxOptimizationResult
    low_fidelity: BoxOptimizationResult
    multi_fidelity: BoxOptimizationResult
    analytical_box: Box
    training_evaluations: int
    calibration_evaluations: int
    high_fidelity_evaluations: int
    replaced_evaluations: int
    multi_fidelity_evaluations: int
    reference_comparison: tuple[ReferenceComparison, ...]
    elapsed_seconds: float


def _surrogate_factory(
    degree: int | None,
) -> tuple[Callable[..., SurrogateModel], Mapping[str, object]]:
    """Return the model factory of the surrogate and its keywords.

    Parameters
    ----------
    degree : int or None
        Positive total degree of the polynomial; None selects the cascade-forward network.

    Returns
    -------
    tuple of (callable, mapping)
        ``PolynomialSurrogate`` with ``{"degree": degree}``, or ``CascadeForwardSurrogate``
        with no keywords (one hidden layer of 10 neurons). Training and active learning call
        the factory with these keywords, so every fit uses the same model class.
    """
    if degree is None:
        return CascadeForwardSurrogate, {}
    return PolynomialSurrogate, {"degree": degree}


def _model_description(surrogate_model: SurrogateModelName, degree: int | None) -> str:
    """Return the printed name of the surrogate.

    Parameters
    ----------
    surrogate_model : {"polynomial", "cascade-forward-network"}
        Model class.
    degree : int or None
        Polynomial degree; None for the network.

    Returns
    -------
    str
        ``"quadratic polynomial"``, ``"linear polynomial"``, ``"polynomial of degree <p>"``,
        or ``"cascade-forward network"``.
    """
    if surrogate_model == "cascade-forward-network":
        return "cascade-forward network"
    return {1: "linear polynomial", 2: "quadratic polynomial"}.get(
        cast(int, degree), f"polynomial of degree {degree}"
    )


def _print_reference_comparison(
    rows: tuple[ReferenceComparison, ...], validation_sample_count: int
) -> None:
    """Print the size and sampled purity of each box beside the analytical reference.

    Parameters
    ----------
    rows : tuple of ReferenceComparison
        One row per box.
    validation_sample_count : int
        Number of uniform validation designs per box, for the heading.

    Returns
    -------
    None
        The function prints the table.

    Notes
    -----
    A missing purity or interval prints ``unavailable`` instead of a number.
    """
    print(
        f"Size and sampled purity of the result ({validation_sample_count} uniform validation "
        "samples per region)",
        flush=True,
    )
    print(
        f"  {'Region':<28} {'Volume':>10} {'Reference':>10} {'Ratio':>8} {'Purity':>8}  "
        "95% Wilson interval"
    )
    for row in rows:
        purity = "unavailable" if row.purity is None else f"{row.purity:.4f}"
        interval = (
            "unavailable"
            if row.purity_interval is None
            else f"[{row.purity_interval[0]:.4f}, {row.purity_interval[1]:.4f}]"
        )
        print(
            f"  {row.name:<28} {row.volume:10.4g} {row.reference_volume:10.4g} "
            f"{row.volume_ratio:8.3f} {purity:>8}  {interval}"
        )
    print(
        "  Ratio is the volume divided by the analytical reference volume. A ratio above 1 "
        "means that the region contains bad designs, even when its sampled purity is close to 1.",
        flush=True,
    )


def _draw_boxes(
    searches: tuple[tuple[str, Box, str], ...],
    analytical_box: Box,
    comparison: tuple[ReferenceComparison, ...],
) -> Figure:
    """Draw the three boxes, the sphere ``r = 5``, and the analytical cube in 3-D.

    Parameters
    ----------
    searches : tuple of (str, Box, str)
        Legend name, returned box, and item color of each search, in table order.
    analytical_box : Box
        The analytical cube, drawn with neutral dashed edges and no fill.
    comparison : tuple of ReferenceComparison
        Comparison rows in the order of ``searches``, for the sampled purity in the legend.

    Returns
    -------
    Figure
        A pyplot figure with one 3-D axes. The caller saves, shows, and closes it. The figure
        is closed when drawing fails.

    Notes
    -----
    The colors tell the searches apart without a good or bad meaning (item colors); the
    sphere and the cube are references (neutral grey). Call it inside ``figure_style()``.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.geometry import plot_sphere_3d
    from designoptpy.core.plotting.style import NEUTRAL_COLOR
    from designoptpy.sso.plotting import plot_box

    # The legend stands beside the three-dimensional view, so the figure is wider than a
    # square and the view keeps a square region of its own.
    figure = plt.figure(figsize=(8.4, 6.4))
    try:
        axes = cast("Axes3D", figure.add_subplot(projection="3d"))
        plot_sphere_3d(
            axes,
            np.zeros(3),
            UPPER_LIMIT,
            number_points=40,
            color=NEUTRAL_COLOR,
            alpha=0.1,
            linewidth=0.0,
            label="sphere r = 5",
        )
        for (name, box, color), row in zip(searches, comparison, strict=True):
            purity = "unavailable" if row.purity is None else f"{row.purity:.3f}"
            plot_box(
                axes,
                box.as_array(),
                color=color,
                alpha=0.1,
                line_width=1.5,
                label=f"{name}; sampled purity {purity}",
            )
        plot_box(
            axes,
            analytical_box.as_array(),
            color=NEUTRAL_COLOR,
            alpha=0.0,
            line_width=1.5,
            linestyles="--",
            label="analytical cube",
        )
        axes.set_xlim(-6.0, 6.0)
        axes.set_ylim(-6.0, 6.0)
        axes.set_zlim(-6.0, 6.0)
        axes.set_box_aspect((1.0, 1.0, 1.0))
        axes.set_xlabel("$x_1$")
        axes.set_ylabel("$x_2$")
        axes.set_zlabel("$x_3$")
        axes.minorticks_on()
        axes.set_title(
            "Radius-five sphere: exact, surrogate, and multi-fidelity boxes\n"
            "purity: sampled fraction of good designs",
            fontweight="normal",
        )
        figure.legend(loc="outside right center", frameon=False)
    except BaseException:
        plt.close(figure)
        raise
    return figure


def _draw_projections(searches: tuple[tuple[str, Box, str], ...], analytical_box: Box) -> Figure:
    """Draw the outlines of the three boxes and the cube in the three coordinate planes.

    Parameters
    ----------
    searches : tuple of (str, Box, str)
        Legend name, returned box, and item color of each search, in table order.
    analytical_box : Box
        The analytical cube, drawn as a neutral dashed outline.

    Returns
    -------
    Figure
        A pyplot figure with a 2-by-2 grid: the pairs ``[x1, x2]``, ``[x1, x3]``, and
        ``[x2, x3]`` in the upper left, upper right, and lower right tiles, and the legend in
        the lower left tile. The caller saves, shows, and closes it. The figure is closed when
        drawing fails.

    Notes
    -----
    Every tile has the limits ``[-4, 4]``, so the cube of half-width about 2.89 and the boxes
    around it fill most of the tile. Call it inside ``figure_style()``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from designoptpy.core.plotting.style import NEUTRAL_COLOR
    from designoptpy.sso.plotting import plot_box

    figure = plt.figure(figsize=(6.4, 6.4))
    try:
        tiles = figure.subplots(2, 2)
        for (row, column), (first, second) in zip(
            ((0, 0), (0, 1), (1, 1)), ((0, 1), (0, 2), (1, 2)), strict=True
        ):
            tile = tiles[row, column]
            for name, box, color in searches:
                plot_box(tile, box.as_array(), dimensions=(first, second), color=color, label=name)
            plot_box(
                tile,
                analytical_box.as_array(),
                dimensions=(first, second),
                color=NEUTRAL_COLOR,
                line_width=1.5,
                linestyle="--",
                label="analytical cube",
            )
            tile.set_xlim(-4.0, 4.0)
            tile.set_ylim(-4.0, 4.0)
            tile.set_xlabel(f"$x_{first + 1}$")
            tile.set_ylabel(f"$x_{second + 1}$")
            tile.minorticks_on()
        legend_tile = tiles[1, 0]
        legend_tile.axis("off")
        handles = [
            Line2D([], [], color=color, linewidth=2.0, label=name) for name, _, color in searches
        ]
        handles.append(
            Line2D(
                [], [], color=NEUTRAL_COLOR, linewidth=1.5, linestyle="--", label="analytical cube"
            )
        )
        legend_tile.legend(handles=handles, loc="center", frameon=False)
    except BaseException:
        plt.close(figure)
        raise
    return figure


def run(
    *,
    rng: np.random.Generator | int | None = 4,
    surrogate_model: SurrogateModelName = "polynomial",
    surrogate_degree: int | None = None,
    training_method: TrainingMethod = "active-learning",
    training_sample_count: int = 40,
    iterations: int = 30,
    candidate_count: int = 1_000_000,
    number_samples: int = 100,
    growth_rate: float = 0.2,
    calibration_candidate_count: int = 2_000,
    calibration_maximum_evaluations: int = 500,
    calibration_batch_size: int = 64,
    calibration_region: Box | None = None,
    validation_sample_count: int = 100_000,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MultiFidelityLessonResult:
    """Train a surrogate, calibrate it, and compare three box searches and their costs.

    The function trains the surrogate, calibrates its score threshold, and runs box SSO from
    ``[3, 0, 0]`` three times from one random state: with the true model, with the surrogate
    only, and with multi-fidelity evaluation. It prints the true-model cost of each method
    and compares each box with the analytical cube on new uniform validation designs.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None, default=4
        Random generator of the whole lesson, integer seed, or None for fresh entropy. It is
        converted once with ``numpy.random.default_rng``. A supplied generator advances. The
        draws come in this order: training, calibration, and then one saved state that each
        search starts from; the validation continues the generator of the multi-fidelity
        search.
    surrogate_model : {"polynomial", "cascade-forward-network"}, default="polynomial"
        ``PolynomialSurrogate`` of total degree ``surrogate_degree``, or
        ``CascadeForwardSurrogate`` (one hidden layer of 10 neurons). Names follow the
        choice-name rule of :mod:`designoptpy.core.choices`.
    surrogate_degree : int or None, default=None
        Positive total degree of the polynomial. None means 2 for the polynomial and not
        applicable for the network; an integer with the network is an input error.
    training_method : {"active-learning", "latin-hypercube"}, default="active-learning"
        Top-down point-prediction active learning near the limit ``d = 5`` (10 initial
        designs and ``iterations`` rounds of one design), or one Latin hypercube sample of
        ``training_sample_count`` designs, evaluated and fitted once.
    training_sample_count : int, default=40
        Positive number of Latin hypercube designs. Only the Latin hypercube uses it.
    iterations : int, default=30
        Positive number of active-learning rounds, and of the exploration and of the
        consolidation iterations of each search.
    candidate_count : int, default=1000000
        Positive number of random candidates of each active-learning request.
    number_samples : int, default=100
        Positive number of designs per search iteration.
    growth_rate : float, default=0.2
        Nonnegative finite initial growth rate of the searches; adaptive growth then changes it.
    calibration_candidate_count : int, default=2000
        Positive number of calibration candidates.
    calibration_maximum_evaluations : int, default=500
        Positive largest number of calibration designs checked with the true model.
    calibration_batch_size : int, default=64
        Positive largest number of calibration designs per true-model call.
    calibration_region : Box or None, default=None
        Three-variable box of the calibration candidates. None uses the box around the good
        training designs (the default of ``find_uncertainty_score``).
    validation_sample_count : int, default=100000
        Positive number of uniform validation designs drawn in each box.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_04_multi_fidelity/<timestamp>``. A relative path starts
        at the current folder. The run folder holds ``Console Output.txt``, a copy of the
        console output, the figures ``boxes.png`` and ``projections.png``, Portable Network
        Graphics (PNG) files, and ``Results.json``, the settings, the cost counts, the
        calibration, the three search records, and the comparison rows. None writes no file.
        Source files are never copied.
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
    MultiFidelityLessonResult
        The surrogate and its training, the calibration, the three searches, the analytical
        box, the four cost counts, the comparison rows, and the elapsed time.

    Raises
    ------
    ValueError
        If a name is not one of its choices, if ``surrogate_degree`` is given with the
        network, if a count is below one, if ``growth_rate`` is negative or not finite, or if
        ``calibration_region`` is not a three-variable box.
    TypeError
        If a count or the degree is not an integer, or ``growth_rate`` is not a real number.

    Notes
    -----
    Every input is checked before the run folder is created, so an invalid input writes no
    file. The search options are the same for every search: fixed iteration counts in both
    phases, adaptive growth, and the saved evaluated samples and evaluation metadata. A
    zero-volume box, possible with a linear surrogate, is valid: its ratio is 0, and its
    purity is still estimated. With ``results_folder=None`` and both figure options false,
    no figure is drawn and Matplotlib is not imported. A figure that fails to draw or save is
    closed before the error propagates.
    """
    surrogate_model = parse_choice(
        surrogate_model, ("polynomial", "cascade-forward-network"), name="surrogate_model"
    )
    if surrogate_model == "polynomial":
        degree: int | None = (
            2
            if surrogate_degree is None
            else validate_integer(surrogate_degree, "surrogate_degree", minimum=1)
        )
    elif surrogate_degree is not None:
        raise ValueError(
            "surrogate_degree applies only to surrogate_model='polynomial'; omit it for "
            "surrogate_model='cascade-forward-network'"
        )
    else:
        degree = None
    training_method = parse_choice(
        training_method, ("active-learning", "latin-hypercube"), name="training_method"
    )
    counts = {
        "training_sample_count": training_sample_count,
        "iterations": iterations,
        "candidate_count": candidate_count,
        "number_samples": number_samples,
        "calibration_candidate_count": calibration_candidate_count,
        "calibration_maximum_evaluations": calibration_maximum_evaluations,
        "calibration_batch_size": calibration_batch_size,
        "validation_sample_count": validation_sample_count,
    }
    for name, value in counts.items():
        validate_integer(value, name, minimum=1)
    if isinstance(growth_rate, (bool, np.bool_)) or not isinstance(
        growth_rate, (int, float, np.integer, np.floating)
    ):
        raise TypeError("growth_rate must be a real number")
    if not np.isfinite(growth_rate) or growth_rate < 0.0:
        raise ValueError("growth_rate must be nonnegative and finite")
    if calibration_region is not None and (
        not isinstance(calibration_region, Box) or calibration_region.lower.shape != (3,)
    ):
        raise ValueError("calibration_region must be a three-variable Box or None")
    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_04_multi_fidelity", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        start = time.perf_counter()
        # The counter is the only way to the true model, so its row count is the cost.
        counter = TrueModelCounter()
        design_space = Box(DESIGN_LOWER, DESIGN_UPPER)
        factory, options = _surrogate_factory(degree)
        model_name = _model_description(surrogate_model, degree)

        # Step 1: training. Its cost is the change of the counter.
        before = counter.rows
        active_learning: TopDownActiveLearningResult | None = None
        if training_method == "latin-hypercube":
            print(
                f"Training: Latin hypercube of {training_sample_count} designs, {model_name}.",
                flush=True,
            )
            training_designs = latin_hypercube_sample(
                design_space, training_sample_count, rng=generator
            )
            training_measures = counter(training_designs)
            surrogate: SurrogateModel = factory(**options).fit(training_designs, training_measures)
        else:
            print(
                f"Training: active learning, 10 initial designs and {iterations} iterations, "
                f"{model_name}.",
                flush=True,
            )
            # One finite limit (d <= 5), so each round requests one design near it.
            active_learning = train_top_down_mapping(
                CallableMapping(counter),
                DESIGN_LOWER,
                DESIGN_UPPER,
                None,
                UPPER_LIMIT,
                model_type="point-prediction",
                model_factory=factory,
                model_options=options,
                iterations=iterations,
                point_candidate_count=candidate_count,
                rng=generator,
            )
            if active_learning.model is None:
                raise RuntimeError("active learning must return a fitted model")
            surrogate = active_learning.model
            training_designs = active_learning.design_samples
            training_measures = active_learning.measures
        training_evaluations = counter.rows - before

        # Step 2: calibration. The threshold is the largest absolute predicted score of a
        # checked design with a wrong label.
        print(
            f"Calibration: up to {calibration_maximum_evaluations} checked designs from "
            f"{calibration_candidate_count} candidates.",
            flush=True,
        )
        before = counter.rows
        calibration = find_uncertainty_score(
            CallableMapping(counter),
            surrogate,
            -np.inf,
            UPPER_LIMIT,
            number_candidate_samples=calibration_candidate_count,
            maximum_evaluations=calibration_maximum_evaluations,
            evaluation_batch_size=calibration_batch_size,
            validation_region=calibration_region,
            rng=generator,
        )
        calibration_evaluations = counter.rows - before
        if calibration.status == "NoErrorsObserved":
            print(
                f"Calibration observed no label errors in {calibration.tested_rows} checked "
                "designs. The threshold is unavailable; conservative selection uses high "
                "fidelity for every query.",
                flush=True,
            )
        else:
            print(
                f"Calibration observed {calibration.error_count} label errors in "
                f"{calibration.tested_rows} checked designs; the score threshold is "
                f"{calibration.threshold:.4g}.",
                flush=True,
            )

        # Step 3: the three evaluators share the upper limit 5, so the surrogate deficits,
        # the true deficits, and the calibration scores have one normalization.
        high = MappingEvaluator(counter, performance_upper=UPPER_LIMIT)
        low = FastForwardEvaluator(performance_model=surrogate, performance_upper=UPPER_LIMIT)
        # A row goes to high fidelity when its absolute predicted score is at most the
        # threshold. Without an observed error, the conservative policy sends every row.
        multi = MultiFidelityEvaluator(
            low,
            high,
            partial(
                score_threshold_decision,
                performance_threshold=calibration.threshold,
                performance_calibration_status=calibration.status,
                no_errors_observed_policy="conservative",
            ),
        )

        # Step 4: three searches with the same options from the same random state (common
        # random numbers).
        search_options = BoxSsoOptions(
            number_samples=number_samples,
            growth_rate=growth_rate,
            adaptive_growth=True,
            maximum_exploration_iterations=iterations,
            maximum_consolidation_iterations=iterations,
            fixed_exploration_iterations=True,
            fixed_consolidation_iterations=True,
            save_evaluated_samples=True,
            save_evaluation_metadata=True,
        )
        initial_box = Box(INITIAL_DESIGN, INITIAL_DESIGN)
        state = copy_generator(generator)
        print("High-fidelity search: box SSO with the true model.", flush=True)
        before = counter.rows
        high_fidelity = optimize_box(
            high, initial_box, design_space, options=search_options, rng=copy_generator(state)
        )
        high_fidelity_evaluations = counter.rows - before
        print("Low-fidelity search: box SSO with the surrogate only.", flush=True)
        low_fidelity = optimize_box(
            low, initial_box, design_space, options=search_options, rng=copy_generator(state)
        )
        print("Multi-fidelity search: box SSO with calibrated replacement.", flush=True)
        # The validation continues this generator after the search.
        validation_generator = copy_generator(state)
        before = counter.rows
        multi_fidelity = optimize_box(
            multi, initial_box, design_space, options=search_options, rng=validation_generator
        )
        replaced_evaluations = counter.rows - before
        multi_fidelity_evaluations = (
            training_evaluations + calibration_evaluations + replaced_evaluations
        )

        # Step 5: the costs in separate categories before their total.
        print("=" * 80)
        print(f"{'High fidelity':>14} - true-model evaluations = {high_fidelity_evaluations}")
        print(f"{'Low fidelity':>14} - true-model evaluations = {training_evaluations}")
        print(
            f"{'Multi-fidelity':>14} - true-model evaluations = {training_evaluations} + "
            f"{calibration_evaluations} + {replaced_evaluations} = {multi_fidelity_evaluations}",
            flush=True,
        )

        # Step 6: compare each box with the analytical cube on new validation designs. The
        # true model labels them without the counter: validation is not a method cost.
        analytical_box = Box(np.full(3, -ANALYTICAL_HALF_WIDTH), np.full(3, ANALYTICAL_HALF_WIDTH))
        reference_volume = float(np.prod(analytical_box.upper - analytical_box.lower))
        truth = MappingEvaluator(distance_from_center, performance_upper=UPPER_LIMIT)
        comparison: list[ReferenceComparison] = []
        searches = (
            ("High fidelity", high_fidelity),
            ("Low fidelity", low_fidelity),
            ("Multi-fidelity", multi_fidelity),
        )
        for name, search in searches:
            box = search.candidate_box
            estimate = estimate_solution_space_purity(
                truth, box, box, validation_sample_count, rng=validation_generator
            )
            volume = float(np.prod(box.upper - box.lower))
            comparison.append(
                ReferenceComparison(
                    name=name,
                    volume=volume,
                    reference_volume=reference_volume,
                    volume_ratio=volume / reference_volume,
                    purity=None if estimate is None else estimate.empirical_purity,
                    purity_interval=None if estimate is None else estimate.purity_interval,
                    validation_sample_count=validation_sample_count,
                )
            )
        reference_comparison = tuple(comparison)
        _print_reference_comparison(reference_comparison, validation_sample_count)

        # Step 7: the figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_style, item_color

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff(), plt.rc_context(figure_style()):
                # Item colors: high fidelity blue, low fidelity yellow, multi-fidelity cyan.
                boxes = (
                    ("high fidelity", high_fidelity.candidate_box, item_color(0)),
                    ("low fidelity", low_fidelity.candidate_box, item_color(2)),
                    ("multi-fidelity", multi_fidelity.candidate_box, item_color(1)),
                )
                try:
                    figures.append(_draw_boxes(boxes, analytical_box, reference_comparison))
                    figures.append(_draw_projections(boxes, analytical_box))
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figures[0], archive.path / "boxes.png")
                        save_figure(figures[1], archive.path / "projections.png")
                except BaseException:
                    # Figures that fail to draw or save do not stay open.
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed_seconds = time.perf_counter() - start
        print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)
        # Step 8: the results file of a saved run. The calibration status text differs
        # between DesignOptPy and DesignOptRs, so the file holds the Boolean errors_observed.
        # The training designs and the models stay in the returned record.
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="tutorial_04_multi_fidelity",
                elapsed_seconds=elapsed_seconds,
                settings={
                    "seed": seed_record(rng),
                    "surrogate_model": surrogate_model,
                    "surrogate_degree": degree,
                    "training_method": training_method,
                    "training_sample_count": int(training_sample_count),
                    "iterations": int(iterations),
                    "candidate_count": int(candidate_count),
                    "number_samples": int(number_samples),
                    "growth_rate": float(growth_rate),
                    "calibration_candidate_count": int(calibration_candidate_count),
                    "calibration_maximum_evaluations": int(calibration_maximum_evaluations),
                    "calibration_batch_size": int(calibration_batch_size),
                    "calibration_region": (
                        None if calibration_region is None else bounds_record(calibration_region)
                    ),
                    "validation_sample_count": int(validation_sample_count),
                },
                results={
                    "training_evaluations": training_evaluations,
                    "calibration_evaluations": calibration_evaluations,
                    "high_fidelity_evaluations": high_fidelity_evaluations,
                    "replaced_evaluations": replaced_evaluations,
                    "multi_fidelity_evaluations": multi_fidelity_evaluations,
                    "calibration": {
                        "errors_observed": calibration.status == "ObservedErrors",
                        "score_threshold": calibration.threshold,
                        "tested_rows": calibration.tested_rows,
                        "error_count": calibration.error_count,
                        "sampling_box": bounds_record(calibration.sampling_box),
                    },
                    "analytical_box": bounds_record(analytical_box),
                    "searches": {
                        "high_fidelity": box_search_record(high_fidelity),
                        "low_fidelity": box_search_record(low_fidelity),
                        "multi_fidelity": box_search_record(multi_fidelity),
                    },
                    "comparison": [
                        {
                            "name": row.name,
                            "volume": row.volume,
                            "reference_volume": row.reference_volume,
                            "volume_ratio": row.volume_ratio,
                            "purity": row.purity,
                            "purity_interval": (
                                None if row.purity_interval is None else list(row.purity_interval)
                            ),
                            "validation_sample_count": row.validation_sample_count,
                        }
                        for row in reference_comparison
                    ],
                },
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return MultiFidelityLessonResult(
        surrogate=surrogate,
        surrogate_degree=degree,
        training_designs=training_designs,
        training_measures=training_measures,
        active_learning=active_learning,
        score_threshold=calibration.threshold,
        calibration=calibration,
        high_fidelity=high_fidelity,
        low_fidelity=low_fidelity,
        multi_fidelity=multi_fidelity,
        analytical_box=analytical_box,
        training_evaluations=training_evaluations,
        calibration_evaluations=calibration_evaluations,
        high_fidelity_evaluations=high_fidelity_evaluations,
        replaced_evaluations=replaced_evaluations,
        multi_fidelity_evaluations=multi_fidelity_evaluations,
        reference_comparison=reference_comparison,
        elapsed_seconds=elapsed_seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run Tutorial 04, record it below RESULTS in the current folder, and show its figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure files"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure windows")
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the short settings of FAST_FIRST_RUN instead of the full lesson",
    )
    arguments = parser.parse_args()
    settings: _FastFirstRun = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The library writes progress records but adds no log handlers.
    # Display the INFO records of training and of every search iteration while they run.
    logging.basicConfig(level=logging.INFO)
    run(
        **settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
