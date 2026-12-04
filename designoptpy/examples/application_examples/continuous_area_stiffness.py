# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare solution spaces for the varying cross-sectional areas of two parallel bars.

A design row holds sampled cross-sectional areas at equally spaced points of two bars.
:func:`two_bar_continuous_area_stiffness` rebuilds each area distribution, integrates the axial
compliance of each bar, and adds the two bar stiffnesses. The design variables are therefore a
sampled property distribution, not one value per bar. The number of area values per bar sets
the dimension of each component, so the model is a natural many-variable test case for
component solution spaces.

:func:`run` runs a batch study. Each combination of a division count (the number of area values
per bar), a sample count, and a random seed is one run. Each run searches a box solution space
and two component solution spaces, one with planar trimming and one with corner removal. It then
checks each returned region with independent designs drawn inside the region. After each run,
the function prints one progress line and one line per method: the normalized measure, the
termination reason, and the validation purity with its 95 percent Wilson interval. At the end,
it plots the summary figures: the normalized measure of each method against the sample count
for each division count, the tendency of the component measures over the division counts, and
the area distributions of trusses drawn inside a region of the last run of each division count.

The default study has 4 division counts and 5 sample counts, so it holds 20 runs. Each run
searches with 50 exploration and 50 consolidation iterations. The default study is a very long
run; the README of the examples gives its cost relative to the other examples. The 4-division
runs are the most expensive, and corner removal takes most of their time. A fast first run
with the small settings of :data:`FAST_FIRST_RUN` is short; most of it is the figure export::

    from examples.application_examples.continuous_area_stiffness import FAST_FIRST_RUN, run

    study = run(**FAST_FIRST_RUN)
    study.runs[-1].methods[-1].validation

By default, :func:`run` records the study in a new
``RESULTS/continuous_area_stiffness/<timestamp>`` folder below the current folder: the console
output, ``Summary.csv``, ``Results.json``, the summary figures, and the figures of each run; the
figures are saved in PNG and PDF. ``Results.json`` holds the settings and the values of every
run and method. The figures of each run are closed as soon as they are saved. After the run
folder closes, the function shows the summary figures and waits until the user closes their
windows. ``results_folder=None`` writes no file, ``show_figures=False`` opens no window, and
``keep_figures=True`` keeps the summary figures open after the call. Direct execution runs the
default study with these defaults. ``python continuous_area_stiffness.py --fast-first-run`` runs
the small study, and ``--no-save`` and ``--no-show`` turn off the run folder and the windows.
Importing the module runs no search.

Supported numeric domain: ordinary engineering magnitudes in double precision. The formulas use
their plain form. A bar compliance that leaves the positive finite range raises ValueError.
"""

from __future__ import annotations

import argparse
import csv
import functools
import logging
import math
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final, Literal, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator

from designoptpy.core.arrays import ImmutableArrayRecord, as_samples, as_vector
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.plotting.colors import color_palette_tol
from designoptpy.core.plotting.figures import save_print_figure
from designoptpy.core.plotting.style import figure_size
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    CornerRemovalRegion,
    CornerTrimmingOptions,
    LeannessPolicy,
    MappingEvaluator,
    PlanarRegion,
    PlanarTrimmingOptions,
    SamplingControls,
    ShapeType,
    SolutionSpacePurityEstimate,
    TrimmingOrderMode,
    TrimmingPasses,
    estimate_solution_space_purity,
    optimize_box,
    optimize_components,
    sample_individual_feasible,
)
from designoptpy.sso.batch_plotting import plot_sso_comparison_box_component_metrics
from designoptpy.sso.plotting import plot_box_metrics, plot_component_metrics, plot_region
from designoptpy.sso.regions import SamplingLimitError

type FloatArray = NDArray[np.float64]
type MethodName = Literal["box", "planar", "corner"]

#: Methods of the study, in run order: box, planar trimming, and corner removal.
METHODS: Final[tuple[MethodName, ...]] = ("box", "planar", "corner")

# Each method has one label, color, and line marker in every figure.
_METHOD_LABELS: Final[dict[MethodName, str]] = {
    "box": "Box",
    "planar": "Planar trimming",
    "corner": "Corner removal",
}
_METHOD_COLORS: Final[dict[MethodName, tuple[float, float, float]]] = {
    "box": (0.0, 0.0, 0.0),
    "planar": cast(tuple[float, float, float], tuple(color_palette_tol("purple")[0])),
    "corner": cast(tuple[float, float, float], tuple(color_palette_tol("cyan")[0])),
}
_METHOD_MARKERS: Final[dict[MethodName, str]] = {"box": "-x", "planar": "-o", "corner": "-d"}
_METHOD_FOLDERS: Final[dict[MethodName, str]] = {
    "box": "ResultsBox",
    "planar": "ResultsPlanarTrimming",
    "corner": "ResultsCornerRemoval",
}
# The validation generator of a run starts from (seed + offset) % 2**32, so the validation
# draws stay apart from the search draws, which start from the seed itself.
_VALIDATION_SEED_OFFSET: Final[int] = 104_729
# Saved figures use the golden ratio and a height of 8.5 cm.
_FIGURE_SIZE_CM: Final[tuple[float, float]] = ((1.0 + math.sqrt(5.0)) / 2.0 * 8.5, 8.5)
_FIGURE_FORMATS: Final[tuple[str, ...]] = ("png", "pdf")


class ContinuousAreaSettings(TypedDict, total=False):
    """Name the study keywords of :func:`run`.

    Each key is a keyword of :func:`run`, with the same meaning and type. A typed dictionary
    declares the value type of each key, so ``**settings`` passes type-checked keywords. The
    study record :class:`ContinuousAreaStudy` stores every key after the defaults are applied.
    The output keywords ``results_folder``, ``show_figures``, and ``keep_figures`` are not
    keys; the record holds their effect in ``run_folder`` and ``figures``.
    """

    seeds: Sequence[int]
    divisions: Sequence[int]
    bar_lengths: tuple[float, float]
    youngs_moduli: tuple[float, float]
    area_bounds: tuple[float, float]
    interpolation_points: int
    stiffness_lower_factor: float
    stiffness_upper_factor: float
    methods: Sequence[MethodName]
    sample_counts: Sequence[int]
    iterations: int
    growth_rate: float
    minimum_padding: int
    maximum_padding: int
    validation_samples: int
    random_truss_count: int
    case_figures: bool
    logging_level: int | str | None
    workers: int


#: Small settings of a fast first run: one and two area values per bar, 100 samples per
#: iteration, 10 iterations per phase, 100 to 1,000 padding rows, 200 validation draws, and
#: 100 drawn trusses per area figure. The other settings keep their defaults. The smaller
#: budgets reduce the work and can give smaller, less pure regions than the default study.
FAST_FIRST_RUN: Final[ContinuousAreaSettings] = {
    "divisions": (1, 2),
    "sample_counts": (100,),
    "iterations": 10,
    "minimum_padding": 100,
    "maximum_padding": 1000,
    "validation_samples": 200,
    "random_truss_count": 100,
}


@dataclass(frozen=True, slots=True, eq=False)
class ContinuousAreaSearch(ImmutableArrayRecord):
    """Store one search of solution spaces of the continuous-area study.

    Attributes
    ----------
    method : {"box", "planar", "corner"}
        ``"box"`` for the box search, ``"planar"`` for planar-trimming components, or
        ``"corner"`` for corner-removal components.
    result : BoxOptimizationResult or ComponentOptimizationResult
        Complete search result, including the returned region and the iteration history.
    normalized_measure : float or None
        Returned measure divided by the volume of the design space, in ``[0, 1]``. ``None``
        means that the search reported no final measure.
    validation : SolutionSpacePurityEstimate or None
        Independent validation evidence of the returned region. It holds the draw counts, the
        drawn designs and their acceptance labels, the empirical purity, and its 95 percent
        Wilson interval. ``None`` when :func:`run` received ``validation_samples=0``. The
        purity and its interval are ``None`` when a component region could not be filled
        with draws.
    elapsed_seconds : float
        Nonnegative wall-clock time of the search and its validation, in seconds. It depends
        on the computer and its load, so compare it only with the other methods of the study.
    """

    method: MethodName
    result: BoxOptimizationResult | ComponentOptimizationResult
    normalized_measure: float | None
    validation: SolutionSpacePurityEstimate | None
    elapsed_seconds: float


@dataclass(frozen=True, slots=True, eq=False)
class ContinuousAreaRun(ImmutableArrayRecord):
    """Store one run of the study: one division count, one sample count, and one seed.

    Attributes
    ----------
    divisions : int
        Positive number of area values per bar. The design has ``2 * divisions`` variables.
    samples : int
        Positive number of samples per iteration in both phases.
    seed : int
        Seed of the search generator of every method, in ``[0, 2**32)``.
    methods : tuple of ContinuousAreaSearch
        One search for each method of ``methods``, in that order.
    """

    divisions: int
    samples: int
    seed: int
    methods: tuple[ContinuousAreaSearch, ...]


@dataclass(frozen=True, slots=True, eq=False)
class ContinuousAreaStudy(ImmutableArrayRecord):
    """Store the complete continuous-area study.

    Attributes
    ----------
    settings : ContinuousAreaSettings
        Every study keyword of :func:`run` after the defaults. ``case_figures`` is True only
        when the figures of each run were saved, and the sequences are tuples.
    run_folder : pathlib.Path or None
        Folder of the written files, or ``None`` when ``results_folder`` was ``None``.
    elapsed_seconds : float
        Wall-clock time of the whole study, in seconds. It ends before the figure windows
        open.
    runs : tuple of ContinuousAreaRun
        One record for each combination of division count, sample count, and seed, ordered by
        division count, then by sample count, then by seed.
    figures : tuple of matplotlib.figure.Figure
        Summary figures kept open after the study; empty when ``keep_figures`` is False. They
        hold the measure figure and the area figure (``random_truss_count`` above zero) of
        each division count, and the tendency figure (only with two or more division counts).
        They are pyplot figures: pyplot keeps them registered until
        ``matplotlib.pyplot.close(figure)``, and ``matplotlib.pyplot.show()`` displays them.
        The figures of each run are never kept; the study saves them and closes them at once.
    """

    settings: ContinuousAreaSettings = field(metadata={"immutable": "opaque"})
    run_folder: Path | None
    elapsed_seconds: float
    runs: tuple[ContinuousAreaRun, ...]
    figures: tuple[Figure, ...] = field(metadata={"immutable": "opaque"})


def two_bar_continuous_area_stiffness(
    designs: ArrayLike, system_parameters: ArrayLike
) -> FloatArray:
    """Return the total axial stiffness of two parallel bars with sampled area distributions.

    Each bar has a cross-sectional area that varies along its length and a constant Young's
    modulus. The function rebuilds each area distribution from its samples, integrates the
    axial compliance ``1/(E*A)`` along each bar, and adds the reciprocal compliances of the
    two bars.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2 * n_divisions)
        Positive finite cross-sectional areas. The first ``n_divisions`` columns are the
        samples of bar one at equally spaced points from its start to its end. The remaining
        columns are the samples of bar two. The column count must be even and at least two.
    system_parameters : array_like of shape (5,)
        Positive finite ``[L1, L2, E1, E2, n]``. These are the two bar lengths, the two
        Young's moduli, and the number ``n`` of integration points per bar. ``n`` must be an
        integer of at least two.

    Returns
    -------
    ndarray of shape (n_samples,)
        Total parallel axial stiffness ``k1 + k2``. With lengths in metres, areas in square
        metres, and moduli in pascals, the stiffness is in newtons per metre. Other
        consistent units are supported.

    Raises
    ------
    ValueError
        If the designs are not a finite real matrix with an even, positive number of
        positive columns. Also if a system parameter is not positive and finite, or if ``n``
        is not an integer of at least two. Also if a bar compliance is not positive and
        finite, or if the total stiffness is not finite.

    Notes
    -----
    The steps for each bar of each design are:

    1. The function places the ``n_divisions`` area samples on
       ``numpy.linspace(0, L, n_divisions)``.
    2. The function rebuilds the area at the ``n`` integration points
       ``numpy.linspace(0, L, n)``. One sample gives a constant area. Two or more samples use
       piecewise cubic Hermite interpolation.
    3. The function integrates the compliance ``c = integral of 1/(E*A(x)) dx`` with the
       trapezoidal rule.
    4. The function returns ``1/c1 + 1/c2``.

    Under an axial force ``F``, a bar section of length ``dx`` and area ``A(x)`` extends by
    ``F*dx/(E*A(x))``. The total extension is therefore ``F*c``. Compliance is the extension
    per unit force, and its reciprocal is the bar stiffness. Parallel bars share one
    extension, so their forces, and therefore their stiffnesses, add.

    Piecewise cubic Hermite interpolation (PCHIP) joins the samples with cubic segments whose
    end slopes preserve the shape of the data. The interpolant creates no new extremum between
    samples, so positive samples give positive areas and ``1/A`` stays finite. A standard
    cubic spline can overshoot below the smallest sample. With two samples, PCHIP is linear.

    The trapezoidal rule has an error of order ``h**2`` for a smooth integrand with the spacing
    ``h = L/(n - 1)``. Increase ``n`` until the stiffness stops changing. For a linear taper
    from ``A0`` to ``A1``, the exact compliance is ``L*ln(A1/A0)/(E*(A1 - A0))``, and the
    computed value converges to it as ``n`` grows.

    The formulas use their plain form. A product ``E*A`` that underflows to zero, a
    compliance that overflows, or a stiffness that overflows is outside the supported domain.
    The function then raises ValueError instead of returning a zero or infinite stiffness.
    """

    samples = as_samples(designs, name="designs")
    if samples.shape[1] < 2 or samples.shape[1] % 2 != 0 or np.any(samples <= 0.0):
        raise ValueError(
            "designs must hold an even, positive number of positive finite area columns"
        )
    parameters = as_vector(system_parameters, name="system_parameters", size=5)
    if np.any(parameters <= 0.0) or parameters[4] < 2.0 or parameters[4] != np.floor(parameters[4]):
        raise ValueError(
            "system_parameters must be positive finite [L1, L2, E1, E2, n] with integer n >= 2"
        )
    length_1, length_2, modulus_1, modulus_2 = (float(value) for value in parameters[:4])
    point_count = int(parameters[4])
    division_count = samples.shape[1] // 2
    if samples.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    stiffness_1 = _bar_stiffness(samples[:, :division_count], length_1, modulus_1, point_count)
    stiffness_2 = _bar_stiffness(samples[:, division_count:], length_2, modulus_2, point_count)
    # Parallel stiffnesses add. The range check below is the signal for an overflowing
    # reciprocal 1/c or sum.
    with np.errstate(over="ignore"):
        total_stiffness = stiffness_1 + stiffness_2
    if not np.all(np.isfinite(total_stiffness)):
        raise ValueError("total stiffness is outside the finite double range")
    return total_stiffness


def run(
    *,
    seeds: Sequence[int] = (4,),
    divisions: Sequence[int] = (1, 2, 3, 4),
    bar_lengths: tuple[float, float] = (1.0, 1.0),
    youngs_moduli: tuple[float, float] = (45e9, 45e9),
    area_bounds: tuple[float, float] = (0.001, 1.0),
    interpolation_points: int = 1000,
    stiffness_lower_factor: float = 0.9,
    stiffness_upper_factor: float = 1.1,
    methods: Sequence[MethodName] = METHODS,
    sample_counts: Sequence[int] = (100, 200, 300, 400, 500),
    iterations: int = 50,
    growth_rate: float = 0.02,
    minimum_padding: int = 1000,
    maximum_padding: int = 10_000,
    validation_samples: int = 1000,
    random_truss_count: int = 1000,
    case_figures: bool = True,
    logging_level: int | str | None = "debug",
    workers: int = 1,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ContinuousAreaStudy:
    """Compare box, planar-trimming, and corner-removal solution spaces over a batch of runs.

    For each division count, each sample count, and each seed, the function runs every method
    of ``methods`` and checks each returned region with ``validation_samples`` designs drawn
    inside the region. After each run, it prints the run line and one line per method. Then it
    plots the summary figures: one measure figure per division count, the tendency figure, and
    one area figure per division count. With a run folder and ``case_figures``, it also saves
    the figures of each run: the region of each bar (at most three divisions), the metric
    figures of each method, and their comparison. After the run folder closes, it shows the
    summary figures (``show_figures``) and then keeps them open (``keep_figures``) or closes
    them. When no file, no window, and no returned record uses a figure, the function plots
    none. The defaults are the full study. ``run(**FAST_FIRST_RUN)`` runs the small settings
    of :data:`FAST_FIRST_RUN`; any other keyword can still be changed.

    The design variables are the cross-sectional areas at ``divisions`` equally spaced points
    of each bar, so a design has ``2 * divisions`` variables. A design is good when the total
    axial stiffness is within the stiffness limits. The model has no physical feasibility
    requirement, so every good design is also a valid design.

    Parameters
    ----------
    seeds : sequence of int, default=(4,)
        Seeds of the search generators, one run for each seed, each in ``[0, 2**32)``.
    divisions : sequence of int, default=(1, 2, 3, 4)
        Positive numbers of area values per bar, one run for each value. One value per bar
        gives a constant area along the bar.
    bar_lengths : tuple of float, default=(1.0, 1.0)
        Positive finite lengths of bar 1 and bar 2, in metres.
    youngs_moduli : tuple of float, default=(45e9, 45e9)
        Positive finite Young's moduli of bar 1 and bar 2, in pascals. Young's modulus relates
        the elastic axial stress to the strain.
    area_bounds : tuple of float, default=(0.001, 1.0)
        Positive finite lower and upper bound of every area variable, in square metres. The
        lower bound must be below the upper bound.
    interpolation_points : int, default=1000
        Integration points per bar, an integer of at least two. Sharp area minima make the
        integrand ``1/A`` peak, so the trapezoidal rule needs many points. For 4,000 random
        designs with four area values per bar, 1,000 points gave the labels of a 20,001-point
        reference for all but one design; 50 points changed 46 labels.
    stiffness_lower_factor : float, default=0.9
        Nonnegative finite lower stiffness limit as a fraction of the initial stiffness.
    stiffness_upper_factor : float, default=1.1
        Positive finite upper stiffness limit as a fraction of the initial stiffness.
    methods : sequence of {"box", "planar", "corner"}, default=METHODS
        Nonempty selection of unique method names, run in the given order.
    sample_counts : sequence of int, default=(100, 200, 300, 400, 500)
        Positive numbers of samples per iteration, one run for each value.
    iterations : int, default=50
        Nonnegative number of iterations of each phase, exploration and consolidation. More
        iterations cost more time and can give other regions. In one measurement with 4 divisions
        and 500 samples, 200 iterations took about 6 times as long as 50 and returned smaller
        regions with higher validation purity (corner removal: 0.998 against 0.986).
    growth_rate : float, default=0.02
        Nonnegative finite initial growth rate of the candidate regions.
    minimum_padding : int, default=1000
        Nonnegative fewest padding rows of each component iteration.
    maximum_padding : int, default=10000
        Most padding rows of each component iteration, at least ``minimum_padding``.
    validation_samples : int, default=1000
        Nonnegative number of independent designs drawn inside each region to check it. ``0``
        skips the check, and every ``validation`` is ``None``. With 1,000 draws that are all
        good, the lower Wilson bound of the purity is about 0.996.
    random_truss_count : int, default=1000
        Nonnegative number of trusses drawn for the area figure of each division count. ``0``
        skips the area figures.
    case_figures : bool, default=True
        Save the figures of each run in the run folder, in the subfolder
        ``Divisions-<n>/Sample-<count>/Seed-<seed>``. Each figure is closed as soon as it is
        saved, so it is never shown or kept. A run has about 40 such figures. Without a run
        folder, they are not plotted. False saves only the summary figures.
    logging_level : int, str, or None, default="debug"
        Lowest severity of the progress records that each search writes (see
        :class:`designoptpy.sso.BoxSsoOptions`). ``"debug"`` writes every record: the label
        counts and the purity and measure of each iteration. ``None`` or ``"off"`` writes none.
        The records reach the console and the console log only when the caller configures
        logging; direct execution of this module shows every record.
    workers : int, default=1
        Worker processes of the runs. ``1`` runs them one after another in this process. A
        larger value runs them in a process pool, at most one process per run. Each run builds
        its own evaluator, options, and generators from its seed, so the study record is the
        same for every worker count. The run lines print in run order when each run's result
        arrives. Each line reports the time that its run took in its worker process; this
        time includes the contention of the other processes but not the queue time. The
        progress records of the searches stay in the worker processes and are not shown. The
        total work does not fall. In one measurement, 6 runs with 20 iterations per phase took
        28 s with four workers instead of 46 s.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped ``continuous_area_stiffness`` run folder. A relative path
        is relative to the current folder. The run folder records the console output, the
        figures in PNG and PDF, ``Summary.csv`` with one row per method and run, and
        ``Results.json`` with the settings and the values of every run and method (no regions,
        designs, or figures). The console prints the run folder first. ``None`` writes no file.
    show_figures : bool, default=True
        Show the summary figures after the run folder closes, so the windows open only at the
        end of the study. Without ``keep_figures``, the call waits until the user closes the
        windows and then closes the figures.
    keep_figures : bool, default=False
        Keep the summary figures open after the call and return them in
        :attr:`ContinuousAreaStudy.figures`. With ``show_figures``, the windows open without
        waiting. Without ``show_figures``, nothing is displayed until the caller calls
        ``matplotlib.pyplot.show()``. False closes the summary figures after they are saved
        and shown. Without a run folder and with both ``show_figures`` and ``keep_figures``
        False, the function plots no figure at all and skips the region sampling of the area
        figures; the console line that reports an area figure without a sampleable region is
        then not printed either.

    Returns
    -------
    ContinuousAreaStudy
        The resolved settings, the run folder, the run time, every run, and the kept figures.

    Raises
    ------
    ValueError
        If a setting is outside its domain. The check runs before the run folder opens, so an
        invalid call writes no file.
    TypeError
        If ``case_figures``, ``show_figures``, or ``keep_figures`` is not a Boolean.

    Notes
    -----
    Model. :func:`two_bar_continuous_area_stiffness` gives the stiffness ``k = 1/c1 + 1/c2``.
    The initial design has every area at the midpoint of ``area_bounds``. Its stiffness
    ``k0`` sets the limits: a design is good when
    ``stiffness_lower_factor * k0 <= k <= stiffness_upper_factor * k0``. The areas of one bar
    form one component, so each component has ``divisions`` variables.

    Methods. The box method gives one interval for each area. Planar trimming cuts each
    component region with planes. Corner removal removes axis-aligned corners of each
    component region. Before each method, a new search generator starts from the seed of the
    run. All methods of one run therefore start from the same random numbers. This technique
    is called common random numbers.

    Selected policies. These settings are selected policies, not calibrated optima:

    - All methods: uniform random sampling, fixed iteration counts, and adaptive growth with
      a target accepted fraction of 0.8 in exploration. One trimming pass
      (``TrimmingPasses.SINGLE``) trims in the order of the lowest score first
      (``TrimmingOrderMode.SCORE_ASCENDING``). Leanness is off, so the regions show growth
      and trimming only.
    - Component methods: each component is drawn inside its own candidate region, both
      phases use the advanced shape construction (``ShapeType.ADVANCED``), and trimming works
      in normalized variables with the slack 0.5. Each candidate region estimates its measure
      with twice its definition rows (``measure_estimation_factor=2``).
    - Corner removal runs its exact redundancy proof at every 20th update that adds cuts
      (``check_redundancy_cadence=20``).

    The single pass and the cadence 20 do less work than the library defaults (full or reduced
    passes, and cadence 10). They can return other regions. The factor 2 gives noisier measure
    estimates than the library default 10.

    Normalized measure and tendency. The normalized measure divides the region measure by the
    volume of the design space, so the values of different runs compare directly. The measure
    figures use a logarithmic axis, because the methods can differ by orders of magnitude. The
    tendency figure divides, for each division count, the largest normalized measure of a
    component method by the largest normalized measure of the box, over all runs of that
    division count. The two maxima can come from different runs. A ratio is unavailable (not
    drawn) when the largest box measure is not positive.

    Validation. For each method, the function draws ``validation_samples`` designs inside the
    returned region with :func:`designoptpy.sso.estimate_solution_space_purity` and evaluates
    them. A box is sampled uniformly. A component region is the Cartesian product of the
    regions of the two bars; each bar is drawn uniformly from the sampling box of its region,
    and only the draws inside the region are kept. This technique is called rejection
    sampling. Independent uniform draws of the two bars are uniform draws of the product. The
    draws come from a separate generator with the seed ``(seed + 104729) % 2**32``. The
    empirical purity is the fraction of good draws. Its 95 percent Wilson score interval stays
    inside ``[0, 1]`` and keeps a nonzero width when all draws are good.

    Area figure. For each division count, the function takes the last run of that count and
    draws ``random_truss_count + 1`` designs inside the corner-removal region, or inside the
    planar region and then the box when that method did not run. The draws come from a
    separate generator with the seed of the run. Thin lines show the area values of each
    design at their division points, scaled so that the upper area bound reaches one fifth of
    the truss width. The thick line with markers shows the last draw.

    Limits. A finite sample does not prove that every design in a region is good. The purity
    is a volume fraction, so a thin layer of bad designs at the boundary gets few draws. A
    component region that the proposals cannot fill within the batch limit reports an
    unavailable purity, and its area figure is skipped. The area figure joins the division
    values with straight lines; the model interpolates them with PCHIP. The region figures of
    each bar exist only for at most three divisions, because a plot shows at most three
    variables.

    Output. While the run folder is open, it captures the console output of the whole process.
    The function therefore shows the summary figures only after the run folder closes, so an
    open window does not hold that capture. The figures of each run are saved and closed one
    run at a time, because the default study makes hundreds of them. Pyplot interactive mode
    (``matplotlib.pyplot.ion()``) displays a figure when it is created, so the function draws
    with interactive mode off and restores the previous mode after the run folder closes. No
    window therefore opens before the show step, or at all without ``show_figures``. A call
    that fails closes the summary figures that it created before the error propagates.
    """

    started = time.perf_counter()
    settings = _checked_settings(
        seeds=seeds,
        divisions=divisions,
        bar_lengths=bar_lengths,
        youngs_moduli=youngs_moduli,
        area_bounds=area_bounds,
        interpolation_points=interpolation_points,
        stiffness_lower_factor=stiffness_lower_factor,
        stiffness_upper_factor=stiffness_upper_factor,
        methods=methods,
        sample_counts=sample_counts,
        iterations=iterations,
        growth_rate=growth_rate,
        minimum_padding=minimum_padding,
        maximum_padding=maximum_padding,
        validation_samples=validation_samples,
        random_truss_count=random_truss_count,
        case_figures=case_figures,
        logging_level=logging_level,
        workers=workers,
        show_figures=show_figures,
        keep_figures=keep_figures,
    )
    summary_figures: list[tuple[Figure, str, float]] = []
    try:
        # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
        # a pyplot figure when it is created: before the show step, and also with
        # show_figures=False. plt.ioff() turns it off for the whole run, so the case figures
        # and the summary figures stay hidden, and restores it on exit.
        with (
            plt.ioff(),
            (
                nullcontext()
                if results_folder is None
                else RunArchive(
                    folder_name="continuous_area_stiffness", results_folder=Path(results_folder)
                )
            ) as archive,
        ):
            run_folder = None if archive is None else archive.path
            if run_folder is not None:
                print(f"Run folder: {run_folder}", flush=True)
            # The figures of each run are saved and closed at once, so they need a run folder.
            settings["case_figures"] = settings["case_figures"] and run_folder is not None
            # A summary figure is used only when a file, a window, or the returned record holds
            # it. Otherwise the function plots none, which saves the figure work and the
            # area-figure sampling.
            figures_used = run_folder is not None or show_figures or keep_figures

            # Run every combination of division count, sample count, and seed.
            cases = [
                (division, sample, seed)
                for division in settings["divisions"]
                for sample in settings["sample_counts"]
                for seed in settings["seeds"]
            ]
            division_digits = len(str(max(settings["divisions"])))
            sample_digits = len(str(max(settings["sample_counts"])))
            runs: list[ContinuousAreaRun] = []
            pool = None
            futures = []
            if settings["workers"] > 1:
                # Each run is independent, so a process pool can run them at the same time.
                pool = ProcessPoolExecutor(max_workers=min(settings["workers"], len(cases)))
                futures = [pool.submit(_timed_run_case, settings, *case) for case in cases]
            try:
                for index, (division, sample, seed) in enumerate(cases, start=1):
                    # The process that runs a case also times it, so a run that ends while this
                    # loop waits for an earlier run still reports its own duration.
                    if pool is None:
                        case_run, case_seconds = _timed_run_case(settings, division, sample, seed)
                    else:
                        case_run, case_seconds = futures[index - 1].result()
                    runs.append(case_run)
                    print(
                        f"Run {index} of {len(cases)}: {division} divisions, {sample} samples, "
                        f"seed {seed}, {case_seconds:.1f} s.",
                        flush=True,
                    )
                    _print_run_summary(runs[-1])
                    # The figures of one run repeat for every run, so the study only saves them.
                    if run_folder is not None and settings["case_figures"]:
                        case_folder = (
                            run_folder
                            / f"Divisions-{division:0{division_digits}d}"
                            / f"Sample-{sample:0{sample_digits}d}"
                            / f"Seed-{seed}"
                        )
                        case_folder.mkdir(parents=True)
                        _plot_case_figures(runs[-1], case_folder)
            finally:
                if pool is not None:
                    pool.shutdown(cancel_futures=True)

            # Plot the normalized measures and their tendency over the division counts.
            if figures_used:
                measure_figures, tendency_figure = plot_normalized_measures(runs)
                summary_figures.extend(
                    (figure, f"NormalizedMeasures-{division:02d}-Divisions", 1.0)
                    for figure, division in zip(measure_figures, settings["divisions"], strict=True)
                )
                if tendency_figure is not None:
                    summary_figures.append((tendency_figure, "NormalizedMeasureTendency", 1.0))

            # Draw the area distributions of sampled trusses for each division count.
            # Each figure samples a region of the last run of its division count.
            if figures_used and settings["random_truss_count"] > 0:
                for division in settings["divisions"]:
                    last_run = [case for case in runs if case.divisions == division][-1]
                    area_figure = plot_area_distribution(
                        last_run, settings["area_bounds"], settings["random_truss_count"]
                    )
                    if area_figure is not None:
                        summary_figures.append(
                            (area_figure, f"AreaDistribution-{division:02d}-Divisions", 1.1)
                        )
            if run_folder is not None:
                for figure, name, scale in summary_figures:
                    save_print_figure(
                        figure,
                        run_folder / name,
                        size=(scale * _FIGURE_SIZE_CM[0], scale * _FIGURE_SIZE_CM[1]),
                        print_format=_FIGURE_FORMATS,
                    )

            # Collect and save the results.
            elapsed = time.perf_counter() - started
            print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
            if run_folder is not None:
                _write_summary_table(run_folder / "Summary.csv", runs)
                write_run_results(
                    run_folder,
                    run_name="continuous_area_stiffness",
                    elapsed_seconds=elapsed,
                    settings=_results_settings(settings),
                    results=_results_record(runs),
                )
    except BaseException:
        # A failed call returns no figure, so the summary figures that it created do not stay
        # open.
        for figure, _, _ in summary_figures:
            plt.close(figure)
        raise

    # Show the summary figures after the run folder closes. While it is open, the run folder
    # captures the console output of the whole process.
    figures = [figure for figure, _, _ in summary_figures]
    if show_figures:
        # A blocking show returns when the user closes the windows.
        plt.show(block=not keep_figures)
    if not keep_figures:
        for figure in figures:
            plt.close(figure)
    return ContinuousAreaStudy(
        settings=settings,
        run_folder=run_folder,
        elapsed_seconds=elapsed,
        runs=tuple(runs),
        figures=tuple(figures) if keep_figures else (),
    )


def plot_normalized_measures(
    runs: Sequence[ContinuousAreaRun],
) -> tuple[tuple[Figure, ...], Figure | None]:
    """Plot the normalized measures of the runs and their tendency over the division counts.

    The function creates one measure figure for each division count of ``runs``, in the order
    of first appearance. A measure figure has one line for each method and seed: the
    normalized measure of each run against its sample count, on a logarithmic vertical axis.
    The tendency figure has one line for each component method: for each division count, the
    largest normalized measure of the method divided by the largest normalized measure of the
    box, on a logarithmic vertical axis. The function writes no file.

    Parameters
    ----------
    runs : sequence of ContinuousAreaRun
        Run records of :func:`run`. Their normalized measures lie in ``[0, 1]`` or are
        ``None``.

    Returns
    -------
    measure_figures : tuple of matplotlib.figure.Figure
        One pyplot figure for each division count.
    tendency_figure : matplotlib.figure.Figure or None
        Pyplot figure of the ratio of the component measures to the box measure, or ``None``
        when ``runs`` hold fewer than two division counts. Pyplot keeps each figure
        registered until ``matplotlib.pyplot.close(figure)``, so ``matplotlib.pyplot.show()``
        can display it.

    Notes
    -----
    A measure figure keeps the runs of one division count together, so the sample counts of
    one design dimension compare directly. Separate lines for the seeds keep the variation
    between runs visible. The tendency ratio uses the largest measure over all runs of a
    division count; the two maxima can come from different runs. A ratio is unavailable, and
    not drawn, when the box did not run or its largest measure is not positive. Unavailable
    measures and measures of zero do not appear on the logarithmic axes. The figures do not
    show the validation purity; that value stays in the validation record of each method.
    """

    division_counts = list(dict.fromkeys(case.divisions for case in runs))
    seeds = list(dict.fromkeys(case.seed for case in runs))
    # largest[division][method] is NaN until the method has a finite measure.
    largest = np.full((len(division_counts), len(METHODS)), np.nan)
    measure_figures: list[Figure] = []
    tendency_figure: Figure | None = None
    try:
        for division_index, division in enumerate(division_counts):
            figure = plt.figure(figsize=_inches(_FIGURE_SIZE_CM), layout="constrained")
            measure_figures.append(figure)
            axes = figure.subplots()
            for method_index, method in enumerate(METHODS):
                for seed in seeds:
                    points = sorted(
                        (
                            case.samples,
                            np.nan
                            if search.normalized_measure is None
                            else search.normalized_measure,
                        )
                        for case in runs
                        if case.divisions == division and case.seed == seed
                        for search in case.methods
                        if search.method == method
                    )
                    if not points:
                        continue
                    measures = np.array([measure for _, measure in points])
                    if np.any(np.isfinite(measures)):
                        largest[division_index, method_index] = np.nanmax(
                            np.append(measures, largest[division_index, method_index])
                        )
                    label = _METHOD_LABELS[method]
                    if len(seeds) > 1:
                        label = f"{label}, seed {seed}"
                    axes.plot(
                        [sample for sample, _ in points],
                        measures,
                        _METHOD_MARKERS[method],
                        color=_METHOD_COLORS[method],
                        linewidth=1.5,
                        label=label,
                    )
            _finish_log_axes(
                axes,
                x_label="Number of evaluated samples per iteration",
                y_label=r"Normalized measure $V/V_{ds}$",
                title=f"Two-bar continuous truss, {division} divisions",
            )

        # One division count gives one point, which shows no tendency.
        if len(division_counts) < 2:
            return tuple(measure_figures), None
        box_largest = largest[:, METHODS.index("box")]
        box_largest = np.where(box_largest > 0.0, box_largest, np.nan)
        tendency_figure = plt.figure(figsize=_inches(_FIGURE_SIZE_CM), layout="constrained")
        axes = tendency_figure.subplots()
        for method_index, method in enumerate(METHODS):
            if method == "box" or np.all(np.isnan(largest[:, method_index])):
                continue
            axes.plot(
                division_counts,
                largest[:, method_index] / box_largest,
                _METHOD_MARKERS[method],
                color=_METHOD_COLORS[method],
                linewidth=1.5,
                label=_METHOD_LABELS[method],
            )
        _finish_log_axes(
            axes,
            x_label="Number of divisions",
            y_label=r"Normalized measure $V/V_{box}$",
            title="Two-bar continuous truss,\ntendency over the divisions",
        )
    except BaseException:
        # A failed drawing closes every figure of this call, so none stays registered.
        for created in (*measure_figures, tendency_figure):
            if created is not None:
                plt.close(created)
        raise
    return tuple(measure_figures), tendency_figure


def plot_area_distribution(
    case: ContinuousAreaRun, area_bounds: tuple[float, float], truss_count: int
) -> Figure | None:
    """Draw the area distributions of trusses sampled inside one region of a run.

    The function draws ``truss_count + 1`` designs inside the corner-removal region of the
    run, or inside the planar region or the box when that method did not run. It draws a
    sketch of the two-bar truss with the walls, the load arrow, and the division points, then
    one thin line for the area distribution of each of the first ``truss_count`` designs. The
    last design is drawn as a thick line with markers and labels.

    Parameters
    ----------
    case : ContinuousAreaRun
        Run record of :func:`run`.
    area_bounds : tuple of float
        Positive increasing lower and upper area bound, in square metres.
    truss_count : int
        Positive number of thin lines.

    Returns
    -------
    matplotlib.figure.Figure or None
        Pyplot area figure, or ``None`` when the region cannot be sampled. Pyplot keeps the
        figure registered until ``matplotlib.pyplot.close(figure)``, so
        ``matplotlib.pyplot.show()`` can display it.

    Notes
    -----
    The draws come from a new generator with the seed of the run, so the figure repeats. The
    sketch places bar 1 on ``[0, 0.5]`` and bar 2 on ``[0.5, 1]``, whatever the bar lengths
    are. The heights are areas scaled by ``0.2 / area_bounds[1]``, so the upper bound reaches
    one fifth of the truss width. Straight lines join the division values; the model
    interpolates them with PCHIP, so the lines sketch the area distribution.
    """

    # Draw the trusses from the preferred region.
    available = [search.method for search in case.methods]
    preferred = next(name for name in ("corner", "planar", "box") if name in available)
    search = [item for item in case.methods if item.method == preferred][-1]
    division = case.divisions
    layout = _layout(division)
    designs = _draw_region_designs(
        search, layout, truss_count + 1, np.random.default_rng(case.seed)
    )
    if designs is None:
        print(
            f"No area figure for {division} divisions: the {preferred} region could not be "
            "sampled.",
            flush=True,
        )
        return None

    # Place the division values along the sketch of each bar.
    scale = 0.2 / area_bounds[1]
    heights = [scale * designs[:, :division], scale * designs[:, division:]]
    if division == 1:
        # One value gives a constant area, so the line spans the whole bar.
        positions = [np.array([0.0, 0.5]), np.array([0.5, 1.0])]
        heights = [np.repeat(height, 2, axis=1) for height in heights]
    else:
        positions = [np.linspace(0.0, 0.5, division), np.linspace(0.5, 1.0, division)]
    sample_color = _METHOD_COLORS["corner"]
    example_color = tuple(0.5 * channel for channel in sample_color)
    grey = tuple(color_palette_tol("grey")[0])
    figure = plt.figure(
        figsize=_inches((1.1 * _FIGURE_SIZE_CM[0], 1.1 * _FIGURE_SIZE_CM[1])),
        layout="constrained",
    )
    try:
        axes = figure.subplots()

        # Draw the sampled area distributions as thin lines. NaN columns separate the designs,
        # so one line object holds all designs of one bar.
        separator = np.full((truss_count, 1), np.nan)
        for position, height in zip(positions, heights, strict=True):
            axes.plot(
                np.hstack((np.tile(position, (truss_count, 1)), separator)).ravel(),
                np.hstack((height[:truss_count], separator)).ravel(),
                "-",
                color=sample_color,
                linewidth=0.1,
            )

        # Draw the division points, the load, the example truss, the bars, and the walls.
        for position in positions:
            for value in position[1:-1]:
                axes.plot([value, value], [0.2, 0.0], "--", color=grey, linewidth=0.5)
        axes.annotate(
            "",
            xy=(0.7, -0.01),
            xytext=(0.5, -0.01),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color_palette_tol("red")[0],
                "linewidth": 4.0,
            },
        )
        for node in (0.0, 0.5, 1.0):
            axes.plot([node, node], [0.2, -0.01], "k--", linewidth=2.0)
        for position, height in zip(positions, heights, strict=True):
            axes.plot(position, height[-1], "-o", color=example_color, linewidth=2.0)
        for bar, (start, end) in enumerate(((0.0, 0.5), (0.5, 1.0)), start=1):
            axes.plot([start, end], [0.0, 0.0], color=grey, linewidth=5.0)
            axes.text((start + end) / 2, 0.0, str(bar), ha="center", va="bottom", fontsize=16)
        for wall in (0.0, 1.0):
            axes.plot([wall, wall], [-0.01, 0.01], color="k", linewidth=12.0)

        # Label the areas of the example truss.
        if division == 1:
            for bar, center in ((1, 0.25), (2, 0.75)):
                axes.text(
                    center,
                    heights[bar - 1][-1, 0],
                    f"$A_{{({bar})}}$",
                    ha="center",
                    va="top",
                    fontsize=16,
                    color=example_color,
                )
        else:
            for index in range(division):
                axes.text(
                    positions[0][index],
                    heights[0][-1, index],
                    f"$A_{{(1){index + 1}}}$",
                    ha="right",
                    va="top",
                    fontsize=16,
                    color=example_color,
                )
                axes.text(
                    positions[1][index],
                    heights[1][-1, index],
                    f"$A_{{(2){index + 1}}}$",
                    ha="left",
                    va="bottom",
                    fontsize=16,
                    color=example_color,
                )
        axes.set_xlim(0.0, 1.0)
        axes.set_ylim(-0.02, 0.2)
        axes.set_axis_off()
        axes.set_title(
            f"{_METHOD_LABELS[preferred]}, divisions = {division}, {truss_count} sampled trusses",
            fontsize=14,
        )
    except BaseException:
        # A failed drawing closes the figure, so it does not stay registered.
        plt.close(figure)
        raise
    return figure


def _checked_settings(
    *,
    seeds: Sequence[int],
    divisions: Sequence[int],
    bar_lengths: tuple[float, float],
    youngs_moduli: tuple[float, float],
    area_bounds: tuple[float, float],
    interpolation_points: int,
    stiffness_lower_factor: float,
    stiffness_upper_factor: float,
    methods: Sequence[MethodName],
    sample_counts: Sequence[int],
    iterations: int,
    growth_rate: float,
    minimum_padding: int,
    maximum_padding: int,
    validation_samples: int,
    random_truss_count: int,
    case_figures: bool,
    logging_level: int | str | None,
    workers: int,
    show_figures: bool,
    keep_figures: bool,
) -> ContinuousAreaSettings:
    """Check every keyword of :func:`run` except ``results_folder`` and return the study keywords.

    Parameters
    ----------
    seeds, divisions, bar_lengths, youngs_moduli, area_bounds, interpolation_points,
    stiffness_lower_factor, stiffness_upper_factor, methods, sample_counts, iterations,
    growth_rate, minimum_padding, maximum_padding, validation_samples, random_truss_count,
    case_figures, logging_level, workers, show_figures, keep_figures
        Keywords of :func:`run`, with the domains that its documentation states.

    Returns
    -------
    ContinuousAreaSettings
        Every study keyword. Sequences become tuples of Python numbers, so later changes of
        the caller's lists do not reach the study. ``case_figures`` is not yet combined with
        the presence of a run folder. ``show_figures`` and ``keep_figures`` are checked but
        not returned, because they set only the output (see :class:`ContinuousAreaSettings`).

    Raises
    ------
    ValueError
        If a value is outside its domain.
    TypeError
        If ``case_figures``, ``show_figures``, or ``keep_figures`` is not a Boolean.

    Notes
    -----
    A Boolean is rejected as an integer, although Python treats ``True`` as 1. The search
    options check the logging level when the first run starts.
    """

    def integers(name: str, values: Sequence[int], minimum: int) -> tuple[int, ...]:
        """Return a nonempty tuple of distinct integers of at least ``minimum`` and below ``2**32``.

        Each value names one case of the batch, so a repeated value would repeat a case and
        reuse its run folder.

        Parameters
        ----------
        name : str
            Keyword name for the error message.
        values : sequence of int
            Values to check.
        minimum : int
            Smallest allowed value.

        Returns
        -------
        tuple of int
            The values as Python integers.
        """
        checked = tuple(values)
        if not checked or any(
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or not minimum <= value < 2**32
            for value in checked
        ):
            raise ValueError(f"{name} must hold integers in [{minimum}, 2**32)")
        if len(set(int(value) for value in checked)) != len(checked):
            raise ValueError(f"{name} must not repeat a value")
        return tuple(int(value) for value in checked)

    def pair(name: str, values: tuple[float, float]) -> tuple[float, float]:
        """Return two positive finite numbers.

        Parameters
        ----------
        name : str
            Keyword name for the error message.
        values : tuple of float
            Values to check.

        Returns
        -------
        tuple of float
            The two values as Python floats.
        """
        checked = np.asarray(values, dtype=np.float64)
        if checked.shape != (2,) or not np.all(np.isfinite(checked) & (checked > 0.0)):
            raise ValueError(f"{name} must hold two positive finite numbers")
        return float(checked[0]), float(checked[1])

    def count(name: str, value: int, minimum: int) -> int:
        """Return an integer of at least ``minimum``.

        Parameters
        ----------
        name : str
            Keyword name for the error message.
        value : int
            Value to check.
        minimum : int
            Smallest allowed value.

        Returns
        -------
        int
            The value as a Python integer.
        """
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
        return int(value)

    checked_bounds = pair("area_bounds", area_bounds)
    if checked_bounds[0] >= checked_bounds[1]:
        raise ValueError("area_bounds must be increasing")
    for name, value, positive in (
        ("stiffness_lower_factor", stiffness_lower_factor, False),
        ("stiffness_upper_factor", stiffness_upper_factor, True),
        ("growth_rate", growth_rate, False),
    ):
        if (
            isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0.0
            or (positive and value == 0.0)
        ):
            raise ValueError(
                f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
            )
    checked_methods = tuple(parse_choice(method, METHODS, name="methods") for method in methods)
    if not checked_methods or len(set(checked_methods)) != len(checked_methods):
        raise ValueError("methods must be a nonempty selection of unique 'box', 'planar', 'corner'")
    padding = (
        count("minimum_padding", minimum_padding, 0),
        count("maximum_padding", maximum_padding, 0),
    )
    if padding[0] > padding[1]:
        raise ValueError("minimum_padding must not exceed maximum_padding")
    for name, flag in (
        ("case_figures", case_figures),
        ("show_figures", show_figures),
        ("keep_figures", keep_figures),
    ):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a Boolean")
    return {
        "seeds": integers("seeds", seeds, 0),
        "divisions": integers("divisions", divisions, 1),
        "bar_lengths": pair("bar_lengths", bar_lengths),
        "youngs_moduli": pair("youngs_moduli", youngs_moduli),
        "area_bounds": checked_bounds,
        "interpolation_points": count("interpolation_points", interpolation_points, 2),
        "stiffness_lower_factor": float(stiffness_lower_factor),
        "stiffness_upper_factor": float(stiffness_upper_factor),
        "methods": checked_methods,
        "sample_counts": integers("sample_counts", sample_counts, 1),
        "iterations": count("iterations", iterations, 0),
        "growth_rate": float(growth_rate),
        "minimum_padding": padding[0],
        "maximum_padding": padding[1],
        "validation_samples": count("validation_samples", validation_samples, 0),
        "random_truss_count": count("random_truss_count", random_truss_count, 0),
        "case_figures": case_figures,
        "logging_level": logging_level,
        "workers": count("workers", workers, 1),
    }


def _timed_run_case(
    settings: ContinuousAreaSettings, division: int, samples: int, seed: int
) -> tuple[ContinuousAreaRun, float]:
    """Run one case with :func:`_run_case` and measure its wall-clock duration.

    Parameters
    ----------
    settings : ContinuousAreaSettings
        Checked settings of :func:`run`, with every key present.
    division, samples, seed : int
        Division count, sample count, and seed of the case, as in :func:`_run_case`.

    Returns
    -------
    tuple[ContinuousAreaRun, float]
        The run record and the nonnegative duration of the case in seconds.

    Notes
    -----
    A worker process calls this function, so the duration covers the work of the case only.
    It excludes the queue time before the case starts and the wait of the parent process.
    """
    started = time.perf_counter()
    case_run = _run_case(settings, division, samples, seed)
    return case_run, time.perf_counter() - started


def _run_case(
    settings: ContinuousAreaSettings, division: int, samples: int, seed: int
) -> ContinuousAreaRun:
    """Compare the selected methods for one division count, sample count, and seed.

    The function builds the two-bar evaluator for ``division`` areas per bar, runs each
    selected method from the same random state, and checks each returned region with
    independent designs drawn inside it.

    Parameters
    ----------
    settings : ContinuousAreaSettings
        Checked settings of :func:`run`, with every key present.
    division : int
        Positive number of area values per bar.
    samples : int
        Positive number of samples per iteration.
    seed : int
        Seed of the search generator before each method, in ``[0, 2**32)``.

    Returns
    -------
    ContinuousAreaRun
        Configuration and method results of one run.

    Notes
    -----
    The design has ``2 * division`` area variables inside ``area_bounds``. The initial design
    is the midpoint of the bounds, and its stiffness sets the requirement limits. The selected
    policies of :func:`run` (Notes) are set here. Neither a large measure nor complete
    acceptance of the validation draws certifies the entire region.
    """

    # Define the design space and the requirement.
    variable_count = 2 * division
    lower_area, upper_area = settings["area_bounds"]
    lower = np.full(variable_count, lower_area)
    upper = np.full(variable_count, upper_area)
    initial = (lower + upper) / 2.0
    parameters = np.array(
        [
            *settings["bar_lengths"],
            *settings["youngs_moduli"],
            float(settings["interpolation_points"]),
        ]
    )

    # Module-level functions with bound arguments (functools.partial), not local closures,
    # so a run and its result can be sent to a worker process (``workers``).
    stiffness = functools.partial(_stiffness_column, parameters=parameters)
    initial_stiffness = float(stiffness(initial[None, :])[0, 0])
    evaluator = MappingEvaluator(
        stiffness,
        performance_lower=settings["stiffness_lower_factor"] * initial_stiffness,
        performance_upper=settings["stiffness_upper_factor"] * initial_stiffness,
    )
    design_space = Box(lower, upper)
    volume = float(np.prod(upper - lower))
    layout = _layout(division)

    # Both phases run a fixed number of iterations, so every method uses the same budget.
    # Adaptive growth changes the growth rate so that about 80 percent of the exploration
    # samples are accepted. One trimming pass trims the rejected samples in the order of the
    # lowest score first. Leanness is off: the comparison shows growth and trimming only.
    box_options = BoxSsoOptions(
        number_samples=samples,
        maximum_exploration_iterations=settings["iterations"],
        maximum_consolidation_iterations=settings["iterations"],
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        growth_rate=settings["growth_rate"],
        adaptive_growth=True,
        target_accepted_fraction=0.8,
        apply_leanness=LeannessPolicy.NEVER,
        trimming_passes=TrimmingPasses.SINGLE,
        trimming_order=TrimmingOrderMode.SCORE_ASCENDING,
        logging_level=settings["logging_level"],
    )
    # Both region types trim in normalized variables and keep half of the gap to the kept
    # designs. They estimate their measure with twice their definition rows. Corner removal
    # proves redundant cuts at every 20th update that adds cuts.
    planar_trimming = PlanarTrimmingOptions(normalize_variables=True, trimming_slack=0.5)
    corner_trimming = CornerTrimmingOptions(normalize_variables=True, trimming_slack=0.5)

    # Each factory returns an empty region of one component from its local outer bounds (in
    # square metres) with the selected study policies; the component search initializes it
    # from its seed box.
    planar_factory = functools.partial(
        PlanarRegion, measure_estimation_factor=2, trimming_options=planar_trimming
    )
    corner_factory = functools.partial(
        CornerRemovalRegion,
        measure_estimation_factor=2,
        check_redundancy_cadence=20,
        trimming_options=corner_trimming,
    )

    # Each component is drawn inside its own candidate region. Padding supplies extra
    # component rows for the shape construction and trimming. The advanced shape construction
    # is used in both phases. The component options repeat the shared box settings.
    component_options = ComponentSsoOptions(
        number_samples=samples,
        maximum_exploration_iterations=settings["iterations"],
        maximum_consolidation_iterations=settings["iterations"],
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        growth_rate=settings["growth_rate"],
        adaptive_growth=True,
        target_accepted_fraction=0.8,
        apply_leanness=LeannessPolicy.NEVER,
        trimming_passes=TrimmingPasses.SINGLE,
        trimming_order=TrimmingOrderMode.SCORE_ASCENDING,
        logging_level=settings["logging_level"],
        minimum_padding=settings["minimum_padding"],
        maximum_padding=settings["maximum_padding"],
        shape_type=ShapeType.ADVANCED,
        candidate_factories=planar_factory,
    )

    # Run each method from the same random state and check its region.
    validation_seed = (seed + _VALIDATION_SEED_OFFSET) % 2**32
    searches: list[ContinuousAreaSearch] = []
    for method in settings["methods"]:
        method_started = time.perf_counter()
        # Common random numbers: every method starts a new generator from the same seed.
        rng = np.random.default_rng(seed)
        result: BoxOptimizationResult | ComponentOptimizationResult
        if method == "box":
            box = optimize_box(evaluator, initial, design_space, options=box_options, rng=rng)
            result = box
            validation = estimate_solution_space_purity(
                evaluator,
                box.candidate_box,
                box.candidate_box,
                settings["validation_samples"],
                rng=np.random.default_rng(validation_seed),
            )
        else:
            component = optimize_components(
                evaluator,
                initial,
                design_space,
                layout,
                options=(
                    component_options
                    if method == "planar"
                    else replace(component_options, candidate_factories=corner_factory)
                ),
                rng=rng,
            )
            result = component
            regions = cast(tuple[CandidateRegion, ...], component.candidate_regions)
            validation = estimate_solution_space_purity(
                evaluator,
                regions,
                _combined_sampling_box(regions, layout),
                settings["validation_samples"],
                component_layout=layout,
                rng=np.random.default_rng(validation_seed),
            )
        measure = result.final_measure
        searches.append(
            ContinuousAreaSearch(
                method,
                result,
                None if measure is None else float(measure) / volume,
                validation,
                time.perf_counter() - method_started,
            )
        )
    return ContinuousAreaRun(division, samples, seed, tuple(searches))


def _draw_region_designs(
    search: ContinuousAreaSearch,
    layout: ComponentLayout,
    count: int,
    rng: np.random.Generator,
) -> FloatArray | None:
    """Draw designs uniformly inside the box or the component regions of one search.

    Parameters
    ----------
    search : ContinuousAreaSearch
        Search whose returned region is sampled.
    layout : ComponentLayout
        Design columns of each bar.
    count : int
        Positive number of designs.
    rng : numpy.random.Generator
        Generator of the draws. It advances.

    Returns
    -------
    FloatArray or None
        Designs of shape ``(count, n_variables)``, or ``None`` when a component region cannot
        be filled within the batch limit of the sampler.

    Notes
    -----
    Rejection sampling from the sampling box of each component region gives uniform draws in
    that region, because the sampling box contains it. Independent uniform component draws
    are uniform in the Cartesian product of the component regions. Padding rows are not
    needed, so the call keeps none.
    """

    result = search.result
    if isinstance(result, BoxOptimizationResult):
        box = result.candidate_box
        return rng.uniform(box.lower, box.upper, size=(count, box.dimension))
    regions = cast(tuple[CandidateRegion, ...], result.candidate_regions)
    try:
        return sample_individual_feasible(
            regions, layout, count, rng, controls=SamplingControls(maximum_padding=0)
        ).samples
    except SamplingLimitError:
        return None


def _plot_case_figures(case: ContinuousAreaRun, folder: Path) -> None:
    """Save the region of each bar, the metric figures of each method, and their comparison.

    For at most three divisions, the function draws one figure for each bar with the
    component regions of that bar. It then draws the metric figures of each method and the
    comparison figures of all methods of the run. It saves every figure in ``folder`` (the
    metric figures in ``ResultsBox``, ``ResultsPlanarTrimming``, ``ResultsCornerRemoval``,
    and ``ResultsComparison``) and releases it at once.

    Parameters
    ----------
    case : ContinuousAreaRun
        Run record of :func:`run`.
    folder : pathlib.Path
        Existing folder of the figure files.

    Returns
    -------
    None
        No return value. No figure stays open. The region and comparison figures are
        unmanaged and are cleared after saving. The metric figures are pyplot figures, because
        :func:`designoptpy.sso.plotting.plot_box_metrics` and
        :func:`designoptpy.sso.plotting.plot_component_metrics` create them with pyplot; these
        functions close them after saving.

    Notes
    -----
    A bar region has ``divisions`` variables. A plot shows one, two, or three variables, so
    the region figures need at most three divisions. The metric figures show the iteration
    history of one method; the comparison figures show the histories of all methods of the
    run on shared axes. A run without iterations has no history, so it gets no metric or
    comparison figure.
    """

    save_options = {"formats": _FIGURE_FORMATS}
    components = [search for search in case.methods if search.method != "box"]
    division = case.divisions

    # Plot the component regions of each bar.
    if components and division <= 3:
        for bar in range(2):
            # Two or three axes are areas of the same scale: a square figure. One area is a
            # strip per method in the golden landscape.
            figure = Figure(
                figsize=figure_size("square") if division >= 2 else _inches(_FIGURE_SIZE_CM),
                layout="constrained",
            )
            axes: Axes = (
                cast(Axes, figure.add_subplot(projection="3d"))
                if division == 3
                else figure.subplots()
            )
            # At most five ticks per axis keep the tick labels of the square view apart.
            axes.locator_params(nbins=4)
            if division == 3:
                # Matplotlib leaves the labels of 3-D axes out of the layout; a smaller box
                # keeps them inside the square figure.
                cast(Axes3D, axes).set_box_aspect(None, zoom=0.85)
            handles: list[Patch] = []
            for level, search in enumerate(components):
                region = cast(ComponentOptimizationResult, search.result).candidate_regions[bar]
                color = _METHOD_COLORS[search.method]
                if division == 1:
                    plot_region(
                        axes, cast(CandidateRegion, region), y_value=float(level), color=color
                    )
                elif division == 2:
                    plot_region(
                        axes,
                        cast(CandidateRegion, region),
                        step_size=0.01,
                        colors=[color],
                        alpha=0.3,
                    )
                else:
                    plot_region(
                        axes,
                        cast(CandidateRegion, region),
                        step_size=0.05,
                        facecolor=color,
                        edgecolor=color,
                        alpha=0.1,
                    )
                handles.append(Patch(color=color, label=_METHOD_LABELS[search.method]))
            labels = [f"$A_{{({bar + 1}){index + 1}}}$ [m$^2$]" for index in range(division)]
            axes.set_xlabel(labels[0])
            if division == 1:
                axes.set_yticks(
                    range(len(components)), [_METHOD_LABELS[s.method] for s in components]
                )
                axes.set_ylim(-0.5, len(components) - 0.5)
            else:
                axes.set_ylabel(labels[1])
            if division == 3:
                cast(Axes3D, axes).set_zlabel(labels[2])
            axes.grid(True, which="both")
            axes.legend(handles=handles, loc="upper right")
            axes.set_title(f"Bar {bar + 1}", fontsize=14)
            save_print_figure(
                figure,
                folder / f"ComponentSolutionSpace{bar + 1}",
                print_format=_FIGURE_FORMATS,
            )
            figure.clear()

    # Plot the metric figures of each method, then compare the methods of the run.
    if any(len(search.result.iterations) == 0 for search in case.methods):
        return
    for search in case.methods:
        method_folder = folder / _METHOD_FOLDERS[search.method]
        line_options = {"color": _METHOD_COLORS[search.method]}
        if isinstance(search.result, BoxOptimizationResult):
            plot_box_metrics(
                search.result,
                line_options=line_options,
                save_folder=method_folder,
                close_after_saving=True,
                save_options=save_options,
            )
        else:
            plot_component_metrics(
                search.result,
                line_options=line_options,
                save_folder=method_folder,
                close_after_saving=True,
                save_options=save_options,
            )
    boxes = [search for search in case.methods if search.method == "box"]
    comparison = plot_sso_comparison_box_component_metrics(
        [cast(BoxOptimizationResult, search.result) for search in boxes],
        [cast(ComponentOptimizationResult, search.result) for search in components],
        save_folder=folder / "ResultsComparison",
        save_options=save_options,
        box_labels=[_METHOD_LABELS[search.method] for search in boxes],
        component_labels=[_METHOD_LABELS[search.method] for search in components],
        box_colors=[_METHOD_COLORS[search.method] for search in boxes],
        component_colors=[_METHOD_COLORS[search.method] for search in components],
    )
    for figure in comparison:
        figure.clear()


def _print_run_summary(case: ContinuousAreaRun) -> None:
    """Print the normalized measure and the validation result of each method of one run.

    Parameters
    ----------
    case : ContinuousAreaRun
        Run record of :func:`run`.

    Returns
    -------
    None
        No return value. Each line holds the method, its normalized measure, its termination
        reason, and, with validation, the good draws, the empirical purity, and its 95 percent
        Wilson interval. An unavailable measure prints as ``unavailable``. A region that could
        not be sampled prints its validation as unavailable.
    """

    for search in case.methods:
        measure = (
            "unavailable"
            if search.normalized_measure is None
            else f"{search.normalized_measure:.4g}"
        )
        line = (
            f"  {search.method:<6} normalized measure {measure}, "
            f"status {search.result.termination_reason.value}"
        )
        validation = search.validation
        if validation is not None:
            if validation.empirical_purity is None or validation.purity_interval is None:
                line += ", validation unavailable (the region could not be sampled)"
            else:
                lower, upper = validation.purity_interval
                line += (
                    f", validation {validation.accepted_count} of {validation.in_region_count} "
                    f"draws good, purity {validation.empirical_purity:.4f}, "
                    f"95% interval [{lower:.4f}, {upper:.4f}]"
                )
        print(f"{line}.", flush=True)


def _write_summary_table(path: Path, runs: Sequence[ContinuousAreaRun]) -> None:
    """Write one comma-separated row for each method of each run.

    Parameters
    ----------
    path : pathlib.Path
        New file in an existing folder.
    runs : sequence of ContinuousAreaRun
        Run records of :func:`run`.

    Returns
    -------
    None
        No return value. The columns are the division count, the sample count, the seed, the
        method, the normalized measure, the termination reason, the drawn and good validation
        designs, the empirical purity, the Wilson interval bounds, and the run time of the
        method in seconds. An unavailable value is an empty field.
    """

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "divisions",
                "samples",
                "seed",
                "method",
                "normalized_measure",
                "status",
                "validation_draws",
                "validation_good",
                "purity",
                "purity_lower",
                "purity_upper",
                "elapsed_seconds",
            ]
        )
        for case in runs:
            for search in case.methods:
                validation = search.validation
                interval = None if validation is None else validation.purity_interval
                writer.writerow(
                    [
                        case.divisions,
                        case.samples,
                        case.seed,
                        search.method,
                        ""
                        if search.normalized_measure is None
                        else repr(search.normalized_measure),
                        search.result.termination_reason.value,
                        "" if validation is None else validation.in_region_count,
                        "" if validation is None else validation.accepted_count,
                        ""
                        if validation is None or validation.empirical_purity is None
                        else repr(validation.empirical_purity),
                        "" if interval is None else repr(interval[0]),
                        "" if interval is None else repr(interval[1]),
                        f"{search.elapsed_seconds:.3f}",
                    ]
                )


def _results_settings(settings: ContinuousAreaSettings) -> dict[str, RunResultsValue]:
    """Return the ``settings`` object of ``Results.json``: the settings of both implementations.

    Parameters
    ----------
    settings : ContinuousAreaSettings
        Checked settings of :func:`run`, with every key present and ``case_figures`` resolved
        against the run folder.

    Returns
    -------
    dict[str, RunResultsValue]
        The 18 keys of :class:`ContinuousAreaSettings` without ``logging_level``, in the key
        order of the class: ``seeds``, ``divisions``, ``bar_lengths`` (m), ``youngs_moduli``
        (Pa), ``area_bounds`` (m^2), ``interpolation_points``, ``stiffness_lower_factor``,
        ``stiffness_upper_factor``, ``methods``, ``sample_counts``, ``iterations``,
        ``growth_rate``, ``minimum_padding``, ``maximum_padding``, ``validation_samples``,
        ``random_truss_count``, ``case_figures``, and ``workers``. Sequences are lists in the
        given order; counts are integers and real quantities are floats.

    Notes
    -----
    The mapping is built key by key, so a later key of :class:`ContinuousAreaSettings` is a
    deliberate addition. ``logging_level`` is not written, because only this implementation has
    it. The validation seed of a run is derived from the run seed, so it is not written either.
    A ``list`` is invariant for the type checker, so each built list is typed
    ``list[RunResultsValue]``.
    """
    return {
        "seeds": list[RunResultsValue](settings["seeds"]),
        "divisions": list[RunResultsValue](settings["divisions"]),
        "bar_lengths": list[RunResultsValue](settings["bar_lengths"]),
        "youngs_moduli": list[RunResultsValue](settings["youngs_moduli"]),
        "area_bounds": list[RunResultsValue](settings["area_bounds"]),
        "interpolation_points": settings["interpolation_points"],
        "stiffness_lower_factor": settings["stiffness_lower_factor"],
        "stiffness_upper_factor": settings["stiffness_upper_factor"],
        "methods": list[RunResultsValue](settings["methods"]),
        "sample_counts": list[RunResultsValue](settings["sample_counts"]),
        "iterations": settings["iterations"],
        "growth_rate": settings["growth_rate"],
        "minimum_padding": settings["minimum_padding"],
        "maximum_padding": settings["maximum_padding"],
        "validation_samples": settings["validation_samples"],
        "random_truss_count": settings["random_truss_count"],
        "case_figures": settings["case_figures"],
        "workers": settings["workers"],
    }


def _results_record(runs: Sequence[ContinuousAreaRun]) -> dict[str, RunResultsValue]:
    """Return the ``results`` object of ``Results.json``: one object per run and per method.

    Parameters
    ----------
    runs : sequence of ContinuousAreaRun
        Run records of :func:`run`, ordered by division count, then sample count, then seed.

    Returns
    -------
    dict[str, RunResultsValue]
        ``runs``, one object per run in record order with ``divisions``, ``samples``, ``seed``,
        and ``methods`` in the method order of the run. Each method object holds the values of
        its ``Summary.csv`` row under the column names, without ``divisions``, ``samples``, and
        ``seed``: ``method``, ``normalized_measure``, ``status``, ``validation_draws``,
        ``validation_good``, ``purity``, ``purity_lower``, ``purity_upper``, and
        ``elapsed_seconds`` (full precision). It adds ``iterations``, and the box method adds
        ``box``, the bounds of the returned box in square metres.

    Notes
    -----
    The file holds numbers, text, and Booleans only. Regions, search results, and validation
    designs have no JSON form; the returned :class:`ContinuousAreaStudy` keeps them. A value that
    the record holds as unavailable stays unavailable: ``None`` without validation, and for a
    component region that could not be sampled 0 draws, 0 good designs, and ``None`` purity
    values, as ``Summary.csv`` writes ``0,0,,,``.
    """
    run_records: list[RunResultsValue] = []
    for case in runs:
        methods: list[RunResultsValue] = []
        for search in case.methods:
            validation = search.validation
            interval = None if validation is None else validation.purity_interval
            method: dict[str, RunResultsValue] = {
                "method": search.method,
                "normalized_measure": search.normalized_measure,
                "status": search.result.termination_reason.value,
                "validation_draws": None if validation is None else validation.in_region_count,
                "validation_good": None if validation is None else validation.accepted_count,
                "purity": None if validation is None else validation.empirical_purity,
                "purity_lower": None if interval is None else interval[0],
                "purity_upper": None if interval is None else interval[1],
                "elapsed_seconds": search.elapsed_seconds,
                "iterations": len(search.result.iterations),
            }
            if isinstance(search.result, BoxOptimizationResult):
                box = search.result.candidate_box
                method["box"] = {"lower": box.lower.tolist(), "upper": box.upper.tolist()}
            methods.append(method)
        run_records.append(
            {
                "divisions": case.divisions,
                "samples": case.samples,
                "seed": case.seed,
                "methods": methods,
            }
        )
    return {"runs": run_records}


def _stiffness_column(designs: FloatArray, parameters: FloatArray) -> FloatArray:
    """Return the stiffness of each design as one performance column.

    Parameters
    ----------
    designs : FloatArray
        Positive finite area matrix of shape (n_samples, 2 * division), one row per two-bar
        design.
    parameters : FloatArray
        Bar lengths, moduli, and integration-point count of
        :func:`two_bar_continuous_area_stiffness`.

    Returns
    -------
    FloatArray
        Total parallel stiffness as an (n_samples, 1) performance matrix, in newtons per metre.
    """
    return two_bar_continuous_area_stiffness(designs, parameters)[:, None]


def _layout(division: int) -> ComponentLayout:
    """Return the two-bar component layout: the first ``division`` columns, then the rest.

    Parameters
    ----------
    division : int
        Positive number of area values per bar.

    Returns
    -------
    ComponentLayout
        Two components of ``division`` columns each, in a ``2 * division`` design.
    """
    return ComponentLayout(
        (np.arange(division), division + np.arange(division)), dimension=2 * division
    )


def _combined_sampling_box(regions: Sequence[CandidateRegion], layout: ComponentLayout) -> Box:
    """Join the sampling box of each component region into one full-design box.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One region per component, in layout order.
    layout : ComponentLayout
        Design columns of each component.

    Returns
    -------
    Box
        Full-design box whose columns of each component are that region's sampling box.
    """
    lower = np.empty(layout.dimension)
    upper = np.empty(layout.dimension)
    for region, indices in zip(regions, layout.indices, strict=True):
        lower[indices] = region.sampling_box.lower
        upper[indices] = region.sampling_box.upper
    return Box(lower, upper)


def _finish_log_axes(axes: Axes, *, x_label: str, y_label: str, title: str) -> None:
    """Set a logarithmic vertical axis, the labels, the grid, and the legend of one plot.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes with the measure lines.
    x_label, y_label, title : str
        Axis labels and title; Matplotlib mathtext is allowed.

    Returns
    -------
    None
        No return value. Nonpositive and unavailable values are masked on the logarithmic
        axis. Axes without lines get no legend.
    """
    axes.set_yscale("log", nonpositive="mask")
    axes.grid(True, which="both")
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    axes.set_title(title, fontsize=14)
    if axes.get_lines():
        axes.legend(loc="best")


def _inches(size_cm: tuple[float, float]) -> tuple[float, float]:
    """Convert a figure size from centimetres to inches.

    Parameters
    ----------
    size_cm : tuple of float
        Positive width and height, in centimetres.

    Returns
    -------
    tuple of float
        Width and height, in inches.
    """
    return size_cm[0] / 2.54, size_cm[1] / 2.54


def _bar_stiffness(
    areas: FloatArray, length: float, modulus: float, point_count: int
) -> FloatArray:
    """Return the axial stiffness of one bar for each row of sampled areas.

    Parameters
    ----------
    areas : ndarray of shape (n_samples, n_divisions)
        Positive area samples at ``numpy.linspace(0, length, n_divisions)``.
    length, modulus : float
        Positive bar length and Young's modulus.
    point_count : int
        Number of integration points, at least two.

    Returns
    -------
    ndarray of shape (n_samples,)
        Reciprocal of the trapezoidal compliance ``integral of 1/(modulus*A(x)) dx``.

    Raises
    ------
    ValueError
        If a compliance is not positive and finite.
    """

    positions = np.linspace(0.0, length, point_count)
    if areas.shape[1] == 1:
        fine_areas = np.repeat(areas, point_count, axis=1)
    else:
        sample_positions = np.linspace(0.0, length, areas.shape[1])
        fine_areas = PchipInterpolator(sample_positions, areas, axis=1)(positions)
    # The range check below is the signal for an underflowing E*A or an overflowing compliance.
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        compliance: FloatArray = trapezoid(1.0 / (modulus * fine_areas), positions, axis=1)
    if not np.all(np.isfinite(compliance) & (compliance > 0.0)):
        raise ValueError("bar compliance is outside the positive finite double range")
    # A subnormal compliance gives an infinite reciprocal; the caller checks the total.
    with np.errstate(over="ignore"):
        return 1.0 / compliance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the continuous-area study, record it below RESULTS in the current folder, "
            "and show its summary figures at the end."
        )
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the small settings of FAST_FIRST_RUN instead of the full study",
    )
    parser.add_argument("--no-save", action="store_true", help="write no run folder")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    settings: ContinuousAreaSettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The library writes progress records but adds no log handlers. Display every record of
    # the searches, including the DEBUG label counts, while the runs work. Other libraries
    # keep the INFO threshold.
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("designoptpy").setLevel(logging.DEBUG)
    # The console output and the figures go into the run folder. The summary figures open
    # when the study ends.
    run(
        **settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
