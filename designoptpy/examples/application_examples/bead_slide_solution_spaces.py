# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare box and component solution spaces of the heights of a bead-slide curve.

A bead slides without friction along a curve from the start point ``(0, V)`` to the end point
``(H, 0)``. It starts at rest, and gravity alone accelerates it. The design variables are the
heights of the curve at ``N`` equally spaced interior positions ``x_i = i*H/(N + 1)``. Piecewise
cubic Hermite interpolation (PCHIP) joins the two fixed end points and the free heights into one
curve. :func:`bead_slide_mapping` builds this mapping from heights to travel time with the
quadratic-grid time model ``bead_slide_time`` of the adjacent ``engineering_applications``
module. A design is good when its travel time is at most the travel-time limit. The model has
no physical feasibility requirement, so every good design is also a valid design.

:func:`run` runs the study in seven steps and prints a line for each result:

1. It builds the mapping and evaluates the straight line from the start to the end point.
2. A gradient-based solver minimizes the travel time over the heights, from the straight line.
   The result is the numerical minimum-time curve.
3. It solves the analytical reference, the cycloid, with the solve evidence of
   ``solve_brachistochrone``.
4. It sets the travel-time limit, by default the straight-line time.
5. It searches a box solution space of the heights, from the numerical minimum-time curve.
6. It groups neighboring heights into components and searches component solution spaces with
   planar trimming and with corner removal, from the same curve and the same random state.
7. It prints the measure of each component region, the products, and their ratios to the box.

A run draws three kinds of summary figures: the minimum-time curve with the cycloid, the box
intervals of the heights over the curve, and one region figure per component. It also draws
the comparison views of the three searches. With a run folder it saves the metric views of
each search, the case figures, and closes them at once.

The default study searches with 200 iterations in each phase and 100 samples per iteration, so
it is a long run; the README of the examples gives its cost relative to the other examples.
The three searches take most of the default run, and the figure export most of the rest. A
fast first run with the small settings of :data:`FAST_FIRST_RUN` is short; most of it is the
export of the figures in PNG and PDF::

    from examples.application_examples.bead_slide_solution_spaces import FAST_FIRST_RUN, run

    study = run(**FAST_FIRST_RUN)
    study.minimum_time, study.cycloid_time, study.planar_measure_ratio

By default, :func:`run` records the study in a new
``RESULTS/bead_slide_solution_spaces/<timestamp>`` folder below the current folder: the console
output, the summary figures in PNG and PDF, the comparison views in ``ResultsComparison``, the
case figures in ``ResultsBox``, ``ResultsPlanarTrimming``, and ``ResultsCornerRemoval``, and
``Results.json``, the settings after the defaults and the numerical outcomes: the times, the
cycloid solve evidence, the box, and the measures of the three searches. After the run folder
closes, the function shows the summary figures and waits until the user closes their windows.
``results_folder=None`` writes no file, ``show_figures=False`` opens no window, and
``keep_figures=True`` keeps the summary figures open after the call. Direct
execution runs the default study. ``python bead_slide_solution_spaces.py --fast-first-run``
runs the small study, and ``--no-save`` and ``--no-show`` turn off the run folder and the
windows. Importing the module runs no search.

Theory:

1. Curve as design variables. The heights at the interior nodes, with the fixed start and end
   heights, define one PCHIP curve. PCHIP adds no extremum between two nodes, so a curve whose
   heights stay at most ``V`` never rises above its start. Each height lies in ``[-V, V]``; the
   bounds apply to the nodes, not to the interpolant.
2. Numerical minimum-time curve. Its heights are the start design of every solution space.
   With the default limit, it is a good design, because it is at least as fast as the
   straight line, where the solver starts.
3. Analytical reference. The cycloid is the brachistochrone: no curve is faster. So the
   numerical minimum time is at least the cycloid time and at most the straight-line time.
4. Requirement. A design is good when its travel time is at most ``travel_time_limit``. The
   default limit, the straight-line time, makes a good design at least as fast as the
   straight line.
5. Box solution space. Solution space optimization (SSO) samples designs in a candidate box,
   grows and trims it in the exploration phase, and only trims it in the consolidation phase.
   Each height then has an interval, and every combination of values is expected to be good.
6. Component solution spaces. Neighboring heights form groups of at most
   ``component_group_size`` heights (the last group can hold fewer). Each group, a component,
   gets its own candidate region. Planar trimming cuts with planes; corner removal removes boxes
   at the corners. A component region can follow the shape of the good designs, so it can have
   a larger measure than the box of the same heights.
7. Comparison. The measure of a component region is its length, area, or volume. The product
   over the components is the measure of the whole solution space. Its ratio to the box measure
   shows the gain. Each method starts from the same random state. This pairing is called common
   random numbers: the result of one method does not depend on the random numbers that earlier
   methods drew, and the comparison of planar trimming and corner removal, which use the same
   sampler, has less random noise.

Limits. The regions come from finite samples and certify nothing. The iteration counts are
fixed, so each run does all consolidation iterations. The termination reason describes only the
last batch: ``consolidation-complete`` when every design of the last batch was good,
``iteration-limit`` otherwise. A region of purity ``p`` gives an all-good batch of 100
independent designs with probability ``p**100``, so the termination reason of one run depends
on the seed. A short run can give a corner-removal product below the box product; the theory
states that a component region *can* be larger, not that it is. A given ``travel_time_limit``
below the numerical minimum time makes the start design bad; the searches then run as the
library defines (the box search logs a warning that the initial design should meet the
requirements). The polyline time model approximates each smooth curve; its error falls as
``interpolation_points`` grows.

Supported numeric domain: ordinary engineering magnitudes in double precision, in metres and
seconds.
"""

from __future__ import annotations

import argparse
import functools
import logging
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict, cast

import numpy as np

from designoptpy.core import (
    ContinuousMappingSetup,
    ContinuousVariableMapping,
    FunctionalDesignBatch,
)
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import copy_generator
from designoptpy.core.validation import validate_integer
from designoptpy.point import (
    EvaluationBudget,
    MappedOptimizationResult,
    optimize_quantities_of_interest,
)
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    CornerRemovalRegion,
    MappingEvaluator,
    PlanarRegion,
    ShapeType,
    TrimmingOrderMode,
    TrimmingPasses,
    optimize_box,
    optimize_components,
)

if TYPE_CHECKING or __package__:
    from .engineering_applications import (
        BrachistochroneSolution,
        bead_slide_time,
        solve_brachistochrone,
    )
else:
    from engineering_applications import (
        BrachistochroneSolution,
        bead_slide_time,
        solve_brachistochrone,
    )

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Gravitational acceleration of the time model ``bead_slide_time``, in m/s².
GRAVITY: Final[float] = 9.80
# Saved summary figures use the golden ratio and a height of 8.5 cm.
_FIGURE_SIZE_CM: Final[tuple[float, float]] = ((1.0 + math.sqrt(5.0)) / 2.0 * 8.5, 8.5)
_FIGURE_FORMATS: Final[tuple[str, ...]] = ("png", "pdf")
# Each method has one label in every printed line and figure.
_METHOD_LABELS: Final[tuple[str, str, str]] = ("Box", "Planar trimming", "Corner removal")
_CASE_FOLDERS: Final[tuple[str, str, str]] = (
    "ResultsBox",
    "ResultsPlanarTrimming",
    "ResultsCornerRemoval",
)


class BeadSlideSettings(TypedDict, total=False):
    """Name the study keywords of :func:`run`.

    Each key is a keyword of :func:`run`, with the same meaning and type. A typed dictionary
    declares the value type of each key, so ``**settings`` passes type-checked keywords. The
    study record :class:`BeadSlideStudy` stores every key after the defaults are applied. The
    keywords ``rng``, ``results_folder``, ``show_figures``, and ``keep_figures`` are not keys;
    the record holds the effect of the output keywords in ``run_folder`` and ``figures``.
    """

    horizontal_distance: float
    vertical_distance: float
    number_heights: int
    interpolation_points: int
    travel_time_limit: float | None
    iterations_per_phase: int
    number_samples: int
    growth_rate: float
    component_group_size: int
    minimum_padding: int
    maximum_padding: int
    minimum_time_evaluation_budget: int | None
    reference_endpoint_tolerance: float
    case_figures: bool | None
    logging_level: int | str | None


#: Small settings of a fast first run: 20 iterations per phase and 50 samples per iteration.
#: The other settings keep their defaults. The smaller budgets reduce the work and can give
#: smaller or less pure regions than the default study.
FAST_FIRST_RUN: Final[BeadSlideSettings] = {"iterations_per_phase": 20, "number_samples": 50}


@dataclass(frozen=True, slots=True, eq=False)
class BeadSlideStudy(ImmutableArrayRecord):
    """Store the bead-slide study: the curves, the times, and the three solution spaces.

    Attributes
    ----------
    settings : BeadSlideSettings
        Every study keyword of :func:`run` after the defaults. ``case_figures`` holds the
        resolved Boolean. ``travel_time_limit`` and ``minimum_time_evaluation_budget`` hold the
        given value, ``None`` for the default.
    run_folder : pathlib.Path or None
        Folder of the written files, or ``None`` when ``results_folder`` was ``None``.
    elapsed_seconds : float
        Wall-clock time of the study, in seconds. It ends before the figure windows open.
    mapping : ContinuousVariableMapping
        Mapping from the ``N`` heights to the travel time (:func:`bead_slide_mapping`).
    node_positions : ndarray of shape (N,)
        Increasing horizontal positions of the free heights, in metres.
    design_space : Box
        Bounds ``[-V, V]`` of every height, in metres.
    component_indices : tuple of ndarray
        Zero-based height indices of each component, in layout order.
    straight_line_design : ndarray of shape (N,)
        Heights of the straight line from the start to the end point, in metres.
    straight_line_time : float
        Travel time of the straight line, in seconds. The quadratic-grid model is exact for it.
    travel_time_limit : float
        Travel-time limit of the requirement, in seconds.
    minimum_time_result : MappedOptimizationResult
        Result of the minimum-time solve, with the solver status, the solver history, and the
        mapping evaluations.
    minimum_time_design : ndarray of shape (N,)
        Heights of the numerical minimum-time curve, in metres, inside the design space.
    minimum_time : float
        Travel time of the numerical minimum-time curve, in seconds.
    cycloid : BrachistochroneSolution
        Analytical reference, with the solve evidence in ``cycloid.evidence``.
    cycloid_time : float
        Travel time of the cycloid, ``theta*sqrt(r/9.80)``, in seconds.
    box_result : BoxOptimizationResult
        Box search, with its box in ``candidate_box`` and its iteration history.
    planar_result, corner_result : ComponentOptimizationResult
        Component searches with planar trimming and with corner removal.
    box_measures : ndarray of shape (n_components,)
        Exact measure of the box restricted to the heights of each component: its length,
        area, or volume, in metres to the power of the component size.
    planar_measures, corner_measures : ndarray of shape (n_components,) or None
        ``final_component_measure`` of each component search, in layout order. ``None`` when a
        component measure is unavailable.
    planar_measure_ratio, corner_measure_ratio : float or None
        Product of the component measures divided by the product of ``box_measures``.
        ``None`` when a product is unavailable or the box product is not positive and finite.
    figures : tuple of matplotlib.figure.Figure
        Figures kept open after the call; empty when ``keep_figures`` is False. They hold the
        summary figures, the comparison views, and, when case figures were drawn without a run
        folder, the metric views of each search. They are pyplot figures: pyplot keeps them
        registered until ``matplotlib.pyplot.close(figure)``.
    """

    settings: BeadSlideSettings = field(metadata={"immutable": "opaque"})
    run_folder: Path | None
    elapsed_seconds: float
    mapping: ContinuousVariableMapping = field(metadata={"immutable": "opaque"})
    node_positions: FloatArray
    design_space: Box
    component_indices: tuple[IntArray, ...]
    straight_line_design: FloatArray
    straight_line_time: float
    travel_time_limit: float
    minimum_time_result: MappedOptimizationResult = field(metadata={"immutable": "opaque"})
    minimum_time_design: FloatArray
    minimum_time: float
    cycloid: BrachistochroneSolution
    cycloid_time: float
    box_result: BoxOptimizationResult
    planar_result: ComponentOptimizationResult
    corner_result: ComponentOptimizationResult
    box_measures: FloatArray
    planar_measures: FloatArray | None
    corner_measures: FloatArray | None
    planar_measure_ratio: float | None
    corner_measure_ratio: float | None
    figures: tuple[Figure, ...] = field(metadata={"immutable": "opaque"})


def bead_slide_mapping(
    *,
    horizontal_distance: float = 4.0,
    vertical_distance: float = 2.0,
    number_heights: int = 15,
    interpolation_points: int = 5000,
) -> ContinuousMappingSetup:
    """Build the mapping from the interior heights of a bead-slide curve to its travel time.

    The curve joins the start point ``(0, V)`` to the end point ``(H, 0)``. Its design
    variables are the heights at ``N`` equally spaced interior positions
    ``x_i = i*H/(N + 1)``, ``i = 1..N``. The mapping joins the fixed end points and the
    heights of one design row into one PCHIP curve and returns its travel time.

    Parameters
    ----------
    horizontal_distance : float, default=4.0
        Positive finite horizontal distance ``H`` from the start to the end point, in metres.
    vertical_distance : float, default=2.0
        Positive finite drop ``V`` from the start to the end point, in metres.
    number_heights : int, default=15
        Number ``N`` of free heights, an integer of at least one. One height sits at ``H/2``.
    interpolation_points : int, default=5000
        Number ``P`` of quadratically spaced points of the time model, an integer of at least
        two.

    Returns
    -------
    ContinuousMappingSetup
        ``mapping`` maps a design matrix of shape ``(n_samples, N)`` (heights in metres) to one
        performance column of travel times in seconds, with no physical feasibility column.
        ``mapping.parameter_points[0]`` holds the ``N`` node positions. ``functional_bounds``
        holds ``[-V, V]`` for every height, and ``initial_design`` holds ``V/2`` for every
        height.

    Raises
    ------
    TypeError
        If a distance is not a real number, or a count is not an integer (a Boolean is not
        an integer).
    ValueError
        If a distance is not positive and finite, or a count is below its minimum.

    Notes
    -----
    Nodes. The free nodes are ``linspace(H/(N + 1), H - H/(N + 1), N)``; the fixed points
    ``(0, V)`` and ``(H, 0)`` complete the curve. Fixed points and free nodes never coincide.

    Interpolation. Piecewise cubic Hermite interpolation (PCHIP) joins the nodes with cubic
    pieces whose end slopes preserve the shape of the data. It adds no extremum between two
    nodes, so a curve with heights at most ``V`` never rises above its start. The interpolant
    extrapolates, but the time model evaluates it only inside ``[0, H]``.

    Time model. ``bead_slide_time`` evaluates the curve at ``x_k = H*(k/(P - 1))**2``, the
    closest spacing near the release at rest. Energy conservation gives the speed
    ``v = sqrt(2*g*max(V - h, 0))`` with ``g = 9.80`` m/s². On each straight segment the
    tangential acceleration is constant, so the segment time is exactly
    ``2*length/(v0 + v1)``. The sum approximates the time of the smooth curve by its polyline;
    the straight line is exact for every ``P``. A segment flat at the start height gives
    ``+inf``, a model rejection. A curve that rises above its start raises ``ValueError``
    during a mapping call.
    """

    distances, count, points = _checked_geometry(
        horizontal_distance, vertical_distance, number_heights, interpolation_points
    )
    horizontal, vertical = distances
    step = horizontal / (count + 1)
    # A module-level function with bound arguments keeps the mapping picklable.
    system = functools.partial(
        _travel_time_column, system_parameters=(horizontal, vertical, float(points))
    )
    return ContinuousVariableMapping.from_design_spaces(
        system,
        [[step], [horizontal - step]],
        [[-vertical], [vertical]],
        [vertical / 2.0],
        number_of_free_interpolation_nodes=count,
        fixed_point_locations=[[0.0], [horizontal]],
        fixed_point_values=[[vertical], [0.0]],
    )


def run(
    *,
    horizontal_distance: float = 4.0,
    vertical_distance: float = 2.0,
    number_heights: int = 15,
    interpolation_points: int = 5000,
    travel_time_limit: float | None = None,
    iterations_per_phase: int = 200,
    number_samples: int = 100,
    growth_rate: float = 0.005,
    component_group_size: int = 3,
    minimum_padding: int = 1000,
    maximum_padding: int = 10_000,
    minimum_time_evaluation_budget: int | None = None,
    reference_endpoint_tolerance: float = 1e-8,
    case_figures: bool | None = None,
    logging_level: int | str | None = "debug",
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> BeadSlideStudy:
    """Compare box, planar-trimming, and corner-removal solution spaces of bead-curve heights.

    The function minimizes the travel time over the heights, solves the cycloid reference, and
    searches a box solution space and two component solution spaces around the numerical
    minimum-time curve. It prints one line per result (see the module docstring). Then it
    draws the summary figures and the comparison views, and, with ``case_figures``, the metric
    views of each search. After the run folder closes, it shows the summary figures
    (``show_figures``) and then keeps them open (``keep_figures``) or closes them. When no
    file, no window, and no returned record uses a figure, the function draws none. The
    defaults are the full study. ``run(**FAST_FIRST_RUN)`` runs the small settings of
    :data:`FAST_FIRST_RUN`; any other keyword can still be changed.

    Parameters
    ----------
    horizontal_distance : float, default=4.0
        Positive finite horizontal distance ``H`` from the start to the end point, in metres.
    vertical_distance : float, default=2.0
        Positive finite drop ``V`` from the start to the end point, in metres.
    number_heights : int, default=15
        Number ``N`` of free heights, an integer of at least one.
    interpolation_points : int, default=5000
        Points of the quadratic time grid, an integer of at least two.
    travel_time_limit : float or None, default=None
        Positive finite travel-time limit of a good design, in seconds. ``None`` uses the
        straight-line time. A limit below the numerical minimum time makes the start design of
        the searches bad.
    iterations_per_phase : int, default=200
        Nonnegative number of iterations of each phase, exploration and consolidation, of each
        search. Both phases always run all of them.
    number_samples : int, default=100
        Positive number of samples per iteration in both phases.
    growth_rate : float, default=0.005
        Finite initial growth rate of the candidate regions. Adaptive growth then adapts it in
        ``[0, 0.2]``. It must be positive when ``iterations_per_phase`` is positive, because
        the searches start from a point and zero growth keeps it flat; zero is allowed only
        without iterations.
    component_group_size : int, default=3
        Largest number of neighboring heights in one component: 1, 2, or 3. The figures show
        at most three variables.
    minimum_padding : int, default=1000
        Nonnegative fewest padding rows of each component iteration.
    maximum_padding : int, default=10000
        Most padding rows of each component iteration, at least ``minimum_padding``.
    minimum_time_evaluation_budget : int or None, default=None
        Positive cap on the model rows of the minimum-time solve, or ``None`` for the solver
        default. A denied batch gives the status ``max_evaluations`` and the last iterate.
    reference_endpoint_tolerance : float, default=1e-8
        Positive finite relative endpoint tolerance of the cycloid reference
        (``endpoint_tolerance`` of ``solve_brachistochrone``).
    case_figures : bool or None, default=None
        Draw the metric views of each search. ``None`` draws them when a run folder exists.
        With a run folder they are saved into ``ResultsBox``, ``ResultsPlanarTrimming``, and
        ``ResultsCornerRemoval`` and closed at once. Without a run folder they are shown and
        kept with the summary figures. A search without iterations has no metric views.
    logging_level : int, str, or None, default="debug"
        Lowest severity of the progress records that each search writes (see
        :class:`designoptpy.sso.BoxSsoOptions`). ``"debug"`` writes every record: the label
        counts and the purity and measure of each iteration. ``None`` or ``"off"`` writes
        none. The records reach the console only when the caller configures logging; direct
        execution of this module shows every record.
    rng : numpy.random.Generator, int, or None, default=4
        Random generator, integer seed, or ``None`` for fresh entropy, converted once with
        ``numpy.random.default_rng``. Each search receives a full copy of it, so every search
        starts from the same random state and a supplied generator does not advance.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped ``bead_slide_solution_spaces`` run folder. A relative path
        is relative to the current folder. The run folder records the console output, the
        figures in PNG and PDF, and ``Results.json``, the settings and the numerical outcomes,
        as its last file. The console prints the run folder first. ``None`` writes no file.
    show_figures : bool, default=True
        Show the summary figures after the run folder closes. Without ``keep_figures``, the
        call waits until the user closes the windows and then closes the figures.
    keep_figures : bool, default=False
        Keep the summary figures open after the call and return them in
        :attr:`BeadSlideStudy.figures`. With ``show_figures``, the windows open without
        waiting. Without ``show_figures``, nothing is displayed until the caller calls
        ``matplotlib.pyplot.show()``.

    Returns
    -------
    BeadSlideStudy
        The settings, the curves, the times, the three search results, the measures, and the
        kept figures.

    Raises
    ------
    TypeError
        If a keyword has the wrong kind: a distance, tolerance, limit, or growth rate that is
        not a real number, a count that is not an integer (a Boolean is not an integer), or a
        figure option that is not a Boolean (``case_figures`` also accepts ``None``).
    ValueError
        If a keyword is outside its domain, for example
        ``"component_group_size must be an integer between 1 and 3"``. The checks, including
        the check of ``logging_level`` by the search options, run before the run folder opens,
        so an invalid call writes no file.
    RuntimeError
        If the minimum-time solve evaluated no design
        (``minimum_time_evaluation_budget`` too small for the first batch).
    UnqualifiedCycloidError
        If the cycloid reference fails its qualification checks (see
        ``solve_brachistochrone``).

    Notes
    -----
    Minimum-time solve. ``optimize_quantities_of_interest`` minimizes the travel time, the
    performance measure itself, over the heights inside the design space, from the straight
    line, with its default local solver (sequential least squares programming, SLSQP, with
    finite differences). A different solver stops at slightly different heights.

    Search settings. These are selected policies, not calibrated optima. Every search uses
    ``number_samples`` samples per iteration, adaptive growth from ``growth_rate`` with the
    target accepted fraction 0.7, the minimum purity reset 0.0, fixed iteration counts in both
    phases, reduced trimming passes, and the trimming order score-ascending-then-descending.
    The component searches add the padding limits, the advanced shape construction in both
    phases, and the region type: planar trimming or corner removal for every component. Every
    other option keeps the library default.

    Start design and random state. Every search starts from the numerical minimum-time curve.
    Each search receives a full copy of one generator (``copy_generator``), so all three start
    from the same random state (common random numbers).

    Measures. The box measure of a component is the product of the box interval lengths of
    its heights. A component region reports its own measure. The products over the components
    and their ratios to the box product compare the methods.

    Output. While the run folder is open, it captures the console output of the whole process.
    The function therefore shows the figures only after the run folder closes. It draws with
    pyplot interactive mode off. A call that fails closes the figures that it created before
    the error propagates.
    """

    started = time.perf_counter()
    # Check every keyword before the run folder opens, so an invalid call writes no file.
    settings = _checked_settings(
        horizontal_distance=horizontal_distance,
        vertical_distance=vertical_distance,
        number_heights=number_heights,
        interpolation_points=interpolation_points,
        travel_time_limit=travel_time_limit,
        iterations_per_phase=iterations_per_phase,
        number_samples=number_samples,
        growth_rate=growth_rate,
        component_group_size=component_group_size,
        minimum_padding=minimum_padding,
        maximum_padding=maximum_padding,
        minimum_time_evaluation_budget=minimum_time_evaluation_budget,
        reference_endpoint_tolerance=reference_endpoint_tolerance,
        case_figures=case_figures,
        logging_level=logging_level,
        show_figures=show_figures,
        keep_figures=keep_figures,
    )
    horizontal = settings["horizontal_distance"]
    vertical = settings["vertical_distance"]
    count = settings["number_heights"]

    # Search settings of every method (selected policies, not calibrated optima): adaptive
    # growth with the target accepted fraction 0.7, no purity reset, fixed iteration counts in
    # both phases, reduced trimming passes, and the score-ascending-then-descending trimming
    # order. The options records also check logging_level before the run folder opens.
    iterations = settings["iterations_per_phase"]
    box_options = BoxSsoOptions(
        number_samples=settings["number_samples"],
        adaptive_growth=True,
        growth_rate=settings["growth_rate"],
        target_accepted_fraction=0.7,
        minimum_purity_reset=0.0,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        maximum_exploration_iterations=iterations,
        maximum_consolidation_iterations=iterations,
        trimming_passes=TrimmingPasses.REDUCED,
        trimming_order=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
        logging_level=settings["logging_level"],
        # The IntervalBounds metric view reads the box before and after each trim.
        save_candidate_box_before_trim=True,
        save_candidate_box_after_trim=True,
    )
    # The component searches add padding rows for the shape construction and trimming, the
    # advanced shape construction in both phases, and one region type for every component.
    planar_options = ComponentSsoOptions(
        number_samples=settings["number_samples"],
        adaptive_growth=True,
        growth_rate=settings["growth_rate"],
        target_accepted_fraction=0.7,
        minimum_purity_reset=0.0,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        maximum_exploration_iterations=iterations,
        maximum_consolidation_iterations=iterations,
        trimming_passes=TrimmingPasses.REDUCED,
        trimming_order=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
        logging_level=settings["logging_level"],
        minimum_padding=settings["minimum_padding"],
        maximum_padding=settings["maximum_padding"],
        shape_type=ShapeType.ADVANCED,
        candidate_factories=PlanarRegion,
    )
    # Corner removal differs from planar trimming only in its region type.
    corner_options = replace(planar_options, candidate_factories=CornerRemovalRegion)
    # Common random numbers: every search receives a full copy of this generator, so every
    # search starts from the same random state. The searches therefore do not depend on the
    # draws of earlier searches, and the comparison of the methods has less random noise. A
    # supplied generator is copied, not advanced.
    generator = np.random.default_rng(rng)

    figures: list[Figure] = []
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("bead_slide_solution_spaces", results_folder=Path(results_folder))
        ) as archive:
            run_folder = None if archive is None else archive.path
            if run_folder is not None:
                print(f"Run folder: {run_folder}", flush=True)
            # Case figures need a run folder unless the caller asks for them explicitly.
            draw_case_figures = (
                run_folder is not None
                if settings["case_figures"] is None
                else settings["case_figures"]
            )
            settings["case_figures"] = draw_case_figures

            # Step 1: the mapping from heights to travel time, and the straight line.
            setup = bead_slide_mapping(
                horizontal_distance=horizontal,
                vertical_distance=vertical,
                number_heights=count,
                interpolation_points=settings["interpolation_points"],
            )
            node_positions = setup.mapping.parameter_points[0]
            straight_line_design = vertical * (1.0 - node_positions / horizontal)
            straight_line_response = setup.mapping.response(straight_line_design[None, :])
            assert straight_line_response.performance is not None
            straight_line_time = float(straight_line_response.performance[0, 0])
            # On a straight line of length L, the constant acceleration g*V/L from rest gives
            # L = g*V/L * T**2 / 2, so T = sqrt(2*L**2/(g*V)).
            analytic_time = math.sqrt(2.0 * (horizontal**2 + vertical**2) / (GRAVITY * vertical))
            print(
                f"Straight-line time: {straight_line_time:.6g} s "
                f"(analytic sqrt(2*(H^2 + V^2)/(g*V)) = {analytic_time:.6g} s)",
                flush=True,
            )

            # Step 2: minimize the travel time over the heights, from the straight line.
            budget = settings["minimum_time_evaluation_budget"]
            minimum_time_result = optimize_quantities_of_interest(
                setup.mapping,
                straight_line_design,
                setup.functional_bounds[0],
                setup.functional_bounds[1],
                # The objective is the performance measure itself: the travel time.
                lambda performance, physical: performance,
                evaluation_budget=None if budget is None else EvaluationBudget(total=budget),
            )
            minimum_time = float(minimum_time_result.objective)
            if math.isnan(minimum_time):
                raise RuntimeError(
                    "the minimum-time solve evaluated no design; "
                    "increase minimum_time_evaluation_budget"
                )
            minimum_time_design = minimum_time_result.design
            print(
                f"Numerical minimum-time curve: {minimum_time:.6g} s "
                f"(straight line: {straight_line_time:.6g} s); solver status "
                f"{minimum_time_result.optimization.status.value}; "
                f"{minimum_time_result.number_of_evaluations} model rows.",
                flush=True,
            )

            # Step 3: the analytical reference, the cycloid, with its solve evidence.
            cycloid = solve_brachistochrone(
                horizontal,
                vertical,
                endpoint_tolerance=settings["reference_endpoint_tolerance"],
            )
            cycloid_time = cycloid.travel_time
            evidence = cycloid.evidence
            assert evidence is not None
            endpoint_residual = evidence.endpoint_residual
            assert endpoint_residual is not None
            print(
                f"Analytical cycloid: radius {cycloid.radius:.6g} m, "
                f"angle {cycloid.terminal_angle:.6g} rad, time {cycloid_time:.6g} s.",
                flush=True,
            )
            print(
                f"Cycloid solve evidence: {evidence.iterations} iterations, "
                f"{evidence.function_evaluations} residual evaluations, endpoint residual "
                f"[{endpoint_residual[0]:.3e}, {endpoint_residual[1]:.3e}] m "
                f"(tolerance {evidence.endpoint_tolerance:g} times each distance).",
                flush=True,
            )

            # Step 4: the requirement. A good design is at most as slow as the limit.
            given_limit = settings["travel_time_limit"]
            limit = straight_line_time if given_limit is None else given_limit
            print(
                f"Travel-time limit: {limit:.6g} s "
                f"({'straight line' if given_limit is None else 'given'}).",
                flush=True,
            )
            evaluator = MappingEvaluator(setup.mapping, performance_upper=limit)
            design_space = Box(setup.functional_bounds[0], setup.functional_bounds[1])

            # Step 5: the box search, from the numerical minimum-time curve.
            box_started = time.perf_counter()
            box_result = optimize_box(
                evaluator,
                minimum_time_design,
                design_space,
                options=box_options,
                rng=copy_generator(generator),
            )
            _print_search(_METHOD_LABELS[0], box_result, time.perf_counter() - box_started)

            # Step 6: groups of neighboring heights, then the two component searches.
            size = settings["component_group_size"]
            groups = tuple(
                np.arange(start, min(start + size, count)) for start in range(0, count, size)
            )
            layout = ComponentLayout(groups, dimension=count)
            component_results: list[ComponentOptimizationResult] = []
            for label, options in zip(
                _METHOD_LABELS[1:], (planar_options, corner_options), strict=True
            ):
                component_started = time.perf_counter()
                component_results.append(
                    optimize_components(
                        evaluator,
                        minimum_time_design,
                        design_space,
                        layout,
                        options=options,
                        rng=copy_generator(generator),
                    )
                )
                _print_search(label, component_results[-1], time.perf_counter() - component_started)
            planar_result, corner_result = component_results

            # Step 7: the measure of each component and the products of the three methods.
            box = box_result.candidate_box
            box_measures = np.array(
                [float(np.prod(box.upper[group] - box.lower[group])) for group in groups]
            )
            planar_measures = planar_result.final_component_measure
            corner_measures = corner_result.final_component_measure
            for index, group in enumerate(groups):
                heights = ", ".join(str(int(height) + 1) for height in group)
                print(
                    f"Component {index + 1} (heights {heights}): box {box_measures[index]:.6g}, "
                    f"planar trimming {_measure_text(planar_measures, index)}, "
                    f"corner removal {_measure_text(corner_measures, index)}",
                    flush=True,
                )
            box_product = float(np.prod(box_measures))
            planar_product = None if planar_measures is None else float(np.prod(planar_measures))
            corner_product = None if corner_measures is None else float(np.prod(corner_measures))
            planar_ratio = _measure_ratio(planar_product, box_product)
            corner_ratio = _measure_ratio(corner_product, box_product)
            print(f"Total box measure: {box_product:g}", flush=True)
            print(
                f"Total component measure (planar trimming): {_number_text(planar_product)}",
                flush=True,
            )
            print(
                f"Total component measure (corner removal): {_number_text(corner_product)}",
                flush=True,
            )
            print(f"Total increase (planar trimming): {_number_text(planar_ratio)}x", flush=True)
            print(f"Total increase (corner removal): {_number_text(corner_ratio)}x", flush=True)

            # Figures: draw them only when a file, a window, or the returned record uses them.
            if run_folder is not None or show_figures or keep_figures:
                figures.extend(
                    _draw_figures(
                        node_positions=node_positions,
                        horizontal_distance=horizontal,
                        vertical_distance=vertical,
                        interpolation_points=settings["interpolation_points"],
                        minimum_time_design=minimum_time_design,
                        minimum_time=minimum_time,
                        cycloid=cycloid,
                        travel_time_limit=limit,
                        groups=groups,
                        results=(box_result, planar_result, corner_result),
                        box_measures=box_measures,
                        component_measures=(planar_measures, corner_measures),
                        case_figures=draw_case_figures,
                        run_folder=run_folder,
                    )
                )

            # The elapsed time is computed once and printed.
            elapsed = time.perf_counter() - started
            print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
            if run_folder is not None:
                # The results file is the last file of the run. It holds the settings after
                # the defaults and the numerical outcomes; the returned record keeps the
                # mapping, the solver results, and the regions.
                write_run_results(
                    run_folder,
                    run_name="bead_slide_solution_spaces",
                    elapsed_seconds=elapsed,
                    settings={
                        "horizontal_distance": horizontal,
                        "vertical_distance": vertical,
                        "number_heights": count,
                        "interpolation_points": settings["interpolation_points"],
                        "travel_time_limit": settings["travel_time_limit"],
                        "minimum_time_evaluation_budget": budget,
                        "iterations_per_phase": iterations,
                        "number_samples": settings["number_samples"],
                        "growth_rate": settings["growth_rate"],
                        "component_group_size": size,
                        "minimum_padding": settings["minimum_padding"],
                        "maximum_padding": settings["maximum_padding"],
                        "reference_endpoint_tolerance": settings["reference_endpoint_tolerance"],
                        "case_figures": draw_case_figures,
                        "seed": (
                            int(rng)
                            if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                            else None
                        ),
                    },
                    results={
                        "node_positions": node_positions.tolist(),
                        "design_space": {
                            "lower": design_space.lower.tolist(),
                            "upper": design_space.upper.tolist(),
                        },
                        "component_indices": [group.tolist() for group in groups],
                        "straight_line_design": straight_line_design.tolist(),
                        "straight_line_time": straight_line_time,
                        "travel_time_limit": limit,
                        "minimum_time_design": minimum_time_design.tolist(),
                        "minimum_time": minimum_time,
                        "minimum_time_status": minimum_time_result.optimization.status.value,
                        "minimum_time_evaluations": minimum_time_result.number_of_evaluations,
                        "cycloid_time": cycloid_time,
                        "cycloid_evidence": {
                            "termination": evidence.termination,
                            "iterations": evidence.iterations,
                            "function_evaluations": evidence.function_evaluations,
                            "angle": evidence.angle,
                            "angle_residual": evidence.angle_residual,
                            "radius": evidence.radius,
                            "endpoint_residual": endpoint_residual.tolist(),
                            "failed_checks": list(evidence.failed_checks),
                            "max_function_evaluations": evidence.max_function_evaluations,
                            "endpoint_tolerance": evidence.endpoint_tolerance,
                        },
                        "box": {"lower": box.lower.tolist(), "upper": box.upper.tolist()},
                        "box_search": {
                            "termination_reason": box_result.termination_reason.value,
                            "final_measure": box_result.final_measure,
                        },
                        "planar_search": {
                            "termination_reason": planar_result.termination_reason.value,
                            "final_measure": planar_result.final_measure,
                        },
                        "corner_search": {
                            "termination_reason": corner_result.termination_reason.value,
                            "final_measure": corner_result.final_measure,
                        },
                        "box_measures": box_measures.tolist(),
                        "planar_measures": (
                            None if planar_measures is None else planar_measures.tolist()
                        ),
                        "corner_measures": (
                            None if corner_measures is None else corner_measures.tolist()
                        ),
                        "planar_measure_ratio": planar_ratio,
                        "corner_measure_ratio": corner_ratio,
                    },
                )
    except BaseException:
        # A failed call returns no figure, so the figures that it created do not stay open.
        if figures:
            import matplotlib.pyplot as plt

            for created in figures:
                plt.close(created)
        raise

    # Show the figures after the run folder closes. While it is open, the run folder captures
    # the console output of the whole process.
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return BeadSlideStudy(
        settings=settings,
        run_folder=run_folder,
        elapsed_seconds=elapsed,
        mapping=setup.mapping,
        node_positions=node_positions,
        design_space=design_space,
        component_indices=groups,
        straight_line_design=straight_line_design,
        straight_line_time=straight_line_time,
        travel_time_limit=limit,
        minimum_time_result=minimum_time_result,
        minimum_time_design=minimum_time_design,
        minimum_time=minimum_time,
        cycloid=cycloid,
        cycloid_time=cycloid_time,
        box_result=box_result,
        planar_result=planar_result,
        corner_result=corner_result,
        box_measures=box_measures,
        planar_measures=planar_measures,
        corner_measures=corner_measures,
        planar_measure_ratio=planar_ratio,
        corner_measure_ratio=corner_ratio,
        figures=tuple(figures) if keep_figures else (),
    )


def _draw_figures(
    *,
    node_positions: FloatArray,
    horizontal_distance: float,
    vertical_distance: float,
    interpolation_points: int,
    minimum_time_design: FloatArray,
    minimum_time: float,
    cycloid: BrachistochroneSolution,
    travel_time_limit: float,
    groups: tuple[IntArray, ...],
    results: tuple[BoxOptimizationResult, ComponentOptimizationResult, ComponentOptimizationResult],
    box_measures: FloatArray,
    component_measures: tuple[FloatArray | None, FloatArray | None],
    case_figures: bool,
    run_folder: Path | None,
) -> list[Figure]:
    """Draw the summary figures, the comparison views, and the case figures of the study.

    The function draws ``minimum_time_curve``, ``box_solution_space_curve``, and one
    ``component_solution_space_{j}`` per component, then the comparison views of the three
    searches, and, with ``case_figures``, the metric views of each search. With a run folder
    it saves the summary figures in PNG and PDF, the comparison views in
    ``ResultsComparison``, and the case figures in their method folders, which it closes at
    once.

    Parameters
    ----------
    node_positions : FloatArray
        Increasing positions of the ``N`` free heights, in metres.
    horizontal_distance, vertical_distance : float
        Positive distances ``H`` and ``V``, in metres.
    interpolation_points : int
        Number of angles of the drawn cycloid path, at least two.
    minimum_time_design : FloatArray
        Heights of the numerical minimum-time curve, shape ``(N,)``.
    minimum_time : float
        Travel time of the numerical minimum-time curve, in seconds.
    cycloid : BrachistochroneSolution
        Analytical reference.
    travel_time_limit : float
        Travel-time limit, in seconds.
    groups : tuple of IntArray
        Zero-based height indices of each component.
    results : tuple
        Box, planar-trimming, and corner-removal results, in this order.
    box_measures : FloatArray
        Box measure of each component.
    component_measures : tuple of FloatArray or None
        Planar-trimming and corner-removal component measures, each ``None`` when unavailable.
    case_figures : bool
        Draw the metric views of each search.
    run_folder : pathlib.Path or None
        Existing run folder, or ``None`` to save no file.

    Returns
    -------
    list of matplotlib.figure.Figure
        Pyplot figures to show or keep: the summary figures, the comparison views, and the
        case figures drawn without a run folder. Case figures drawn with a run folder are
        already closed and are not returned.

    Notes
    -----
    Matplotlib and the plotting views load only here, so a run without figures does not pay
    their import time. Pyplot interactive mode displays a figure when it is created, so the
    function draws with interactive mode off and restores the previous mode on exit. A
    drawing that fails closes the figures of this call before the error propagates.
    """

    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_print_figure
    from designoptpy.core.plotting.style import ITEM_COLORS, figure_style
    from designoptpy.sso.batch_plotting import plot_sso_comparison_box_component_metrics
    from designoptpy.sso.plotting import plot_box_metrics, plot_component_metrics

    box_result, planar_result, corner_result = results
    # Box, planar trimming, and corner removal take the item blue, purple, and cyan.
    method_colors = (ITEM_COLORS[0], ITEM_COLORS[3], ITEM_COLORS[1])
    created: list[Figure] = []
    with plt.ioff(), plt.rc_context(figure_style()):
        try:
            # The numerical curve with the cycloid, then the box intervals over the curve.
            curve_figure = _plot_curve_figure(
                node_positions=node_positions,
                horizontal_distance=horizontal_distance,
                vertical_distance=vertical_distance,
                interpolation_points=interpolation_points,
                minimum_time_design=minimum_time_design,
                minimum_time=minimum_time,
                cycloid=cycloid,
                title=(
                    f"Numerical time {minimum_time:.4g} s; cycloid time {cycloid.travel_time:.4g} s"
                ),
            )
            created.append(curve_figure)
            box_figure = _plot_curve_figure(
                node_positions=node_positions,
                horizontal_distance=horizontal_distance,
                vertical_distance=vertical_distance,
                interpolation_points=interpolation_points,
                minimum_time_design=minimum_time_design,
                minimum_time=minimum_time,
                cycloid=cycloid,
                title=(
                    f"Numerical time {minimum_time:.4g} s; "
                    f"travel-time limit {travel_time_limit:.4g} s"
                ),
                box=box_result.candidate_box,
                box_color=method_colors[0],
            )
            created.append(box_figure)
            summary: list[tuple[Figure, str]] = [
                (curve_figure, "minimum_time_curve"),
                (box_figure, "box_solution_space_curve"),
            ]
            # One region figure per component: the box of its heights and its two regions.
            for index, group in enumerate(groups):
                figure = _plot_component_figure(
                    index=index,
                    group=group,
                    box=box_result.candidate_box,
                    regions=(
                        cast(CandidateRegion, planar_result.candidate_regions[index]),
                        cast(CandidateRegion, corner_result.candidate_regions[index]),
                    ),
                    box_measure=float(box_measures[index]),
                    component_measures=component_measures,
                    colors=method_colors,
                )
                created.append(figure)
                summary.append((figure, f"component_solution_space_{index + 1}"))
            if run_folder is not None:
                # Each figure keeps the size it was drawn at.
                for figure, name in summary:
                    save_print_figure(figure, run_folder / name, print_format=_FIGURE_FORMATS)

            # A search without iterations has no history, so it gets no metric view.
            save_options = {"formats": _FIGURE_FORMATS}
            all_iterated = all(len(result.iterations) > 0 for result in results)
            if all_iterated:
                created.extend(
                    plot_sso_comparison_box_component_metrics(
                        [box_result],
                        [planar_result, corner_result],
                        save_folder=None
                        if run_folder is None
                        else run_folder / "ResultsComparison",
                        save_options=save_options,
                        box_labels=[_METHOD_LABELS[0]],
                        component_labels=list(_METHOD_LABELS[1:]),
                        box_colors=[method_colors[0]],
                        component_colors=list(method_colors[1:]),
                    )
                )

            # Case figures: the metric views of each search. With a run folder they are
            # saved and closed at once; without one they join the shown figures.
            if case_figures:
                folders = [
                    None if run_folder is None else run_folder / name for name in _CASE_FOLDERS
                ]
                if box_result.iterations:
                    views = plot_box_metrics(
                        box_result,
                        line_options={"color": method_colors[0]},
                        save_folder=folders[0],
                        close_after_saving=folders[0] is not None,
                        save_options=save_options,
                    )
                    if folders[0] is None:
                        created.extend(views)
                for result, folder, color in zip(
                    (planar_result, corner_result), folders[1:], method_colors[1:], strict=True
                ):
                    if not result.iterations:
                        continue
                    views = plot_component_metrics(
                        result,
                        line_options={"color": color},
                        save_folder=folder,
                        close_after_saving=folder is not None,
                        save_options=save_options,
                    )
                    if folder is None:
                        created.extend(views)
        except BaseException:
            # A figure that fails to draw or save does not stay open.
            for figure in created:
                plt.close(figure)
            raise
    return created


def _plot_curve_figure(
    *,
    node_positions: FloatArray,
    horizontal_distance: float,
    vertical_distance: float,
    interpolation_points: int,
    minimum_time_design: FloatArray,
    minimum_time: float,
    cycloid: BrachistochroneSolution,
    title: str,
    box: Box | None = None,
    box_color: str | None = None,
) -> Figure:
    """Draw the numerical minimum-time curve and the cycloid, optionally with the box intervals.

    The figure shows the numerical curve through its nodes (neutral, circle markers), the
    analytical cycloid (neutral, dashed), and the end height ``h = 0`` (light grey). With
    ``box``, one thick vertical bar per height shows its box interval.

    Parameters
    ----------
    node_positions : FloatArray
        Increasing positions of the ``N`` free heights, in metres.
    horizontal_distance, vertical_distance : float
        Positive distances ``H`` and ``V``, in metres.
    interpolation_points : int
        Number of angles of the drawn cycloid path, at least two.
    minimum_time_design : FloatArray
        Heights of the numerical minimum-time curve, shape ``(N,)``.
    minimum_time : float
        Travel time of the numerical curve, in seconds, for its legend label.
    cycloid : BrachistochroneSolution
        Analytical reference.
    title : str
        Axes title.
    box : Box or None, default=None
        Box solution space of the heights, or ``None`` for no intervals.
    box_color : str or None, default=None
        Color of the box intervals; required with ``box``.

    Returns
    -------
    matplotlib.figure.Figure
        New pyplot figure, golden ratio times 8.5 cm, with a figure legend above the axes.

    Notes
    -----
    The two curves are references for the solution spaces, so they take the neutral color.
    The markers and the dashes tell them apart without color. The cycloid path is
    ``x = r*(t - sin t)``, ``h = V - r*(1 - cos t)`` for ``t`` in ``[0, theta]``. A figure
    legend with an "outside" location needs constrained layout, which ``figure_style`` turns
    on.
    """

    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.style import NEUTRAL_COLOR, PHASE_COLOR

    figure = plt.figure(figsize=_inches(_FIGURE_SIZE_CM))
    try:
        axes = figure.subplots()
        axes.plot(
            [0.0, *node_positions, horizontal_distance],
            [vertical_distance, *minimum_time_design, 0.0],
            color=NEUTRAL_COLOR,
            marker="o",
            markersize=4,
            linewidth=1.2,
            label=f"numerical minimum-time curve, $T = {minimum_time:.4f}$ s",
        )
        angles = np.linspace(0.0, cycloid.terminal_angle, interpolation_points)
        axes.plot(
            cycloid.radius * (angles - np.sin(angles)),
            vertical_distance - cycloid.radius * (1.0 - np.cos(angles)),
            color=NEUTRAL_COLOR,
            linestyle="--",
            linewidth=1.4,
            label=f"analytical cycloid, $T = {cycloid.travel_time:.4f}$ s",
        )
        axes.axhline(0.0, color=PHASE_COLOR, linewidth=0.8, zorder=0)
        if box is not None:
            axes.vlines(
                node_positions,
                box.lower,
                box.upper,
                colors=box_color,
                linewidth=8,
                alpha=0.6,
                label="box solution space: one interval per height",
            )
        axes.set_xlim(0.0, horizontal_distance)
        axes.set_xlabel("horizontal distance $x$ [m]")
        axes.set_ylabel("height $h$ [m]")
        axes.grid(True)
        axes.set_title(title)
        figure.legend(loc="outside upper center", ncols=1, frameon=False)
    except BaseException:
        plt.close(figure)
        raise
    return figure


def _plot_component_figure(
    *,
    index: int,
    group: IntArray,
    box: Box,
    regions: tuple[CandidateRegion, CandidateRegion],
    box_measure: float,
    component_measures: tuple[FloatArray | None, FloatArray | None],
    colors: tuple[str, str, str],
) -> Figure:
    """Draw the box of the heights of one component and its two component regions.

    One height gives three rows: the box interval (row 0), the planar region (row 1), and the
    corner region (row 2). Two heights give the box outline and the two regions as translucent
    areas. Three heights give a three-dimensional view with the box edges and the two regions as
    translucent surfaces.

    Parameters
    ----------
    index : int
        Zero-based component index; the title uses ``index + 1``.
    group : IntArray
        Zero-based height indices of the component, one to three of them.
    box : Box
        Box solution space of all heights; the figure restricts it to ``group``.
    regions : tuple of CandidateRegion
        Planar-trimming and corner-removal regions of the component.
    box_measure : float
        Measure of the restricted box.
    component_measures : tuple of FloatArray or None
        Planar-trimming and corner-removal component measures, each ``None`` when unavailable.
    colors : tuple of str
        Colors of the box, planar trimming, and corner removal.

    Returns
    -------
    matplotlib.figure.Figure
        New pyplot figure, golden ratio times 8.5 cm, with one legend patch per method.

    Notes
    -----
    The regions are drawn by classifying a regular grid of their plot envelope (``plot_region``),
    so the drawn boundaries are approximate. The step sizes are 0.001 (one height), 0.01 (two
    heights), and 0.05 (three heights) of each plotted interval.
    """

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d import Axes3D

    from designoptpy.core.plotting.style import figure_size
    from designoptpy.sso.plotting import plot_box, plot_region

    planar, corner = regions
    restricted = Box(box.lower[group], box.upper[group])
    labels = [f"$h_{{{int(height) + 1}}}$ [m]" for height in group]
    # Two or three heights share one scale (meters): a square figure. One height is a strip.
    figure = plt.figure(
        figsize=_inches(_FIGURE_SIZE_CM) if group.size == 1 else figure_size("square")
    )
    try:
        axes: Axes
        if group.size == 1:
            axes = figure.subplots()
            plot_box(axes, restricted, color=colors[0], y_value=0.0)
            plot_region(axes, planar, y_value=1.0, color=colors[1])
            plot_region(axes, corner, y_value=2.0, color=colors[2])
            axes.set_yticks([0.0, 1.0, 2.0], list(_METHOD_LABELS))
            axes.set_ylim(-0.5, 2.5)
        elif group.size == 2:
            axes = figure.subplots()
            plot_box(axes, restricted, color=colors[0], line_width=1.6, linestyle="--")
            plot_region(axes, planar, step_size=0.01, colors=[colors[1]], alpha=0.3)
            plot_region(axes, corner, step_size=0.01, colors=[colors[2]], alpha=0.3)
            # The filled regions end the axes at their envelope, where a region edge would hide
            # the box outline. A margin of 5 percent on each side keeps both edges visible.
            for get_limits, set_limits in (
                (axes.get_xlim, axes.set_xlim),
                (axes.get_ylim, axes.set_ylim),
            ):
                low, high = get_limits()
                set_limits(low - 0.05 * (high - low), high + 0.05 * (high - low))
            axes.set_ylabel(labels[1])
        else:
            axes = cast(Axes3D, figure.add_subplot(projection="3d"))
            # At most five ticks per axis keep the tick labels of the square view apart.
            axes.locator_params(nbins=4)
            # Matplotlib leaves the labels of 3-D axes out of the layout; a smaller box
            # keeps them inside the square figure.
            cast(Axes3D, axes).set_box_aspect(None, zoom=0.85)
            plot_box(axes, restricted, color=colors[0], alpha=0.0)
            plot_region(
                axes,
                planar,
                step_size=0.05,
                facecolor=colors[1],
                edgecolor=colors[1],
                alpha=0.1,
            )
            plot_region(
                axes, corner, step_size=0.05, facecolor=colors[2], edgecolor="none", alpha=0.3
            )
            axes.set_ylabel(labels[1])
            cast(Axes3D, axes).set_zlabel(labels[2])
        axes.set_xlabel(labels[0])
        axes.grid(True)
        planar_measures, corner_measures = component_measures
        axes.set_title(
            f"Component {index + 1}: box {box_measure:.4g},\n"
            f"planar trimming {_measure_text(planar_measures, index, '.4g')}, "
            f"corner removal {_measure_text(corner_measures, index, '.4g')}"
        )
        figure.legend(
            handles=[
                Patch(color=color, label=label)
                for color, label in zip(colors, _METHOD_LABELS, strict=True)
            ],
            loc="outside upper center",
            ncols=3,
            frameon=False,
        )
    except BaseException:
        plt.close(figure)
        raise
    return figure


def _checked_geometry(
    horizontal_distance: float,
    vertical_distance: float,
    number_heights: int,
    interpolation_points: int,
) -> tuple[tuple[float, float], int, int]:
    """Check the curve geometry of :func:`bead_slide_mapping` and :func:`run`.

    Parameters
    ----------
    horizontal_distance, vertical_distance : float
        Candidate distances ``H`` and ``V``, in metres.
    number_heights : int
        Candidate number of free heights.
    interpolation_points : int
        Candidate number of time-grid points.

    Returns
    -------
    tuple
        The two distances as positive finite floats, the number of heights (at least one),
        and the number of grid points (at least two), as built-in integers.

    Raises
    ------
    TypeError
        If a distance is not a real number or a count is not an integer.
    ValueError
        If a distance is not positive and finite, or a count is below its minimum.
    """
    distances = (
        _positive_real("horizontal_distance", horizontal_distance),
        _positive_real("vertical_distance", vertical_distance),
    )
    count = validate_integer(number_heights, "number_heights", minimum=1)
    points = validate_integer(interpolation_points, "interpolation_points", minimum=2)
    return distances, count, points


def _checked_settings(
    *,
    horizontal_distance: float,
    vertical_distance: float,
    number_heights: int,
    interpolation_points: int,
    travel_time_limit: float | None,
    iterations_per_phase: int,
    number_samples: int,
    growth_rate: float,
    component_group_size: int,
    minimum_padding: int,
    maximum_padding: int,
    minimum_time_evaluation_budget: int | None,
    reference_endpoint_tolerance: float,
    case_figures: bool | None,
    logging_level: int | str | None,
    show_figures: bool,
    keep_figures: bool,
) -> BeadSlideSettings:
    """Check every keyword of :func:`run` except ``rng`` and ``results_folder``.

    Parameters
    ----------
    horizontal_distance, vertical_distance, number_heights, interpolation_points,
    travel_time_limit, iterations_per_phase, number_samples, growth_rate,
    component_group_size, minimum_padding, maximum_padding, minimum_time_evaluation_budget,
    reference_endpoint_tolerance, case_figures, logging_level, show_figures, keep_figures
        Keywords of :func:`run`, with the domains that its documentation states.

    Returns
    -------
    BeadSlideSettings
        Every study keyword, with Python numbers. ``case_figures`` is not yet resolved
        against the run folder. ``show_figures`` and ``keep_figures`` are checked but not
        returned, because they set only the output.

    Raises
    ------
    TypeError
        If a value has the wrong kind.
    ValueError
        If a value is outside its domain.

    Notes
    -----
    The search options check ``logging_level`` when :func:`run` builds them, also before the
    run folder opens.
    """
    (horizontal, vertical), count, points = _checked_geometry(
        horizontal_distance, vertical_distance, number_heights, interpolation_points
    )
    limit = (
        None
        if travel_time_limit is None
        else _positive_real("travel_time_limit", travel_time_limit)
    )
    iterations = validate_integer(iterations_per_phase, "iterations_per_phase", minimum=0)
    samples = validate_integer(number_samples, "number_samples", minimum=1)
    rate = _real("growth_rate", growth_rate)
    if not math.isfinite(rate) or rate < 0.0:
        raise ValueError("growth_rate must be finite and nonnegative")
    # The searches start from one design, a box of zero width. Zero growth keeps it flat, so
    # the component searches reject it; the check moves that rejection before any work.
    if rate == 0.0 and iterations > 0:
        raise ValueError("growth_rate must be positive when iterations_per_phase is positive")
    group_size = validate_integer(component_group_size, "component_group_size", minimum=1)
    if group_size > 3:
        raise ValueError("component_group_size must be an integer between 1 and 3")
    padding = (
        validate_integer(minimum_padding, "minimum_padding", minimum=0),
        validate_integer(maximum_padding, "maximum_padding", minimum=0),
    )
    if padding[1] < padding[0]:
        raise ValueError("maximum_padding must be at least minimum_padding")
    budget = (
        None
        if minimum_time_evaluation_budget is None
        else validate_integer(
            minimum_time_evaluation_budget, "minimum_time_evaluation_budget", minimum=1
        )
    )
    tolerance = _positive_real("reference_endpoint_tolerance", reference_endpoint_tolerance)
    if case_figures is not None and not isinstance(case_figures, bool):
        raise TypeError("case_figures must be a Boolean or None")
    for name, flag in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a Boolean")
    return {
        "horizontal_distance": horizontal,
        "vertical_distance": vertical,
        "number_heights": count,
        "interpolation_points": points,
        "travel_time_limit": limit,
        "iterations_per_phase": iterations,
        "number_samples": samples,
        "growth_rate": rate,
        "component_group_size": group_size,
        "minimum_padding": padding[0],
        "maximum_padding": padding[1],
        "minimum_time_evaluation_budget": budget,
        "reference_endpoint_tolerance": tolerance,
        "case_figures": case_figures,
        "logging_level": logging_level,
    }


def _real(name: str, value: float) -> float:
    """Return a real number as a built-in float.

    Parameters
    ----------
    name : str
        Keyword name for the error message.
    value : float
        Candidate value.

    Returns
    -------
    float
        The value as a built-in float; it can be infinite or NaN.

    Raises
    ------
    TypeError
        If the value is a Boolean or not a Python or NumPy real number.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    return float(value)


def _positive_real(name: str, value: float) -> float:
    """Return a positive finite real number as a built-in float.

    Parameters
    ----------
    name : str
        Keyword name for the error message.
    value : float
        Candidate value.

    Returns
    -------
    float
        The value, positive and finite.

    Raises
    ------
    TypeError
        If the value is not a real number.
    ValueError
        If the value is not positive and finite.
    """
    number = _real(name, value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def _travel_time_column(
    designs: FunctionalDesignBatch, system_parameters: tuple[float, float, float]
) -> FloatArray:
    """Return the travel time of each functional design as one performance column.

    Parameters
    ----------
    designs : sequence of tuples of callables
        One tuple per design, holding the one interpolation curve ``height = f(x)`` of the
        design.
    system_parameters : tuple of float
        ``(H, V, P)`` of ``bead_slide_time``: the distances in metres and the number of grid
        points.

    Returns
    -------
    FloatArray
        Travel times of shape ``(n_samples, 1)``, in seconds; ``+inf`` for a curve that is
        flat at its start height.
    """
    return bead_slide_time([design[0] for design in designs], system_parameters)[:, None]


def _print_search(
    label: str, result: BoxOptimizationResult | ComponentOptimizationResult, seconds: float
) -> None:
    """Print the termination reason, the product measure, and the time of one search.

    Parameters
    ----------
    label : str
        Method label.
    result : BoxOptimizationResult or ComponentOptimizationResult
        Search result.
    seconds : float
        Wall-clock time of the search, in seconds.

    Returns
    -------
    None
        No return value. An unavailable measure prints as ``unavailable``.
    """
    print(
        f"{label}: termination {result.termination_reason.value}; product measure "
        f"{_number_text(result.final_measure, '.6g')}; {seconds:.1f} s.",
        flush=True,
    )


def _measure_ratio(product: float | None, box_product: float) -> float | None:
    """Return a component product divided by the box product, or ``None`` when unavailable.

    Parameters
    ----------
    product : float or None
        Product of the component measures, or ``None`` when unavailable.
    box_product : float
        Product of the box measures.

    Returns
    -------
    float or None
        ``product / box_product``. ``None`` when ``product`` is ``None`` or not finite, or the
        box product is not positive and finite.
    """
    if (
        product is None
        or not math.isfinite(product)
        or not math.isfinite(box_product)
        or box_product <= 0.0
    ):
        return None
    return product / box_product


def _measure_text(measures: FloatArray | None, index: int, spec: str = ".6g") -> str:
    """Format one component measure, or ``unavailable``.

    Parameters
    ----------
    measures : FloatArray or None
        Component measures, or ``None`` when unavailable.
    index : int
        Zero-based component index.
    spec : str, default=".6g"
        Format specification of the number.

    Returns
    -------
    str
        The formatted measure, or ``"unavailable"``.
    """
    return "unavailable" if measures is None else format(float(measures[index]), spec)


def _number_text(value: float | None, spec: str = "g") -> str:
    """Format a number, or ``unavailable`` for ``None``.

    Parameters
    ----------
    value : float or None
        Number to format.
    spec : str, default="g"
        Format specification.

    Returns
    -------
    str
        The formatted number, or ``"unavailable"``.
    """
    return "unavailable" if value is None else format(value, spec)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the bead-slide solution-space study, record it below RESULTS in the current "
            "folder, and show its summary figures at the end."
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
    settings: BeadSlideSettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The library writes progress records but adds no log handlers. Display every record of
    # the searches, including the DEBUG label counts, while the searches work. Other
    # libraries keep the INFO threshold.
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("designoptpy").setLevel(logging.DEBUG)
    # The console output and the figures go into the run folder. The summary figures open
    # when the study ends.
    run(
        **settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
