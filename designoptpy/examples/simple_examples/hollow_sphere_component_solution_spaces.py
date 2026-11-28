# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare a box solution space with component solution spaces inside a hollow sphere.

The design variables are ``x = (x, y, z)``. A design is good when its distance from the origin
lies between an inner and an outer radius, both included. The good designs fill a hollow
sphere, also called a spherical shell. The problem has no physical feasibility requirement, so
every good design is also a valid design.

The study first searches one box solution space. It then splits the variables into two
components, the xy plane (``x`` and ``y``) and the z axis (``z``), and searches component
solution spaces with each selected candidate-region method: planar trimming, corner removal,
and, on request, the convex hull. A component solution space is the Cartesian product of an xy
region and a z interval, so it can follow the curved shell better than one box.

A call of :func:`run`, and also direct execution, prints the run folder, one line for the box
and one line for each component method, a line for each method without a closed product
surface, and the elapsed time. It records a new
``RESULTS/hollow_sphere_component_solution_spaces/<timestamp>`` folder below the current folder
with ``Console Output.txt``, the summary figures ``spheres.png``, ``component_1_xy.png``,
``component_2_z.png``, and ``solution_spaces_3d.png``, the box-versus-component comparison
views in ``comparison/``, with case figures the metric views of each search in
``metrics/box/`` and ``metrics/<method>/``, and ``Results.json``: the settings after the
defaults, the box, and the measures and the product surface data of each component method.
Then it shows the summary figures and the comparison views. ``results_folder=None``, or the
script option ``--no-save``, writes no file; ``--no-show`` opens no window.

The default study runs 20 exploration and 20 consolidation iterations of 100 samples for each
search. ``FAST_FIRST_RUN`` (script option ``--fast-first-run``) runs 5 + 5 iterations of 50
samples. Interactive path::

    from examples.simple_examples.hollow_sphere_component_solution_spaces import (
        FAST_FIRST_RUN,
        run,
    )

    study = run(**FAST_FIRST_RUN, results_folder=None)            # short, no file
    study.box_result.candidate_box                                # the box
    study.component_results["planar-trimming"].candidate_regions  # the two regions
    run(inner_radius=4.0)                       # a thinner shell, starts at [4.5, 0, 0]
    run(component_methods=("planar-trimming", "convex-hull"))     # much slower, see run()
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, TypedDict, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import copy_generator
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    ConvexHullRegion,
    CornerRemovalRegion,
    LeannessPolicy,
    MappingEvaluator,
    MeasureEstimate,
    PlanarRegion,
    TrimmingOrderMode,
    TrimmingPasses,
    optimize_box,
    optimize_components,
)

if TYPE_CHECKING:
    # Matplotlib loads only when a run draws figures (see run).
    from matplotlib.artist import Artist
    from matplotlib.figure import Figure

    from designoptpy.sso.models import CandidateRegionFactory
    from designoptpy.sso.plotting import ComponentProductMesh

if TYPE_CHECKING or __package__:
    from .geometric_models import distance_to_centers
else:
    from geometric_models import distance_to_centers

type ComponentMethod = Literal["planar-trimming", "corner-removal", "convex-hull"]

#: The exact names of the component methods, in table order.
COMPONENT_METHODS: Final[tuple[ComponentMethod, ...]] = (
    "planar-trimming",
    "corner-removal",
    "convex-hull",
)

#: Coordinates of each component: the xy plane, then the z axis (zero-based).
COMPONENT_INDICES: Final[tuple[tuple[int, ...], ...]] = ((0, 1), (2,))


class ComponentStudySettings(TypedDict, total=False):
    """Name the keywords of :func:`run` that a fast first run changes.

    Attributes
    ----------
    maximum_iterations : int
        Iterations of each phase of every search.
    number_samples : int
        Samples per iteration.
    """

    maximum_iterations: int
    number_samples: int


#: Small settings of a fast first run: 5 + 5 iterations of 50 samples. Fewer samples can reduce
#: solution quality.
FAST_FIRST_RUN: Final[ComponentStudySettings] = {"maximum_iterations": 5, "number_samples": 50}


class _SharedOptions(TypedDict):
    """Name the options that the box search and every component search share.

    Attributes
    ----------
    adaptive_growth : bool
        Adapt the growth rate to the sampled purity.
    number_samples : int
        Samples per iteration.
    growth_rate : float
        Initial growth rate.
    fixed_exploration_iterations, fixed_consolidation_iterations : bool
        Run every scheduled iteration of the phase, without a convergence stop.
    maximum_exploration_iterations, maximum_consolidation_iterations : int
        Iterations of each phase.
    trimming_passes : TrimmingPasses
        Anchors that a trim tries.
    trimming_order : TrimmingOrderMode
        Order of the trimming anchors.
    apply_leanness : LeannessPolicy
        When leanness runs.
    """

    adaptive_growth: bool
    number_samples: int
    growth_rate: float
    fixed_exploration_iterations: bool
    fixed_consolidation_iterations: bool
    maximum_exploration_iterations: int
    maximum_consolidation_iterations: int
    trimming_passes: TrimmingPasses
    trimming_order: TrimmingOrderMode
    apply_leanness: LeannessPolicy


class _Method(NamedTuple):
    """Hold the fixed presentation and region class of one component method.

    Attributes
    ----------
    label : str
        Text of the method in printed lines, legends, and ticks.
    factory : CandidateRegionFactory
        Region class that each component search builds for this method.
    color_index : int
        Index of the method color in ``designoptpy.core.plotting.style.item_color``.
    """

    label: str
    factory: CandidateRegionFactory
    color_index: int


#: The method table: label, region class, and item-color index (0 blue, 1 cyan, 3 purple).
_METHODS: Final[Mapping[ComponentMethod, _Method]] = {
    "planar-trimming": _Method("planar trimming", PlanarRegion, 0),
    "corner-removal": _Method("corner removal", CornerRemovalRegion, 1),
    "convex-hull": _Method("convex hull", ConvexHullRegion, 3),
}


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HollowSphereComponentStudy(ImmutableArrayRecord):
    """Store the inputs, the searches, and the product surfaces of one study run.

    Attributes
    ----------
    inner_radius, outer_radius : float
        Radii of the hollow sphere around the origin.
    initial_design : FloatArray
        Starting design ``(3,)`` of every search.
    design_space : Box
        Three-dimensional design space of every search.
    component_methods : tuple[ComponentMethod, ...]
        Component methods in run order.
    box_result : BoxOptimizationResult
        Result of the box search.
    component_results : Mapping[ComponentMethod, ComponentOptimizationResult]
        Result of each component search, keyed by method, in run order. Each result holds the
        xy region and the z region in ``candidate_regions``.
    product_meshes : Mapping[ComponentMethod, ComponentProductMesh]
        Display surface of each method's product of the xy region and the z interval (see
        ``designoptpy.sso.plotting.component_product_mesh``), with the same keys.
    elapsed_seconds : float
        Wall-clock time of the run after the input checks, including the figures, measured
        with ``time.perf_counter``.
    """

    inner_radius: float
    outer_radius: float
    initial_design: FloatArray
    design_space: Box
    component_methods: tuple[ComponentMethod, ...]
    box_result: BoxOptimizationResult
    component_results: Mapping[ComponentMethod, ComponentOptimizationResult]
    product_meshes: Mapping[ComponentMethod, ComponentProductMesh]
    elapsed_seconds: float


def _positive_radius(value: float, name: str) -> float:
    """Return a radius as a positive finite float.

    Parameters
    ----------
    value : float
        Candidate radius.
    name : str
        Argument name for the error text.

    Returns
    -------
    float
        The radius.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is not finite or not positive.
    """
    message = f"{name} must be a positive finite number"
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(message)
    radius = float(value)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError(message)
    return radius


def _definition_arrays(region: CandidateRegion, width: int) -> tuple[FloatArray, BoolArray]:
    """Return the definition samples and labels of a region, or empty arrays without them.

    Parameters
    ----------
    region : CandidateRegion
        Component region of a search result.
    width : int
        Coordinate count of the region, for the empty sample matrix.

    Returns
    -------
    tuple[FloatArray, BoolArray]
        ``(definition.samples, definition.is_inside)``, or ``(np.empty((0, width)),
        np.empty(0, dtype=bool))`` when the region has retained no definition.
    """
    definition = region.definition
    if definition is None:
        return np.empty((0, width)), np.empty(0, dtype=bool)
    return definition.samples, definition.is_inside


def _measure_text(value: float | None, estimate: MeasureEstimate | None = None) -> str:
    """Write a measure with four significant digits and, for an estimate, its interval.

    Parameters
    ----------
    value : float | None
        Measure, or ``None`` when the library reports it as unavailable.
    estimate : MeasureEstimate | None, default=None
        Measure evidence of the region. A sampled estimate (``sample_count > 0`` with an
        interval) adds its confidence interval; an exact measure adds nothing.

    Returns
    -------
    str
        For example ``"11.77 (estimate, 95 % interval 11.2 to 12.31)"``, ``"18.91"``, or
        ``"unavailable"``.

    Notes
    -----
    The text names the interval, not the standard error, because the standard error is zero
    when every sample falls inside the region, while the Wilson interval keeps a width.
    """
    if value is None:
        return "unavailable"
    text = f"{value:.4g}"
    if estimate is not None and estimate.sample_count > 0 and estimate.measure_interval is not None:
        lower, upper = estimate.measure_interval
        level = 100.0 * estimate.confidence_level
        text += f" (estimate, {level:g} % interval {lower:.4g} to {upper:.4g})"
    return text


def run(
    *,
    inner_radius: float = 2.0,
    outer_radius: float = 5.0,
    design_space: Box | None = None,
    initial_design: ArrayLike | None = None,
    maximum_iterations: int = 20,
    number_samples: int = 100,
    growth_rate: float = 0.1,
    target_accepted_fraction: float = 0.7,
    component_methods: Sequence[ComponentMethod] = ("planar-trimming", "corner-removal"),
    case_figures: bool | None = None,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> HollowSphereComponentStudy:
    """Search a box and component solution spaces in a hollow sphere and compare them.

    The function checks every input, then opens the run folder. It searches one box solution
    space and, for each method in ``component_methods``, component solution spaces of the xy
    plane and the z axis, all from the same initial design and with the same shared options.
    It builds the display surface of each method's product, prints one line per search and
    one line per method without a closed surface, draws the figures, and prints the elapsed
    time.

    Parameters
    ----------
    inner_radius : float, default=2.0
        Positive finite inner radius. It must be smaller than ``outer_radius``.
    outer_radius : float, default=5.0
        Positive finite outer radius.
    design_space : Box or None, default=None
        Three-dimensional design space. ``None`` uses ``[-6, 6]`` for every coordinate.
    initial_design : array_like or None, default=None
        Three finite real coordinates inside ``design_space``. ``None`` uses ``[3, 0, 0]`` when
        ``inner_radius <= 3 <= outer_radius``, else ``[(inner_radius + outer_radius) / 2, 0,
        0]``, a point in the middle of the shell (for example ``[4.5, 0, 0]`` for radii 4 and 5).
    maximum_iterations : int, default=20
        Nonnegative number of exploration iterations, and also of consolidation iterations, of
        every search. Zero runs no search: each result is ``not-run``.
    number_samples : int, default=100
        Positive number of samples per iteration.
    growth_rate : float, default=0.1
        Nonnegative finite initial growth rate of every search.
    target_accepted_fraction : float, default=0.7
        Target fraction of accepted samples in ``(0, 1)`` for the growth adaptation of the
        component searches. The box search keeps the library default, 0.7.
    component_methods : sequence of str, default=("planar-trimming", "corner-removal")
        Distinct method names, in run order, from ``"planar-trimming"``, ``"corner-removal"``,
        and ``"convex-hull"``. The names follow the choice-name rule of
        :mod:`designoptpy.core.choices`.
    case_figures : bool or None, default=None
        Draw the metric views of each search. ``None`` draws them only with a run folder.
        With a run folder they are saved in ``metrics/`` and closed at once, never shown or
        kept. Without a run folder they are shown and kept with the summary figures.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the start generator: a Generator, an integer seed, or None for fresh
        operating-system entropy. Every search receives its own copy of the start generator,
        so a supplied generator does not advance. NumPy's global random state stays unchanged.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/hollow_sphere_component_solution_spaces/<timestamp>``
        run folder. A relative path starts at the current folder. The run folder holds
        ``Console Output.txt``, the four summary PNG files, ``comparison/``, with case figures
        ``metrics/``, and ``Results.json``, the settings and the measures of every search.
        None writes no file.
    show_figures : bool, default=True
        Show the summary figures and the comparison views after the run folder closes.
        Without ``keep_figures``, the call waits until the user closes the windows, and then
        closes the figures.
    keep_figures : bool, default=False
        Leave the shown figures open in pyplot after the call returns. With ``show_figures``,
        the windows open and the call returns without waiting.

    Returns
    -------
    HollowSphereComponentStudy
        The inputs, the box result, the component results, and the product surfaces.

    Raises
    ------
    ValueError
        If a radius is not positive and finite, ``inner_radius >= outer_radius``,
        ``design_space`` does not have three coordinates, ``initial_design`` is not three
        finite real values inside ``design_space``, a count or a rate is outside its domain, or
        ``component_methods`` is empty or holds an unknown or a repeated name. Every check
        runs before the run folder is created.
    TypeError
        If a radius, a count, ``design_space``, ``case_figures``, ``show_figures``, or
        ``keep_figures`` has the wrong type.

    Notes
    -----
    Shell model. ``distance_to_centers`` returns the distance ``d(x) = ||x||`` from the
    origin. A design is good when ``inner_radius <= d(x) <= outer_radius``. Tutorial-level
    solid-ball lessons study the ball of radius five; the excluded inner ball makes this
    problem harder.

    Shared options. Every search uses adaptive growth, ``number_samples`` samples per
    iteration, ``growth_rate``, and exactly ``maximum_iterations`` exploration and
    ``maximum_iterations`` consolidation iterations (no convergence stop). Trimming uses
    every retained anchor (full passes) in the order "score ascending, then descending", and
    leanness never runs. The component searches add ``target_accepted_fraction``, padding
    samples that take part in trimming, and consolidation batches of new samples only (no
    reuse of earlier evaluated samples). The methods share these selected policies; they are
    not calibrated optima.

    Box search. Box solution space optimization (SSO) samples designs in a candidate box and
    evaluates them. Exploration grows the box and trims it to exclude bad samples;
    consolidation only trims. A box cannot hold the excluded inner ball, so it fits in one side
    of the shell.

    Component searches. Each component gets its own candidate region, and the solution space
    is the product of an xy region and a z interval. Planar trimming cuts the xy region with
    lines; its region is convex: the intersection of retained half-planes and an envelope box.
    Corner removal removes axis-aligned boxes at the corners and can be nonconvex. The convex
    hull fits the hull of the accepted samples; its first hull grows from the initial design
    during exploration, and a component without enough accepted samples has no hull. The
    convex hull can hold bad designs between good ones, because it holds every convex
    combination of its accepted samples; cuts exclude bad samples directly. In this study the
    planar-trimming measures are seeded Monte Carlo estimates (the line prints their
    confidence interval), and the corner-removal and convex-hull measures are exact.

    Product surfaces. The 3D view extrudes the accepted xy samples between the smallest and the
    largest accepted z value and closes them with a prism over their convex hull
    (``component_product_mesh``). Its legend calls the surface a sample envelope.

    Comparison. The comparison views show the measure, the growth rate, the sample counts, the
    purity, and the elapsed time per iteration of every search. Purity is the fraction of good
    samples in a region. ``case_figures`` adds 9 metric views for the box search (the
    interval-bounds view needs retained candidate boxes, which the shared options do not keep)
    and 10 for each component search, 29 with the default methods. A view without its data is
    skipped.

    Limits. The spaces come from finite samples and do not prove that every design inside is
    good. Each component projection uses its own accepted evidence, so a component without
    evidence does not hide the other projection. The product surface interpolates a sample
    envelope and does not certify a nonconvex product; point, line, and planar products have no
    closed surface. A smaller budget reduces effort and can reduce solution quality. The
    convex-hull method is much slower, because it fits a hull for every trial trim: in one
    measurement it took about 25 times the time of the default pair of methods.
    With ``results_folder=None`` and both figure options false, no figure is drawn. With
    ``case_figures=True`` and no run folder, the call opens about 40 figures, and Matplotlib
    warns that more than 20 figures are open.
    A figure that fails to draw or save is closed before the error propagates.
    """
    # Input checks: an invalid input raises before the run folder exists.
    inner_radius = _positive_radius(inner_radius, "inner_radius")
    outer_radius = _positive_radius(outer_radius, "outer_radius")
    if inner_radius >= outer_radius:
        raise ValueError(
            f"inner_radius ({inner_radius:g}) must be smaller than outer_radius ({outer_radius:g})"
        )
    if design_space is None:
        design_space = Box(np.full(3, -6.0), np.full(3, 6.0))
    elif not isinstance(design_space, Box):
        raise TypeError("design_space must be a Box or None")
    if design_space.dimension != 3:
        raise ValueError("design_space must have three coordinates")
    if initial_design is None:
        # A point of the shell on the x axis: 3 when the shell holds it, else the middle radius.
        middle = 3.0 if inner_radius <= 3.0 <= outer_radius else (inner_radius + outer_radius) / 2
        start_design = np.array([middle, 0.0, 0.0])
    else:
        start_design = as_float_array(initial_design, name="initial_design").reshape(-1)
        if start_design.shape != (3,) or not np.all(np.isfinite(start_design)):
            raise ValueError("initial_design must hold three finite values")
    if not bool(design_space.contains(start_design.reshape(1, 3))[0]):
        raise ValueError("initial_design must lie inside design_space")
    maximum_iterations = validate_integer(maximum_iterations, "maximum_iterations", minimum=0)
    number_samples = validate_integer(number_samples, "number_samples", minimum=1)
    if (
        isinstance(growth_rate, bool)
        or not isinstance(growth_rate, (int, float))
        or not math.isfinite(growth_rate)
        or growth_rate < 0.0
    ):
        raise ValueError("growth_rate must be a nonnegative finite number")
    if (
        isinstance(target_accepted_fraction, bool)
        or not isinstance(target_accepted_fraction, (int, float))
        or not 0.0 < target_accepted_fraction < 1.0
    ):
        raise ValueError("target_accepted_fraction must lie in (0, 1)")
    methods = tuple(parse_choice(m, _METHODS, name="component_methods") for m in component_methods)
    if not methods or len(set(methods)) != len(methods):
        raise ValueError(
            "component_methods must hold distinct names from: "
            "planar-trimming, corner-removal, convex-hull"
        )
    if case_figures is not None and not isinstance(case_figures, bool):
        raise TypeError("case_figures must be a bool or None")
    for name, flag in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a bool")
    # Every search receives a copy of this start generator, made before any draw (step 4).
    start = np.random.default_rng(rng)

    started = time.perf_counter()
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            "hollow_sphere_component_solution_spaces", results_folder=Path(results_folder)
        )
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        draw_case_figures = archive is not None if case_figures is None else case_figures

        # Step 1: the shell model. Without centers, distance_to_centers measures from the origin.
        evaluator = MappingEvaluator(
            distance_to_centers, performance_lower=inner_radius, performance_upper=outer_radius
        )

        # Steps 2 and 3: the shared options of every search, so the shared policy is visible.
        # The methods share these selected policies; they are not calibrated optima.
        common: _SharedOptions = {
            "adaptive_growth": True,
            "number_samples": number_samples,
            "growth_rate": float(growth_rate),
            "fixed_exploration_iterations": True,
            "fixed_consolidation_iterations": True,
            "maximum_exploration_iterations": maximum_iterations,
            "maximum_consolidation_iterations": maximum_iterations,
            "trimming_passes": TrimmingPasses.FULL,
            "trimming_order": TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
            "apply_leanness": LeannessPolicy.NEVER,
        }

        # Step 4: the box search. It keeps the library default target accepted fraction.
        box_result = optimize_box(
            evaluator,
            start_design,
            design_space,
            options=BoxSsoOptions(**common),
            rng=copy_generator(start),
        )
        box = box_result.candidate_box
        print(
            f"Box solution space computed: lower {np.array2string(box.lower, precision=3)}, "
            f"upper {np.array2string(box.upper, precision=3)}, measure "
            f"{_measure_text(box_result.final_measure)} ({box_result.termination_reason}).",
            flush=True,
        )

        # Step 5: one component search per method, xy plane and z axis, from the same copy.
        layout = ComponentLayout(
            tuple(np.array(indices) for indices in COMPONENT_INDICES), dimension=3
        )
        component_results: dict[ComponentMethod, ComponentOptimizationResult] = {}
        for method in methods:
            result = optimize_components(
                evaluator,
                start_design,
                design_space,
                layout,
                options=ComponentSsoOptions(
                    **common,
                    target_accepted_fraction=float(target_accepted_fraction),
                    use_padding=True,
                    reuse_previous_samples=False,
                    candidate_factories=_METHODS[method].factory,
                ),
                rng=copy_generator(start),
            )
            component_results[method] = result
            # The library gives both component measures, or None when one is unavailable.
            measures = result.final_component_measure
            estimates = result.final_measure_estimates or (None, None)
            xy_text, z_text = (
                ("unavailable", "unavailable")
                if measures is None
                else (
                    _measure_text(float(measures[0]), estimates[0]),
                    _measure_text(float(measures[1]), estimates[1]),
                )
            )
            print(
                f"Component solution spaces computed with {_METHODS[method].label}: "
                f"xy area {xy_text}, z length {z_text}, product "
                f"{_measure_text(result.final_measure)} ({result.termination_reason}).",
                flush=True,
            )

        # Step 6: the product surface of each method, from the definition samples of its two
        # regions. This module imports pyplot, so it loads here and not at script import.
        from designoptpy.sso.plotting import component_product_mesh

        product_meshes: dict[ComponentMethod, ComponentProductMesh] = {}
        for method, result in component_results.items():
            xy_region, z_region = (cast(CandidateRegion, item) for item in result.candidate_regions)
            mesh = component_product_mesh(
                *_definition_arrays(xy_region, 2), *_definition_arrays(z_region, 1)
            )
            product_meshes[method] = mesh
            label = _METHODS[method].label
            if not mesh.has_definition:
                which = {
                    (True, False): "the z component",
                    (False, True): "the xy component",
                    (False, False): "either component",
                }[mesh.projection_defined]
                print(f"{label}: no accepted samples in {which}; no product surface to draw.")
            elif mesh.product_dimension is None:
                print(f"{label}: the product dimension is unavailable; no product surface to draw.")
            elif mesh.product_dimension < 3:
                print(
                    f"{label}: the sampled product has dimension {mesh.product_dimension}; "
                    "no closed surface to draw."
                )

        # Step 7: the figures, drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            figures = _draw_figures(
                inner_radius=inner_radius,
                outer_radius=outer_radius,
                box_result=box_result,
                component_results=component_results,
                product_meshes=product_meshes,
                case_figures=draw_case_figures,
                folder=None if archive is None else archive.path,
            )

        elapsed_seconds = time.perf_counter() - started
        print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            # The results file is the last file of the run: the settings after the defaults,
            # the box, and the outcome of each component method.
            write_run_results(
                archive.path,
                run_name="hollow_sphere_component_solution_spaces",
                elapsed_seconds=elapsed_seconds,
                settings={
                    "inner_radius": inner_radius,
                    "outer_radius": outer_radius,
                    "design_space": {
                        "lower": design_space.lower.tolist(),
                        "upper": design_space.upper.tolist(),
                    },
                    "initial_design": start_design.tolist(),
                    "maximum_iterations": maximum_iterations,
                    "number_samples": number_samples,
                    "growth_rate": float(growth_rate),
                    "target_accepted_fraction": float(target_accepted_fraction),
                    "component_methods": list(methods),
                    "case_figures": draw_case_figures,
                    "seed": (
                        int(rng)
                        if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                        else None
                    ),
                },
                results={
                    "box": {"lower": box.lower.tolist(), "upper": box.upper.tolist()},
                    "box_measure": box_result.final_measure,
                    "box_termination_reason": box_result.termination_reason.value,
                    "components": {
                        method: {
                            "termination_reason": result.termination_reason.value,
                            "component_measures": (
                                None
                                if result.final_component_measure is None
                                else result.final_component_measure.tolist()
                            ),
                            "product_measure": result.final_measure,
                            "projection_defined": list(product_meshes[method].projection_defined),
                            "product_dimension": product_meshes[method].product_dimension,
                            "faces": int(product_meshes[method].faces.shape[0]),
                        }
                        for method, result in component_results.items()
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
    return HollowSphereComponentStudy(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        initial_design=start_design,
        design_space=design_space,
        component_methods=methods,
        box_result=box_result,
        component_results=component_results,
        product_meshes=product_meshes,
        elapsed_seconds=elapsed_seconds,
    )


def _draw_figures(
    *,
    inner_radius: float,
    outer_radius: float,
    box_result: BoxOptimizationResult,
    component_results: Mapping[ComponentMethod, ComponentOptimizationResult],
    product_meshes: Mapping[ComponentMethod, ComponentProductMesh],
    case_figures: bool,
    folder: Path | None,
) -> list[Figure]:
    """Draw and save the summary figures, the comparison views, and the case figures.

    Parameters
    ----------
    inner_radius, outer_radius : float
        Radii of the hollow sphere.
    box_result : BoxOptimizationResult
        Result of the box search.
    component_results : Mapping[ComponentMethod, ComponentOptimizationResult]
        Result of each component search, in run order.
    product_meshes : Mapping[ComponentMethod, ComponentProductMesh]
        Product surface of each method, with the same keys.
    case_figures : bool
        Draw the metric views of each search.
    folder : Path or None
        Run folder. With a folder, the summary figures are saved as PNG files, the comparison
        views in ``comparison/``, and the case figures in ``metrics/``, where they are closed
        at once. ``None`` saves nothing.

    Returns
    -------
    list of Figure
        The pyplot figures to show: the four summary figures, the comparison views, and,
        without a run folder, the case figures.

    Raises
    ------
    Exception
        Any error of drawing or saving. The figures of this call are closed first.

    Notes
    -----
    Every figure follows the color roles: grey for the reference spheres and the box, one item
    color per method. The comparison views are unmanaged figures, so ``plt.figure`` registers
    each one with pyplot, which can then show it.
    """
    # Matplotlib and the plotting views load only when a figure is drawn.
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from designoptpy.core.plotting import plot_convex_hull_3d, plot_sphere_3d
    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.core.plotting.style import (
        NEUTRAL_COLOR,
        figure_size,
        figure_style,
        item_color,
    )
    from designoptpy.sso.batch_plotting import plot_sso_comparison_box_component_metrics
    from designoptpy.sso.plotting import (
        plot_box,
        plot_box_metrics,
        plot_component_metrics,
        plot_region,
    )

    labels = [_METHODS[method].label for method in component_results]
    colors = [item_color(_METHODS[method].color_index) for method in component_results]
    box = box_result.candidate_box
    figures: list[Figure] = []

    def save(figure: Figure, name: str) -> None:
        """Save a summary figure as a PNG file in the run folder, when one exists.

        Parameters
        ----------
        figure : Figure
            Figure to save.
        name : str
            File stem in the run folder.

        Returns
        -------
        None
            No return value.
        """
        if folder is not None:
            save_figure(figure, folder / f"{name}.png")

    # Interactive mode (plt.ion()) would display each pyplot figure when it is created.
    # plt.ioff() turns it off here and restores it on exit. figure_style() gives the figures
    # the font, sizes, and layout of the library views.
    with plt.ioff(), plt.rc_context(figure_style()):
        try:
            # The case figures with a run folder: saved and closed at once, before the summary
            # figures, so that at most about ten figures are open at a time.
            if case_figures and folder is not None:
                plot_box_metrics(
                    box_result, save_folder=folder / "metrics" / "box", close_after_saving=True
                )
                for method, result in component_results.items():
                    plot_component_metrics(
                        result, save_folder=folder / "metrics" / method, close_after_saving=True
                    )

            # The two reference spheres: grey, the outer one lighter.
            figure = plt.figure(figsize=figure_size("square"))
            figures.append(figure)
            axes = figure.add_subplot(projection="3d")
            # At most five ticks per axis keep the tick labels of the square view apart.
            axes.locator_params(nbins=4)
            plot_sphere_3d(
                axes,
                (0.0, 0.0, 0.0),
                outer_radius,
                color=NEUTRAL_COLOR,
                alpha=0.1,
                label=f"outer sphere, radius {outer_radius:g}",
            )
            plot_sphere_3d(
                axes,
                (0.0, 0.0, 0.0),
                inner_radius,
                color=NEUTRAL_COLOR,
                alpha=0.3,
                label=f"inner sphere, radius {inner_radius:g}",
            )
            axes.set_xlabel("$x$")
            axes.set_ylabel("$y$")
            axes.set_zlabel("$z$")
            # Box sides in proportion to the data ranges give the three axes one scale, as
            # set_aspect("equal") does. The zoom of 0.85 keeps the 3-D axis labels, which
            # Matplotlib leaves out of the layout, inside the square figure.
            axes.set_box_aspect(
                np.ptp([axes.get_xlim(), axes.get_ylim(), axes.get_zlim()], axis=1), zoom=0.85
            )
            axes.set_title(f"Hollow sphere: radii {inner_radius:g} and {outer_radius:g}")
            figure.legend(loc="outside upper center", ncols=2, frameon=False)
            save(figure, "spheres")

            # Component 1: the box projected on (x, y) and each defined xy region.
            figure = plt.figure(figsize=figure_size("square"))
            figures.append(figure)
            axes = figure.subplots()
            (box_patch,) = plot_box(
                axes,
                box,
                dimensions=(0, 1),
                color=NEUTRAL_COLOR,
                alpha=0.15,
                label="box solution space",
            )
            handles: list[Artist] = [box_patch]
            for (method, result), label, color in zip(
                component_results.items(), labels, colors, strict=True
            ):
                if not product_meshes[method].projection_defined[0]:
                    continue
                plot_region(
                    axes,
                    cast(CandidateRegion, result.candidate_regions[0]),
                    colors=[color],
                    alpha=0.25,
                )
                # A filled contour has no legend handle, so a patch stands for the region.
                handles.append(Patch(facecolor=color, alpha=0.25, edgecolor=color, label=label))
            axes.set_xlabel("$x$")
            axes.set_ylabel("$y$")
            axes.set_aspect("equal")
            axes.set_title("Component 1 (xy plane)")
            figure.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False)
            save(figure, "component_1_xy")

            # Component 2: one row per series, the box z interval at the bottom.
            figure = plt.figure(figsize=figure_size("landscape"))
            figures.append(figure)
            axes = figure.subplots()
            plot_box(axes, box, dimensions=(2,), y_value=-1.0, color=NEUTRAL_COLOR)
            ticks = ["box solution space"]
            for index, ((method, result), label, color) in enumerate(
                zip(component_results.items(), labels, colors, strict=True)
            ):
                if product_meshes[method].projection_defined[1]:
                    plot_region(
                        axes,
                        cast(CandidateRegion, result.candidate_regions[1]),
                        y_value=float(index),
                        color=color,
                    )
                    ticks.append(label)
                else:
                    ticks.append(f"{label} (no accepted samples)")
            axes.set_yticks([float(index) for index in range(-1, len(labels))], ticks)
            axes.set_ylim(-1.6, len(labels) - 0.4)
            axes.set_xlabel("$z$")
            axes.set_title("Component 2 (z axis)")
            axes.grid(visible=False, axis="y")
            save(figure, "component_2_z")

            # The solution spaces in 3D: the spheres, the box, and each closed product surface.
            figure = plt.figure(figsize=figure_size("square"))
            figures.append(figure)
            axes = figure.add_subplot(projection="3d")
            # At most five ticks per axis keep the tick labels of the square view apart.
            axes.locator_params(nbins=4)
            plot_sphere_3d(
                axes,
                (0.0, 0.0, 0.0),
                outer_radius,
                color=NEUTRAL_COLOR,
                alpha=0.08,
                label="outer sphere",
            )
            plot_sphere_3d(
                axes,
                (0.0, 0.0, 0.0),
                inner_radius,
                color=NEUTRAL_COLOR,
                alpha=0.2,
                label="inner sphere",
            )
            plot_box(axes, box, color=NEUTRAL_COLOR, alpha=0.15, label="box solution space")
            for method, label, color in zip(component_results, labels, colors, strict=True):
                mesh = product_meshes[method]
                if mesh.faces.shape[0] > 0:
                    plot_convex_hull_3d(
                        axes,
                        mesh.vertices,
                        mesh.faces,
                        color=color,
                        alpha=0.2,
                        label=f"{label} (sample envelope)",
                    )
            axes.set_xlabel("$x$")
            axes.set_ylabel("$y$")
            axes.set_zlabel("$z$")
            # Box sides in proportion to the data ranges give the three axes one scale, as
            # set_aspect("equal") does. The zoom of 0.85 keeps the 3-D axis labels, which
            # Matplotlib leaves out of the layout, inside the square figure.
            axes.set_box_aspect(
                np.ptp([axes.get_xlim(), axes.get_ylim(), axes.get_zlim()], axis=1), zoom=0.85
            )
            axes.set_title("Solution spaces in 3D")
            figure.legend(loc="outside upper center", ncols=1, frameon=False)
            save(figure, "solution_spaces_3d")

            # The box-versus-component comparison views: unmanaged figures, registered with
            # pyplot so that they can be shown with the summary figures.
            for view in plot_sso_comparison_box_component_metrics(
                [box_result],
                list(component_results.values()),
                save_folder=None if folder is None else folder / "comparison",
                box_labels=("box",),
                component_labels=labels,
                box_colors=(NEUTRAL_COLOR,),
                component_colors=colors,
            ):
                figures.append(plt.figure(view))

            # The case figures without a run folder: shown with the summary figures.
            if case_figures and folder is None:
                figures.extend(plot_box_metrics(box_result))
                for result in component_results.values():
                    figures.extend(plot_component_metrics(result))
        except BaseException:
            # A figure that fails to draw or save does not stay open.
            for figure in figures:
                plt.close(figure)
            raise
    return figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare a box and component solution spaces in a hollow sphere, record the run "
            "below RESULTS in the current folder, and show the figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run 5 + 5 iterations of 50 samples instead of the full study",
    )
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the searches run.
    logging.basicConfig(level=logging.INFO)
    run(
        **(FAST_FIRST_RUN if arguments.fast_first_run else {}),
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
