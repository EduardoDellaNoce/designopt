# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare solution spaces for the cross-section and the material of each bar of a truss.

Each bar of the truss is a hollow circular tube, called a tube here. Its outer radius ``r``, its
wall thickness ``t``, and its Young's modulus ``E`` are design variables. A material table
relates the modulus to the density and the yield strength, so a design that changes ``E``
also changes the mass and the strength of its bar. The node positions are fixed.

:func:`run` compares a box solution space with two component solution spaces, one with planar
trimming and one with corner removal. A component is the group of design variables of one
bar, so each bar gets its own region. The study runs one case for each number of variables per
element (three: ``r, t, E``; two: ``t, E`` with a fixed radius) and each sample count per
iteration. Each case runs the three methods from the same random numbers and checks each
returned region with independent designs drawn inside the region. The lesson: component
regions can be much larger than the box, because the variables of one bar do not restrict the
variables of another bar, and the price is a longer search.

A design is good when the tip displacement in the load direction lies within 10 percent of the
displacement of the initial truss (the middle of every interval). It is physically feasible
when every wall is thinner than its radius and the truss has an equilibrium. A valid design is
good and physically feasible. Mass, stress ratios, and buckling ratios have no limit; they stay
diagnostics, so a region does not certify the structural requirements.

After each case, the run prints the normalized measure of each method and one line per method
with the termination reason and the validation purity. It plots the material relations and the
truss first and, after the sample counts of one variable count, the normalized measure and the
search time of each method against the sample count. These are the summary figures.

The default study has 2 variable counts and 5 sample counts (100 to 500) of the 12-bar spatial
truss, so it holds 10 cases with 200 iterations per phase. It is a very long run, the longest
example; the README of the examples gives its cost relative to the other examples. A fast first
run with the small settings of :data:`FAST_FIRST_RUN` is a reduced configuration: the 2-bar
planar truss with 50 and 100 samples and 10 iterations per phase, four cases in all::

    from examples.application_examples.truss_bar_property_solution_spaces import (
        FAST_FIRST_RUN,
        run,
    )

    study = run(**FAST_FIRST_RUN)
    study.cases[-1].methods[-1].validation

By default, :func:`run` records the study in a new
``RESULTS/truss_bar_property_solution_spaces/<timestamp>`` folder below the current folder: the
console output, ``Summary.csv``, ``Results.json`` with the settings and the values of every case
and method, the summary figures, and the figures of each case, all figures in PNG. The figures
of each case are closed as soon as they are saved. After the run folder closes, the function
shows the summary figures and waits until the user closes their windows. ``results_folder=None``
writes no file, ``show_figures=False`` opens no window, and ``keep_figures=True`` keeps the
summary figures open after the call. Direct execution runs the default study with these
defaults. ``python truss_bar_property_solution_spaces.py --fast-first-run`` runs the small
study, and ``--no-save`` and ``--no-show`` turn off the run folder and the windows. Importing
the module runs no search.

Supported numeric domain: ordinary engineering magnitudes in double precision (metres, newtons,
pascals, kilograms per cubic metre), as for the truss tube models.
"""

from __future__ import annotations

import argparse
import csv
import functools
import logging
import math
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final, Literal, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.typing import NDArray

from designoptpy.core import (
    BottomUpMapping,
    CallableMapping,
    FixedVariableMapping,
    RequirementSpace,
    coerce_mapping_result,
)
from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.plotting.figures import save_print_figure
from designoptpy.core.plotting.style import (
    NEUTRAL_COLOR,
    TOL_BRIGHT,
    figure_size,
    figure_style,
    item_color,
)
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
    ShapeType,
    SolutionSpacePurityEstimate,
    TrimmingOrderMode,
    TrimmingPasses,
    estimate_solution_space_purity,
    optimize_box,
    optimize_components,
)
from designoptpy.sso.batch_plotting import plot_sso_comparison_box_component_metrics
from designoptpy.sso.box_plotting import plot_component_boxes
from designoptpy.sso.plotting import (
    plot_box_metrics,
    plot_component_metrics,
    plot_component_regions,
)
from designoptpy.truss import (
    BAR_PROPERTY_TRUSS_STUDY_NAMES,
    BarPropertyTrussStudy,
    BarPropertyTrussStudyName,
    bar_property_truss_study,
    evaluate_truss_bar_properties_movable_nodes,
)
from designoptpy.truss.plotting import plot_truss_structure

type FloatArray = NDArray[np.float64]
type VariablesPerElement = Literal[2, 3]
type SolutionSpaceMethod = Literal["box", "planar", "corner"]
type TrimmingPassName = Literal["single", "reduced", "full"]

#: Methods of every case, in run order: box, planar trimming, and corner removal.
METHODS: Final[tuple[SolutionSpaceMethod, ...]] = ("box", "planar", "corner")

# Each method has one label, color, and marker in every figure. The box is the reference against
# which the component regions are compared, so it takes the neutral color. Green and red stay
# reserved for good and bad designs.
_METHOD_LABELS: Final[dict[SolutionSpaceMethod, str]] = {
    "box": "Box",
    "planar": "Planar trimming",
    "corner": "Corner removal",
}
_METHOD_COLORS: Final[dict[SolutionSpaceMethod, str]] = {
    "box": NEUTRAL_COLOR,
    "planar": TOL_BRIGHT["purple"],
    "corner": TOL_BRIGHT["cyan"],
}
_METHOD_MARKERS: Final[dict[SolutionSpaceMethod, str]] = {"box": "x", "planar": "o", "corner": "d"}
_METHOD_FOLDERS: Final[dict[SolutionSpaceMethod, str]] = {
    "box": "ResultsBox",
    "planar": "ResultsPlanarTrimming",
    "corner": "ResultsCornerRemoval",
}
# The validation generator starts from (seed + offset) % 2**32 by default, so the validation
# draws stay apart from the search draws, which start from the seed itself.
_VALIDATION_SEED_OFFSET: Final[int] = 104_729
# Saved figures use the golden ratio and a height of 8.5 cm; the three-dimensional views are
# square (designoptpy.core.plotting.style.figure_size). Raster files have the shared
# resolution of 200 dots per inch.
_FIGURE_SIZE_CM: Final[tuple[float, float]] = ((1.0 + math.sqrt(5.0)) / 2.0 * 8.5, 8.5)
_ELEMENT_LABELS: Final[dict[int, tuple[str, ...]]] = {
    3: ("Element radius [m]", "Element thickness [m]", "Young's modulus [Pa]"),
    2: ("Element thickness [m]", "Young's modulus [Pa]"),
}


class BarPropertySettings(TypedDict, total=False):
    """Name the study keywords of :func:`run`.

    Each key is a keyword of :func:`run`, with the same meaning. A typed dictionary declares the
    value type of each key, so ``**settings`` passes type-checked keywords. The study record
    :class:`BarPropertyStudy` stores every key after the defaults are applied: the material
    table in modulus order, the catalogue values of ``maximum_iterations_per_phase``,
    ``growth_rate``, and ``trimming_passes`` where the keyword was ``None``, the resolved
    ``validation_seed``, the parsed ``requirement_space``, and the resolved ``case_figures``.
    The output keywords ``results_folder``, ``show_figures``, and ``keep_figures`` are not keys;
    the record holds their effect in ``run_folder`` and ``figures``.
    """

    topology: BarPropertyTrussStudyName
    material_youngs_modulus: Sequence[float]
    material_density: Sequence[float]
    material_yield_strength: Sequence[float]
    radius_bounds: tuple[float, float]
    thickness_bounds: tuple[float, float]
    displacement_lower_factor: float
    displacement_upper_factor: float
    requirement_space: RequirementSpace | str
    variables_per_element: Sequence[VariablesPerElement]
    sample_counts: Sequence[int]
    maximum_iterations_per_phase: int | None
    growth_rate: float | None
    trimming_passes: TrimmingPassName | None
    maximum_growth_factor: float
    minimum_padding: int
    maximum_padding: int
    trimming_slack: float
    measure_estimation_factor: int
    validation_samples: int
    validation_seed: int | None
    seed: int
    case_figures: bool
    logging_level: int | str | None


#: Small settings of a fast first run, a reduced configuration of the study: the 2-bar planar
#: truss, 50 and 100 samples per iteration, and 10 iterations per phase. The other settings keep
#: their defaults, for example three and then two variables per element, so the run has four
#: cases. The 2-bar truss has 2 components instead of 12, and the smaller budgets reduce the
#: work further. In each case of this run, the component regions are larger than the box. The
#: default study stays the full configuration.
FAST_FIRST_RUN: Final[BarPropertySettings] = {
    "topology": "2-bar-planar",
    "sample_counts": (50, 100),
    "maximum_iterations_per_phase": 10,
}


@dataclass(frozen=True, slots=True, eq=False)
class BarPropertySearch(ImmutableArrayRecord):
    """Store one method of one case of the element-property study.

    Attributes
    ----------
    method : {"box", "planar", "corner"}
        ``"box"`` for the box search, ``"planar"`` for planar-trimming components, or
        ``"corner"`` for corner-removal components.
    result : BoxOptimizationResult or ComponentOptimizationResult
        Complete search result, including the returned region and the iteration record.
    options : BoxSsoOptions or ComponentSsoOptions
        Options of the search, so a reader can repeat it.
    normalized_measure : float or None
        Returned measure divided by the volume of the design space, in ``[0, 1]``. ``None``
        when the search completed no iteration or reported no final measure.
    search_seconds : float
        Nonnegative wall-clock time of the search alone, in seconds; the validation is
        excluded. It depends on the computer and its load, so compare it only with the other
        methods of the study.
    validation : SolutionSpacePurityEstimate or None
        Independent validation evidence of the returned region: the draw counts, the drawn
        designs and their labels, the empirical purity, and its 95 percent Wilson interval.
        ``None`` when :func:`run` received ``validation_samples=0``. The purity and its
        interval are ``None`` when a component region could not be filled with draws.
    """

    method: SolutionSpaceMethod
    result: BoxOptimizationResult | ComponentOptimizationResult
    options: BoxSsoOptions | ComponentSsoOptions = field(metadata={"immutable": "opaque"})
    normalized_measure: float | None
    search_seconds: float
    validation: SolutionSpacePurityEstimate | None


@dataclass(frozen=True, slots=True, eq=False)
class BarPropertyCase(ImmutableArrayRecord):
    """Store one case of the study: one variable count per element and one sample count.

    The record replaces a snapshot of the model: the catalogue record of the study, the
    material table, ``fixed_radius``, the layout, and the limits rebuild the model without a
    run folder.

    Attributes
    ----------
    variables_per_element : int
        2 (thickness and modulus of each bar) or 3 (radius, thickness, and modulus).
    sample_count : int
        Positive number of samples per iteration in both phases.
    seed : int
        Seed of the search generator of every method, in ``[0, 2**32)``.
    fixed_radius : float or None
        Outer radius of every bar in metres with two variables per element (the middle of the
        radius bounds), else ``None``.
    initial_design : FloatArray
        Middle of every interval, shape ``(n_variables,)``, in the column order of the
        layout: ``[r0, t0, E0, r1, ...]`` or ``[t0, E0, t1, ...]``.
    initial_performance : FloatArray
        Performance row of the initial design: tip displacement (m), mass (kg), one stress
        ratio per bar, then one Euler buckling ratio per bar.
    design_space : Box
        Bounds of every design variable.
    component_layout : ComponentLayout
        One component per bar, in connectivity order.
    performance_lower, performance_upper : FloatArray
        Performance limits: column 0 is ``[lower factor * d0, upper factor * d0]``; every other
        column has ``-inf`` and ``+inf`` (no limit).
    methods : tuple of BarPropertySearch
        Box, planar trimming, and corner removal, in this order.
    """

    variables_per_element: int
    sample_count: int
    seed: int
    fixed_radius: float | None
    initial_design: FloatArray
    initial_performance: FloatArray
    design_space: Box
    component_layout: ComponentLayout = field(metadata={"immutable": "opaque"})
    performance_lower: FloatArray
    performance_upper: FloatArray
    methods: tuple[BarPropertySearch, ...]


@dataclass(frozen=True, slots=True, eq=False)
class BarPropertyStudy(ImmutableArrayRecord):
    """Store the complete element-property study.

    Attributes
    ----------
    settings : BarPropertySettings
        Every study keyword of :func:`run` after the defaults (see
        :class:`BarPropertySettings`). ``case_figures`` is True only when the figures of each
        case were saved, and the sequences are tuples.
    run_folder : pathlib.Path or None
        Folder of the written files, or ``None`` when ``results_folder`` was ``None``.
    elapsed_seconds : float
        Wall-clock time of the whole study, in seconds. It ends before the figure windows open.
    topology : BarPropertyTrussStudy
        Catalogue record of the truss: its geometry and its study settings.
    material_youngs_modulus, material_density, material_yield_strength : FloatArray
        Material table sorted by Young's modulus (Pa), with the density (kg/m^3) and the yield
        strength (Pa) of each modulus.
    cases : tuple of BarPropertyCase
        One record per case, ordered by ``variables_per_element``, then by ``sample_counts``.
    figures : tuple of matplotlib.figure.Figure
        Summary figures kept open after the study; empty when ``keep_figures`` is False. They
        are pyplot figures: pyplot keeps them registered until
        ``matplotlib.pyplot.close(figure)``, and ``matplotlib.pyplot.show()`` displays them. The
        figures of each case are never kept; the study saves them and closes them at once.
    """

    settings: BarPropertySettings = field(metadata={"immutable": "opaque"})
    run_folder: Path | None
    elapsed_seconds: float
    topology: BarPropertyTrussStudy
    material_youngs_modulus: FloatArray
    material_density: FloatArray
    material_yield_strength: FloatArray
    cases: tuple[BarPropertyCase, ...]
    figures: tuple[Figure, ...] = field(metadata={"immutable": "opaque"})


def run(
    *,
    topology: BarPropertyTrussStudyName = "12-bar-spatial",
    material_youngs_modulus: Sequence[float] = (200e9, 70e9, 116e9, 45e9),
    material_density: Sequence[float] = (7850.0, 2700.0, 4500.0, 1740.0),
    material_yield_strength: Sequence[float] = (250e6, 110e6, 1200e6, 200e6),
    radius_bounds: tuple[float, float] = (0.02, 0.2),
    thickness_bounds: tuple[float, float] = (0.002, 0.02),
    displacement_lower_factor: float = 0.9,
    displacement_upper_factor: float = 1.1,
    requirement_space: RequirementSpace | str = "Omega1",
    variables_per_element: Sequence[VariablesPerElement] = (3, 2),
    sample_counts: Sequence[int] = (100, 200, 300, 400, 500),
    maximum_iterations_per_phase: int | None = None,
    growth_rate: float | None = None,
    trimming_passes: TrimmingPassName | None = None,
    maximum_growth_factor: float = 1.5,
    minimum_padding: int = 1000,
    maximum_padding: int = 10_000,
    trimming_slack: float = 0.5,
    measure_estimation_factor: int = 2,
    validation_samples: int = 1000,
    validation_seed: int | None = None,
    seed: int = 4,
    case_figures: bool = True,
    logging_level: int | str | None = "debug",
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> BarPropertyStudy:
    """Compare box, planar-trimming, and corner-removal solution spaces of tube bar properties.

    For each value of ``variables_per_element``, then each value of ``sample_counts``, the
    function runs one case: the three methods from the same random numbers, each followed by a
    validation of the returned region with ``validation_samples`` independent draws. After each
    case, it prints the case line and one summary line per method. It plots the material
    relations and the truss first; after the sample counts of one variable count, it plots the
    normalized measure and the search time of each method against the sample count. With a run
    folder and ``case_figures``, it also saves the figures of each case: the regions of each
    bar, the metric figures of each method, and their comparison. After the run folder closes,
    it shows the summary figures (``show_figures``) and then keeps them open
    (``keep_figures``) or closes them. When no file, no window, and no returned record uses a
    figure, the function plots none. The defaults are the full study. ``run(**FAST_FIRST_RUN)``
    runs the small settings of :data:`FAST_FIRST_RUN`; any other keyword can still be changed.

    Parameters
    ----------
    topology : str, default="12-bar-spatial"
        Fixed-node truss of :func:`designoptpy.truss.bar_property_truss_study`, one of
        ``BAR_PROPERTY_TRUSS_STUDY_NAMES``. The load is 60 kN; lengths are in metres.
    material_youngs_modulus : sequence of float, default=(200e9, 70e9, 116e9, 45e9)
        Positive finite Young's moduli of the material table, in pascals, in any order but
        without a repeated value. Young's modulus relates the elastic axial stress to the
        strain. The defaults are steel, aluminium, titanium, and magnesium.
    material_density : sequence of float, default=(7850.0, 2700.0, 4500.0, 1740.0)
        Positive finite density of each table entry, in kilograms per cubic metre.
    material_yield_strength : sequence of float, default=(250e6, 110e6, 1200e6, 200e6)
        Positive finite yield strength of each table entry, in pascals. The three sequences
        have the same length, at least two.
    radius_bounds : tuple of float, default=(0.02, 0.2)
        Positive finite lower and upper outer radius of every tube, in metres, lower below
        upper.
    thickness_bounds : tuple of float, default=(0.002, 0.02)
        Positive finite lower and upper wall thickness of every tube, in metres, lower below
        upper.
    displacement_lower_factor : float, default=0.9
        Finite nonnegative lower limit of the tip displacement, as a fraction of the
        displacement ``d0`` of the initial design.
    displacement_upper_factor : float, default=1.1
        Finite positive upper limit as a fraction of ``d0``, at least
        ``displacement_lower_factor``. Reversed factors would admit no design.
    requirement_space : RequirementSpace or str, default="Omega1"
        Rule of :class:`designoptpy.core.RequirementSpace` that decides which designs a search
        accepts and which it counts as useful. ``"Omega1"`` accepts only valid designs (good
        and physically feasible); ``"Omega0"``, ``"Omega2"``, and ``"Omega3"`` are the other
        rules.
    variables_per_element : sequence of {2, 3}, default=(3, 2)
        Nonempty selection without repeats; one block of cases per value, in the given order.
        ``3`` makes ``r, t, E`` of every bar free; ``2`` fixes every radius at the middle of
        ``radius_bounds`` and keeps ``t, E`` free.
    sample_counts : sequence of int, default=(100, 200, 300, 400, 500)
        Nonempty positive samples per iteration in both phases, without repeats; one case per
        value, in the given order.
    maximum_iterations_per_phase : int or None, default=None
        Nonnegative fixed number of iterations of each phase, exploration and consolidation.
        ``None`` takes the catalogue value of the topology (200 for ``12-bar-spatial``).
    growth_rate : float or None, default=None
        Finite nonnegative initial growth rate of the candidate regions. ``None`` takes the
        catalogue value (0.005 for ``12-bar-spatial``).
    trimming_passes : {"single", "reduced", "full"} or None, default=None
        Trimming-pass policy of every search. ``None`` takes the catalogue value.
    maximum_growth_factor : float, default=1.5
        Finite largest factor of one adaptive growth-rate update, at least 1.
    minimum_padding : int, default=1000
        Nonnegative fewest padding rows of each component iteration.
    maximum_padding : int, default=10000
        Most padding rows of each component iteration, at least ``minimum_padding``.
    trimming_slack : float, default=0.5
        Fraction in ``[0, 1]`` of the gap to the kept designs that a component trim keeps.
    measure_estimation_factor : int, default=2
        Positive sample factor of the measure estimate of a candidate region: the estimate uses
        this many rows per definition row.
    validation_samples : int, default=1000
        Nonnegative number of independent designs drawn inside each final region to check it.
        ``0`` skips the check, and every ``validation`` is ``None``.
    validation_seed : int or None, default=None
        Seed of the validation generators, in ``[0, 2**32)``. ``None`` uses
        ``(seed + 104729) % 2**32``.
    seed : int, default=4
        Seed of the search generator of every method, in ``[0, 2**32)``.
    case_figures : bool, default=True
        Save the figures of each case in the subfolder
        ``VariablesPerElement-<k>/Sample-<count>`` of the run folder: one region figure per
        bar, the metric figures of each method, and their comparison. Each figure is closed as
        soon as it is saved, so it is never shown or kept. Without a run folder, they are not
        plotted. False saves only the summary figures.
    logging_level : int, str, or None, default="debug"
        Lowest severity of the progress records that each search writes (see
        :class:`designoptpy.sso.BoxSsoOptions`). ``"debug"`` writes every record: the label
        counts and the purity and measure of each iteration. ``None`` or ``"off"`` writes none.
        The records reach the console and the console log only when the caller configures
        logging; direct execution of this module shows every record.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped ``truss_bar_property_solution_spaces`` run folder. A
        relative path is relative to the current folder. The run folder records the console
        output, the figures in PNG, ``Summary.csv`` with one row per method and case, and last
        ``Results.json`` with the settings and the values of every case and method (no regions,
        designs, or figures). The console prints the run folder first. ``None`` writes no file.
    show_figures : bool, default=True
        Show the summary figures after the run folder closes. Without ``keep_figures``, the
        call waits until the user closes the windows and then closes the figures.
    keep_figures : bool, default=False
        Keep the summary figures open after the call and return them in
        :attr:`BarPropertyStudy.figures`. With ``show_figures``, the windows open without
        waiting. Without ``show_figures``, nothing is displayed until the caller calls
        ``matplotlib.pyplot.show()``.

    Returns
    -------
    BarPropertyStudy
        The resolved settings, the run folder, the run time, the catalogue record, the sorted
        material table, every case, and the kept figures.

    Raises
    ------
    ValueError
        If a setting is outside its domain, for example a material table with a repeated
        modulus. The check runs before the run folder opens, so an invalid call writes no file.
    TypeError
        If ``case_figures``, ``show_figures``, or ``keep_figures`` is not a Boolean, or
        ``requirement_space`` is neither a member nor text.

    Notes
    -----
    Model. A tube with outer radius ``r`` and wall thickness ``t`` has the area
    ``A = pi (r**2 - (r - t)**2)`` and the second moment of area
    ``I = pi (r**4 - (r - t)**4) / 4``. The model
    :func:`designoptpy.truss.evaluate_truss_bar_properties_movable_nodes`
    solves the linear equilibrium of the pin-jointed truss and returns the tip displacement in
    the load direction (m), the mass ``sum(density * A * L)`` (kg), one stress ratio
    ``|sigma| / sigma_y`` per bar, and one Euler buckling ratio ``max(N, 0) / (pi**2 E I / L**2)``
    per bar, with ``N`` the compression force. Physical feasibility holds one section deficit
    ``t - r`` per bar (positive when the wall is thicker than the radius, ``+inf`` when a value
    is not positive) and the structural-rejection column (``+inf`` when the truss has no
    equilibrium). With two variables per element, a fixed-variable mapping
    (:class:`designoptpy.core.mapping.FixedVariableMapping`) restores the fixed radius of each
    bar before the model call.

    Material table. The density and the yield strength of a bar are linear interpolations in
    the table sorted by modulus (``numpy.interp``, NaN outside the table). The moduli span the
    table, so every design lies inside it. Interpolation does not establish that intermediate
    materials exist: a modulus between steel and titanium is a mathematical blend, not a
    material.

    Requirement. The initial design is the middle of every interval. Its tip displacement
    ``d0`` sets the limits: a design is good when
    ``displacement_lower_factor * d0 <= d <= displacement_upper_factor * d0``. The two variable
    counts share the initial design, because the fixed radius is the middle of the bounds.

    Methods. A box solution space gives one interval per variable. A component solution space
    is a Cartesian product of one region per bar: each bar may take any value in its own region,
    whatever the other bars take. Planar trimming cuts each component region with planes;
    corner removal removes axis-aligned corners. Before each method, a new search generator
    starts from ``seed``, so all methods of one case start from the same random numbers. This
    technique is called common random numbers. Component regions can exceed the box, because a
    box must hold every combination of its intervals, while the regions of a component space
    only need to hold every combination of their own component values.

    Selected policies. These settings are selected policies, not calibrated optima: uniform
    random sampling, fixed iteration counts in both phases, adaptive growth with the library
    target accepted fraction 0.7, no leanness, trimming in the order "score ascending, then
    descending", and the catalogue trimming passes. Component methods: each component is drawn
    inside its own candidate region, padding rows between the two limits, the advanced shape
    construction in both phases, trimming in normalized variables with ``trimming_slack``, and
    measure estimates with ``measure_estimation_factor`` rows per definition row. Corner
    removal runs its exact redundancy proof at every 20th update that adds cuts (library
    default 10).

    Normalized measure. The normalized measure divides the returned measure by the volume of
    the design space, so cases of different dimensions compare directly. The measure of a
    component solution space is the product of the component measures. Each component
    estimates its measure with its own seed, so the estimates are independent and their product
    has no bias from correlated estimates. The ratio is computed in logarithms, so a
    design-space volume above the double range (two variables per element of the 38-bar and
    39-bar trusses, about ``1e367``) still gives a finite ratio. The search time excludes the
    validation.

    Validation. For each method, the function draws ``validation_samples`` designs inside the
    returned region with :func:`designoptpy.sso.estimate_solution_space_purity` and evaluates
    them. A box is sampled uniformly. A component region is drawn one bar at a time, uniformly
    in the sampling box of the bar's region, and only the draws inside the region are kept.
    This technique is called rejection sampling. The draws are therefore uniform in the region,
    so the empirical purity estimates the fraction of the region volume that holds valid
    designs. Its 95 percent Wilson score interval describes the uncertainty of a finite sample.
    Every method starts a new validation generator from the same validation seed, so every
    method sees the same validation stream.

    Limits. Stresses, buckling ratios, and mass are diagnostics without limits, so a region
    does not certify the strength of its designs. A finite sample does not prove that every
    design of a region is valid. A component region that 1,000 batches of proposals cannot fill
    reports validation draw count 0 and an unavailable purity. A search with zero iterations
    reports an unavailable measure. The default study is a very long run; on the default
    12-bar spatial truss, each case runs three searches of 200 iterations per phase with up to
    500 samples.

    Output. While the run folder is open, it captures the console output of the whole process.
    The function therefore shows the summary figures only after the run folder closes. The
    figures of each case are saved and closed one case at a time. The function draws with
    pyplot interactive mode off and restores the previous mode after the run folder closes. A
    call that fails closes the summary figures that it created before the error propagates.
    """

    started = time.perf_counter()
    settings, study = _checked_settings(
        topology=topology,
        material_youngs_modulus=material_youngs_modulus,
        material_density=material_density,
        material_yield_strength=material_yield_strength,
        radius_bounds=radius_bounds,
        thickness_bounds=thickness_bounds,
        displacement_lower_factor=displacement_lower_factor,
        displacement_upper_factor=displacement_upper_factor,
        requirement_space=requirement_space,
        variables_per_element=variables_per_element,
        sample_counts=sample_counts,
        maximum_iterations_per_phase=maximum_iterations_per_phase,
        growth_rate=growth_rate,
        trimming_passes=trimming_passes,
        maximum_growth_factor=maximum_growth_factor,
        minimum_padding=minimum_padding,
        maximum_padding=maximum_padding,
        trimming_slack=trimming_slack,
        measure_estimation_factor=measure_estimation_factor,
        validation_samples=validation_samples,
        validation_seed=validation_seed,
        seed=seed,
        case_figures=case_figures,
        logging_level=logging_level,
        show_figures=show_figures,
        keep_figures=keep_figures,
    )
    moduli = np.asarray(settings["material_youngs_modulus"], dtype=np.float64)
    densities = np.asarray(settings["material_density"], dtype=np.float64)
    strengths = np.asarray(settings["material_yield_strength"], dtype=np.float64)
    bar_count = len(study.definition.connectivity)
    summary_figures: list[tuple[Figure, str]] = []
    try:
        # Interactive mode displays a pyplot figure when it is created. plt.ioff() turns it off
        # for the whole run, so no window opens before the show step, and restores it on exit.
        with (
            plt.ioff(),
            (
                nullcontext()
                if results_folder is None
                else RunArchive(
                    folder_name="truss_bar_property_solution_spaces",
                    results_folder=Path(results_folder),
                )
            ) as archive,
        ):
            run_folder = None if archive is None else archive.path
            if run_folder is not None:
                print(f"Run folder: {run_folder}", flush=True)
            # The figures of each case are saved and closed at once, so they need a run folder.
            settings["case_figures"] = settings["case_figures"] and run_folder is not None
            # A summary figure is used only when a file, a window, or the returned record holds
            # it. Otherwise the function plots none.
            figures_used = run_folder is not None or show_figures or keep_figures
            if figures_used:
                summary_figures.extend(_plot_material_figures(moduli, densities, strengths))
                summary_figures.append((_plot_truss_figure(study), "Truss"))

            # Run every case: each variable count, then each sample count.
            sample_digits = len(str(max(settings["sample_counts"])))
            cases: list[BarPropertyCase] = []
            for variable_count in settings["variables_per_element"]:
                block: list[BarPropertyCase] = []
                for sample_count in settings["sample_counts"]:
                    case = _run_case(
                        settings,
                        study,
                        (moduli, densities, strengths),
                        variable_count,
                        sample_count,
                    )
                    block.append(case)
                    _print_case(case)
                    if run_folder is not None and settings["case_figures"]:
                        case_folder = (
                            run_folder
                            / f"VariablesPerElement-{variable_count}"
                            / f"Sample-{sample_count:0{sample_digits}d}"
                        )
                        case_folder.mkdir(parents=True)
                        _plot_case_figures(case, case_folder)
                cases.extend(block)
                # After the sample counts of one variable count, compare the methods over them.
                if figures_used:
                    measure_figure, time_figure = plot_sample_count_study(block, bar_count)
                    folder = f"VariablesPerElement-{variable_count}"
                    summary_figures.append((measure_figure, f"{folder}/NormalizedMeasure"))
                    summary_figures.append((time_figure, f"{folder}/SearchTime"))
            if run_folder is not None:
                for figure, stem in summary_figures:
                    save_print_figure(
                        figure,
                        run_folder / stem,
                        size=_FIGURE_SIZE_CM,
                        print_format=("png",),
                    )

            # Collect and save the results.
            elapsed = time.perf_counter() - started
            print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
            if run_folder is not None:
                _write_summary_table(run_folder / "Summary.csv", cases)
                write_run_results(
                    run_folder,
                    run_name="truss_bar_property_solution_spaces",
                    elapsed_seconds=elapsed,
                    settings=_results_settings(settings),
                    results=_results_record(settings["topology"], cases),
                )
    except BaseException:
        # A failed call returns no figure, so the summary figures that it created do not stay
        # open.
        for figure, _ in summary_figures:
            plt.close(figure)
        raise

    # Show the summary figures after the run folder closes. While it is open, the run folder
    # captures the console output of the whole process.
    figures = [figure for figure, _ in summary_figures]
    if show_figures and figures:
        # A blocking show returns when the user closes the windows.
        plt.show(block=not keep_figures)
    if not keep_figures:
        for figure in figures:
            plt.close(figure)
    return BarPropertyStudy(
        settings=settings,
        run_folder=run_folder,
        elapsed_seconds=elapsed,
        topology=study,
        material_youngs_modulus=moduli,
        material_density=densities,
        material_yield_strength=strengths,
        cases=tuple(cases),
        figures=tuple(figures) if keep_figures else (),
    )


def material_relation(modulus: FloatArray, *, moduli: FloatArray, values: FloatArray) -> FloatArray:
    """Return a material property of each modulus by linear interpolation in a material table.

    The study passes this function, with the table bound by ``functools.partial``, as the
    density and as the yield strength of the tube model: a material property becomes a
    function of Young's modulus.

    Parameters
    ----------
    modulus : FloatArray
        Young's moduli of any shape, in pascals.
    moduli : FloatArray
        Strictly increasing finite moduli of the table, at least two, in pascals.
    values : FloatArray
        Finite property of each table modulus, for example the density in kg/m^3.

    Returns
    -------
    FloatArray
        Interpolated property with the shape of ``modulus``. A modulus outside
        ``[moduli[0], moduli[-1]]`` gives NaN: the table defines no material there.

    Notes
    -----
    Linear interpolation (``numpy.interp``) joins the table entries with straight lines. It
    does not establish that intermediate materials exist; a value between two entries is a
    mathematical blend of two materials. NaN outside the table makes the tube model reject or
    raise, so an extrapolated material never enters a result silently.
    """
    return np.asarray(
        np.interp(modulus, moduli, values, left=np.nan, right=np.nan), dtype=np.float64
    )


def plot_sample_count_study(
    cases: Sequence[BarPropertyCase], bar_count: int
) -> tuple[Figure, Figure]:
    """Plot the normalized measure and the search time of each method against the sample count.

    The function creates two pyplot figures for the cases of one variable count: the final
    normalized measure of each method against the sample count on a logarithmic vertical axis,
    and the search time of each method against the sample count on a linear axis. It writes no
    file.

    Parameters
    ----------
    cases : sequence of BarPropertyCase
        Nonempty cases of :func:`run` with one ``variables_per_element`` value.
    bar_count : int
        Positive number of bars of the truss, for the titles.

    Returns
    -------
    measure_figure, time_figure : matplotlib.figure.Figure
        Pyplot figures. Pyplot keeps each figure registered until
        ``matplotlib.pyplot.close(figure)``, so ``matplotlib.pyplot.show()`` can display it.

    Notes
    -----
    Each method has its color and marker of the module (box neutral grey with crosses, planar
    trimming purple with circles, corner removal cyan with diamonds). An unavailable measure is
    not drawn, and a measure of zero does not appear on the logarithmic axis. With two or more
    sample counts, the horizontal axis spans exactly the sample counts. The search times depend
    on the computer and its load, so read them as ratios between the methods.
    """

    variable_count = cases[0].variables_per_element
    counts = [case.sample_count for case in cases]
    title = f"{bar_count}-bar truss, {variable_count} design variables per element"
    figures: list[Figure] = []
    try:
        with plt.rc_context(figure_style()):
            for quantity in ("measure", "time"):
                figure = plt.figure()
                figures.append(figure)
                axes = figure.subplots()
                for method in METHODS:
                    values = []
                    for case in cases:
                        search = next(item for item in case.methods if item.method == method)
                        if quantity == "time":
                            values.append(search.search_seconds)
                        elif search.normalized_measure is None:
                            values.append(np.nan)
                        else:
                            values.append(search.normalized_measure)
                    axes.plot(
                        counts,
                        values,
                        "-",
                        marker=_METHOD_MARKERS[method],
                        color=_METHOD_COLORS[method],
                        label=_METHOD_LABELS[method],
                    )
                if quantity == "measure":
                    axes.set_yscale("log", nonpositive="mask")
                    axes.set_ylabel(r"Normalized measure $V/V_{ds}$")
                else:
                    axes.set_ylabel("Search time (s)")
                axes.set_xlabel("Number of evaluated samples per iteration")
                axes.set_title(title)
                if len(counts) >= 2:
                    axes.set_xlim(min(counts), max(counts))
                axes.grid(True, which="both")
                axes.legend(loc="best")
    except BaseException:
        # A failed drawing closes every figure of this call, so none stays registered.
        for figure in figures:
            plt.close(figure)
        raise
    return figures[0], figures[1]


def _checked_settings(
    *,
    topology: BarPropertyTrussStudyName,
    material_youngs_modulus: Sequence[float],
    material_density: Sequence[float],
    material_yield_strength: Sequence[float],
    radius_bounds: tuple[float, float],
    thickness_bounds: tuple[float, float],
    displacement_lower_factor: float,
    displacement_upper_factor: float,
    requirement_space: RequirementSpace | str,
    variables_per_element: Sequence[VariablesPerElement],
    sample_counts: Sequence[int],
    maximum_iterations_per_phase: int | None,
    growth_rate: float | None,
    trimming_passes: TrimmingPassName | None,
    maximum_growth_factor: float,
    minimum_padding: int,
    maximum_padding: int,
    trimming_slack: float,
    measure_estimation_factor: int,
    validation_samples: int,
    validation_seed: int | None,
    seed: int,
    case_figures: bool,
    logging_level: int | str | None,
    show_figures: bool,
    keep_figures: bool,
) -> tuple[BarPropertySettings, BarPropertyTrussStudy]:
    """Check every keyword of :func:`run` except ``results_folder`` and resolve the defaults.

    Parameters
    ----------
    topology, material_youngs_modulus, material_density, material_yield_strength,
    radius_bounds, thickness_bounds, displacement_lower_factor, displacement_upper_factor,
    requirement_space, variables_per_element, sample_counts, maximum_iterations_per_phase,
    growth_rate, trimming_passes, maximum_growth_factor, minimum_padding, maximum_padding,
    trimming_slack, measure_estimation_factor, validation_samples, validation_seed, seed,
    case_figures, logging_level, show_figures, keep_figures
        Keywords of :func:`run`, with the domains that its documentation states.

    Returns
    -------
    settings : BarPropertySettings
        Every study keyword. Sequences become tuples of Python numbers, the material table is
        sorted by modulus, ``None`` iteration, growth, and trimming keywords take the catalogue
        values, ``validation_seed`` is resolved, and ``requirement_space`` is a member.
        ``case_figures`` is not yet combined with the presence of a run folder.
    study : BarPropertyTrussStudy
        Catalogue record of ``topology``.

    Raises
    ------
    ValueError
        If a value is outside its domain.
    TypeError
        If a Boolean keyword is not a Boolean, or ``requirement_space`` has the wrong kind.

    Notes
    -----
    A Boolean is rejected as an integer, although Python treats ``True`` as 1. The search
    options check the logging level when the first search starts.
    """

    def count(name: str, value: object, minimum: int) -> int:
        """Return an integer of at least ``minimum``.

        Parameters
        ----------
        name : str
            Keyword name for the error message.
        value : object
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

    def seed_value(name: str, value: object) -> int:
        """Return an integer seed in ``[0, 2**32)``.

        Parameters
        ----------
        name : str
            Keyword name for the error message.
        value : object
            Value to check.

        Returns
        -------
        int
            The seed as a Python integer.
        """
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or not 0 <= value < 2**32
        ):
            raise ValueError(f"{name} must be an integer in [0, 2**32)")
        return int(value)

    def finite(name: str, value: object, *, minimum: float = 0.0, positive: bool = False) -> float:
        """Return a finite real number of at least ``minimum`` (above it with ``positive``).

        Parameters
        ----------
        name : str
            Keyword name for the error message.
        value : object
            Value to check.
        minimum : float, default=0.0
            Smallest allowed value.
        positive : bool, default=False
            Require a value above ``minimum`` instead of at least ``minimum``.

        Returns
        -------
        float
            The value as a Python float.
        """
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(value)
            or value < minimum
            or (positive and value == minimum)
        ):
            bound = "above" if positive else "at least"
            raise ValueError(f"{name} must be finite and {bound} {minimum:g}")
        return float(value)

    def bounds(name: str, values: tuple[float, float]) -> tuple[float, float]:
        """Return two positive finite numbers with the lower one below the upper one.

        Parameters
        ----------
        name : str
            Keyword name for the error message.
        values : tuple of float
            Values to check.

        Returns
        -------
        tuple of float
            The lower and the upper value as Python floats.
        """
        checked = np.asarray(values, dtype=np.float64)
        if (
            checked.shape != (2,)
            or not np.all(np.isfinite(checked) & (checked > 0.0))
            or checked[0] >= checked[1]
        ):
            raise ValueError(f"{name} must hold two positive finite increasing numbers")
        return float(checked[0]), float(checked[1])

    if topology not in BAR_PROPERTY_TRUSS_STUDY_NAMES:
        raise ValueError(
            f"topology must be one of {', '.join(BAR_PROPERTY_TRUSS_STUDY_NAMES)}, not {topology!r}"
        )
    study = bar_property_truss_study(topology)

    # The material table: same lengths, at least two entries, positive finite values, and one
    # density and yield strength for each distinct modulus.
    table = [
        np.asarray(values, dtype=np.float64).reshape(-1)
        for values in (material_youngs_modulus, material_density, material_yield_strength)
    ]
    if (
        len({len(values) for values in table}) != 1
        or len(table[0]) < 2
        or not all(np.all(np.isfinite(values) & (values > 0.0)) for values in table)
        or len(np.unique(table[0])) != len(table[0])
    ):
        raise ValueError(
            "the material table needs at least two distinct moduli and one density and yield "
            "strength for each"
        )
    order = np.argsort(table[0])
    moduli, densities, strengths = (
        tuple(float(value) for value in values[order]) for values in table
    )

    lower_factor = finite("displacement_lower_factor", displacement_lower_factor)
    upper_factor = finite("displacement_upper_factor", displacement_upper_factor, positive=True)
    if lower_factor > upper_factor:
        raise ValueError("displacement_lower_factor must not exceed displacement_upper_factor")
    checked_variables = tuple(variables_per_element)
    if (
        not checked_variables
        or any(isinstance(value, bool) or value not in (2, 3) for value in checked_variables)
        or len(set(checked_variables)) != len(checked_variables)
    ):
        raise ValueError("variables_per_element must be a nonempty selection of unique 2 and 3")
    checked_counts = tuple(count("sample_counts", value, 1) for value in sample_counts)
    if not checked_counts:
        raise ValueError("sample_counts must hold at least one positive integer")
    if len(set(checked_counts)) != len(checked_counts):
        # Each sample count names one case and its case folder.
        raise ValueError("sample_counts must not repeat a value")
    iterations = (
        study.maximum_iterations_per_phase
        if maximum_iterations_per_phase is None
        else count("maximum_iterations_per_phase", maximum_iterations_per_phase, 0)
    )
    growth = study.growth_rate if growth_rate is None else finite("growth_rate", growth_rate)
    passes = study.trimming_passes if trimming_passes is None else trimming_passes
    if passes not in ("single", "reduced", "full"):
        raise ValueError("trimming_passes must be None, 'single', 'reduced', or 'full'")
    padding = (
        count("minimum_padding", minimum_padding, 0),
        count("maximum_padding", maximum_padding, 0),
    )
    if padding[0] > padding[1]:
        raise ValueError("minimum_padding must not exceed maximum_padding")
    slack = finite("trimming_slack", trimming_slack)
    if slack > 1.0:
        raise ValueError("trimming_slack must lie in [0, 1]")
    checked_seed = seed_value("seed", seed)
    for name, flag in (
        ("case_figures", case_figures),
        ("show_figures", show_figures),
        ("keep_figures", keep_figures),
    ):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a Boolean")
    return {
        "topology": topology,
        "material_youngs_modulus": moduli,
        "material_density": densities,
        "material_yield_strength": strengths,
        "radius_bounds": bounds("radius_bounds", radius_bounds),
        "thickness_bounds": bounds("thickness_bounds", thickness_bounds),
        "displacement_lower_factor": lower_factor,
        "displacement_upper_factor": upper_factor,
        "requirement_space": RequirementSpace.parse(requirement_space),
        "variables_per_element": checked_variables,
        "sample_counts": checked_counts,
        "maximum_iterations_per_phase": iterations,
        "growth_rate": growth,
        "trimming_passes": passes,
        "maximum_growth_factor": finite(
            "maximum_growth_factor", maximum_growth_factor, minimum=1.0
        ),
        "minimum_padding": padding[0],
        "maximum_padding": padding[1],
        "trimming_slack": slack,
        "measure_estimation_factor": count(
            "measure_estimation_factor", measure_estimation_factor, 1
        ),
        "validation_samples": count("validation_samples", validation_samples, 0),
        "validation_seed": (
            (checked_seed + _VALIDATION_SEED_OFFSET) % 2**32
            if validation_seed is None
            else seed_value("validation_seed", validation_seed)
        ),
        "seed": checked_seed,
        "case_figures": case_figures,
        "logging_level": logging_level,
    }, study


def _run_case(
    settings: BarPropertySettings,
    study: BarPropertyTrussStudy,
    material: tuple[FloatArray, FloatArray, FloatArray],
    variable_count: int,
    sample_count: int,
) -> BarPropertyCase:
    """Compare the three methods for one variable count per element and one sample count.

    The function builds the tube model, the requirement limits from the initial design, and the
    options of the three methods. It then runs box, planar trimming, and corner removal from
    the same random numbers and validates each returned region.

    Parameters
    ----------
    settings : BarPropertySettings
        Checked settings of :func:`run`, with every key present.
    study : BarPropertyTrussStudy
        Catalogue record of the truss.
    material : tuple of FloatArray
        Moduli (sorted, Pa), densities (kg/m^3), and yield strengths (Pa) of the table.
    variable_count : int
        2 or 3 design variables per bar.
    sample_count : int
        Positive number of samples per iteration in both phases.

    Returns
    -------
    BarPropertyCase
        The configuration, the limits, and the three method records of the case.

    Notes
    -----
    The selected policies of :func:`run` (Notes) are set here. Neither a large measure nor
    complete acceptance of the validation draws certifies the entire region.
    """

    # Step 1: the material relations. Density and yield strength are functions of the modulus,
    # undefined (NaN) outside the table.
    moduli, densities, strengths = material
    density = functools.partial(material_relation, moduli=moduli, values=densities)
    strength = functools.partial(material_relation, moduli=moduli, values=strengths)

    # Step 2: the bounds of each bar, [r, t, E], repeated for every bar.
    bar_count = len(study.definition.connectivity)
    radius_lower, radius_upper = settings["radius_bounds"]
    thickness_lower, thickness_upper = settings["thickness_bounds"]
    lower = np.tile([radius_lower, thickness_lower, moduli[0]], bar_count)
    upper = np.tile([radius_upper, thickness_upper, moduli[-1]], bar_count)

    # Step 3: the full tube model, three variables per bar. The mapping wraps a partial of a
    # module-level function, so a record that holds it stays picklable.
    mapping: BottomUpMapping = CallableMapping(
        functools.partial(
            evaluate_truss_bar_properties_movable_nodes,
            definition=study.definition,
            density=density,
            yield_strength=strength,
        )
    )
    fixed_radius: float | None = None
    if variable_count == 2:
        # Step 4: fix the radius of every bar at the middle of its bounds. The free columns are
        # [t0, E0, t1, E1, ...].
        fixed_radius = (radius_lower + radius_upper) / 2.0
        radius_columns = np.arange(0, 3 * bar_count, 3)
        mapping = FixedVariableMapping(
            mapping,
            n_dimension=3 * bar_count,
            fixed_indices=radius_columns,
            fixed_values=np.full(bar_count, fixed_radius),
        )
        free = np.setdiff1d(np.arange(3 * bar_count), radius_columns)
        lower, upper = lower[free], upper[free]
    design_space = Box(lower, upper)
    initial = (lower + upper) / 2.0

    # Step 5: the requirement. The tip displacement of the initial design sets its limits; the
    # other performance columns have no limit.
    # The tube model always returns a performance group.
    response = coerce_mapping_result(mapping.response(initial[None, :]), 1)
    initial_performance = cast(FloatArray, response.performance)[0]
    performance_lower = np.full(initial_performance.shape, -np.inf)
    performance_upper = np.full(initial_performance.shape, np.inf)
    performance_lower[0] = settings["displacement_lower_factor"] * initial_performance[0]
    performance_upper[0] = settings["displacement_upper_factor"] * initial_performance[0]
    evaluator = MappingEvaluator(
        mapping, performance_lower=performance_lower, performance_upper=performance_upper
    )

    # Step 6: one component per bar.
    layout = ComponentLayout(
        tuple(variable_count * bar + np.arange(variable_count) for bar in range(bar_count)),
        dimension=variable_count * bar_count,
    )

    # Both phases run a fixed number of iterations, so every method uses the same budget.
    # Adaptive growth changes the growth rate so that about 70 percent of the samples are
    # accepted (the library target). Leanness is off: the comparison shows growth and trimming.
    box_options = BoxSsoOptions(
        number_samples=sample_count,
        maximum_exploration_iterations=settings["maximum_iterations_per_phase"],
        maximum_consolidation_iterations=settings["maximum_iterations_per_phase"],
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        growth_rate=cast(float, settings["growth_rate"]),
        adaptive_growth=True,
        maximum_growth_factor=settings["maximum_growth_factor"],
        apply_leanness=LeannessPolicy.NEVER,
        trimming_passes=TrimmingPasses(cast(str, settings["trimming_passes"])),
        trimming_order=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
        requirement_space=cast(RequirementSpace, settings["requirement_space"]),
        logging_level=settings["logging_level"],
    )
    # Each factory returns an empty region of one bar from its local bounds; the component
    # search initializes it. Both region types trim in normalized variables with the selected
    # slack and estimate their measure with the selected factor. Corner removal proves
    # redundant cuts at every 20th update that adds cuts.
    planar_factory = functools.partial(
        PlanarRegion,
        measure_estimation_factor=settings["measure_estimation_factor"],
        trimming_options=PlanarTrimmingOptions(
            normalize_variables=True, trimming_slack=settings["trimming_slack"]
        ),
    )
    corner_factory = functools.partial(
        CornerRemovalRegion,
        measure_estimation_factor=settings["measure_estimation_factor"],
        check_redundancy_cadence=20,
        trimming_options=CornerTrimmingOptions(
            normalize_variables=True, trimming_slack=settings["trimming_slack"]
        ),
    )
    # Each component is drawn inside its own candidate region. Padding supplies extra component
    # rows for the shape construction and trimming. The component options repeat the box
    # settings.
    planar_options = ComponentSsoOptions(
        number_samples=sample_count,
        maximum_exploration_iterations=settings["maximum_iterations_per_phase"],
        maximum_consolidation_iterations=settings["maximum_iterations_per_phase"],
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        growth_rate=cast(float, settings["growth_rate"]),
        adaptive_growth=True,
        maximum_growth_factor=settings["maximum_growth_factor"],
        apply_leanness=LeannessPolicy.NEVER,
        trimming_passes=TrimmingPasses(cast(str, settings["trimming_passes"])),
        trimming_order=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
        requirement_space=cast(RequirementSpace, settings["requirement_space"]),
        logging_level=settings["logging_level"],
        minimum_padding=settings["minimum_padding"],
        maximum_padding=settings["maximum_padding"],
        shape_type=ShapeType.ADVANCED,
        candidate_factories=planar_factory,
    )
    corner_options = replace(planar_options, candidate_factories=corner_factory)

    # Run each method from the same random numbers and validate its region.
    searches: list[BarPropertySearch] = []
    for method in METHODS:
        # Common random numbers: every method starts a new generator from the same seed.
        rng = np.random.default_rng(settings["seed"])
        validation_rng = np.random.default_rng(settings["validation_seed"])
        search_started = time.perf_counter()
        result: BoxOptimizationResult | ComponentOptimizationResult
        options: BoxSsoOptions | ComponentSsoOptions
        if method == "box":
            options = box_options
            box = optimize_box(evaluator, initial, design_space, options=box_options, rng=rng)
            search_seconds = time.perf_counter() - search_started
            result = box
            validation = estimate_solution_space_purity(
                evaluator,
                box.candidate_box,
                box.candidate_box,
                settings["validation_samples"],
                rng=validation_rng,
            )
        else:
            options = planar_options if method == "planar" else corner_options
            component = optimize_components(
                evaluator, initial, design_space, layout, options=options, rng=rng
            )
            search_seconds = time.perf_counter() - search_started
            result = component
            regions = cast(tuple[CandidateRegion, ...], component.candidate_regions)
            validation = estimate_solution_space_purity(
                evaluator,
                regions,
                _combined_sampling_box(regions, layout),
                settings["validation_samples"],
                component_layout=layout,
                rng=validation_rng,
            )
        searches.append(
            BarPropertySearch(
                method=method,
                result=result,
                options=options,
                normalized_measure=_normalized_measure(result, design_space),
                search_seconds=search_seconds,
                validation=validation,
            )
        )
    return BarPropertyCase(
        variables_per_element=variable_count,
        sample_count=sample_count,
        seed=settings["seed"],
        fixed_radius=fixed_radius,
        initial_design=initial,
        initial_performance=initial_performance,
        design_space=design_space,
        component_layout=layout,
        performance_lower=performance_lower,
        performance_upper=performance_upper,
        methods=tuple(searches),
    )


def _normalized_measure(
    result: BoxOptimizationResult | ComponentOptimizationResult, design_space: Box
) -> float | None:
    """Return the final measure of a search divided by the volume of the design space.

    Parameters
    ----------
    result : BoxOptimizationResult or ComponentOptimizationResult
        Search result.
    design_space : Box
        Design space of the search, with positive interval widths.

    Returns
    -------
    float or None
        The ratio in ``[0, 1]``, or ``None`` when the search completed no iteration, reported
        no final measure, or reported a measure that is not finite.

    Notes
    -----
    The ratio is ``exp(log(measure) - sum(log(widths)))``. The logarithms keep it finite when
    the volume of the design space exceeds the double range, as with two variables per element
    of the largest trusses. A measure of zero gives zero.
    """
    measure = result.final_measure
    if len(result.iterations) == 0 or measure is None or not math.isfinite(measure):
        return None
    if measure <= 0.0:
        return 0.0
    log_volume = float(np.sum(np.log(design_space.upper - design_space.lower)))
    return math.exp(math.log(measure) - log_volume)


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


def _print_case(case: BarPropertyCase) -> None:
    """Print the case line and one summary line per method of one case.

    Parameters
    ----------
    case : BarPropertyCase
        Case record of :func:`run`.

    Returns
    -------
    None
        No return value. The case line holds the normalized measure of each method (three
        significant digits, or ``unavailable``). Each method line holds the method, its
        normalized measure, its termination reason, and, with validation, the valid draws, the
        empirical purity, and its 95 percent Wilson interval. A region that could not be
        sampled prints its validation as unavailable.
    """

    def measure_text(value: float | None, digits: int) -> str:
        """Return a measure with ``digits`` significant digits, or ``unavailable``.

        Parameters
        ----------
        value : float or None
            Normalized measure.
        digits : int
            Positive number of significant digits.

        Returns
        -------
        str
            The formatted text.
        """
        return "unavailable" if value is None else f"{value:.{digits}g}"

    measures = {search.method: search.normalized_measure for search in case.methods}
    print(
        f"{case.variables_per_element} variables per element, {case.sample_count} samples: "
        f"normalized measure box {measure_text(measures['box'], 3)}, "
        f"planar trimming {measure_text(measures['planar'], 3)}, "
        f"corner removal {measure_text(measures['corner'], 3)}.",
        flush=True,
    )
    for search in case.methods:
        measure = measure_text(search.normalized_measure, 4)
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
                    f"draws valid, purity {validation.empirical_purity:.4f}, "
                    f"95% interval [{lower:.4f}, {upper:.4f}]"
                )
        print(f"{line}.", flush=True)


def _plot_material_figures(
    moduli: FloatArray, densities: FloatArray, strengths: FloatArray
) -> list[tuple[Figure, str]]:
    """Plot the density and the yield strength of the material table against the modulus.

    Parameters
    ----------
    moduli : FloatArray
        Sorted Young's moduli of the table, in pascals.
    densities, strengths : FloatArray
        Density (kg/m^3) and yield strength (Pa) of each modulus.

    Returns
    -------
    list of tuple
        ``(figure, stem)`` pairs of the pyplot figures ``MaterialDensity`` and
        ``MaterialYieldStrength``.

    Notes
    -----
    The lines join the table entries. The model interpolates linearly between them, so each
    line is exactly the relation that the model uses inside the table.
    """
    figures: list[tuple[Figure, str]] = []
    try:
        with plt.rc_context(figure_style()):
            for values, label, stem in (
                (densities, "Density [kg/m$^3$]", "MaterialDensity"),
                (strengths, "Yield strength [Pa]", "MaterialYieldStrength"),
            ):
                figure = plt.figure()
                figures.append((figure, stem))
                axes = figure.subplots()
                axes.plot(moduli, values, "-o", color=item_color(0))
                axes.set_xlabel("Young's modulus [Pa]")
                axes.set_ylabel(label)
                axes.grid(True)
    except BaseException:
        for figure, _ in figures:
            plt.close(figure)
        raise
    return figures


def _plot_truss_figure(study: BarPropertyTrussStudy) -> Figure:
    """Plot the truss with its bar numbers, the support wall, and the load.

    Parameters
    ----------
    study : BarPropertyTrussStudy
        Catalogue record of the truss.

    Returns
    -------
    matplotlib.figure.Figure
        Pyplot figure with two-dimensional axes for a planar truss and three-dimensional axes
        for a spatial truss. The axes are hidden.
    """
    with plt.rc_context(figure_style()):
        figure = plt.figure()
        try:
            spatial = study.definition.node_positions.shape[1] == 3
            axes = figure.add_subplot(projection="3d") if spatial else figure.subplots()
            plot_truss_structure(
                axes,
                study.definition,
                initial_options={"show_bar_numbers": True},
                show_wall=True,
                show_loads=True,
            )
        except BaseException:
            plt.close(figure)
            raise
    return figure


def _plot_case_figures(case: BarPropertyCase, folder: Path) -> None:
    """Save the regions of each bar, the metric figures of each method, and their comparison.

    The function draws one figure per bar with the box, the planar-trimming region, and the
    corner-removal region of that bar in the bar's own variables. It then draws the metric
    figures of each method and the comparison figures of the three methods. It saves every
    figure in ``folder`` (the metric figures in ``ResultsBox``, ``ResultsPlanarTrimming``,
    ``ResultsCornerRemoval``, and ``ResultsComparison``) and releases it at once.

    Parameters
    ----------
    case : BarPropertyCase
        Case record of :func:`run`.
    folder : pathlib.Path
        Existing folder of the figure files.

    Returns
    -------
    None
        No return value. No figure stays open.

    Notes
    -----
    A component solution space is a Cartesian product of the bar regions, so each region is
    drawn in its own variables without a slice through the other bars. The region drawings
    classify a grid (step 0.01 of each interval in two dimensions, 0.05 in three), so they are
    sampled displays and certify nothing. In three dimensions, the surface of a region is a
    mesh of many small triangles (a marching-tetrahedra surface). The surfaces therefore have
    no edge lines, so they stay translucent. A run without iterations has no history, so the
    metric and comparison figures are skipped when any method ran no iteration.
    """

    searches = {search.method: search for search in case.methods}
    box = cast(BoxOptimizationResult, searches["box"].result).candidate_box
    planar = cast(
        tuple[CandidateRegion, ...],
        cast(ComponentOptimizationResult, searches["planar"].result).candidate_regions,
    )
    corner = cast(
        tuple[CandidateRegion, ...],
        cast(ComponentOptimizationResult, searches["corner"].result).candidate_regions,
    )
    layout = case.component_layout
    bar_count = len(layout.indices)
    digits = len(str(bar_count))
    three_d = case.variables_per_element == 3
    labels = _ELEMENT_LABELS[case.variables_per_element]

    with plt.rc_context(figure_style()):
        # One unmanaged figure per bar; the component plotters draw each bar on its own axes.
        figures = [Figure() for _ in range(bar_count)]
        axes_list: list[Axes] = [
            cast(Axes, figure.add_subplot(projection="3d")) if three_d else figure.subplots()
            for figure in figures
        ]
        if three_d:
            # At most five ticks per axis keep the tick labels of the square views apart.
            for axes in axes_list:
                axes.locator_params(nbins=4)
                # Matplotlib leaves the labels of 3-D axes out of the layout; a smaller box
                # keeps them inside the square figure.
                cast(Axes3D, axes).set_box_aspect(None, zoom=0.85)
        box_artists = plot_component_boxes(axes_list, box, layout, color=NEUTRAL_COLOR)
        if three_d:
            # The surfaces have no edge lines. An edge on every small triangle of the surface
            # would make it look opaque and hide the box behind it.
            planar_artists = plot_component_regions(
                axes_list,
                planar,
                step_size=0.05,
                facecolor=_METHOD_COLORS["planar"],
                edgecolor="none",
                alpha=0.25,
            )
            corner_artists = plot_component_regions(
                axes_list,
                corner,
                step_size=0.05,
                facecolor=_METHOD_COLORS["corner"],
                edgecolor="none",
                alpha=0.4,
            )
        else:
            planar_artists = plot_component_regions(
                axes_list, planar, step_size=0.01, colors=[_METHOD_COLORS["planar"]], alpha=0.25
            )
            corner_artists = plot_component_regions(
                axes_list, corner, step_size=0.01, colors=[_METHOD_COLORS["corner"]], alpha=0.4
            )
        for bar, (figure, axes) in enumerate(zip(figures, axes_list, strict=True)):
            axes.set_xlabel(labels[0])
            axes.set_ylabel(labels[1])
            if three_d:
                cast(Axes3D, axes).set_zlabel(labels[2])
            axes.set_title(f"Element {bar + 1}")
            # A region without drawn geometry gets no legend entry. Each patch has the face
            # opacity of its region.
            handles: list[Artist] = []
            if box_artists[bar]:
                handles.append(
                    Line2D([], [], color=NEUTRAL_COLOR, linewidth=2.0, label=_METHOD_LABELS["box"])
                )
            if _has_geometry(planar_artists[bar]):
                handles.append(
                    Patch(
                        color=_METHOD_COLORS["planar"], alpha=0.25, label=_METHOD_LABELS["planar"]
                    )
                )
            if _has_geometry(corner_artists[bar]):
                handles.append(
                    Patch(color=_METHOD_COLORS["corner"], alpha=0.4, label=_METHOD_LABELS["corner"])
                )
            axes.legend(handles=handles, loc="upper right")
            save_print_figure(
                figure,
                folder / f"ElementSolutionSpace{bar + 1:0{digits}d}",
                units="inches" if three_d else "centimeters",
                size=figure_size("square") if three_d else _FIGURE_SIZE_CM,
                print_format=("png",),
            )
            figure.clear()

    # Plot the metric figures of each method, then compare the three methods.
    if any(len(search.result.iterations) == 0 for search in case.methods):
        return
    save_options = {"formats": ("png",)}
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
    comparison = plot_sso_comparison_box_component_metrics(
        [cast(BoxOptimizationResult, searches["box"].result)],
        [
            cast(ComponentOptimizationResult, searches["planar"].result),
            cast(ComponentOptimizationResult, searches["corner"].result),
        ],
        save_folder=folder / "ResultsComparison",
        save_options=save_options,
        box_labels=[_METHOD_LABELS["box"]],
        component_labels=[_METHOD_LABELS["planar"], _METHOD_LABELS["corner"]],
        box_colors=[_METHOD_COLORS["box"]],
        component_colors=[_METHOD_COLORS["planar"], _METHOD_COLORS["corner"]],
        box_markers=[_METHOD_MARKERS["box"]],
        component_markers=[_METHOD_MARKERS["planar"], _METHOD_MARKERS["corner"]],
    )
    for figure in comparison:
        figure.clear()


def _has_geometry(artists: object) -> bool:
    """Return whether a region drawing holds any drawn geometry.

    Parameters
    ----------
    artists : object
        Return value of :func:`designoptpy.sso.plotting.plot_region` for one region.

    Returns
    -------
    bool
        False for an empty tuple (no grid node inside a two-dimensional slice) or a
        three-dimensional triangle collection without triangles; True otherwise.
    """
    if isinstance(artists, tuple):
        return len(artists) > 0
    if isinstance(artists, Poly3DCollection):
        # A 3-D collection projects its paths only when it is drawn, but it keeps one face
        # color per triangle from the start.
        return len(artists.get_facecolor()) > 0
    return True


def _write_summary_table(path: Path, cases: Sequence[BarPropertyCase]) -> None:
    """Write one comma-separated row for each method of each case.

    Parameters
    ----------
    path : pathlib.Path
        New file in an existing folder.
    cases : sequence of BarPropertyCase
        Case records of :func:`run`.

    Returns
    -------
    None
        No return value. The columns are the variable count per element, the sample count, the
        seed, the method, the normalized measure, the termination reason, the search time in
        seconds, the in-region and valid validation draws, the empirical purity, and the
        Wilson interval bounds. An unavailable value is an empty field. Floats use the shortest
        round-trip text; seconds use three decimals.
    """

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "variables_per_element",
                "samples",
                "seed",
                "method",
                "normalized_measure",
                "status",
                "search_seconds",
                "validation_draws",
                "validation_valid",
                "purity",
                "purity_lower",
                "purity_upper",
            ]
        )
        for case in cases:
            for search in case.methods:
                validation = search.validation
                interval = None if validation is None else validation.purity_interval
                writer.writerow(
                    [
                        case.variables_per_element,
                        case.sample_count,
                        case.seed,
                        search.method,
                        ""
                        if search.normalized_measure is None
                        else repr(search.normalized_measure),
                        search.result.termination_reason.value,
                        f"{search.search_seconds:.3f}",
                        "" if validation is None else validation.in_region_count,
                        "" if validation is None else validation.accepted_count,
                        ""
                        if validation is None or validation.empirical_purity is None
                        else repr(validation.empirical_purity),
                        "" if interval is None else repr(interval[0]),
                        "" if interval is None else repr(interval[1]),
                    ]
                )


def _results_settings(settings: BarPropertySettings) -> dict[str, RunResultsValue]:
    """Return the ``settings`` object of ``Results.json``: the study settings after the defaults.

    Parameters
    ----------
    settings : BarPropertySettings
        Checked settings of :func:`run`, with every key present and ``case_figures`` resolved
        against the run folder.

    Returns
    -------
    dict[str, RunResultsValue]
        Every key of :class:`BarPropertySettings` except ``logging_level``, in the key order of
        the class. Sequences are lists, the material table is in modulus order,
        ``requirement_space`` is its text (for example ``"Omega1"``), and
        ``maximum_iterations_per_phase``, ``growth_rate``, ``trimming_passes``, and
        ``validation_seed`` are the values that the study used, from the catalogue or the
        seed where the keyword was ``None``.

    Notes
    -----
    The mapping is built key by key, so a later key of :class:`BarPropertySettings` is a
    deliberate addition. ``logging_level`` is not written, because it sets only the threshold of
    the progress records. A ``list`` is invariant for the type checker, so each built list is
    typed ``list[RunResultsValue]``.
    """
    return {
        "topology": settings["topology"],
        "material_youngs_modulus": list[RunResultsValue](settings["material_youngs_modulus"]),
        "material_density": list[RunResultsValue](settings["material_density"]),
        "material_yield_strength": list[RunResultsValue](settings["material_yield_strength"]),
        "radius_bounds": list[RunResultsValue](settings["radius_bounds"]),
        "thickness_bounds": list[RunResultsValue](settings["thickness_bounds"]),
        "displacement_lower_factor": settings["displacement_lower_factor"],
        "displacement_upper_factor": settings["displacement_upper_factor"],
        "requirement_space": RequirementSpace.parse(settings["requirement_space"]).value,
        "variables_per_element": list[RunResultsValue](settings["variables_per_element"]),
        "sample_counts": list[RunResultsValue](settings["sample_counts"]),
        "maximum_iterations_per_phase": settings["maximum_iterations_per_phase"],
        "growth_rate": settings["growth_rate"],
        "trimming_passes": settings["trimming_passes"],
        "maximum_growth_factor": settings["maximum_growth_factor"],
        "minimum_padding": settings["minimum_padding"],
        "maximum_padding": settings["maximum_padding"],
        "trimming_slack": settings["trimming_slack"],
        "measure_estimation_factor": settings["measure_estimation_factor"],
        "validation_samples": settings["validation_samples"],
        "validation_seed": settings["validation_seed"],
        "seed": settings["seed"],
        "case_figures": settings["case_figures"],
    }


def _results_record(
    topology: BarPropertyTrussStudyName, cases: Sequence[BarPropertyCase]
) -> dict[str, RunResultsValue]:
    """Return the ``results`` object of ``Results.json``: one object per case and method.

    Parameters
    ----------
    topology : str
        Catalogue name of the truss.
    cases : sequence of BarPropertyCase
        Case records of :func:`run`, in run order.

    Returns
    -------
    dict[str, RunResultsValue]
        ``topology`` and ``cases``. Each case object holds ``variables_per_element``,
        ``sample_count``, ``fixed_radius`` (m, ``None`` with three variables per element),
        ``initial_displacement`` (the tip displacement of the initial design, m), and
        ``methods`` in the order box, planar, corner. Each method object holds the values of
        its ``Summary.csv`` row under the column names, without ``variables_per_element``,
        ``samples``, and ``seed``: ``method``, ``normalized_measure``, ``status``,
        ``search_seconds`` (full precision), ``validation_draws``, ``validation_valid``,
        ``purity``, ``purity_lower``, and ``purity_upper``. It adds ``iterations``, and the box
        method adds ``box``, the bounds of the returned box.

    Notes
    -----
    The file holds numbers, text, and Booleans only. Regions, search results, and validation
    designs have no JSON form; the returned :class:`BarPropertyStudy` keeps them. A value that
    ``Summary.csv`` writes as an empty field is ``None``, which the writer writes as the
    unavailable tag.
    """
    case_records: list[RunResultsValue] = []
    for case in cases:
        methods: list[RunResultsValue] = []
        for search in case.methods:
            validation = search.validation
            interval = None if validation is None else validation.purity_interval
            method: dict[str, RunResultsValue] = {
                "method": search.method,
                "normalized_measure": search.normalized_measure,
                "status": search.result.termination_reason.value,
                "search_seconds": search.search_seconds,
                "validation_draws": None if validation is None else validation.in_region_count,
                "validation_valid": None if validation is None else validation.accepted_count,
                "purity": None if validation is None else validation.empirical_purity,
                "purity_lower": None if interval is None else interval[0],
                "purity_upper": None if interval is None else interval[1],
                "iterations": len(search.result.iterations),
            }
            if isinstance(search.result, BoxOptimizationResult):
                box = search.result.candidate_box
                method["box"] = {"lower": box.lower.tolist(), "upper": box.upper.tolist()}
            methods.append(method)
        case_records.append(
            {
                "variables_per_element": case.variables_per_element,
                "sample_count": case.sample_count,
                "fixed_radius": case.fixed_radius,
                "initial_displacement": float(case.initial_performance[0]),
                "methods": methods,
            }
        )
    return {"topology": topology, "cases": case_records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the truss element-property study, record it below RESULTS in the current "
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
    settings: BarPropertySettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The library writes progress records but adds no log handlers. Display every record of
    # the searches, including the DEBUG label counts, while the cases run. Other libraries keep
    # the INFO threshold.
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("designoptpy").setLevel(logging.DEBUG)
    # The console output and the figures go into the run folder. The summary figures open when
    # the study ends.
    run(
        **settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
