# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare box and component solution spaces for the node positions of a truss.

The coordinates of the movable nodes of a truss are the design variables; a movable node is a
node whose position a design chooses. The coordinates of each movable node form one component,
a group of design variables, so each node gets its own region and the position of one node does
not restrict the others. :func:`run` compares a box solution space with planar-trimming and
corner-removal component solution spaces for up to three requirement studies:

- displacement: the tip displacement may not exceed that of the initial truss;
- mass: the mass may not exceed that of the initial truss;
- displacement and mass: both limits together.

A design is good when its responses meet the limits of the study. A rejected geometry (a
zero-length bar, a collapsed node, or a mechanism) has infinite responses, so it is bad. The
structural solve decides physical feasibility: a design is physically feasible when the truss
has an equilibrium. Stresses have no limits.

After each study, the run prints one line per method with the normalized measure, the
termination reason, and, with validation draws, the validation purity. It draws the initial
truss with the box and component regions of each study at the nodes that they move, and a few
trusses sampled inside the regions with their deformations. These truss figures are the summary
figures. The comparison of the methods and, with ``case_figures``, the metric figures of each
method are saved and never shown. Optional reference searches with a genetic algorithm find a
good design of each study before the regions are computed.

The default study (the 36-coordinate spatial truss, 300 iterations of 100 samples, box and
planar trimming) is a very long run. A fast first run with the small settings of
:data:`FAST_FIRST_RUN` uses the 4-coordinate planar truss with 10 iterations per phase::

    from examples.application_examples.truss_movable_node_solution_spaces import (
        FAST_FIRST_RUN,
        run,
    )

    study = run(**FAST_FIRST_RUN)
    study.studies[0].searches

By default, :func:`run` records the study in a new
``RESULTS/truss_movable_node_solution_spaces/<timestamp>`` folder below the current folder: the
console output, ``Summary.csv``, ``Results.json`` with the settings and the values of every
reference search, study, and method, the truss figures (with a rotating GIF of each spatial
figure), the comparison figures, and the metric figures of each method, all figures in PNG.
After the run folder closes, the function shows the truss figures and waits until the user
closes their windows. ``results_folder=None`` writes no file, ``show_figures=False`` opens no
window, and ``keep_figures=True`` keeps the figures open after the call. Direct execution runs
the default study. ``python truss_movable_node_solution_spaces.py --fast-first-run`` runs the
small study, and ``--no-save`` and ``--no-show`` turn off the run folder and the windows.
Importing the module runs no search.

Supported numeric domain: the catalogue entries of
:func:`designoptpy.truss.movable_node_truss_study`, in millimetres, newtons, megapascals, and
kilograms.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from designoptpy.core import coerce_mapping_result
from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.plotting.style import NEUTRAL_COLOR, TOL_BRIGHT
from designoptpy.point import (
    GeneticAlgorithmOptions,
    MappedOptimizationResult,
    optimize_performance_score,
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
    LeannessPolicy,
    MappingEvaluator,
    PlanarRegion,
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
from designoptpy.sso.plotting import plot_box_metrics, plot_component_metrics
from designoptpy.sso.regions import SamplingLimitError
from designoptpy.truss import (
    MOVABLE_NODE_TRUSS_STUDY_NAMES,
    MovableNodeTrussStudy,
    MovableNodeTrussStudyName,
    movable_node_truss_study,
)

if TYPE_CHECKING or __package__:
    from .truss_movable_node_figures import (
        STUDY_KINDS,
        STUDY_LABELS,
        MovableNodeStudyKind,
        draw_movable_node_figure,
        movable_node_displacements,
        movable_node_layout,
        movable_node_mapping,
        movable_node_requirement_limits,
        save_movable_node_figure,
    )
else:
    from truss_movable_node_figures import (
        STUDY_KINDS,
        STUDY_LABELS,
        MovableNodeStudyKind,
        draw_movable_node_figure,
        movable_node_displacements,
        movable_node_layout,
        movable_node_mapping,
        movable_node_requirement_limits,
        save_movable_node_figure,
    )

type FloatArray = NDArray[np.float64]
type MovableNodeComponentMethod = Literal["planar", "corner"]
type SearchMethod = Literal["box", "planar", "corner"]
type TrimmingPassName = Literal["single", "reduced", "full"]

#: Component methods of the study, in run order.
COMPONENT_METHODS: Final[tuple[MovableNodeComponentMethod, ...]] = ("planar", "corner")

# Each method has one label, color, and marker in every figure. The box is the reference against
# which the component regions are compared, so it takes the neutral color.
_METHOD_LABELS: Final[dict[SearchMethod, str]] = {
    "box": "Box",
    "planar": "Planar trimming",
    "corner": "Corner removal",
}
_METHOD_COLORS: Final[dict[SearchMethod, str]] = {
    "box": NEUTRAL_COLOR,
    "planar": TOL_BRIGHT["purple"],
    "corner": TOL_BRIGHT["cyan"],
}
_METHOD_MARKERS: Final[dict[SearchMethod, str]] = {"box": "x", "planar": "o", "corner": "d"}
_METHOD_FOLDERS: Final[dict[SearchMethod, str]] = {
    "box": "PerformanceBox",
    "planar": "PerformancePlanarTrimming",
    "corner": "PerformanceCornerRemoval",
}
# The validation generator starts from (seed + offset) % 2**32 by default, so the validation
# draws stay apart from the search draws, which start from the seed itself.
_VALIDATION_SEED_OFFSET: Final[int] = 104_729


class MovableNodeStudySettings(TypedDict, total=False):
    """Name the study keywords of :func:`run`.

    Each key is a keyword of :func:`run`, with the same meaning. A typed dictionary declares the
    value type of each key, so ``**settings`` passes type-checked keywords. The study record
    :class:`MovableNodeSolutionSpaceStudy` stores every key after the defaults are applied:
    ``studies`` and ``component_methods`` in run order, the catalogue values of
    ``number_samples``, ``trimming_passes``, and ``random_truss_count`` where the keyword was
    ``None``, the resolved ``validation_seed``, and the resolved ``case_figures``. The iteration
    count and the growth rate are resolved per study, so each study run records them. The
    output keywords ``results_folder``, ``show_figures``, and ``keep_figures`` are not keys.
    """

    topology: MovableNodeTrussStudyName
    studies: Sequence[MovableNodeStudyKind]
    component_methods: Sequence[MovableNodeComponentMethod]
    start_components_from_box: bool
    number_samples: int | None
    maximum_iterations_per_phase: int | None
    growth_rate: float | None
    trimming_passes: TrimmingPassName | None
    maximum_function_evaluations: int | None
    minimum_padding: int
    maximum_padding: int
    validation_samples: int
    validation_seed: int | None
    reference_searches: bool
    reference_population_size: int | None
    reference_max_iterations: int | None
    random_truss_count: int | None
    seed: int
    case_figures: bool
    rotating_views: bool
    rotation_video: bool
    logging_level: int | str | None


#: Small settings of a fast first run: the 4-coordinate planar truss with 10 iterations per
#: phase. The other settings keep their defaults. The smaller budget gives smaller regions.
FAST_FIRST_RUN: Final[MovableNodeStudySettings] = {
    "topology": "4-coordinate-planar",
    "maximum_iterations_per_phase": 10,
}


@dataclass(frozen=True, slots=True, eq=False)
class MovableNodeSearch(ImmutableArrayRecord):
    """Store one method of one study of the movable-node solution-space study.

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
    elapsed_seconds : float
        Nonnegative wall-clock time of the search and its validation, in seconds.
    validation : SolutionSpacePurityEstimate or None
        Independent validation evidence of the returned region, or ``None`` with
        ``validation_samples=0``. The purity and its interval are ``None`` when a component
        region could not be filled with draws.
    """

    method: SearchMethod
    result: BoxOptimizationResult | ComponentOptimizationResult
    options: BoxSsoOptions | ComponentSsoOptions = field(metadata={"immutable": "opaque"})
    normalized_measure: float | None
    elapsed_seconds: float
    validation: SolutionSpacePurityEstimate | None


@dataclass(frozen=True, slots=True, eq=False)
class MovableNodeStudyRun(ImmutableArrayRecord):
    """Store one requirement study: its limits, its searches, and its sampled trusses.

    Attributes
    ----------
    kind : {"displacement", "mass", "displacement-and-mass"}
        Requirement study.
    design_space : Box
        Design space of the study: the mass design space for ``"mass"``, else the displacement
        design space of the catalogue entry.
    performance_lower, performance_upper : FloatArray
        Performance limits of :func:`truss_movable_node_figures.movable_node_requirement_limits`.
    maximum_iterations_per_phase : int
        Fixed number of iterations of each phase.
    growth_rate : float
        Initial growth rate of every search of the study.
    searches : tuple of MovableNodeSearch
        The box search first, then the component methods in the order planar, corner.
    sampled_designs : FloatArray
        Designs drawn inside a region for the figures, shape ``(count, n_coordinates)``; shape
        ``(0, n_coordinates)`` when none was drawn, for example without figures.
    sampled_method : {"box", "planar", "corner"} or None
        Region of the sampled designs: the planar regions, else the corner regions, else the
        box; ``None`` when none was drawn.
    """

    kind: MovableNodeStudyKind
    design_space: Box
    performance_lower: FloatArray
    performance_upper: FloatArray
    maximum_iterations_per_phase: int
    growth_rate: float
    searches: tuple[MovableNodeSearch, ...]
    sampled_designs: FloatArray
    sampled_method: SearchMethod | None


@dataclass(frozen=True, slots=True, eq=False)
class MovableNodeReferenceSearch(ImmutableArrayRecord):
    """Store one reference search of the genetic algorithm.

    Attributes
    ----------
    kind : {"displacement", "mass", "displacement-and-mass"}
        Study whose objective the search minimizes: the displacement, the mass, or the combined
        margin score.
    result : MappedOptimizationResult
        Design, objective, and solver evidence of the search.
    options : GeneticAlgorithmOptions
        Explicit options of the genetic algorithm.
    """

    kind: MovableNodeStudyKind
    result: MappedOptimizationResult
    options: GeneticAlgorithmOptions = field(metadata={"immutable": "opaque"})


@dataclass(frozen=True, slots=True, eq=False)
class MovableNodeSolutionSpaceStudy(ImmutableArrayRecord):
    """Store the complete movable-node solution-space study.

    Attributes
    ----------
    settings : MovableNodeStudySettings
        Every study keyword of :func:`run` after the defaults (see
        :class:`MovableNodeStudySettings`).
    run_folder : pathlib.Path or None
        Folder of the written files, or ``None`` when ``results_folder`` was ``None``.
    elapsed_seconds : float
        Wall-clock time of the whole study, in seconds. It ends before the figure windows open.
    study : MovableNodeTrussStudy
        Catalogue entry: the truss, its materials, units, start, design spaces, and settings.
    component_layout : ComponentLayout
        One component per movable node: the design columns of each node.
    performance_names : tuple of str
        Names of the response columns: displacement, mass, and the stress of each bar.
    initial_performance : FloatArray
        Responses of the initial truss.
    references : tuple of MovableNodeReferenceSearch
        One reference search per enabled study, in study order; empty without reference
        searches.
    studies : tuple of MovableNodeStudyRun
        Enabled studies in the order displacement, mass, displacement and mass.
    figures : tuple of matplotlib.figure.Figure
        Figures kept open after the study; empty when ``keep_figures`` is False. The truss
        figures are pyplot figures; the comparison figures are unmanaged figures, which
        ``matplotlib.pyplot.show()`` does not display.
    """

    settings: MovableNodeStudySettings = field(metadata={"immutable": "opaque"})
    run_folder: Path | None
    elapsed_seconds: float
    study: MovableNodeTrussStudy
    component_layout: ComponentLayout = field(metadata={"immutable": "opaque"})
    performance_names: tuple[str, ...]
    initial_performance: FloatArray
    references: tuple[MovableNodeReferenceSearch, ...]
    studies: tuple[MovableNodeStudyRun, ...]
    figures: tuple[Figure, ...] = field(metadata={"immutable": "opaque"})


def run(
    *,
    topology: MovableNodeTrussStudyName = "36-coordinate-spatial",
    studies: Sequence[MovableNodeStudyKind] = ("displacement",),
    component_methods: Sequence[MovableNodeComponentMethod] = ("planar",),
    start_components_from_box: bool = False,
    number_samples: int | None = None,
    maximum_iterations_per_phase: int | None = None,
    growth_rate: float | None = None,
    trimming_passes: TrimmingPassName | None = None,
    maximum_function_evaluations: int | None = None,
    minimum_padding: int = 1000,
    maximum_padding: int = 10_000,
    validation_samples: int = 0,
    validation_seed: int | None = None,
    reference_searches: bool = False,
    reference_population_size: int | None = None,
    reference_max_iterations: int | None = None,
    random_truss_count: int | None = 3,
    seed: int = 4,
    case_figures: bool = True,
    rotating_views: bool = True,
    rotation_video: bool = False,
    logging_level: int | str | None = "info",
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MovableNodeSolutionSpaceStudy:
    """Compare box, planar-trimming, and corner-removal solution spaces of movable truss nodes.

    The function evaluates the initial truss and prints the study line and the initial
    responses. With ``reference_searches``, it first runs one genetic-algorithm search per
    enabled study. Then, for each enabled study in the order displacement, mass, displacement
    and mass, it sets the limits from the initial responses, runs the box search and the
    selected component methods from the same random numbers, validates each region, and prints
    one line per method. It draws the truss figures of each study (summary figures, shown) and
    saves the comparison and metric figures (never shown). With a run folder, it saves every
    figure and ``Summary.csv``. After the run folder closes, it shows the truss figures
    (``show_figures``) and then keeps them open (``keep_figures``) or closes them. When no
    file, no window, and no returned record uses a figure, the function draws none and draws
    no sampled truss.

    Parameters
    ----------
    topology : str, default="36-coordinate-spatial"
        Catalogue entry of :func:`designoptpy.truss.movable_node_truss_study`, one of
        ``MOVABLE_NODE_TRUSS_STUDY_NAMES``.
    studies : sequence of str, default=("displacement",)
        Nonempty selection of unique requirement studies: ``"displacement"``, ``"mass"``, and
        ``"displacement-and-mass"``. They run in the order displacement, mass, displacement and
        mass, whatever the input order.
    component_methods : sequence of {"planar", "corner"}, default=("planar",)
        Unique component methods, run in the order planar, corner after the box. An empty
        selection runs the box only.
    start_components_from_box : bool, default=False
        Start each component search from the box of the study instead of the initial design.
    number_samples : int or None, default=None
        Positive samples per iteration of every search. ``None`` takes the catalogue value
        (100).
    maximum_iterations_per_phase : int or None, default=None
        Nonnegative fixed iterations of each phase in every study. ``None`` takes the catalogue
        value of each study.
    growth_rate : float or None, default=None
        Finite nonnegative initial growth rate of every search. ``None`` takes the catalogue
        value: the displacement rate for the displacement and combined studies, the mass rate
        for the mass study.
    trimming_passes : {"single", "reduced", "full"} or None, default=None
        Trimming-pass policy of every search. ``None`` takes the catalogue value
        (``"reduced"``).
    maximum_function_evaluations : int or None, default=None
        Nonnegative largest number of model rows of each search; ``None`` sets no limit.
    minimum_padding : int, default=1000
        Nonnegative fewest padding rows of each component iteration.
    maximum_padding : int, default=10000
        Most padding rows of each component iteration, at least ``minimum_padding``.
    validation_samples : int, default=0
        Nonnegative number of independent designs drawn inside each final region to check it.
        ``0`` skips the check, and every ``validation`` is ``None``.
    validation_seed : int or None, default=None
        Seed of the validation generators, in ``[0, 2**32)``. ``None`` uses
        ``(seed + 104729) % 2**32``.
    reference_searches : bool, default=False
        Before the studies, minimize the displacement, the mass, or the combined score of each
        enabled study with the genetic algorithm, for comparison. The references do not change
        the limits.
    reference_population_size : int or None, default=None
        Positive population size of the genetic algorithm; ``None`` keeps the solver default.
    reference_max_iterations : int or None, default=None
        Positive number of generations of the genetic algorithm; ``None`` keeps the solver
        default.
    random_truss_count : int or None, default=3
        Nonnegative number of trusses drawn inside a region of each study for the figures.
        ``None`` takes the catalogue value; ``0`` draws none.
    seed : int, default=4
        Seed of every search, of the sampled trusses, and of the genetic algorithm, in
        ``[0, 2**32)``.
    case_figures : bool, default=True
        Save the metric figures of each method in ``Performance<Method><Label>`` folders of the
        run folder. They are closed as soon as they are saved. Without a run folder, they are
        not plotted.
    rotating_views : bool, default=True
        With a run folder and a spatial truss, also save one camera turn of each truss figure
        as a GIF animation.
    rotation_video : bool, default=False
        With a rotating view, also save it as a video; this needs the external program FFmpeg.
    logging_level : int, str, or None, default="info"
        Lowest severity of the progress records that each search writes (see
        :class:`designoptpy.sso.BoxSsoOptions`). ``None`` or ``"off"`` writes none.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped ``truss_movable_node_solution_spaces`` run folder. A
        relative path is relative to the current folder. The run folder records the console
        output, the figures, ``Summary.csv`` with one row per study and method, and last
        ``Results.json`` with the settings and the values of every reference search, study, and
        method (no regions, designs drawn for the figures, or figures). ``None`` writes no file.
    show_figures : bool, default=True
        Show the truss figures after the run folder closes. Without ``keep_figures``, the call
        waits until the user closes the windows and then closes the figures.
    keep_figures : bool, default=False
        Keep the truss figures and the comparison figures open after the call and return them
        in :attr:`MovableNodeSolutionSpaceStudy.figures`.

    Returns
    -------
    MovableNodeSolutionSpaceStudy
        The settings, the run folder, the run time, the catalogue entry, the layout, the initial
        responses, the reference searches, every study, and the kept figures.

    Raises
    ------
    ValueError
        If a setting is outside its domain. The check runs before the run folder opens, so an
        invalid call writes no file.
    TypeError
        If a Boolean keyword is not a Boolean.

    Notes
    -----
    Model and requirements. :func:`truss_movable_node_figures.movable_node_mapping` returns the
    displacement in the load direction (mm), the mass (kg), and the stress of each bar (MPa).
    The limits of each study are the responses of the initial truss
    (:func:`truss_movable_node_figures.movable_node_requirement_limits`): lower limits 0, upper
    limit ``d0`` for displacement, ``m0`` for mass, or both. The requirement-space rule is the
    library default ``Omega2``: performance decides acceptance, physical feasibility decides
    usefulness.

    Methods. A component solution space is a Cartesian product of one region per movable node:
    each node may take any position in its own region, whatever the other nodes take. Planar
    trimming cuts each node region with planes; corner removal removes axis-aligned corners.
    Each method starts a new generator from ``seed``, so all methods of one study start from the
    same random numbers. This technique is called common random numbers.

    Selected policies, not optimized values: fixed iteration counts in both phases, adaptive
    growth (library target accepted fraction 0.7), no leanness, trimming in the order "score
    ascending, then descending", the catalogue trimming passes, and for the component methods
    the padding limits, the advanced shape construction in both phases, and the default region
    options.

    Validation. With ``validation_samples > 0``, each final region is checked with independent
    draws: the box from draws in the box, the component regions from draws inside each node
    region (rejection sampling in the sampling box of each region). The draws are uniform in
    the region, so the empirical purity estimates the fraction of the region volume that holds
    valid designs; its 95 percent Wilson score interval describes the uncertainty of a finite
    sample.

    Limits. Finite sampling estimates the regions and certifies nothing. The genetic algorithm
    limits bound its population and generations, not its time. The support wall is drawn at
    ``x = 0`` for every topology; it is an illustration. Minimum-mass designs approach
    ill-conditioned geometries; the truss model then warns ("truss conditioning"), and the
    warning is not filtered. The default study is a very long run: 300 iterations per phase of 100
    samples with 1,000 to 10,000 padding rows on 36 coordinates.
    """

    started = time.perf_counter()
    settings = _checked_settings(
        topology=topology,
        studies=studies,
        component_methods=component_methods,
        start_components_from_box=start_components_from_box,
        number_samples=number_samples,
        maximum_iterations_per_phase=maximum_iterations_per_phase,
        growth_rate=growth_rate,
        trimming_passes=trimming_passes,
        maximum_function_evaluations=maximum_function_evaluations,
        minimum_padding=minimum_padding,
        maximum_padding=maximum_padding,
        validation_samples=validation_samples,
        validation_seed=validation_seed,
        reference_searches=reference_searches,
        reference_population_size=reference_population_size,
        reference_max_iterations=reference_max_iterations,
        random_truss_count=random_truss_count,
        seed=seed,
        case_figures=case_figures,
        rotating_views=rotating_views,
        rotation_video=rotation_video,
        logging_level=logging_level,
        show_figures=show_figures,
        keep_figures=keep_figures,
    )
    study = movable_node_truss_study(topology)
    layout = movable_node_layout(study)
    mapping = movable_node_mapping(study)
    # Truss figures are shown; comparison figures are unmanaged and are only saved or kept.
    truss_figures: list[tuple[Figure, str]] = []
    kept_comparisons: list[Figure] = []
    try:
        with (
            plt.ioff(),
            (
                nullcontext()
                if results_folder is None
                else RunArchive(
                    folder_name="truss_movable_node_solution_spaces",
                    results_folder=Path(results_folder),
                )
            ) as archive,
        ):
            run_folder = None if archive is None else archive.path
            if run_folder is not None:
                print(f"Run folder: {run_folder}", flush=True)
            # The metric figures of each method are saved and closed at once, so they need a
            # run folder.
            settings["case_figures"] = settings["case_figures"] and run_folder is not None
            figures_used = run_folder is not None or show_figures or keep_figures

            # Step 1: the responses of the initial truss.
            initial = study.initial_design
            response = coerce_mapping_result(mapping.response(initial[None, :]), 1)
            initial_performance = cast(FloatArray, response.performance)[0]
            names = tuple(str(name) for name in cast(tuple[str, ...], response.metadata))
            methods = ", ".join(("box", *settings["component_methods"]))
            print(
                f"Movable-node study {topology}: {len(layout.indices)} movable nodes, "
                f"{len(layout.indices[0])} coordinates each, studies "
                f"{', '.join(settings['studies'])}, methods {methods}.",
                flush=True,
            )
            print(
                f"Initial truss: displacement {initial_performance[0]:.6g} {study.units.length}, "
                f"mass {initial_performance[1]:.6g} {study.units.mass}.",
                flush=True,
            )

            # Step 2: the reference searches of the genetic algorithm, one per enabled study.
            references: tuple[MovableNodeReferenceSearch, ...] = ()
            if settings["reference_searches"]:
                references = _reference_searches(settings, study, initial_performance)

            # Step 3: the studies, each with the box and the component methods. The metric and
            # comparison figures of a study are saved at once; they are never shown, because
            # Matplotlib cannot show an unmanaged figure. They are drawn only when a file or the
            # returned record holds them.
            runs: list[MovableNodeStudyRun] = []
            for kind in settings["studies"]:
                study_run = _run_study(settings, study, layout, initial_performance, kind)
                print(f"{STUDY_LABELS[kind]} study: solution spaces computed.", flush=True)
                _print_searches(study_run)
                if run_folder is not None or keep_figures:
                    comparison = _plot_metric_figures(settings, study_run, run_folder)
                    if keep_figures:
                        kept_comparisons.extend(comparison)
                    else:
                        for figure in comparison:
                            figure.clear()
                runs.append(study_run)

            # Step 4: the truss figures, which stay open until the show step: the initial
            # truss, the reference designs, and the regions and sampled trusses of each study.
            # They are drawn after the metric figures, so the open pyplot figures stay few
            # while the metric figures are drawn.
            if figures_used:
                truss_figures.append(
                    (draw_movable_node_figure(study, initial_design=initial), "InitialTruss")
                )
                initial_motion = movable_node_displacements(study, initial, "The initial truss")
                if references:
                    _draw_reference_figures(study, references, initial_motion, truss_figures)
                runs = [
                    _draw_study_figures(
                        settings, study, layout, study_run, initial_motion, truss_figures
                    )
                    for study_run in runs
                ]
            if run_folder is not None:
                for figure, stem in truss_figures:
                    save_movable_node_figure(
                        figure,
                        run_folder / stem,
                        study,
                        rotating_views=rotating_views,
                        rotation_video=rotation_video,
                    )

            # Step 5: collect and save the results.
            elapsed = time.perf_counter() - started
            print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
            if run_folder is not None:
                _write_summary_table(run_folder / "Summary.csv", runs)
                write_run_results(
                    run_folder,
                    run_name="truss_movable_node_solution_spaces",
                    elapsed_seconds=elapsed,
                    settings=_results_settings(settings),
                    results=_results_record(names, initial_performance, layout, references, runs),
                )
    except BaseException:
        # A failed call returns no figure, so the figures that it created do not stay open.
        for figure, _ in truss_figures:
            plt.close(figure)
        raise

    # Show the truss figures after the run folder closes. While it is open, the run folder
    # captures the console output of the whole process.
    shown = [figure for figure, _ in truss_figures]
    if show_figures and shown:
        plt.show(block=not keep_figures)
    if not keep_figures:
        for figure in shown:
            plt.close(figure)
    return MovableNodeSolutionSpaceStudy(
        settings=settings,
        run_folder=run_folder,
        elapsed_seconds=elapsed,
        study=study,
        component_layout=layout,
        performance_names=names,
        initial_performance=initial_performance,
        references=references,
        studies=tuple(runs),
        figures=(*shown, *kept_comparisons) if keep_figures else (),
    )


def _checked_settings(
    *,
    topology: MovableNodeTrussStudyName,
    studies: Sequence[MovableNodeStudyKind],
    component_methods: Sequence[MovableNodeComponentMethod],
    start_components_from_box: bool,
    number_samples: int | None,
    maximum_iterations_per_phase: int | None,
    growth_rate: float | None,
    trimming_passes: TrimmingPassName | None,
    maximum_function_evaluations: int | None,
    minimum_padding: int,
    maximum_padding: int,
    validation_samples: int,
    validation_seed: int | None,
    reference_searches: bool,
    reference_population_size: int | None,
    reference_max_iterations: int | None,
    random_truss_count: int | None,
    seed: int,
    case_figures: bool,
    rotating_views: bool,
    rotation_video: bool,
    logging_level: int | str | None,
    show_figures: bool,
    keep_figures: bool,
) -> MovableNodeStudySettings:
    """Check every keyword of :func:`run` except ``results_folder`` and resolve the defaults.

    Parameters
    ----------
    topology, studies, component_methods, start_components_from_box, number_samples,
    maximum_iterations_per_phase, growth_rate, trimming_passes, maximum_function_evaluations,
    minimum_padding, maximum_padding, validation_samples, validation_seed, reference_searches,
    reference_population_size, reference_max_iterations, random_truss_count, seed,
    case_figures, rotating_views, rotation_video, logging_level, show_figures, keep_figures
        Keywords of :func:`run`, with the domains that its documentation states.

    Returns
    -------
    MovableNodeStudySettings
        Every study keyword, with the studies and the component methods in run order, the
        catalogue values of ``number_samples``, ``trimming_passes``, and
        ``random_truss_count`` where the keyword is ``None``, and the resolved
        ``validation_seed``. ``case_figures`` is not yet combined with the presence of a run
        folder.

    Raises
    ------
    ValueError
        If a value is outside its domain.
    TypeError
        If a Boolean keyword is not a Boolean.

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

    def optional_count(name: str, value: object, minimum: int) -> int | None:
        """Return ``None`` or an integer of at least ``minimum``.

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
        int or None
            ``None``, or the value as a Python integer.
        """
        return None if value is None else count(name, value, minimum)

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

    if topology not in MOVABLE_NODE_TRUSS_STUDY_NAMES:
        raise ValueError(
            f"topology must be one of {', '.join(MOVABLE_NODE_TRUSS_STUDY_NAMES)}, not {topology!r}"
        )
    study = movable_node_truss_study(topology)
    selected_studies = tuple(studies)
    if (
        not selected_studies
        or any(kind not in STUDY_KINDS for kind in selected_studies)
        or len(set(selected_studies)) != len(selected_studies)
    ):
        raise ValueError(f"studies must be a nonempty selection of unique {', '.join(STUDY_KINDS)}")
    selected_methods = tuple(component_methods)
    if any(method not in COMPONENT_METHODS for method in selected_methods) or len(
        set(selected_methods)
    ) != len(selected_methods):
        raise ValueError("component_methods must be a selection of unique 'planar' and 'corner'")
    if growth_rate is not None and (
        isinstance(growth_rate, bool)
        or not isinstance(growth_rate, (int, float, np.integer, np.floating))
        or not math.isfinite(growth_rate)
        or growth_rate < 0.0
    ):
        raise ValueError("growth_rate must be None or finite and nonnegative")
    passes = study.trimming_passes if trimming_passes is None else trimming_passes
    if passes not in ("single", "reduced", "full"):
        raise ValueError("trimming_passes must be None, 'single', 'reduced', or 'full'")
    padding = (
        count("minimum_padding", minimum_padding, 0),
        count("maximum_padding", maximum_padding, 0),
    )
    if padding[0] > padding[1]:
        raise ValueError("minimum_padding must not exceed maximum_padding")
    checked_seed = seed_value("seed", seed)
    for name, flag in (
        ("start_components_from_box", start_components_from_box),
        ("reference_searches", reference_searches),
        ("case_figures", case_figures),
        ("rotating_views", rotating_views),
        ("rotation_video", rotation_video),
        ("show_figures", show_figures),
        ("keep_figures", keep_figures),
    ):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a Boolean")
    trusses = optional_count("random_truss_count", random_truss_count, 0)
    return {
        "topology": topology,
        "studies": tuple(kind for kind in STUDY_KINDS if kind in selected_studies),
        "component_methods": tuple(
            method for method in COMPONENT_METHODS if method in selected_methods
        ),
        "start_components_from_box": start_components_from_box,
        "number_samples": (
            study.number_samples
            if number_samples is None
            else count("number_samples", number_samples, 1)
        ),
        "maximum_iterations_per_phase": optional_count(
            "maximum_iterations_per_phase", maximum_iterations_per_phase, 0
        ),
        "growth_rate": None if growth_rate is None else float(growth_rate),
        "trimming_passes": passes,
        "maximum_function_evaluations": optional_count(
            "maximum_function_evaluations", maximum_function_evaluations, 0
        ),
        "minimum_padding": padding[0],
        "maximum_padding": padding[1],
        "validation_samples": count("validation_samples", validation_samples, 0),
        "validation_seed": (
            (checked_seed + _VALIDATION_SEED_OFFSET) % 2**32
            if validation_seed is None
            else seed_value("validation_seed", validation_seed)
        ),
        "reference_searches": reference_searches,
        "reference_population_size": optional_count(
            "reference_population_size", reference_population_size, 1
        ),
        "reference_max_iterations": optional_count(
            "reference_max_iterations", reference_max_iterations, 1
        ),
        "random_truss_count": study.random_truss_count if trusses is None else trusses,
        "seed": checked_seed,
        "case_figures": case_figures,
        "rotating_views": rotating_views,
        "rotation_video": rotation_video,
        "logging_level": logging_level,
    }


def _reference_searches(
    settings: MovableNodeStudySettings,
    study: MovableNodeTrussStudy,
    initial_performance: FloatArray,
) -> tuple[MovableNodeReferenceSearch, ...]:
    """Run one genetic-algorithm reference search per enabled study and print its line.

    Parameters
    ----------
    settings : MovableNodeStudySettings
        Checked settings of :func:`run`, with every key present.
    study : MovableNodeTrussStudy
        Catalogue entry of the study.
    initial_performance : FloatArray
        Responses of the initial truss, for the limits of the combined score.

    Returns
    -------
    tuple of MovableNodeReferenceSearch
        One search per enabled study, in study order. The displacement search minimizes the
        displacement over the displacement design space, the mass search the mass over the mass
        design space, and the combined search the margin score over the displacement design
        space.

    Notes
    -----
    Each search starts a new generator from ``seed`` through the ``rng`` field of the options.
    The references serve only for comparison; they do not change the limits of the studies.
    The printed line shows ``unavailable`` for a NaN objective, which means that the search
    evaluated no design.
    """
    population = settings["reference_population_size"]
    generations = settings["reference_max_iterations"]
    options = GeneticAlgorithmOptions(rng=settings["seed"])
    if population is not None:
        options = replace(options, population_size=population)
    if generations is not None:
        options = replace(options, max_iterations=generations)
    mapping = movable_node_mapping(study)
    space = study.displacement_design_space
    mass_space = study.mass_design_space
    initial = study.initial_design
    references: list[MovableNodeReferenceSearch] = []
    for kind in settings["studies"]:
        if kind == "displacement":
            result = optimize_quantities_of_interest(
                mapping,
                initial,
                space.lower,
                space.upper,
                _displacement_column,
                solver="genetic-algorithm",
                options=options,
            )
        elif kind == "mass":
            result = optimize_quantities_of_interest(
                mapping,
                initial,
                mass_space.lower,
                mass_space.upper,
                _mass_column,
                solver="genetic-algorithm",
                options=options,
            )
        else:
            lower, upper = movable_node_requirement_limits(initial_performance, kind)
            evaluator = MappingEvaluator(mapping, performance_lower=lower, performance_upper=upper)
            result = optimize_performance_score(
                evaluator,
                initial,
                space.lower,
                space.upper,
                solver="genetic-algorithm",
                options=options,
            )
        objective = "unavailable" if math.isnan(result.objective) else f"{result.objective:.6g}"
        print(
            f"Reference search, {kind}: objective {objective}, status "
            f"{result.optimization.status.value}, {result.number_of_evaluations} model "
            "evaluations.",
            flush=True,
        )
        references.append(MovableNodeReferenceSearch(kind=kind, result=result, options=options))
    return tuple(references)


def _run_study(
    settings: MovableNodeStudySettings,
    study: MovableNodeTrussStudy,
    layout: ComponentLayout,
    initial_performance: FloatArray,
    kind: MovableNodeStudyKind,
) -> MovableNodeStudyRun:
    """Run the box search and the component methods of one requirement study.

    Parameters
    ----------
    settings : MovableNodeStudySettings
        Checked settings of :func:`run`, with every key present.
    study : MovableNodeTrussStudy
        Catalogue entry of the study.
    layout : ComponentLayout
        One component per movable node.
    initial_performance : FloatArray
        Responses of the initial truss.
    kind : {"displacement", "mass", "displacement-and-mass"}
        Requirement study.

    Returns
    -------
    MovableNodeStudyRun
        The limits, the resolved iteration count and growth rate, and the searches, with no
        sampled truss yet.

    Notes
    -----
    The selected policies of :func:`run` (Notes) are set here. Neither a large measure nor
    complete acceptance of the validation draws certifies the entire region.
    """

    # Step 1: the limits of the study.
    lower, upper = movable_node_requirement_limits(initial_performance, kind)
    evaluator = MappingEvaluator(
        movable_node_mapping(study), performance_lower=lower, performance_upper=upper
    )

    # Step 2: the design space, the iteration count, and the growth rate of the study.
    design_space = study.mass_design_space if kind == "mass" else study.displacement_design_space
    catalogue_iterations = {
        "displacement": study.displacement_maximum_iterations_per_phase,
        "mass": study.mass_maximum_iterations_per_phase,
        "displacement-and-mass": study.displacement_and_mass_maximum_iterations_per_phase,
    }[kind]
    iterations = settings["maximum_iterations_per_phase"]
    iterations = catalogue_iterations if iterations is None else iterations
    growth = settings["growth_rate"]
    if growth is None:
        growth = study.mass_growth_rate if kind == "mass" else study.displacement_growth_rate

    # Step 3: the options. Both phases run a fixed number of iterations; adaptive growth uses
    # the library target accepted fraction; leanness is off.
    box_options = BoxSsoOptions(
        number_samples=cast(int, settings["number_samples"]),
        maximum_exploration_iterations=iterations,
        maximum_consolidation_iterations=iterations,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        growth_rate=growth,
        adaptive_growth=True,
        apply_leanness=LeannessPolicy.NEVER,
        trimming_passes=TrimmingPasses(cast(str, settings["trimming_passes"])),
        trimming_order=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
        maximum_function_evaluations=settings["maximum_function_evaluations"],
        logging_level=settings["logging_level"],
    )
    # Each node is drawn inside its own candidate region, with padding rows for the shape
    # construction and trimming. The factories are the region types with their default options.
    planar_options = ComponentSsoOptions(
        number_samples=cast(int, settings["number_samples"]),
        maximum_exploration_iterations=iterations,
        maximum_consolidation_iterations=iterations,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        growth_rate=growth,
        adaptive_growth=True,
        apply_leanness=LeannessPolicy.NEVER,
        trimming_passes=TrimmingPasses(cast(str, settings["trimming_passes"])),
        trimming_order=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
        maximum_function_evaluations=settings["maximum_function_evaluations"],
        logging_level=settings["logging_level"],
        minimum_padding=settings["minimum_padding"],
        maximum_padding=settings["maximum_padding"],
        shape_type=ShapeType.ADVANCED,
        candidate_factories=PlanarRegion,
    )
    corner_options = replace(planar_options, candidate_factories=CornerRemovalRegion)

    # Step 4: the box, then the component methods, each from the same random numbers.
    volume = float(np.prod(design_space.upper - design_space.lower))
    searches: list[MovableNodeSearch] = []
    started = time.perf_counter()
    box = optimize_box(
        evaluator,
        study.initial_design,
        design_space,
        options=box_options,
        rng=np.random.default_rng(settings["seed"]),
    )
    # Step 5: the validation of each final region.
    validation = estimate_solution_space_purity(
        evaluator,
        box.candidate_box,
        box.candidate_box,
        settings["validation_samples"],
        rng=np.random.default_rng(settings["validation_seed"]),
    )
    searches.append(
        MovableNodeSearch(
            method="box",
            result=box,
            options=box_options,
            normalized_measure=_normalized_measure(box, volume),
            elapsed_seconds=time.perf_counter() - started,
            validation=validation,
        )
    )
    start: Box | FloatArray = (
        box.candidate_box if settings["start_components_from_box"] else study.initial_design
    )
    for method in settings["component_methods"]:
        options = planar_options if method == "planar" else corner_options
        started = time.perf_counter()
        component = optimize_components(
            evaluator,
            start,
            design_space,
            layout,
            options=options,
            rng=np.random.default_rng(settings["seed"]),
        )
        regions = cast(tuple[CandidateRegion, ...], component.candidate_regions)
        validation = estimate_solution_space_purity(
            evaluator,
            regions,
            _combined_sampling_box(regions, layout),
            settings["validation_samples"],
            component_layout=layout,
            rng=np.random.default_rng(settings["validation_seed"]),
        )
        searches.append(
            MovableNodeSearch(
                method=method,
                result=component,
                options=options,
                normalized_measure=_normalized_measure(component, volume),
                elapsed_seconds=time.perf_counter() - started,
                validation=validation,
            )
        )
    return MovableNodeStudyRun(
        kind=kind,
        design_space=design_space,
        performance_lower=lower,
        performance_upper=upper,
        maximum_iterations_per_phase=iterations,
        growth_rate=growth,
        searches=tuple(searches),
        sampled_designs=np.empty((0, layout.dimension)),
        sampled_method=None,
    )


def _normalized_measure(
    result: BoxOptimizationResult | ComponentOptimizationResult, volume: float
) -> float | None:
    """Return the final measure of a search divided by the volume of the design space.

    Parameters
    ----------
    result : BoxOptimizationResult or ComponentOptimizationResult
        Search result.
    volume : float
        Positive finite volume of the design space.

    Returns
    -------
    float or None
        The ratio in ``[0, 1]``, or ``None`` when the search completed no iteration or reported
        no final measure.
    """
    if len(result.iterations) == 0 or result.final_measure is None:
        return None
    return float(result.final_measure) / volume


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


def _print_searches(study_run: MovableNodeStudyRun) -> None:
    """Print one line per search of one study.

    Parameters
    ----------
    study_run : MovableNodeStudyRun
        Study record of :func:`run`.

    Returns
    -------
    None
        No return value. Each line holds the method, its normalized measure (four significant
        digits, or ``unavailable``), its termination reason, and, with validation, the valid
        draws, the empirical purity, and its 95 percent Wilson interval. A region that could
        not be sampled prints its validation as unavailable.
    """
    for search in study_run.searches:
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
                    f"draws valid, purity {validation.empirical_purity:.4f}, "
                    f"95% interval [{lower:.4f}, {upper:.4f}]"
                )
        print(f"{line}.", flush=True)


def _draw_reference_figures(
    study: MovableNodeTrussStudy,
    references: tuple[MovableNodeReferenceSearch, ...],
    initial_motion: FloatArray | None,
    figures: list[tuple[Figure, str]],
) -> None:
    """Draw the figures of the reference searches.

    Parameters
    ----------
    study : MovableNodeTrussStudy
        Catalogue entry of the study.
    references : tuple of MovableNodeReferenceSearch
        Reference searches of :func:`_reference_searches`.
    initial_motion : FloatArray or None
        Displacements of the initial truss, or ``None`` when it has no equilibrium.
    figures : list of tuple
        List that receives each new ``(figure, stem)`` pair as soon as the figure exists.

    Returns
    -------
    None
        No return value. The figures are, in this order: ``InitialTrussDeformation``; with the
        displacement reference, ``InitialOptimizedTrussDisplacement`` and
        ``InitialOptimizedTrussDeformation`` (both trusses with their deformations); with the
        mass reference, ``InitialOptimizedTrussMass``; with the combined reference,
        ``InitialOptimizedTrussDisplacementAndMass``.
    """
    initial = study.initial_design
    figures.append(
        (
            draw_movable_node_figure(
                study, initial_design=initial, initial_displacements=initial_motion
            ),
            "InitialTrussDeformation",
        )
    )
    for reference in references:
        design = reference.result.design
        figures.append(
            (
                draw_movable_node_figure(study, initial_design=initial, optimized_design=design),
                f"InitialOptimizedTruss{STUDY_LABELS[reference.kind]}",
            )
        )
        if reference.kind == "displacement":
            figures.append(
                (
                    draw_movable_node_figure(
                        study,
                        initial_design=initial,
                        initial_displacements=initial_motion,
                        optimized_design=design,
                        optimized_displacements=movable_node_displacements(
                            study, design, "The displacement reference design"
                        ),
                    ),
                    "InitialOptimizedTrussDeformation",
                )
            )


def _draw_study_figures(
    settings: MovableNodeStudySettings,
    study: MovableNodeTrussStudy,
    layout: ComponentLayout,
    study_run: MovableNodeStudyRun,
    initial_motion: FloatArray | None,
    figures: list[tuple[Figure, str]],
) -> MovableNodeStudyRun:
    """Draw the truss figures of one study: its regions and the trusses sampled inside them.

    Parameters
    ----------
    settings : MovableNodeStudySettings
        Checked settings of :func:`run`, with every key present.
    study : MovableNodeTrussStudy
        Catalogue entry of the study.
    layout : ComponentLayout
        One component per movable node.
    study_run : MovableNodeStudyRun
        Study record without sampled trusses.
    initial_motion : FloatArray or None
        Displacements of the initial truss, or ``None`` when it has no equilibrium.
    figures : list of tuple
        List that receives each new ``(figure, stem)`` pair as soon as the figure exists.

    Returns
    -------
    MovableNodeStudyRun
        The study record with its sampled designs and their region.

    Notes
    -----
    The figures are ``TrussResult<Label>/InitialTrussBoxComponent`` (the initial truss with the
    box and the component regions) and ``TrussResult<Label>/InitialRandomTrussComponent<k>``,
    one per sampled truss: the initial truss and sampled truss ``k`` with both deformations and
    the region of the sample. ``<k>`` is one-based with leading zeros to the digit count of the
    number of trusses. The trusses are drawn uniformly inside the planar regions, else the
    corner regions, else the box, from a new generator with ``seed``. A component region is
    sampled one node at a time inside its sampling box, keeping the draws inside the region
    (rejection sampling); padding rows are not needed.
    """
    searches = {search.method: search for search in study_run.searches}
    box = cast(BoxOptimizationResult, searches["box"].result).candidate_box
    regions: dict[SearchMethod, tuple[CandidateRegion, ...]] = {
        method: cast(
            tuple[CandidateRegion, ...],
            cast(ComponentOptimizationResult, searches[method].result).candidate_regions,
        )
        for method in ("planar", "corner")
        if method in searches
    }
    folder = f"TrussResult{STUDY_LABELS[study_run.kind]}"
    initial = study.initial_design
    figures.append(
        (
            draw_movable_node_figure(
                study,
                initial_design=initial,
                box=box,
                planar_regions=regions.get("planar"),
                corner_regions=regions.get("corner"),
            ),
            f"{folder}/InitialTrussBoxComponent",
        )
    )

    # Draw the sampled trusses from the planar regions, else the corner regions, else the box.
    count = cast(int, settings["random_truss_count"])
    if count == 0:
        return study_run
    method: SearchMethod = next((name for name in ("planar", "corner") if name in regions), "box")
    rng = np.random.default_rng(settings["seed"])
    if method == "box":
        designs = rng.uniform(box.lower, box.upper, size=(count, box.dimension))
    else:
        try:
            designs = sample_individual_feasible(
                regions[method], layout, count, rng, controls=SamplingControls(maximum_padding=0)
            ).samples
        except SamplingLimitError:
            print(
                f"No sampled truss for the {study_run.kind} study: the region could not be "
                "sampled.",
                flush=True,
            )
            return study_run
    digits = len(str(count))
    for index, design in enumerate(designs, start=1):
        motion = movable_node_displacements(study, design, f"Sampled truss {index}")
        figures.append(
            (
                draw_movable_node_figure(
                    study,
                    initial_design=initial,
                    initial_displacements=initial_motion,
                    sample_designs=design[None, :],
                    sample_displacements=None if motion is None else motion[None],
                    box=box if method == "box" else None,
                    planar_regions=regions.get("planar") if method == "planar" else None,
                    corner_regions=regions.get("corner") if method == "corner" else None,
                ),
                f"{folder}/InitialRandomTrussComponent{index:0{digits}d}",
            )
        )
    return replace(study_run, sampled_designs=designs, sampled_method=method)


def _plot_metric_figures(
    settings: MovableNodeStudySettings, study_run: MovableNodeStudyRun, run_folder: Path | None
) -> tuple[Figure, ...]:
    """Draw the comparison of the methods and, with case figures, the metric figures of each.

    Parameters
    ----------
    settings : MovableNodeStudySettings
        Checked settings of :func:`run`, with ``case_figures`` resolved.
    study_run : MovableNodeStudyRun
        Study record of :func:`run`.
    run_folder : pathlib.Path or None
        Run folder, or ``None`` when nothing is saved.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        The unmanaged comparison figures, saved in ``PerformanceComparison<Label>`` when a run
        folder exists. Matplotlib cannot show them; the caller keeps or clears them. The tuple
        is empty when any method ran no iteration.

    Notes
    -----
    The metric figures of each method are saved in ``Performance<Method><Label>`` and closed at
    once. A run without iterations has no history, so the metric and comparison figures are
    skipped when any method ran no iteration.
    """
    if any(len(search.result.iterations) == 0 for search in study_run.searches):
        return ()
    label = STUDY_LABELS[study_run.kind]
    save_options = {"formats": ("png",)}
    if settings["case_figures"] and run_folder is not None:
        for search in study_run.searches:
            folder = run_folder / f"{_METHOD_FOLDERS[search.method]}{label}"
            line_options = {"color": _METHOD_COLORS[search.method]}
            if isinstance(search.result, BoxOptimizationResult):
                plot_box_metrics(
                    search.result,
                    line_options=line_options,
                    save_folder=folder,
                    close_after_saving=True,
                    save_options=save_options,
                )
            else:
                plot_component_metrics(
                    search.result,
                    line_options=line_options,
                    save_folder=folder,
                    close_after_saving=True,
                    save_options=save_options,
                )
    boxes = [search for search in study_run.searches if search.method == "box"]
    components = [search for search in study_run.searches if search.method != "box"]
    return plot_sso_comparison_box_component_metrics(
        [cast(BoxOptimizationResult, search.result) for search in boxes],
        [cast(ComponentOptimizationResult, search.result) for search in components],
        save_folder=None if run_folder is None else run_folder / f"PerformanceComparison{label}",
        save_options=save_options,
        box_labels=[_METHOD_LABELS[search.method] for search in boxes],
        component_labels=[_METHOD_LABELS[search.method] for search in components],
        box_colors=[_METHOD_COLORS[search.method] for search in boxes],
        component_colors=[_METHOD_COLORS[search.method] for search in components],
        box_markers=[_METHOD_MARKERS[search.method] for search in boxes],
        component_markers=[_METHOD_MARKERS[search.method] for search in components],
    )


def _displacement_column(performance: FloatArray, physical_feasibility: FloatArray) -> FloatArray:
    """Return the displacement column of a response batch as the objective.

    Parameters
    ----------
    performance : FloatArray
        Performance rows of the truss model, shape ``(n_samples, n_performance)``.
    physical_feasibility : FloatArray
        Physical feasibility rows; not used, because the displacement is the whole objective.

    Returns
    -------
    FloatArray
        Displacement of each row, shape ``(n_samples,)``.
    """
    del physical_feasibility
    return performance[:, 0]


def _mass_column(performance: FloatArray, physical_feasibility: FloatArray) -> FloatArray:
    """Return the mass column of a response batch as the objective.

    Parameters
    ----------
    performance : FloatArray
        Performance rows of the truss model, shape ``(n_samples, n_performance)``.
    physical_feasibility : FloatArray
        Physical feasibility rows; not used, because the mass is the whole objective.

    Returns
    -------
    FloatArray
        Mass of each row, shape ``(n_samples,)``.
    """
    del physical_feasibility
    return performance[:, 1]


def _write_summary_table(path: Path, runs: Sequence[MovableNodeStudyRun]) -> None:
    """Write one comma-separated row for each method of each study.

    Parameters
    ----------
    path : pathlib.Path
        New file in an existing folder.
    runs : sequence of MovableNodeStudyRun
        Study records of :func:`run`.

    Returns
    -------
    None
        No return value. The columns are the study, the method, the normalized measure, the
        termination reason, the time of the search and its validation in seconds, the in-region
        and valid validation draws, the empirical purity, and the Wilson interval bounds. An
        unavailable value is an empty field. Floats use the shortest round-trip text; seconds
        use three decimals.
    """
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "study",
                "method",
                "normalized_measure",
                "status",
                "elapsed_seconds",
                "validation_draws",
                "validation_valid",
                "purity",
                "purity_lower",
                "purity_upper",
            ]
        )
        for study_run in runs:
            for search in study_run.searches:
                validation = search.validation
                interval = None if validation is None else validation.purity_interval
                writer.writerow(
                    [
                        study_run.kind,
                        search.method,
                        ""
                        if search.normalized_measure is None
                        else repr(search.normalized_measure),
                        search.result.termination_reason.value,
                        f"{search.elapsed_seconds:.3f}",
                        "" if validation is None else validation.in_region_count,
                        "" if validation is None else validation.accepted_count,
                        ""
                        if validation is None or validation.empirical_purity is None
                        else repr(validation.empirical_purity),
                        "" if interval is None else repr(interval[0]),
                        "" if interval is None else repr(interval[1]),
                    ]
                )


def _results_settings(settings: MovableNodeStudySettings) -> dict[str, RunResultsValue]:
    """Return the ``settings`` object of ``Results.json``: the study settings after the defaults.

    Parameters
    ----------
    settings : MovableNodeStudySettings
        Checked settings of :func:`run`, with every key present and ``case_figures`` resolved
        against the run folder.

    Returns
    -------
    dict[str, RunResultsValue]
        ``topology``, ``studies`` and ``component_methods`` (names in run order),
        ``start_components_from_box``, ``number_samples`` and ``trimming_passes`` (the option,
        else the catalogue value), ``maximum_function_evaluations`` (a count, or ``None``),
        ``minimum_padding``, ``maximum_padding``, ``validation_samples``, ``validation_seed``
        (resolved), ``reference_searches``, ``reference_population_size`` and
        ``reference_max_iterations`` (counts, or ``None`` for the solver defaults),
        ``random_truss_count`` (the option, else the catalogue value), ``seed``,
        ``case_figures`` (resolved), and ``rotating_views``.

    Notes
    -----
    Each study resolves its own iteration count and growth rate, so the study objects of
    :func:`_results_record` hold them. ``rotation_video`` and ``logging_level`` are not written:
    the first only adds a video file, and the second sets only the threshold of the progress
    records.
    """
    return {
        "topology": settings["topology"],
        "studies": list[RunResultsValue](settings["studies"]),
        "component_methods": list[RunResultsValue](settings["component_methods"]),
        "start_components_from_box": settings["start_components_from_box"],
        "number_samples": settings["number_samples"],
        "trimming_passes": settings["trimming_passes"],
        "maximum_function_evaluations": settings["maximum_function_evaluations"],
        "minimum_padding": settings["minimum_padding"],
        "maximum_padding": settings["maximum_padding"],
        "validation_samples": settings["validation_samples"],
        "validation_seed": settings["validation_seed"],
        "reference_searches": settings["reference_searches"],
        "reference_population_size": settings["reference_population_size"],
        "reference_max_iterations": settings["reference_max_iterations"],
        "random_truss_count": settings["random_truss_count"],
        "seed": settings["seed"],
        "case_figures": settings["case_figures"],
        "rotating_views": settings["rotating_views"],
    }


def _results_record(
    names: tuple[str, ...],
    initial_performance: FloatArray,
    layout: ComponentLayout,
    references: Sequence[MovableNodeReferenceSearch],
    runs: Sequence[MovableNodeStudyRun],
) -> dict[str, RunResultsValue]:
    """Return the ``results`` object of ``Results.json``: references, studies, and methods.

    Parameters
    ----------
    names : tuple of str
        Names of the response columns.
    initial_performance : FloatArray
        Responses of the initial truss, shape ``(n_performance,)``.
    layout : ComponentLayout
        One component per movable node.
    references : sequence of MovableNodeReferenceSearch
        Reference searches in study order; empty without reference searches.
    runs : sequence of MovableNodeStudyRun
        Study records of :func:`run`, in run order.

    Returns
    -------
    dict[str, RunResultsValue]
        ``performance_names``, ``initial_performance``, ``component_indices`` (zero-based
        design columns, one list per movable node), ``references`` (one object per reference
        search with ``kind``, ``objective``, ``status``, ``evaluations``, and ``design``), and
        ``studies``. Each study object holds ``kind``, ``maximum_iterations_per_phase``,
        ``growth_rate``, ``sampled_method`` (``None`` when no truss was drawn), and
        ``searches`` in the order box, planar, corner. Each search object holds the values of
        its ``Summary.csv`` row under the column names, without ``study``: ``method``,
        ``normalized_measure``, ``status``, ``elapsed_seconds`` (full precision),
        ``validation_draws``, ``validation_valid``, ``purity``, ``purity_lower``, and
        ``purity_upper``. It adds ``iterations``, and the box method adds ``box``, the bounds
        of the returned box.

    Notes
    -----
    The file holds numbers, text, and Booleans only. Regions, search results, and sampled
    designs have no JSON form; the returned :class:`MovableNodeSolutionSpaceStudy` keeps them.
    A value that ``Summary.csv`` writes as an empty field is ``None``, which the writer writes
    as the unavailable tag. A NaN reference objective means that the search evaluated no design;
    it is ``None``, the unavailable tag. A rejected design keeps its ``+inf`` objective as the
    nonfinite tag.
    """
    reference_records: list[RunResultsValue] = [
        {
            "kind": reference.kind,
            "objective": (
                None
                if math.isnan(reference.result.objective)
                else float(reference.result.objective)
            ),
            "status": reference.result.optimization.status.value,
            "evaluations": reference.result.number_of_evaluations,
            "design": [float(value) for value in reference.result.design],
        }
        for reference in references
    ]
    study_records: list[RunResultsValue] = []
    for study_run in runs:
        searches: list[RunResultsValue] = []
        for search in study_run.searches:
            validation = search.validation
            interval = None if validation is None else validation.purity_interval
            method: dict[str, RunResultsValue] = {
                "method": search.method,
                "normalized_measure": search.normalized_measure,
                "status": search.result.termination_reason.value,
                "elapsed_seconds": search.elapsed_seconds,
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
            searches.append(method)
        study_records.append(
            {
                "kind": study_run.kind,
                "maximum_iterations_per_phase": study_run.maximum_iterations_per_phase,
                "growth_rate": study_run.growth_rate,
                "sampled_method": study_run.sampled_method,
                "searches": searches,
            }
        )
    return {
        "performance_names": list[RunResultsValue](names),
        "initial_performance": initial_performance.tolist(),
        "component_indices": [[int(index) for index in indices] for indices in layout.indices],
        "references": reference_records,
        "studies": study_records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the movable-node solution-space study, record it below RESULTS in the current "
            "folder, and show its truss figures at the end."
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
    settings: MovableNodeStudySettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The library writes progress records but adds no log handlers. Display the INFO records of
    # the searches while the studies run.
    logging.basicConfig(level=logging.INFO)
    run(
        **settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
