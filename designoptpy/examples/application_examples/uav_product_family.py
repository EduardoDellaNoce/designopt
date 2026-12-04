# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Design a quadrotor product family with box and component solution spaces.

A product family is a set of products that can share component designs. Five quadrotor products
(indoor, cinematic, racer, surveyor, and spot-sprayer) use five component types: motor, frame,
electronic speed controller (ESC), battery, and propeller. :func:`run` runs the study in seven
steps:

1. Seeds. It checks the stored starting design of each product and repairs a design that fails
   (:func:`~uav_seed_search.uav_seed_search`). A seed is a valid design inside the bounds.
2. Solution spaces. It grows a box solution space and a component solution space around each
   seed with stochastic solution space optimization (SSO).
3. Family design. It searches which products share each component design, inside the box
   spaces and inside the component spaces, and minimizes the family cost of each assignment.
4. Compensation (optional, off by default). It develops solution-compensation spaces: the
   motor, frame, ESC, and battery form the A-space; the propeller forms the B-space.
5. Commonality heuristic. It estimates the fewest designs of each component with cliques.
6. Metaheuristic. It repeats a genetic algorithm family search and summarizes the runs.
7. Independent designs. It optimizes one design per product that shares no component, from
   several valid starts. These designs are the cost reference of the family.

Then it compares the family cost with the independent designs (:func:`cost_summary`), prints
the reports, and draws the figures (``uav_product_family_figures.py``).

A good design meets all performance requirements of its product. A physically feasible design
lies inside the catalogue hull of each component. A valid design is good and physically
feasible. In the family search, a shared component design is feasible when it lies inside the
solution space of every product that shares it and inside the component hull.

:func:`run` runs the full study by default: 300 exploration and 300 consolidation iterations
with 300 samples each, and the other defaults of :class:`UavFamilyOptions`. The component
searches of step 2 take most of the time, and a default run is very long. A fast first run with
the small settings of :data:`FAST_FIRST_RUN` runs every step::

    from examples.application_examples.uav_product_family import FAST_FIRST_RUN, run

    result = run(FAST_FIRST_RUN)
    print(result.cost_summary)

The regions of this short run are small, so few products can share a design. To preview the
stored designs without any search, call ``run(UavFamilyOptions(run_optimization=False))``.

A run, imported or direct, records itself in a new ``RESULTS/uav_product_family/<timestamp>``
folder below the current folder: the console log, one checkpoint per product
(``checkpoint-product-<p>.json``, written when the solution spaces of product ``p`` finished, so
a failed later product keeps the finished ones), ``Results.json`` with the settings, the results,
and the figure data, the summary figures, and the case figures. Then it shows the summary figures
and waits until their windows close. ``results_folder=None`` writes no file,
``show_figures=False`` shows nothing, and ``keep_figures=True`` keeps the summary figures open
after :func:`run` returns. ``python uav_product_family.py`` runs the full study;
``--fast-first-run`` runs the small study, and ``--no-save`` and ``--no-show`` turn off the files
and the windows. Importing the module runs no search.

A saved run can be drawn again without any search: ``Results.json`` holds every value that a
figure draws (``uav_product_family_results.UavFigureData``), so::

    from examples.application_examples.uav_product_family import redraw_figures

    redraw_figures("RESULTS/uav_product_family/<timestamp>/Results.json")

draws the figures of that run into a new run folder; ``python uav_product_family.py --redraw
RESULTS_FILE`` does the same from the command line.
"""

from __future__ import annotations

import argparse
import copy
import functools
import io
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
from numpy.typing import NDArray

from designoptpy.core import coerce_evaluation
from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.input_limits import InputLimits
from designoptpy.core.io import RunArchive
from designoptpy.core.sampling import latin_hypercube_sample
from designoptpy.point import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationResult,
    PatternSearchOptions,
    PatternSearchResult,
    StationarityOptions,
    pattern_search,
    scipy_minimize,
    solve,
)
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    CompensationEvaluationMetadata,
    CompensationEvaluator,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    MappingEvaluator,
    PlanarRegion,
    TrimmingPasses,
    optimize_box,
    optimize_components,
    scipy_compensation_optimizer,
)
from designoptpy.sso.family import (
    AssignmentGeneticOptions,
    AssignmentScheme,
    AssignmentVectorization,
    CliqueGroupingResult,
    CommonalityValidationResult,
    CommonDesignFinder,
    CommonDesignOptions,
    CommonDesignResult,
    ExhaustiveFamilyResult,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    SubproblemResult,
    clique_compatible_groups,
    find_common_design,
    iter_assignment_schemes,
    optimize_box_product_family_exhaustive,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic_runs,
    validate_component_commonality,
    vectors_for_assignment_schemes,
)
from designoptpy.sso.regions import RegionQuery

if TYPE_CHECKING:
    # Matplotlib loads only when a run draws figures (see run).
    from matplotlib.figure import Figure

if TYPE_CHECKING or __package__:
    from .quadrotor_uav import (
        QUADROTOR_COMPONENTS,
        ComponentName,
        QuadrotorComponent,
        component_hull_facets,
        component_physical_feasibility,
        drone_individual_design_model,
        quadrotor_uav_model,
    )
    from .uav_product_family_results import (
        EvaluationSeries,
        read_uav_figure_data,
        uav_figure_data,
        write_product_checkpoint,
        write_uav_results,
    )
    from .uav_seed_search import (
        UavProblem,
        UavSeedSearchResult,
        repair_seed,
        uav_problem,
        uav_seed_search,
        uav_variant_evaluator,
    )
else:
    from quadrotor_uav import (
        QUADROTOR_COMPONENTS,
        ComponentName,
        QuadrotorComponent,
        component_hull_facets,
        component_physical_feasibility,
        drone_individual_design_model,
        quadrotor_uav_model,
    )
    from uav_product_family_results import (
        EvaluationSeries,
        read_uav_figure_data,
        uav_figure_data,
        write_product_checkpoint,
        write_uav_results,
    )
    from uav_seed_search import (
        UavProblem,
        UavSeedSearchResult,
        repair_seed,
        uav_problem,
        uav_seed_search,
        uav_variant_evaluator,
    )

type FloatArray = NDArray[np.float64]
type ShapeDefinition = Literal["none", "extremes", "extremes-and-anchors"]
type FamilyKind = Literal["box", "component", "compensation"]
type FigureFormat = Literal["png", "pdf", "svg"]
type StartStatus = Literal["searched", "invalid", "duplicate", "unavailable"]
type ReturnedPhase = Literal["search", "refinement", "none"]

#: Saved figure formats of :class:`UavFigureOptions`: PNG, PDF, and SVG.
FIGURE_FORMATS: Final[tuple[FigureFormat, ...]] = ("png", "pdf", "svg")
#: Component names in design-column order: motor, frame, ESC, battery, propeller.
COMPONENT_NAMES: Final[tuple[ComponentName, ...]] = tuple(QUADROTOR_COMPONENTS)
#: Product-family A-space mask of step 4: the motor, frame, ESC, and battery coordinates (the
#: early-decision variables). The propeller coordinates form the B-space (the late-decision,
#: compensation variables).
A_SPACE_MASK: Final[NDArray[np.bool_]] = np.array([True] * 10 + [False] * 3)
#: Largest number usable as an unlimited pattern-search evaluation allowance.
_UNLIMITED_EVALUATIONS: Final[int] = 2**62
#: First spawn-key entry of the random stream of each product in step 2 (see
#: :func:`unit_stream`).
SOLUTION_SPACE_STREAM: Final[int] = 0
#: First spawn-key entry of the random stream of each genetic algorithm run in step 6.
METAHEURISTIC_STREAM: Final[int] = 1


def _is_integer(value: object, minimum: int) -> bool:
    """Return True for an integer (not a Boolean) of at least ``minimum``.

    Parameters
    ----------
    value : object
        Candidate value. Python and NumPy integers count; Booleans do not.
    minimum : int
        Inclusive lower bound.

    Returns
    -------
    bool
        True only for a non-Boolean integer at least ``minimum``.
    """
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, np.integer))
        and int(value) >= minimum
    )


class UavFamilyError(RuntimeError):
    """Signal that the study cannot continue with truthful results.

    The study raises it when a seed does not qualify, or when the compensation study finds no
    qualified propeller start that works with the selected shared components.
    """


@dataclass(frozen=True, slots=True)
class UavFigureOptions:
    """Store the display settings of the study figures (``uav_product_family_figures.py``).

    The defaults draw every element of every figure at the default sizes. The record holds
    no Matplotlib object, so this module needs no Matplotlib import.

    Attributes
    ----------
    figure_size : tuple of (float, float) or None, default=None
        Width and height in inches of the cost figure. Every other figure keeps its
        proportion to it: each width scales by ``width / 6.4`` and each height by
        ``height / 3.955``, the default cost-figure size. ``None`` keeps the default sizes:
        solution spaces ``(12.6, 8.0)`` for a two-coordinate component and ``(8.4, 14.6)`` for
        a three-coordinate component, cost ``(6.4, 3.955)`` (a golden landscape), one
        assignment ``(4.8, 4.8)`` (a square) for three coordinates and ``(6.4, 5.0)`` for two,
        run distributions ``(4.0 * panels, 4.0 / GOLDEN_RATIO)`` (golden landscape panels,
        4.0 by 2.472 each), and compensation work counts
        ``(6.4, 3.955)``. Both numbers must be positive and finite.
        The text scales with the figures: for ``figure_size=(W, H)``, its base size is
        ``12 * scale`` points with ``scale = min(W / 6.4, H / 3.955)``, so ``None`` keeps 12
        points and ``(3.2, 2.2)`` gives 6 points. Reason: Matplotlib leaves the axis labels of
        3-D axes out of the constrained layout (``mpl_toolkits/mplot3d/axis3d.py``), so at a
        fixed text size the 3-D labels of a reduced figure reach the legend below the axes or
        the title of the next tile. Tradeoff: markers and line widths keep their point sizes,
        so they are relatively larger in a reduced figure. Below the default size, a 3-D
        solution-space figure also gets a right margin of ``(1 - scale) * 25`` points for its
        z labels. The SSO convergence views keep their own sizes and their own style.
    formats : tuple of {"png", "pdf", "svg"}, default=("png", "pdf")
        File formats of each saved figure, also of the SSO convergence views: one file per
        format with the same name, Portable Network Graphics (PNG) at 200 dots per inch,
        Portable Document Format (PDF), or Scalable Vector Graphics (SVG). A nonempty tuple of
        distinct values; a list is converted to a tuple. The formats select the image files
        only; ``pickle_file`` adds the editable figure file. Tradeoff: the default writes
        twice the image files of ``("png",)`` and spends more time saving them.
    pickle_file : bool, default=True
        Also write the editable figure file ``<name>.pickle.gz`` of each saved figure, also
        of the SSO convergence views; ``designoptpy.core.plotting.load_figure`` opens it
        again. ``False`` leaves it out, so ``formats=("png",)`` then writes one file per
        figure. DesignOptRs has no counterpart: it writes no editable figure files.
    metaheuristic_median : bool, default=True
        Draw the dashed ``Median`` line in the final-cost and the runtime panels of the
        run-distribution figure.
    metaheuristic_runtime : bool, default=True
        Draw the third panel of the run-distribution figure, the histogram of the run times.
        ``False`` draws the final-cost and the assignment-count panels only.
    cost_parameters_in_title : bool, default=True
        Write the economies-of-scale exponent ``e`` and the complexity cost into the title of
        the cost figure, for example ``motor: e = -0.01, complexity cost 3.5e+06``. ``False``
        gives the title ``motor: cost against the number of designs``.

    Raises
    ------
    ValueError
        If ``figure_size`` is not ``None`` or two positive finite numbers, or if ``formats``
        is not a nonempty tuple of distinct values from ``"png"``, ``"pdf"``, and ``"svg"``.
        The format names follow the choice-name rule (ASCII case, ``-`` equals ``_``), and the
        record keeps the canonical names.
    """

    figure_size: tuple[float, float] | None = None
    formats: tuple[FigureFormat, ...] = ("png", "pdf")
    pickle_file: bool = True
    metaheuristic_median: bool = True
    metaheuristic_runtime: bool = True
    cost_parameters_in_title: bool = True

    def __post_init__(self) -> None:
        """Validate the figure size and the formats.

        No call-time inputs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If ``figure_size`` is not ``None`` or two positive finite numbers, or if
            ``formats`` is not a nonempty tuple of distinct values from ``"png"``, ``"pdf"``,
            and ``"svg"``.
        """
        # A caller can pass any value; the annotation states only the accepted one.
        formats: object = self.formats
        if isinstance(formats, list):
            formats = tuple(formats)
            # The record is frozen, so the conversion writes the field directly.
            object.__setattr__(self, "formats", formats)
        if (
            not isinstance(formats, tuple)
            or not formats
            or not all(isinstance(value, str) for value in formats)
        ):
            raise ValueError(
                "formats must be a nonempty tuple of distinct values from png, pdf, svg"
            )
        # Format names follow the choice-name rule of designoptpy.core.choices; the record keeps
        # the canonical names.
        canonical = tuple(parse_choice(value, FIGURE_FORMATS, name="formats") for value in formats)
        object.__setattr__(self, "formats", canonical)
        if len(set(canonical)) != len(canonical):
            raise ValueError(
                "formats must be a nonempty tuple of distinct values from png, pdf, svg"
            )
        if self.figure_size is not None:
            size = np.asarray(self.figure_size)
            if (
                size.shape != (2,)
                or size.dtype.kind not in "iuf"
                or not np.all(np.isfinite(size))
                or np.any(size <= 0.0)
            ):
                raise ValueError("figure_size must hold two positive finite numbers (inches)")
            object.__setattr__(self, "figure_size", (float(size[0]), float(size[1])))


@dataclass(frozen=True, slots=True)
class UavFamilyOptions:
    """Store the settings of the product-family study.

    The defaults are the full study. :data:`FAST_FIRST_RUN` holds small budgets.

    Attributes
    ----------
    random_seed : int or None, default=4
        Seed of the random streams of the run. ``None`` draws fresh operating-system entropy.
        Each product of step 2 and each genetic algorithm run of step 6 draws from its own
        stream, derived from this seed and the product index or the component and run indices
        (:func:`unit_stream`). The seed and A-space searches of step 4 draw from one study
        stream of this seed in step order.
    case_figures : bool, default=True
        With a run folder, also draw the case figures: one figure per assignment of each
        family search, the convergence figures of every SSO search (with step 4 also of the
        A-space searches of the compensation study), and with step 4 the evaluation count of
        each product. They number in the hundreds, so each one is saved in the run folder and
        closed at once; they are never shown or kept. Without a run folder, they are not
        drawn. ``False`` saves only the summary figures. The keywords of :func:`run` decide
        where the summary figures go.
    create_figures : bool, default=True
        Draw the figures of the run. ``False`` draws no figure, also with a run folder. Without
        a run folder it also skips the region reconstruction of the figures; with one, the
        reconstruction still runs once for the figure data of ``Results.json``, so the run can
        be drawn later (:func:`redraw_figures`). The run then saves its console log, the
        checkpoints, and ``Results.json``. ``case_figures`` keeps its meaning when this setting
        is true.
    figures : UavFigureOptions, default=UavFigureOptions()
        Display settings of the figures: the base size, the saved file formats (PNG and PDF
        by default), and the median, runtime, and cost-title toggles.
    logging_level : str or None, default="info"
        Severity threshold of the SSO progress records (``"debug"``, ``"info"``, ``"warning"``,
        ``"error"``, or ``None``/``"off"``). Configure a log handler to display them.
    run_optimization : bool, default=True
        Run steps 1 to 7. ``False`` only evaluates the stored designs (preview).
    use_compensation : bool, default=False
        Run the solution-compensation study (step 4). It is long: each A-space sample of its
        component searches runs a B-space search.
    run_commonality_heuristic : bool, default=True
        Run the clique heuristic (step 5).
    run_metaheuristic : bool, default=True
        Run the genetic algorithm study (step 6).
    feasibility_data_folder : pathlib.Path or None, default=None
        Alternate catalogue folder of the model; ``None`` uses the adjacent snapshots.
    battery_voltage : float, default=24.0
        Supply voltage of the model, in volts.
    maximum_iterations : int, default=300
        Iterations of each SSO phase, exploration and consolidation (step 2).
    number_samples : int, default=300
        Designs sampled in each SSO iteration.
    growth_rate : float, default=0.01
        Initial growth rate of the candidate spaces; adaptive growth then changes it.
    target_accepted_fraction : float, default=0.8
        Accepted fraction that adaptive growth aims at.
    minimum_padding, maximum_padding : int, default=1000, 10000
        Fewest and most padding rows of each component iteration. Padding rows are acceptable,
        not useful rows that help trimming, without model evaluations.
    check_redundancy_cadence : int, default=5
        Planar-trimming updates between redundancy checks of the cuts (the
        :class:`~designoptpy.sso.PlanarRegion` default). A smaller value checks more often and
        costs more; a larger value keeps redundant planes longer.
    shape_definition : {"none", "extremes", "extremes-and-anchors"}, default="none"
        Rows of each planar region that trimming keeps as shape rows (the planar default).
    seed_repair_iterations : int, default=60
        Iteration limit of each phase I seed repair (SciPy SLSQP), steps 1 and 4. Both this
        limit and ``seed_repair_maximum_evaluations`` apply.
    seed_repair_maximum_evaluations : int or None, default=None
        Evaluation allowance of each phase I seed repair, steps 1 and 4: the objective and
        constraint callback rows at the accounting boundary of the point solvers
        (:class:`~designoptpy.point.EvaluationBudget`, see
        :func:`~uav_seed_search.repair_seed`). ``None`` sets no allowance, so the iteration
        limit alone bounds the repair. An exhausted allowance stops the repair; the
        independent check still decides whether the seed qualifies.
    compensation_seed_attempts : int or None, default=None
        Sampled starts of each seed search of step 4. ``None`` gives ten per searched
        coordinate: 130 full-design starts and 30 propeller starts per product.
    recovery_maximum_evaluations : int, default=1000
        Evaluation allowance of each full-design recovery of step 4, in pattern-search
        evaluations.
    family_maximum_evaluations : int or None, default=None
        Evaluation allowance of each assignment cost search (steps 3, 4, and 6), in
        pattern-search evaluations. ``None`` leaves the stopping rules of pattern search as the
        only bound.
    commonality_max_iterations : int, default=100
        Iteration limit of the SciPy SLSQP score search of each commonality check (steps 3 to
        6); 100 is the SLSQP default. Both this limit and
        ``commonality_maximum_evaluations`` apply.
    commonality_maximum_evaluations : int, default=3000
        Evaluation allowance of the score search of each commonality check (steps 3 to 6): the
        score-objective and inequality callback rows of the SLSQP score search
        (:func:`budgeted_score_search`). An exhausted allowance stops the search; the
        independent check of the commonality workflow still decides.
    refinement_iterations : int, default=100
        Iteration limit of the SLSQP refinement of each cost search.
    constraint_backoff : float, default=1e-4
        Inward back-off ``d`` of the refinement of the component cost searches (Notes of
        :func:`hybrid_family_optimizer`).
    individual_maximum_evaluations : int or None, default=100000
        Evaluation allowance of each independent-design search of step 7, in pattern-search
        evaluations. ``None`` leaves the stopping rules as the only bound.
    compensation_max_iterations : int, default=100
        SLSQP iteration limit of each B-space search of step 4. Both this limit and
        ``compensation_maximum_evaluations`` apply.
    compensation_maximum_evaluations : int, default=3000
        Evaluation allowance of each B-space (propeller) search of step 4: the calls of its
        model in one search (``maximum_evaluations`` of
        :func:`~designoptpy.sso.scipy_compensation_optimizer`; one call per distinct design).
        A call can reuse a stored evaluation of the compensation evaluator, so the base-model
        evaluations are at most this count. An exhausted allowance stops the search; the
        independent check of the compensation evaluator still decides.
    constraint_tolerance : float, default=0.0
        Constraint tolerance of the pattern searches and of the genetic algorithm family runs.
        With 0, a design is feasible only when every constraint value is nonpositive.
    number_metaheuristic_runs : int, default=5
        Independent genetic algorithm runs per component (step 6).
    metaheuristic_population_size : int, default=5
        Genetic algorithm population size.
    metaheuristic_generations : int, default=20
        Largest number of genetic algorithm generations.
    share_metaheuristic_answers : bool, default=False
        Let the genetic algorithm runs of one component (step 6) share the answers of their
        commonality searches and their solved assignments, so a later run repeats no search
        and no cost solve of an earlier run. Both searches are deterministic, so the
        assignments, designs, and costs do not change. The run times of the later runs then
        no longer describe independent runs, which the run-time summary of step 6 reports;
        this is why the default is off. The work counters of the later runs fall too. With
        three runs per component in a small run, step 6 made 94 commonality searches instead
        of 245.
    separable_group_searches : bool, default=False
        Search each group of the family searches of steps 3 and 4 once, and assemble every
        assignment from these group designs, instead of one joint cost search per assignment.
        The family cost is a sum of group costs, and the bounds, the regions, and the hull
        act on each group alone, so the cheapest design of a group does not depend on the
        other groups. Each assembled design still gets the family check. A group search has
        the width of one component instead of the width of all groups, and one search serves
        every assignment with that group. Tradeoff: both searches are local, so the designs
        and costs can differ from the joint search, mostly at the level of the search
        tolerances; a nonconvex group problem can end in another local minimum. The candidate
        records hold the check of the assembled design, not a joint search output. The
        genetic runs of step 6 keep the joint search. On regions of 10 iterations with 100
        samples, the component cost searches of step 3 took about 22 s instead of 47 s, with
        equal or lower costs.
    search_history_limit : int or None, default=None
        Most iteration records that each pattern search of the study keeps in its result: the
        cost searches of steps 3, 4, and 6, the recoveries of step 4, and the
        independent-design searches of step 7. ``None`` keeps every record, each with the
        poll designs, objectives, and violations of one iteration. A small value lowers the
        memory of the result. The search decisions, designs, costs, and evaluation counts do
        not change, and no step reads this history; only the stored diagnostics are shorter.
        In step 3 on regions of 10 iterations with 100 samples, a limit of 1 kept 11 of 1,047
        records.
    workers : int, default=1
        Worker processes of step 2. ``1`` grows the solution spaces of the products one after
        another in this process. A larger value grows them in a process pool, at most one
        process per product. Each product draws from its own stream, so the results do not
        depend on this value. With more workers, the progress block of a product (its start
        and end lines and its SSO records) prints when that product ends, and the search times
        include the contention of the other processes. The total work does not fall. In one
        measurement with 3 iterations of 40 samples per phase, five workers cut step 2 from
        about 15 s to about 8 s, including the start of the processes.

    Raises
    ------
    TypeError
        If ``figures`` is not a :class:`UavFigureOptions` record.
    ValueError
        If a count is not a positive integer, a rate or tolerance is outside its range, or the
        shape definition is unknown.
    """

    random_seed: int | None = 4
    case_figures: bool = True
    create_figures: bool = True
    figures: UavFigureOptions = field(default_factory=UavFigureOptions)
    logging_level: str | None = "info"
    run_optimization: bool = True
    use_compensation: bool = False
    run_commonality_heuristic: bool = True
    run_metaheuristic: bool = True
    feasibility_data_folder: Path | None = None
    battery_voltage: float = 24.0
    maximum_iterations: int = 300
    number_samples: int = 300
    growth_rate: float = 0.01
    target_accepted_fraction: float = 0.8
    minimum_padding: int = 1000
    maximum_padding: int = 10000
    check_redundancy_cadence: int = 5
    shape_definition: ShapeDefinition = "none"
    seed_repair_iterations: int = 60
    seed_repair_maximum_evaluations: int | None = None
    compensation_seed_attempts: int | None = None
    recovery_maximum_evaluations: int = 1000
    family_maximum_evaluations: int | None = None
    commonality_max_iterations: int = 100
    commonality_maximum_evaluations: int = 3000
    refinement_iterations: int = 100
    constraint_backoff: float = 1e-4
    individual_maximum_evaluations: int | None = 100_000
    compensation_max_iterations: int = 100
    compensation_maximum_evaluations: int = 3000
    constraint_tolerance: float = 0.0
    number_metaheuristic_runs: int = 5
    metaheuristic_population_size: int = 5
    metaheuristic_generations: int = 20
    share_metaheuristic_answers: bool = False
    separable_group_searches: bool = False
    search_history_limit: int | None = None
    workers: int = 1

    def __post_init__(self) -> None:
        """Validate the counts, rates, and tolerances.

        No call-time inputs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``figures`` is not a :class:`UavFigureOptions` record.
        ValueError
            If a setting is outside its documented range.
        """
        if not isinstance(self.figures, UavFigureOptions):
            raise TypeError("figures must be a UavFigureOptions record")
        positive = (
            "maximum_iterations",
            "number_samples",
            "check_redundancy_cadence",
            "seed_repair_iterations",
            "recovery_maximum_evaluations",
            "commonality_max_iterations",
            "commonality_maximum_evaluations",
            "refinement_iterations",
            "compensation_max_iterations",
            "compensation_maximum_evaluations",
            "number_metaheuristic_runs",
            "metaheuristic_generations",
            "workers",
        )
        for name in positive:
            if not _is_integer(getattr(self, name), 1):
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "seed_repair_maximum_evaluations",
            "compensation_seed_attempts",
            "family_maximum_evaluations",
            "individual_maximum_evaluations",
            "search_history_limit",
        ):
            value = getattr(self, name)
            if value is not None and not _is_integer(value, 1):
                raise ValueError(f"{name} must be a positive integer or None")
        if not _is_integer(self.metaheuristic_population_size, 2):
            raise ValueError("metaheuristic_population_size must be an integer of at least 2")
        if not (_is_integer(self.minimum_padding, 0) and _is_integer(self.maximum_padding, 0)):
            raise ValueError("padding counts must be nonnegative integers")
        if self.minimum_padding > self.maximum_padding:
            raise ValueError("minimum_padding must not exceed maximum_padding")
        if self.random_seed is not None and not _is_integer(self.random_seed, 0):
            raise ValueError("random_seed must be a nonnegative integer or None")
        if not np.isfinite(self.growth_rate) or self.growth_rate < 0.0:
            raise ValueError("growth_rate must be finite and nonnegative")
        if not 0.0 < self.target_accepted_fraction <= 1.0:
            raise ValueError("target_accepted_fraction must lie in (0, 1]")
        if not np.isfinite(self.battery_voltage) or self.battery_voltage <= 0.0:
            raise ValueError("battery_voltage must be positive and finite")
        for name in ("constraint_tolerance", "constraint_backoff"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        object.__setattr__(
            self,
            "shape_definition",
            parse_choice(
                self.shape_definition,
                ("none", "extremes", "extremes-and-anchors"),
                name="shape_definition",
            ),
        )


#: Small settings of a fast first run: one iteration per SSO phase with ten samples, two
#: metaheuristic runs, an allowance of 50 evaluations for each cost search and each
#: independent-design search, and ten SLSQP iterations per commonality check and refinement.
#: The run shows every step, but its regions are small, so few products can share a design.
FAST_FIRST_RUN: Final[UavFamilyOptions] = UavFamilyOptions(
    maximum_iterations=1,
    number_samples=10,
    number_metaheuristic_runs=2,
    family_maximum_evaluations=50,
    commonality_max_iterations=10,
    refinement_iterations=10,
    individual_maximum_evaluations=50,
)


@dataclass(frozen=True, slots=True, eq=False)
class HybridSearchOutput(ImmutableArrayRecord):
    """Store both phases of one hybrid cost search and the check of their designs.

    Attributes
    ----------
    search : PatternSearchResult
        Pattern-search phase on the original constraints.
    refinement : OptimizationResult or None
        SLSQP refinement on the tightened problem; ``None`` when no refinement ran.
    search_passed, refinement_passed : bool
        Whether the design of each phase passed the exact check: inside the bounds, every
        inequality at most ``constraint_tolerance``, and a finite cost.
    returned_phase : {"search", "refinement", "none"}
        Phase whose design the search returned; ``"none"`` when neither design passed. The
        search then returns the pattern-search design, which the family check rejects.
    """

    search: PatternSearchResult = field(metadata={"immutable": "opaque"})
    refinement: OptimizationResult | None = field(metadata={"immutable": "opaque"})
    search_passed: bool
    refinement_passed: bool
    returned_phase: ReturnedPhase


@dataclass(frozen=True, slots=True, eq=False)
class ComponentFamily(ImmutableArrayRecord):
    """Store the family search of one component type.

    Attributes
    ----------
    name : str
        Component name.
    regions : tuple or ndarray
        Solution spaces of the products: candidate regions (component and compensation
        searches) or the box array of shape ``(2, width, n_products)`` (box search).
    validation : CommonalityValidationResult or None
        Feasible (witnessed), failed (certified infeasible), and unresolved commonality
        patterns; ``None`` for the box search, which intersects intervals exactly.
    result : ExhaustiveFamilyResult
        Cost search of every assignment, with verification evidence.
    elapsed_seconds : float
        Run time of the family search of this component.
    """

    name: ComponentName
    regions: tuple[RegionQuery, ...] | FloatArray = field(metadata={"immutable": "opaque"})
    validation: CommonalityValidationResult | None
    result: ExhaustiveFamilyResult = field(metadata={"immutable": "opaque"})
    elapsed_seconds: float

    @property
    def finite_candidates(self) -> tuple[FamilyOptimizationCandidate, ...]:
        """Return the assignments with a verified design and a finite cost, in search order.

        No call-time inputs.

        Returns
        -------
        tuple of FamilyOptimizationCandidate
            Candidates whose optimization holds a design and a finite cost.
        """
        return tuple(
            candidate
            for candidate in self.result.candidates
            if candidate.optimization.design is not None
            and np.isfinite(candidate.optimization.cost)
        )

    def cheapest(self, *, unshared: bool = False) -> FamilyOptimizationCandidate | None:
        """Return the cheapest finite assignment, or ``None`` when none exists.

        Parameters
        ----------
        unshared : bool, default=False
            Consider only the assignment in which every product has its own design.

        Returns
        -------
        FamilyOptimizationCandidate or None
            Lowest-cost finite candidate; equal costs keep the earlier one.
        """
        candidates = [
            candidate
            for candidate in self.finite_candidates
            if not unshared
            or candidate.assignment.number_of_groups == len(candidate.assignment.groups)
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda candidate: candidate.optimization.cost)


@dataclass(frozen=True, slots=True, eq=False)
class FamilySearch(ImmutableArrayRecord):
    """Store the family search of every component type of one kind of solution space.

    Attributes
    ----------
    kind : {"box", "component", "compensation"}
        Kind of the solution spaces.
    components : tuple of ComponentFamily
        One family search per component, in design-column order.
    """

    kind: FamilyKind
    components: tuple[ComponentFamily, ...]


@dataclass(frozen=True, slots=True, eq=False)
class ProductSolutionSpaces(ImmutableArrayRecord):
    """Store the box and the component solution space of one product (step 2).

    Attributes
    ----------
    box : BoxOptimizationResult
        Box search with its iteration records.
    component : ComponentOptimizationResult
        Component search with planar trimming, one region per component.
    box_seconds, component_seconds : float
        Run time of each search.
    """

    box: BoxOptimizationResult = field(metadata={"immutable": "opaque"})
    component: ComponentOptimizationResult = field(metadata={"immutable": "opaque"})
    box_seconds: float
    component_seconds: float


def component_hull_rows(
    component: ComponentName,
    lower: FloatArray,
    upper: FloatArray,
    *,
    data_folder: Path | None = None,
    feasibility_tolerance: float = 1e-6,
) -> tuple[FloatArray, FloatArray]:
    """Return facet rows ``A @ x <= b`` that every design accepted by a component hull meets.

    Each facet with point ``p`` and inward unit normal ``n`` gives the row
    ``-n @ x <= -n @ p + m + feasibility_tolerance``. The family searches pass these rows to the
    linear-program test of :func:`~designoptpy.sso.family.find_common_design`
    (``physical_linear_inequalities``), so that test includes the hull.

    Parameters
    ----------
    component : {"motor", "frame", "esc", "battery", "propeller"}
        Component type.
    lower, upper : ndarray of shape (width,)
        Finite design bounds of the component coordinates.
    data_folder : pathlib.Path, optional
        Catalogue folder; ``None`` uses the adjacent snapshots.
    feasibility_tolerance : float, default=1e-6
        Nonnegative allowance of the hull residual in the family check.

    Returns
    -------
    matrix : ndarray of shape (n_facets, width)
        Row coefficients ``-n``.
    right_hand_side : ndarray of shape (n_facets,)
        Right-hand sides ``-n @ p + m + feasibility_tolerance``.

    Notes
    -----
    The hull check accepts a design ``x`` when ``-(x - p) @ n - t <= feasibility_tolerance``
    for every facet. Its automatic tolerance ``t`` bounds the rounding of the projection; it is
    at most about ``10 * eps * |n| @ (xmax + |p| + w)`` for these widths. Here ``xmax`` is the
    largest coordinate magnitude of the bounds and ``w`` the coordinate range of the facet
    points. The outward move ``m = 1e-12 * (|n| @ (xmax + w) + |n| @ |p|)`` is more than 100
    times that bound. Every accepted design therefore meets the rows, and the rows are an outer
    description of the hull. This keeps the emptiness certificate of the linear program valid.
    The hull check stays the check of every witness.
    """
    points, normals = component_hull_facets(component, data_folder=data_folder)
    hull_width = np.ptp(points, axis=0)
    magnitude = np.maximum(np.abs(lower), np.abs(upper))
    outward_move = 1e-12 * (
        np.abs(normals) @ (magnitude + hull_width) + np.sum(np.abs(normals) * np.abs(points), 1)
    )
    allowance = feasibility_tolerance * np.linalg.norm(normals, axis=1)
    right_hand_side = -np.sum(points * normals, axis=1) + outward_move + allowance
    return np.array(-normals, dtype=np.float64), right_hand_side


def hull_constraint(
    component: ComponentName, *, data_folder: Path | None = None
) -> Callable[[FloatArray], FloatArray]:
    """Return the hull residual of one component design as a family constraint function.

    Parameters
    ----------
    component : {"motor", "frame", "esc", "battery", "propeller"}
        Component type.
    data_folder : pathlib.Path, optional
        Catalogue folder; ``None`` uses the adjacent snapshots.

    Returns
    -------
    callable
        ``constraint(block)`` maps one component design of shape ``(width,)`` with positive
        finite values to a residual array of shape ``(1,)``: the largest hull facet deficit.
        A nonpositive value lies inside the hull.

    Notes
    -----
    The function loads the facets once (:func:`~quadrotor_uav.component_hull_facets`), and
    every call of the constraint reuses them. The family searches call the constraint with
    one row at a time, so the file check per call of the model functions would be most of
    its cost. The constraint therefore does not detect a catalogue file that changes during
    the run; a missing or invalid catalogue raises when this function runs.
    """
    facets = component_hull_facets(component, data_folder=data_folder)

    def constraint(block: FloatArray) -> FloatArray:
        """Return the hull deficit of one component design.

        Parameters
        ----------
        block : FloatArray
            Positive finite component design, shape ``(width,)``.

        Returns
        -------
        FloatArray
            Largest facet deficit, shape ``(1,)``; nonpositive inside the hull.
        """
        return component_physical_feasibility(
            component, np.asarray(block, dtype=np.float64)[None, :], hull=facets
        )

    return constraint


def assignment_cost(
    design: FloatArray,
    assignment: AssignmentScheme,
    *,
    component: QuadrotorComponent,
    units: FloatArray,
    exponent: float,
    complexity_cost: float,
) -> float:
    """Return the production and complexity cost of one component assignment.

    Parameters
    ----------
    design : ndarray of shape (n_groups * width,)
        Group designs side by side, in group-label order; positive finite values.
    assignment : AssignmentScheme
        Group label of each product; equal labels share one design.
    component : QuadrotorComponent
        Component type: its unit cost and its demand per aircraft.
    units : ndarray of shape (n_products,)
        Production volume of each product.
    exponent : float
        Economies-of-scale exponent ``e``.
    complexity_cost : float
        Cost of each distinct design.

    Returns
    -------
    float
        ``sum over groups of n * c(x) * n**e`` plus ``complexity_cost`` times the number of
        groups.

    Notes
    -----
    The demand ``n`` of a group is the component demand per aircraft times the summed volume of
    its products. Sharing raises the demand of a design and lowers its unit cost
    (economies of scale); each distinct design adds the complexity cost.

    One call of the cost fit prices the blocks of every group with a positive demand; the fits
    act on each row alone. The group terms are then added in group order.
    """
    groups = np.asarray(assignment.groups)
    width = len(component.indices)
    blocks = np.asarray(design, dtype=np.float64).reshape(assignment.number_of_groups, width)
    demands = [
        component.demand * float(np.sum(units[groups == group]))
        for group in range(assignment.number_of_groups)
    ]
    priced = [group for group, demand in enumerate(demands) if demand > 0.0]
    unit_costs = component.cost(blocks[priced])
    total = complexity_cost * assignment.number_of_groups
    for group, unit_cost in zip(priced, unit_costs, strict=True):
        demand = demands[group]
        total += demand * float(unit_cost) * demand**exponent
    return float(total)


def _batch(
    function: Callable[[FloatArray], FloatArray] | None,
) -> Callable[[FloatArray], FloatArray] | None:
    """Return a row-batch version of a one-design residual function.

    Parameters
    ----------
    function : callable or None
        Residual function of one design vector; ``None`` passes through.

    Returns
    -------
    callable or None
        Function of a design matrix ``(n, d)`` that stacks the residual rows, or ``None``.
    """
    if function is None:
        return None

    def batched(points: FloatArray) -> FloatArray:
        """Stack the residuals of each design row.

        Parameters
        ----------
        points : FloatArray
            Design matrix of shape ``(n_samples, d)``.

        Returns
        -------
        FloatArray
            Residual matrix of shape ``(n_samples, n_residuals)``.
        """
        return np.vstack([np.atleast_1d(function(point)) for point in points])

    return batched


def budgeted_score_search(
    objective: Callable[[FloatArray], float],
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    equality_constraint: Callable[[FloatArray], FloatArray] | None = None,
    *,
    maximum_iterations: int = 100,
    maximum_evaluations: int | None = None,
) -> SubproblemResult:
    """Minimize the score of a commonality check with SLSQP inside an evaluation allowance.

    The function has the signature of :class:`~designoptpy.sso.family.BoundedOptimizer`, so
    :class:`~designoptpy.sso.family.CommonDesignOptions` takes it as ``score_optimizer``. It
    minimizes ``objective`` from ``initial_design`` inside the bounds, subject to
    ``constraint(x) <= 0`` and ``equality_constraint(x) = 0``, with SciPy Sequential Least
    Squares Programming (SLSQP). The point adapter :func:`~designoptpy.point.scipy_minimize`
    runs SLSQP, so the evaluation allowance of the point solvers
    (:class:`~designoptpy.point.EvaluationBudget`) bounds the work.

    Parameters
    ----------
    objective : callable
        Score of one design vector; a finite real number.
    initial_design : ndarray of shape (d,)
        Start inside the bounds.
    lower_bounds, upper_bounds : ndarray of shape (d,)
        Finite bounds with ``lower <= upper``.
    constraint : callable or None
        Inequality residuals of one design; nonpositive values are feasible.
    equality_constraint : callable or None, default=None
        Equality residuals of one design; zero is feasible.
    maximum_iterations : int, default=100
        SLSQP iteration limit (``maxiter``), a positive integer; 100 is the SLSQP default.
    maximum_evaluations : int or None, default=None
        Most objective and constraint callback rows of the search, a positive integer. Each
        inequality and equality callback counts its own rows. ``None`` sets no allowance.

    Returns
    -------
    SubproblemResult
        Proposed design, its objective value ``objective(design)``, and the
        :class:`~designoptpy.point.OptimizationResult` of the adapter as ``output``. A
        nonfinite design gives ``design=None`` and an infinite cost, as
        :func:`~designoptpy.sso.family.scipy_bounded_optimizer` does. An exhausted allowance
        gives the status ``MAX_EVALUATIONS`` and the last accepted SLSQP iterate (or the
        start). The commonality workflow checks the proposal; the status is no evidence.

    Raises
    ------
    ValueError
        If ``maximum_iterations`` is not a positive integer, if ``maximum_evaluations`` is not
        ``None`` or a positive integer, or if the start lies outside the bounds.

    Notes
    -----
    SciPy receives the same objective and inequality values as in a direct call of
    :func:`~designoptpy.sso.family.scipy_bounded_optimizer` with ``options={"maxiter": N}``,
    and both calls use the finite differences of SciPy. So SLSQP follows the same path and
    returns the same design. The adapter adds rows that the direct call does not request:
    the objective and the constraint residuals at the start, and the feasibility check of the
    returned design. These rows count toward the allowance. The first-order stationarity
    check of the adapter is off (``StationarityOptions(verify=False)``), so it adds no rows.
    The adapter rejects a nonfinite objective value; the score objective of the commonality
    workflow is finite by construction.

    An exhausted allowance stops the local search. It proves neither that no common design
    exists nor that the returned design has the best score; the independent check of the
    commonality workflow still decides.

    Limit: :class:`~designoptpy.sso.family.CommonDesignOptions` runs its early linear-program
    test (``linear_program_before_score_search``, also with ``accept_linear_program_witness``)
    only with the default ``scipy_bounded_optimizer``. A caller who sets it together with this
    score search gets no early test. The study sets neither, so nothing changes there.
    """
    if not _is_integer(maximum_iterations, 1):
        raise ValueError("maximum_iterations must be a positive integer")
    if maximum_evaluations is not None and not _is_integer(maximum_evaluations, 1):
        raise ValueError("maximum_evaluations must be a positive integer or None")

    def batch_objective(points: FloatArray) -> FloatArray:
        """Return the score of each design row.

        Parameters
        ----------
        points : FloatArray
            Design matrix of shape ``(n_samples, d)``.

        Returns
        -------
        FloatArray
            Score of each row, shape ``(n_samples,)``.
        """
        return np.array([objective(point) for point in points], dtype=np.float64)

    problem = OptimizationProblem(
        objective=batch_objective,
        initial_design=np.asarray(initial_design, dtype=np.float64),
        bounds=Bounds(
            np.asarray(lower_bounds, dtype=np.float64), np.asarray(upper_bounds, dtype=np.float64)
        ),
        constraints=None
        if constraint is None and equality_constraint is None
        else NonlinearConstraints(
            inequality=_batch(constraint), equality=_batch(equality_constraint)
        ),
        evaluation_budget=None
        if maximum_evaluations is None
        else EvaluationBudget(total=int(maximum_evaluations)),
        name="commonality score search",
    )
    result = scipy_minimize(
        problem,
        options=ScipyMinimizeOptions(
            method="SLSQP",
            scipy_options={"maxiter": int(maximum_iterations)},
            stationarity=StationarityOptions(verify=False),
        ),
    )
    design = np.asarray(result.point, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(design)):
        return SubproblemResult(None, np.inf, result)
    return SubproblemResult(design, float(objective(design)), result)


def hybrid_family_optimizer(
    objective: Callable[[FloatArray], float],
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    equality_constraint: Callable[[FloatArray], FloatArray] | None = None,
    *,
    max_evaluations: int | None = None,
    constraint_tolerance: float = 0.0,
    refine: bool = True,
    constraint_backoff: float = 0.0,
    refinement_iterations: int = 100,
    history_limit: int | None = None,
) -> SubproblemResult:
    """Minimize a cost by pattern search, refine it with SLSQP, and return the better design.

    The function has the signature of :class:`~designoptpy.sso.family.BoundedOptimizer`, so the
    family searches can call it. It runs three steps:

    1. Pattern search minimizes the cost from ``initial_design`` on the original bounds and
       constraints, with the constraint tolerance ``constraint_tolerance``.
    2. SLSQP (sequential least squares programming) refines the pattern-search design on a
       tightened problem: every inequality ``c(x)`` must meet ``c(x) + d <= 0`` and every
       coordinate ``lb + s <= x <= ub - s``, with the back-off ``d = constraint_backoff`` and
       ``s = min(d, 1/2) * (ub - lb)``. A back-off of 1/2 or more collapses each bound pair to
       its midpoint instead of inverting it. The SLSQP tolerance is ``d / 10`` (``1e-6`` for
       ``d = 0``). The
       refinement returns its best feasible iterate (``return_best_feasible``).
    3. It checks both designs exactly against the original problem: inside the bounds, every
       inequality at most ``constraint_tolerance``, every equality within it, and a finite
       cost. It returns the cheaper design that passes; equal costs return the refinement.

    Parameters
    ----------
    objective : callable
        Cost of one design vector.
    initial_design : ndarray of shape (d,)
        Start inside the bounds.
    lower_bounds, upper_bounds : ndarray of shape (d,)
        Finite bounds with ``lower <= upper``.
    constraint : callable or None
        Inequality residuals of one design; nonpositive values are feasible.
    equality_constraint : callable or None, default=None
        Equality residuals of one design; zero is feasible.
    max_evaluations : int or None, default=None
        Objective-evaluation allowance of the pattern search. ``None`` leaves its stopping
        rules (mesh tolerance ``1e-6`` and ``100 * d`` iterations) as the only bound.
    constraint_tolerance : float, default=0.0
        Constraint tolerance of the pattern search and of the exact check.
    refine : bool, default=True
        Run the SLSQP refinement.
    constraint_backoff : float, default=0.0
        Inward back-off ``d`` of the refinement; finite and nonnegative. The bound pairs move
        inward by at most half their width (step 2).
    refinement_iterations : int, default=100
        SLSQP iteration limit.
    history_limit : int or None, default=None
        Most iteration records that the pattern-search result keeps (the latest ones).
        ``None`` keeps every record. The search decisions, the design, and the evaluation
        counts do not depend on it.

    Returns
    -------
    SubproblemResult
        Returned design, its cost, and a :class:`HybridSearchOutput` as ``output``. The family
        workflow checks the design again and keeps its start unless the design passes and costs
        strictly less.

    Raises
    ------
    ValueError
        ``constraint_backoff`` is negative or not finite.

    Notes
    -----
    The cheapest design of an assignment often lies on a region boundary, where a region score
    is zero. SLSQP accepts a violation up to its tolerance, so on the original problem it can
    stop slightly outside the region, and the exact check rejects that design. On the tightened
    problem, a design that SLSQP accepts meets each original inequality with a margin of at
    least ``0.9 * d``, and it keeps the bound back-off ``s``. It therefore passes the exact
    check. The bound back-off follows the width of each coordinate, because the coordinates
    span four orders of magnitude. Tradeoff: the refined design lies inside the boundary by
    about its back-offs, so it can cost slightly more than a design on the boundary; to first
    order, the extra cost is each back-off times its Lagrange multiplier. The box searches use
    ``d = 0``.

    Pattern search is local and derivative-free. It polls the coordinate directions on an
    adaptive mesh relative to the bounds, and it prefers feasible improvements. A start that
    passes the check is a feasible start.
    """
    if not np.isfinite(constraint_backoff) or constraint_backoff < 0.0:
        raise ValueError("constraint_backoff must be finite and nonnegative")
    start = np.asarray(initial_design, dtype=np.float64)
    lower = np.asarray(lower_bounds, dtype=np.float64)
    upper = np.asarray(upper_bounds, dtype=np.float64)
    dimension = start.size

    def batch_objective(points: FloatArray) -> FloatArray:
        """Return the cost of each design row.

        Parameters
        ----------
        points : FloatArray
            Design matrix of shape ``(n_samples, d)``.

        Returns
        -------
        FloatArray
            Cost of each row, shape ``(n_samples,)``.
        """
        return np.array([objective(point) for point in points], dtype=np.float64)

    def passes(design: FloatArray) -> tuple[bool, float]:
        """Check one design exactly against the original problem.

        Parameters
        ----------
        design : FloatArray
            Candidate design of shape ``(d,)``.

        Returns
        -------
        tuple of (bool, float)
            Whether the design passes, and its cost (``inf`` when it does not).
        """
        if not np.all(np.isfinite(design)) or np.any(design < lower) or np.any(design > upper):
            return False, np.inf
        if constraint is not None and np.any(constraint(design) > constraint_tolerance):
            return False, np.inf
        if equality_constraint is not None and np.any(
            np.abs(equality_constraint(design)) > constraint_tolerance
        ):
            return False, np.inf
        cost = float(objective(design))
        return bool(np.isfinite(cost)), cost

    # Step 1: pattern search on the original problem.
    search_problem = OptimizationProblem(
        objective=batch_objective,
        initial_design=start,
        bounds=Bounds(lower, upper),
        constraints=None
        if constraint is None and equality_constraint is None
        else NonlinearConstraints(
            inequality=_batch(constraint),
            equality=_batch(equality_constraint),
            tolerance=constraint_tolerance,
        ),
        name="assignment cost search",
    )
    search = pattern_search(
        search_problem,
        options=PatternSearchOptions(
            max_iterations=100 * dimension,
            max_evaluations=_UNLIMITED_EVALUATIONS if max_evaluations is None else max_evaluations,
            history_limit=history_limit,
        ),
    )
    search_design = np.asarray(search.point, dtype=np.float64).reshape(-1)
    search_passed, search_cost = passes(search_design)

    # Step 2: SLSQP refinement on the tightened problem.
    refinement: OptimizationResult | None = None
    refinement_passed, refinement_cost = False, np.inf
    refinement_design = search_design
    if refine and dimension:
        shift = min(constraint_backoff, 0.5) * (upper - lower)
        tight_lower, tight_upper = lower + shift, upper - shift
        # Near a back-off of 1/2, rounding can cross the two bounds; they then collapse to the
        # midpoint, as the documented semantics state.
        crossed = tight_lower > tight_upper
        middle = (lower + upper) / 2.0
        tight_lower = np.where(crossed, middle, tight_lower)
        tight_upper = np.where(crossed, middle, tight_upper)
        tightened = None if constraint is None else _shifted(constraint, constraint_backoff)
        refinement_problem = OptimizationProblem(
            objective=batch_objective,
            initial_design=np.clip(search_design, tight_lower, tight_upper),
            bounds=Bounds(tight_lower, tight_upper),
            constraints=None
            if tightened is None and equality_constraint is None
            else NonlinearConstraints(
                inequality=_batch(tightened),
                equality=_batch(equality_constraint),
                tolerance=constraint_backoff / 10.0 if constraint_backoff > 0.0 else 1e-6,
            ),
            name="assignment cost refinement",
        )
        solved = solve(
            refinement_problem,
            "scipy-minimize",
            options=ScipyMinimizeOptions(
                method="SLSQP", scipy_options={"maxiter": refinement_iterations}
            ),
            return_best_feasible=True,
        )
        if not isinstance(solved, OptimizationResult):
            raise TypeError("the SLSQP refinement must return a scalar optimization result")
        refinement = solved
        refinement_design = np.asarray(refinement.point, dtype=np.float64).reshape(-1)
        refinement_passed, refinement_cost = passes(refinement_design)

    # Step 3: return the cheaper design that passes the exact check.
    phase: ReturnedPhase = "none"
    design, cost = search_design, float(search.objective_value)
    if search_passed:
        phase, cost = "search", search_cost
    if refinement_passed and refinement_cost <= (search_cost if search_passed else np.inf):
        phase, design, cost = "refinement", refinement_design, refinement_cost
    output = HybridSearchOutput(search, refinement, search_passed, refinement_passed, phase)
    return SubproblemResult(design, cost if np.isfinite(cost) else np.inf, output)


def _shifted(
    function: Callable[[FloatArray], FloatArray], backoff: float
) -> Callable[[FloatArray], FloatArray]:
    """Return ``function(x) + backoff``: the tightened inequalities of the refinement.

    Parameters
    ----------
    function : callable
        Inequality residuals of one design.
    backoff : float
        Nonnegative inward back-off.

    Returns
    -------
    callable
        Shifted residual function; nonpositive values keep the margin ``backoff``.
    """

    def shifted(design: FloatArray) -> FloatArray:
        """Return the residuals of one design plus the back-off.

        Parameters
        ----------
        design : FloatArray
            Design vector.

        Returns
        -------
        FloatArray
            Shifted residuals.
        """
        return np.asarray(function(design), dtype=np.float64) + backoff

    return shifted


def qualify_seeds(
    problem: UavProblem,
    evaluators: Sequence[MappingEvaluator],
    settings: UavFamilyOptions,
) -> tuple[UavSeedSearchResult, ...]:
    """Check the stored design of each product and repair a design that fails (step 1).

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the stored starting designs.
    evaluators : sequence of MappingEvaluator
        Deficit evaluator of each product (:func:`~uav_seed_search.uav_variant_evaluator`).
    settings : UavFamilyOptions
        Study settings; ``seed_repair_iterations`` and ``seed_repair_maximum_evaluations``
        limit each phase I repair.

    Returns
    -------
    tuple of UavSeedSearchResult
        One search per product with exactly one seed.

    Raises
    ------
    UavFamilyError
        If a stored design does not qualify after its repair. All seeds are checked before any
        solution space search runs.

    Notes
    -----
    The phase I repair minimizes the largest requirement deficit ``s`` subject to
    ``g_i(x) <= s`` (:func:`~uav_seed_search.repair_seed`). A result with ``s < 0`` meets every
    requirement with the margin ``-s``. Only the independent check qualifies a seed.
    """
    repair = functools.partial(
        repair_seed,
        options=ScipyMinimizeOptions(
            method="SLSQP", scipy_options={"maxiter": settings.seed_repair_iterations}
        ),
        maximum_evaluations=settings.seed_repair_maximum_evaluations,
    )
    searches: list[UavSeedSearchResult] = []
    for variant, name in enumerate(problem.variant_names):
        search = uav_seed_search(
            evaluators[variant],
            problem.design_lower,
            problem.design_upper,
            maximum_attempts=1,
            number_seeds=1,
            initial_samples=problem.initial_designs[variant : variant + 1],
            repair=repair,
        )
        if not search.complete:
            raise UavFamilyError(f"no qualified seed was found for product {name}")
        searches.append(search)
    return tuple(searches)


def sso_options(
    settings: UavFamilyOptions, *, save_evaluation_metadata: bool = False
) -> tuple[BoxSsoOptions, ComponentSsoOptions]:
    """Return the box and component SSO settings of the study (steps 2 and 4).

    Parameters
    ----------
    settings : UavFamilyOptions
        Study settings: iterations, samples, growth, padding, and planar trimming.
    save_evaluation_metadata : bool, default=False
        Keep the evaluation metadata of each iteration. The compensation study needs it for
        its evaluation counts.

    Returns
    -------
    box, component : tuple of (BoxSsoOptions, ComponentSsoOptions)
        Settings of the box and the component searches.

    Notes
    -----
    Both phases run a fixed number of iterations with an adaptive growth rate. The Omega2
    requirement space (the library default) accepts good designs and counts physically
    feasible designs as useful. Leanness after every iteration (the library default) removes
    geometry without useful evaluated support. Trimming uses one pass
    (``TrimmingPasses.SINGLE``) in the ascending and the descending order of the requirement
    scores. The component searches trim with planes (:class:`~designoptpy.sso.PlanarRegion`),
    use padding rows, and do not reuse the samples of earlier iterations. These are selected
    policies of the study, not calibrated optima.
    """
    box = BoxSsoOptions(
        number_samples=settings.number_samples,
        maximum_exploration_iterations=settings.maximum_iterations,
        maximum_consolidation_iterations=settings.maximum_iterations,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        adaptive_growth=True,
        growth_rate=settings.growth_rate,
        target_accepted_fraction=settings.target_accepted_fraction,
        trimming_passes=TrimmingPasses.SINGLE,
        logging_level=settings.logging_level,
    )
    component = ComponentSsoOptions(
        number_samples=settings.number_samples,
        maximum_exploration_iterations=settings.maximum_iterations,
        maximum_consolidation_iterations=settings.maximum_iterations,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        adaptive_growth=True,
        growth_rate=settings.growth_rate,
        target_accepted_fraction=settings.target_accepted_fraction,
        trimming_passes=TrimmingPasses.SINGLE,
        logging_level=settings.logging_level,
        candidate_factories=functools.partial(
            PlanarRegion,
            check_redundancy_cadence=settings.check_redundancy_cadence,
            shape_definition=settings.shape_definition,
        ),
        use_padding=True,
        minimum_padding=settings.minimum_padding,
        maximum_padding=settings.maximum_padding,
        shape_samples_useful_exploration=False,
        shape_samples_useful_consolidation=False,
        reuse_previous_samples=False,
        save_evaluation_metadata=save_evaluation_metadata,
    )
    return box, component


def component_layout(names: Sequence[ComponentName]) -> ComponentLayout:
    """Return the component layout of consecutive component types.

    Parameters
    ----------
    names : sequence of ComponentName
        Consecutive component types, starting at the motor.

    Returns
    -------
    ComponentLayout
        One zero-based index array per component, over the coordinates of these components.
    """
    indices = tuple(np.array(QUADROTOR_COMPONENTS[name].indices) for name in names)
    return ComponentLayout(indices, dimension=int(sum(index.size for index in indices)))


def unit_stream(entropy: int, *key: int) -> np.random.Generator:
    """Return the random generator of one independent unit of the study.

    Parameters
    ----------
    entropy : int
        Nonnegative entropy of the run: ``random_seed``, or the operating-system entropy that
        :class:`numpy.random.SeedSequence` drew for ``random_seed=None``.
    *key : int
        Nonnegative identity of the unit. Step 2 uses ``(SOLUTION_SPACE_STREAM, product)``,
        and step 6 uses ``(METAHEURISTIC_STREAM, component, run)``. The stream of a run does
        not depend on the number of runs per component.

    Returns
    -------
    numpy.random.Generator
        New generator whose stream depends only on ``entropy`` and ``key``.

    Notes
    -----
    :class:`numpy.random.SeedSequence` mixes the entropy with the spawn key, so units with
    different keys get independent streams. The study stream of the run has the empty key, so
    no unit shares it. A stream that depends only on the seed and the unit identity does not
    depend on the order in which the units run. A process pool therefore gives the same
    result as the serial loop.
    """
    return np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=key))


def grow_solution_spaces(
    problem: UavProblem,
    evaluators: Sequence[MappingEvaluator],
    seeds: FloatArray,
    settings: UavFamilyOptions,
    entropy: int,
    *,
    on_product: Callable[[int, ProductSolutionSpaces], None] | None = None,
) -> tuple[ProductSolutionSpaces, ...]:
    """Grow a box and a component solution space around the seed of each product (step 2).

    Parameters
    ----------
    problem : UavProblem
        Product definitions and design bounds.
    evaluators : sequence of MappingEvaluator
        Deficit evaluator of each product. With ``settings.workers > 1`` each evaluator must
        pickle, as the evaluators of :func:`~uav_seed_search.uav_variant_evaluator` do.
    seeds : ndarray of shape (n_products, 13)
        Qualified seed of each product.
    settings : UavFamilyOptions
        Study settings (:func:`sso_options`), including ``workers``.
    entropy : int
        Entropy of the run (:func:`unit_stream`). Product ``p`` draws from
        ``unit_stream(entropy, SOLUTION_SPACE_STREAM, p)``.
    on_product : callable or None, default=None, keyword-only
        Called in this process as ``on_product(index, product)`` with the zero-based product
        index after each product finished: in product order without workers, in completion
        order with them. :func:`run` writes the checkpoint of the product there.

    Returns
    -------
    tuple of ProductSolutionSpaces
        Box and component search of each product in product order, with run times.

    Notes
    -----
    SSO grows a region of good designs around the seed. Exploration grows the region;
    consolidation removes the bad designs that sampling finds in it. A box solution space is a
    product of coordinate intervals. A component solution space bounds each component in its
    own coordinates, so a product can accept more component designs. The component regions are
    cut by planes (planar trimming). A plane is redundant when the other planes already exclude
    everything it excludes; the regions check their planes for redundancy at every
    ``check_redundancy_cadence``-th update that adds cuts.

    No search reads the result of another search, and each product draws from its own stream.
    The products are therefore independent units. With ``settings.workers > 1``, a process
    pool runs them, and each process returns the result and the progress text of its product.
    The progress text holds the printed lines, the warnings, and, when the root logger of this
    process has a handler, the log records in the :data:`logging.BASIC_FORMAT` layout. This
    function prints the text of a product when its process ends.
    """
    design_space = Box(problem.design_lower, problem.design_upper)
    names = problem.variant_names
    streams = [unit_stream(entropy, SOLUTION_SPACE_STREAM, index) for index in range(len(names))]
    if settings.workers == 1:
        products: list[ProductSolutionSpaces] = []
        for variant, name in enumerate(names):
            product = _product_solution_spaces(
                evaluators[variant], seeds[variant], design_space, name, settings, streams[variant]
            )
            if on_product is not None:
                on_product(variant, product)
            products.append(product)
        return tuple(products)
    root = logging.getLogger()
    log_level = root.getEffectiveLevel() if root.handlers else None
    spaces: dict[int, ProductSolutionSpaces] = {}
    with ProcessPoolExecutor(max_workers=min(settings.workers, len(names))) as pool:
        futures = {
            pool.submit(
                _run_with_captured_progress,
                log_level,
                _product_solution_spaces,
                evaluators[variant],
                seeds[variant],
                design_space,
                name,
                settings,
                streams[variant],
            ): variant
            for variant, name in enumerate(names)
        }
        for future in as_completed(futures):
            product, progress = future.result()
            print(progress, end="", flush=True)
            spaces[futures[future]] = product
            if on_product is not None:
                on_product(futures[future], product)
    return tuple(spaces[variant] for variant in range(len(names)))


def _product_solution_spaces(
    evaluator: MappingEvaluator,
    seed: FloatArray,
    design_space: Box,
    name: str,
    settings: UavFamilyOptions,
    rng: np.random.Generator,
) -> ProductSolutionSpaces:
    """Grow the box and then the component solution space of one product (one unit of step 2).

    Parameters
    ----------
    evaluator : MappingEvaluator
        Deficit evaluator of the product.
    seed : ndarray of shape (13,)
        Qualified seed of the product.
    design_space : Box
        Design bounds of the study.
    name : str
        Product name of the progress lines.
    settings : UavFamilyOptions
        Study settings (:func:`sso_options`).
    rng : numpy.random.Generator
        Stream of the product; the box search draws from it first.

    Returns
    -------
    ProductSolutionSpaces
        Box and component search of the product, with run times.
    """
    box_options, component_options = sso_options(settings)
    started = time.perf_counter()
    print(f"Box solution space of {name}: started.", flush=True)
    box = optimize_box(evaluator, seed, design_space, options=box_options, rng=rng)
    box_seconds = time.perf_counter() - started
    print(f"Box solution space of {name}: {box_seconds:.1f} s.", flush=True)
    started = time.perf_counter()
    print(f"Component solution space of {name}: started.", flush=True)
    component = optimize_components(
        evaluator,
        seed,
        design_space,
        component_layout(COMPONENT_NAMES),
        options=component_options,
        rng=rng,
    )
    component_seconds = time.perf_counter() - started
    print(f"Component solution space of {name}: {component_seconds:.1f} s.", flush=True)
    return ProductSolutionSpaces(box, component, box_seconds, component_seconds)


def _run_with_captured_progress[T](
    log_level: int | None, task: Callable[..., T], *arguments: object
) -> tuple[T, str]:
    """Run one unit of the study in a worker process and keep its progress text.

    Parameters
    ----------
    log_level : int or None
        Level of the root logger of the parent process, or ``None`` when that logger has no
        handler. With a level, the log records of the task join the progress text.
    task : callable
        Module-level function of one unit, called as ``task(*arguments)``.
    *arguments : object
        Picklable arguments of ``task``.

    Returns
    -------
    tuple
        The result of ``task`` and the text that it printed, warned, and logged.

    Notes
    -----
    A worker process does not share the console capture of a run archive, and its records
    would interleave with those of the other workers. The parent prints the returned text as
    one block, so the run archive records it and each block stays readable.
    """
    buffer = io.StringIO()
    root = logging.getLogger()
    handler: logging.Handler | None = None
    if log_level is not None:
        handler = logging.StreamHandler(buffer)
        handler.setFormatter(logging.Formatter(logging.BASIC_FORMAT))
        root.addHandler(handler)
        root.setLevel(log_level)
    try:
        with redirect_stdout(buffer), redirect_stderr(buffer):
            result = task(*arguments)
    finally:
        if handler is not None:
            root.removeHandler(handler)
    return result, buffer.getvalue()


def _cost_function(
    problem: UavProblem, name: ComponentName, members: Sequence[int] | None = None
) -> Callable[[FloatArray, AssignmentScheme], float]:
    """Return the assignment cost function of one component type.

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the cost parameters.
    name : ComponentName
        Component type.
    members : sequence of int or None, default=None
        Zero-based products whose assignments the function prices, in this order. ``None``
        prices assignments of every product.

    Returns
    -------
    callable
        ``cost(design, assignment)``; see :func:`assignment_cost`.
    """
    index = COMPONENT_NAMES.index(name)
    return functools.partial(
        assignment_cost,
        component=QUADROTOR_COMPONENTS[name],
        units=problem.number_units if members is None else problem.number_units[list(members)],
        exponent=problem.economies_of_scale_factor,
        complexity_cost=float(problem.complexity_cost[index]),
    )


def assembled_group_designs(
    objective: Callable[[FloatArray], float],
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    equality_constraint: Callable[[FloatArray], FloatArray] | None = None,
) -> SubproblemResult:
    """Return the start design as the proposal of an assignment (separable group searches).

    The function has the signature of :class:`~designoptpy.sso.family.BoundedOptimizer`. With
    ``separable_group_searches``, the start of an assignment already joins the searched design
    of each of its groups, so no joint search follows. The family workflow checks the start
    against the bounds, the regions, and the constraints, and recomputes its cost.

    Parameters
    ----------
    objective : callable
        Cost of one design vector.
    initial_design : ndarray of shape (d,)
        Assembled group designs, one block per group.
    lower_bounds, upper_bounds : ndarray of shape (d,)
        Bounds of the assignment; the family check applies them.
    constraint : callable or None
        Inequality residuals of one design; the family check applies them.
    equality_constraint : callable or None, default=None
        Equality residuals of one design; the family check applies them.

    Returns
    -------
    SubproblemResult
        The start design and its cost, with the output ``"assembled-group-designs"``.
    """
    design = np.array(initial_design, dtype=np.float64)
    return SubproblemResult(design, float(objective(design)), "assembled-group-designs")


def separable_box_family(
    problem: UavProblem,
    name: ComponentName,
    component_boxes: FloatArray,
    optimizer_options: Mapping[str, object],
    hull: Callable[[FloatArray], FloatArray],
) -> ExhaustiveFamilyResult:
    """Search each group of one box family once and assemble every assignment (steps 3 and 4).

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the cost parameters.
    name : ComponentName
        Component type.
    component_boxes : ndarray of shape (2, width, n_products)
        Box solution space of each product in the component coordinates.
    optimizer_options : mapping
        Keyword arguments of :func:`hybrid_family_optimizer` for each group search.
    hull : callable
        Hull constraint of one component design (:func:`hull_constraint`).

    Returns
    -------
    ExhaustiveFamilyResult
        One candidate per assignment, in the order of the joint search, each with the checked
        assembled design.

    Notes
    -----
    The family cost is a sum of group costs plus one complexity cost per group, and the hull
    and the box of a group act on its own block. The cheapest block of a group therefore does
    not depend on the other groups. The function searches each group with a nonempty box
    intersection once, from the midpoint of that box, with :func:`hybrid_family_optimizer`.
    The design of a group then serves every assignment that holds the group (memoization over
    groups). A group whose search ends without a checked design keeps the midpoint, and the
    family check then rejects its assignments. The family workflow checks each assembled
    design and recomputes its cost, so the candidate records keep their form.
    """
    width = component_boxes.shape[1]
    schemes = tuple(iter_assignment_schemes(component_boxes.shape[2]))
    group_boxes: dict[tuple[int, ...], tuple[FloatArray, FloatArray]] = {}
    blocks: dict[tuple[int, ...], FloatArray] = {}
    for members in dict.fromkeys(members for scheme in schemes for members in scheme.memberships):
        lower = np.max(component_boxes[0][:, list(members)], axis=1)
        upper = np.min(component_boxes[1][:, list(members)], axis=1)
        group_boxes[members] = (lower, upper)
        if np.any(lower > upper):
            continue
        group = optimize_box_product_family_exhaustive(
            _cost_function(problem, name, members),
            component_boxes[:, :, list(members)],
            optimizer=hybrid_family_optimizer,
            optimizer_options=optimizer_options,
            component_indices=(tuple(range(width)),),
            assignment_schemes_by_component=((AssignmentScheme((0,) * len(members)),),),
            constraint_function=hull,
        )
        design = group.components[0].candidates[0].optimization.design
        if design is not None:
            blocks[members] = design
    starts = [
        np.concatenate(
            [
                blocks.get(members, np.add(*group_boxes[members]) / 2.0)
                for members in scheme.memberships
            ]
        )
        for scheme in schemes
    ]
    return optimize_box_product_family_exhaustive(
        _cost_function(problem, name),
        component_boxes,
        optimizer=assembled_group_designs,
        component_indices=(tuple(range(width)),),
        assignment_schemes_by_component=(schemes,),
        initial_designs_by_component=(starts,),
        constraint_function=hull,
    ).components[0]


def box_family_search(
    problem: UavProblem,
    spaces: Sequence[ProductSolutionSpaces],
    settings: UavFamilyOptions,
) -> FamilySearch:
    """Search the family assignments of each component inside the box spaces (step 3).

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the cost parameters.
    spaces : sequence of ProductSolutionSpaces
        Box solution space of each product.
    settings : UavFamilyOptions
        Study settings: cost-search allowance, iterations, and tolerance.

    Returns
    -------
    FamilySearch
        One :class:`ComponentFamily` per component, kind ``"box"``.

    Notes
    -----
    Products can share a component design when their component intervals intersect; the
    intersection is exact, so no commonality search runs. The function enumerates every
    assignment of the products (52 for five products). An assignment with an empty group
    intersection is unavailable without a cost search; the other assignments are minimized
    inside their intersection boxes, subject to the hull, by :func:`hybrid_family_optimizer`
    without back-off. With ``separable_group_searches``, :func:`separable_box_family` searches
    each group once instead and assembles the assignments.
    """
    boxes = np.stack([space.box.candidate_box.as_array() for space in spaces], axis=2)
    families: list[ComponentFamily] = []
    for name in COMPONENT_NAMES:
        started = time.perf_counter()
        component = QUADROTOR_COMPONENTS[name]
        component_boxes = np.array(boxes[:, list(component.indices), :])
        optimizer_options: dict[str, object] = {
            "max_evaluations": settings.family_maximum_evaluations,
            "constraint_tolerance": settings.constraint_tolerance,
            "constraint_backoff": 0.0,
            "refinement_iterations": settings.refinement_iterations,
            "history_limit": settings.search_history_limit,
        }
        hull = hull_constraint(name, data_folder=settings.feasibility_data_folder)
        if settings.separable_group_searches:
            result = separable_box_family(problem, name, component_boxes, optimizer_options, hull)
        else:
            result = optimize_box_product_family_exhaustive(
                _cost_function(problem, name),
                component_boxes,
                optimizer=hybrid_family_optimizer,
                optimizer_options=optimizer_options,
                component_indices=(tuple(range(len(component.indices))),),
                constraint_function=hull,
            ).components[0]
        families.append(
            ComponentFamily(name, component_boxes, None, result, time.perf_counter() - started)
        )
    return FamilySearch("box", tuple(families))


def memoized_common_design(options: CommonDesignOptions) -> CommonDesignFinder:
    """Return a common-design finder that searches each subset of regions only once.

    Parameters
    ----------
    options : CommonDesignOptions
        Settings of :func:`~designoptpy.sso.family.find_common_design`, including the hull
        constraint and its feasibility tolerance.

    Returns
    -------
    CommonDesignFinder
        ``finder(regions)`` returns ``find_common_design(regions, options)``. A repeated call
        with the same region objects in the same order returns the stored result.

    Notes
    -----
    Every family workflow starts with an empty memo, so steps 3 and 5 search the same subsets
    of the same regions again, and so do the genetic runs of step 6. The search is
    deterministic: a fixed start, one SLSQP solve, and one linear program after a miss. A
    stored result therefore equals a new search; this reuse is memoization. The key is the
    identity of the region objects in member order. The store keeps the regions, so no
    identity can be reused while the store lives. A stored search miss stays a search miss
    and prunes nothing. The workflow still checks each witness (exact bounds, membership,
    score); the hull residual is checked inside ``find_common_design``. The workflow counts
    each finder call and adds the evaluations of the returned result, so its counters keep
    their values. Only the elapsed times fall.
    """
    answers: dict[tuple[int, ...], tuple[tuple[RegionQuery, ...], CommonDesignResult]] = {}

    def finder(regions: Sequence[RegionQuery]) -> CommonDesignResult:
        """Return the stored or new common-design result of these regions.

        Parameters
        ----------
        regions : sequence of RegionQuery
            Regions of one subset of products, in member order.

        Returns
        -------
        CommonDesignResult
            Result of :func:`~designoptpy.sso.family.find_common_design` with ``options``.
        """
        key = tuple(id(region) for region in regions)
        if key not in answers:
            answers[key] = (tuple(regions), find_common_design(regions, options))
        return answers[key][1]

    return finder


def common_design_options(
    problem: UavProblem,
    name: ComponentName,
    settings: UavFamilyOptions,
    *,
    with_constraint: bool,
) -> CommonDesignOptions:
    """Return the commonality-check settings of one component type.

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the design bounds.
    name : ComponentName
        Component type.
    settings : UavFamilyOptions
        Study settings; ``commonality_max_iterations`` and ``commonality_maximum_evaluations``
        limit the SLSQP score search (:func:`budgeted_score_search`).
    with_constraint : bool
        Include the hull constraint. The cost workflows pass the constraint themselves and
        reject it in these settings.

    Returns
    -------
    CommonDesignOptions
        Score search :func:`budgeted_score_search` with its iteration and evaluation limits,
        the hull constraint (when requested), and the hull facet rows of
        :func:`component_hull_rows` for the linear-program test.
    """
    columns = list(QUADROTOR_COMPONENTS[name].indices)
    rows = component_hull_rows(
        name,
        problem.design_lower[columns],
        problem.design_upper[columns],
        data_folder=settings.feasibility_data_folder,
    )
    return CommonDesignOptions(
        score_optimizer=budgeted_score_search,
        score_optimizer_options={
            "maximum_iterations": settings.commonality_max_iterations,
            "maximum_evaluations": settings.commonality_maximum_evaluations,
        },
        constraint_function=hull_constraint(name, data_folder=settings.feasibility_data_folder)
        if with_constraint
        else None,
        physical_linear_inequalities=rows,
    )


def component_family_search(
    problem: UavProblem,
    regions_by_component: Sequence[tuple[RegionQuery, ...]],
    names: Sequence[ComponentName],
    settings: UavFamilyOptions,
    finders: Mapping[ComponentName, CommonDesignFinder] | None = None,
) -> tuple[ComponentFamily, ...]:
    """Search the family assignments of component types inside component regions (step 3).

    For each component type, the function runs three steps:

    1. It tests the commonality patterns with
       :func:`~designoptpy.sso.family.validate_component_commonality`. A pattern lists the
       products that share one design. It is feasible when a verified design lies inside the
       region of every product of the pattern and inside the hull.
    2. It builds every assignment whose groups are feasible patterns, with the group bounds
       and the witness of each group as the start
       (:func:`~designoptpy.sso.family.vectors_for_assignment_schemes`).
    3. It minimizes the cost of each assignment inside its regions, subject to the hull, with
       :func:`hybrid_family_optimizer` and the back-off ``constraint_backoff``.

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the cost parameters and bounds.
    regions_by_component : sequence of tuple of RegionQuery
        Region of each product, one tuple per component type.
    names : sequence of ComponentName
        Component type of each tuple.
    settings : UavFamilyOptions
        Study settings.
    finders : mapping of ComponentName to CommonDesignFinder, optional
        Commonality finder of each component type, for example the memoizing finders of
        :func:`memoized_common_design` that step 5 reuses. ``None`` passes the options record
        of :func:`common_design_options`, so the validation searches on its own.

    Returns
    -------
    tuple of ComponentFamily
        One family search per component type, in the order of ``names``.

    Notes
    -----
    The commonality check first verifies the retained inside samples and runs a local score
    search (SLSQP). The regions are planar, so two regions can share only a thin sliver far
    from every retained sample, and the local search can miss it. A linear-program test of the
    planes, the bounds, and the hull facet rows (:func:`component_hull_rows`) then finds a
    witness or proves that the regions share no point. A pattern stays unresolved only when the
    regions touch or are separated by less than the tolerances, or when the solver fails. An
    unresolved pattern proves nothing and gives no assignment. The enumeration of the
    assignments does not prove a global optimum: every cost search is local and bounded.

    With ``separable_group_searches``, step 3 searches each feasible pattern once
    (:func:`separable_group_starts`) and checks each assignment of these group designs
    (:func:`assembled_group_designs`) instead of a joint search per assignment.
    """
    families: list[ComponentFamily] = []
    for name, regions in zip(names, regions_by_component, strict=True):
        started = time.perf_counter()
        validation = validate_component_commonality(
            regions,
            common_design=common_design_options(problem, name, settings, with_constraint=True)
            if finders is None
            else finders[name],
        )
        assignments: tuple[AssignmentScheme, ...] = ()
        bounds: list[tuple[FloatArray, FloatArray]] = []
        starts: list[FloatArray] = []
        if validation.patterns.shape[0]:
            vectorization = vectors_for_assignment_schemes(
                validation.patterns,
                validation.lower_bounds,
                validation.upper_bounds,
                validation.designs,
            )
            if not isinstance(vectorization, AssignmentVectorization):
                raise TypeError("one pattern matrix must give one assignment vectorization")
            assignments = tuple(vectorization.assignments)
            for lower, upper, start in vectorization.values_by_assignment:
                bounds.append((np.asarray(lower, dtype=np.float64), np.asarray(upper)))
                starts.append(np.asarray(start, dtype=np.float64))
        optimizer_options: dict[str, object] = {
            "max_evaluations": settings.family_maximum_evaluations,
            "constraint_tolerance": settings.constraint_tolerance,
            "constraint_backoff": settings.constraint_backoff,
            "refinement_iterations": settings.refinement_iterations,
            "history_limit": settings.search_history_limit,
        }
        hull = hull_constraint(name, data_folder=settings.feasibility_data_folder)
        optimizer: Callable[..., SubproblemResult] = hybrid_family_optimizer
        if settings.separable_group_searches:
            starts = separable_group_starts(
                problem, name, regions, validation, assignments, starts, optimizer_options, hull
            )
            optimizer, optimizer_options = assembled_group_designs, {}
        result = optimize_component_product_family_exhaustive(
            _cost_function(problem, name),
            regions,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            assignment_schemes=assignments,
            assignment_bounds=bounds,
            initial_designs=starts,
            constraint_function=hull,
        )
        families.append(
            ComponentFamily(name, regions, validation, result, time.perf_counter() - started)
        )
    return tuple(families)


def separable_group_starts(
    problem: UavProblem,
    name: ComponentName,
    regions: Sequence[RegionQuery],
    validation: CommonalityValidationResult,
    assignments: Sequence[AssignmentScheme],
    starts: Sequence[FloatArray],
    optimizer_options: Mapping[str, object],
    hull: Callable[[FloatArray], FloatArray],
) -> list[FloatArray]:
    """Search each feasible pattern once and join the group designs of each assignment.

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the cost parameters.
    name : ComponentName
        Component type.
    regions : sequence of RegionQuery
        Region of each product for this component.
    validation : CommonalityValidationResult
        Feasible patterns with their witnesses and outer bounds.
    assignments : sequence of AssignmentScheme
        Assignments whose groups are feasible patterns.
    starts : sequence of ndarray
        Witness start of each assignment, one block per group.
    optimizer_options : mapping
        Keyword arguments of :func:`hybrid_family_optimizer` for each group search.
    hull : callable
        Hull constraint of one component design (:func:`hull_constraint`).

    Returns
    -------
    list of ndarray
        Start of each assignment: the checked design of each group search, or the witness of
        a group whose search ended without one.

    Notes
    -----
    The family cost is a sum of group costs plus one complexity cost per group, and the region
    score, the hull, and the bounds of a group act on its own block. The cheapest block of a
    group therefore does not depend on the other groups of an assignment. One search per
    pattern, from its witness inside its outer bounds, serves every assignment that holds the
    pattern (memoization over groups). The search has the width of one component (2 or 3
    coordinates) instead of the width of all groups, so its polls and iteration limit shrink.
    The family check of each assignment then verifies the joined design.
    """
    width = len(QUADROTOR_COMPONENTS[name].indices)
    blocks: dict[tuple[int, ...], FloatArray] = {}
    for pattern, lower, upper, witness in zip(
        validation.patterns,
        validation.lower_bounds,
        validation.upper_bounds,
        validation.designs,
        strict=True,
    ):
        members = tuple(int(index) for index in np.flatnonzero(pattern))
        group = optimize_component_product_family_exhaustive(
            _cost_function(problem, name, members),
            [regions[index] for index in members],
            optimizer=hybrid_family_optimizer,
            optimizer_options=optimizer_options,
            assignment_schemes=(AssignmentScheme((0,) * len(members)),),
            assignment_bounds=[(lower, upper)],
            initial_designs=[witness],
            constraint_function=hull,
        )
        design = group.candidates[0].optimization.design
        if design is not None:
            blocks[members] = design
    return [
        np.concatenate(
            [
                blocks.get(members, start[group * width : (group + 1) * width])
                for group, members in enumerate(assignment.memberships)
            ]
        )
        for assignment, start in zip(assignments, starts, strict=True)
    ]


def candidate_regions(result: ComponentOptimizationResult) -> tuple[RegionQuery, ...]:
    """Return the candidate regions of a component search as region queries.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Component search.

    Returns
    -------
    tuple of RegionQuery
        One region per component, in layout order.

    Raises
    ------
    TypeError
        If a region lacks the region-query interface.
    """
    regions: list[RegionQuery] = []
    for region in result.candidate_regions:
        if not isinstance(region, PlanarRegion):
            raise TypeError("the component searches of the study must return planar regions")
        regions.append(region)
    return tuple(regions)


@dataclass(frozen=True, slots=True, eq=False)
class RecoveryEvidence(ImmutableArrayRecord):
    """Store one full-design recovery of the compensation study.

    Attributes
    ----------
    candidate : ndarray of shape (13,)
        Raw recovery proposal; it can be unqualified.
    valid : bool
        Whether the proposal is a valid design inside the bounds.
    shared_restored : ndarray of shape (13,) or None
        Proposal with the selected shared coordinates restored; ``None`` when the proposal is
        not a finite in-bound design.
    shared_restored_valid : bool
        Whether the restored design is valid. Only this check can accept a recovery.
    shared_coordinates_changed : bool
        Whether the proposal changed a shared coordinate.
    search : SubproblemResult
        Output of the recovery search (:func:`hybrid_family_optimizer`).
    """

    candidate: FloatArray
    valid: bool
    shared_restored: FloatArray | None
    shared_restored_valid: bool
    shared_coordinates_changed: bool
    search: SubproblemResult = field(metadata={"immutable": "opaque"})


@dataclass(frozen=True, slots=True, eq=False)
class CompensationStudy(ImmutableArrayRecord):
    """Store the solution-compensation study (step 4).

    Attributes
    ----------
    seed_searches : tuple of UavSeedSearchResult
        Qualified full designs of each product; they start the B-space searches.
    a_space : tuple of ComponentOptimizationResult
        Solution-compensation spaces of the shared components (motor, frame, ESC, battery).
    b_space_seeds : tuple of UavSeedSearchResult
        Propeller seed search of each product with the shared family fixed.
    recoveries : tuple of RecoveryEvidence or None
        Full-design recovery of each product; ``None`` when a propeller seed qualified.
    b_space : tuple of ComponentOptimizationResult
        Propeller solution space of each product.
    family : FamilySearch
        Family search of all components, kind ``"compensation"``: the shared components on
        the A-space regions, the propeller on the B-space regions.
    evaluation_series : tuple of EvaluationSeries
        B-space evaluations per A-space iteration of each product.
    elapsed_seconds : float
        Run time of the study.
    """

    seed_searches: tuple[UavSeedSearchResult, ...]
    a_space: tuple[ComponentOptimizationResult, ...] = field(metadata={"immutable": "opaque"})
    b_space_seeds: tuple[UavSeedSearchResult, ...]
    recoveries: tuple[RecoveryEvidence | None, ...]
    b_space: tuple[ComponentOptimizationResult, ...] = field(metadata={"immutable": "opaque"})
    family: FamilySearch
    evaluation_series: tuple[EvaluationSeries, ...]
    elapsed_seconds: float


def _latin_hypercube(
    rng: np.random.Generator,
) -> Callable[[FloatArray, FloatArray, int], FloatArray]:
    """Return a seed-search start sampler that draws Latin-hypercube rows from ``rng``.

    Parameters
    ----------
    rng : numpy.random.Generator
        Generator of the run.

    Returns
    -------
    callable
        ``sampler(lower, upper, count)`` returns ``count`` rows inside the bounds.
    """

    def sampler(lower: FloatArray, upper: FloatArray, count: int) -> FloatArray:
        """Return ``count`` Latin-hypercube rows inside the bounds.

        Parameters
        ----------
        lower, upper : FloatArray
            Finite bounds with ``lower < upper``.
        count : int
            Nonnegative number of rows.

        Returns
        -------
        FloatArray
            Rows of shape ``(count, d)``.
        """
        return latin_hypercube_sample(Box(lower, upper), count, rng=rng)

    return sampler


def _fixed_a_space_evaluator(
    problem: UavProblem, variant: int, shared: FloatArray, data_folder: Path | None
) -> MappingEvaluator:
    """Return the deficit evaluator of the propeller coordinates with the A-space fixed.

    Parameters
    ----------
    problem : UavProblem
        Product definitions.
    variant : int
        Zero-based product row.
    shared : ndarray of shape (10,)
        Fixed A-space coordinates (motor, frame, ESC, battery).
    data_folder : pathlib.Path or None
        Catalogue folder of the model.

    Returns
    -------
    MappingEvaluator
        Evaluator of propeller rows of shape ``(n, 3)``.
    """
    payload = float(problem.payloads[variant])

    def responses(designs: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the model responses of full designs built from propeller rows.

        Parameters
        ----------
        designs : FloatArray
            Propeller rows of shape ``(n, 3)``.

        Returns
        -------
        tuple of FloatArray
            Performance measures ``(n, 5)`` and hull scores ``(n, 5)``.
        """
        full = np.empty((designs.shape[0], A_SPACE_MASK.size))
        full[:, A_SPACE_MASK] = shared
        full[:, ~A_SPACE_MASK] = designs
        result = quadrotor_uav_model(
            full,
            payload,
            feasibility_data_folder=data_folder,
            battery_voltage=problem.battery_voltage,
        )
        return result.performance, result.physical_feasibility

    return MappingEvaluator(
        responses,
        performance_lower=problem.performance_lower[variant],
        performance_upper=problem.performance_upper[variant],
    )


def qualify_design(
    evaluator: MappingEvaluator, design: FloatArray, lower: FloatArray, upper: FloatArray
) -> tuple[bool, FloatArray | None]:
    """Check the bounds and every deficit of one design.

    Parameters
    ----------
    evaluator : MappingEvaluator
        Deficit evaluator.
    design : ndarray of shape (d,)
        Candidate design.
    lower, upper : ndarray of shape (d,)
        Design bounds.

    Returns
    -------
    valid : bool
        True only for a finite in-bound design whose deficits are all nonpositive. ``-inf``
        is a satisfied inactive limit; ``+inf`` and NaN never qualify.
    residual : ndarray or None
        Performance deficits, then physical deficits; ``None`` when the design is rejected
        before any evaluation.
    """
    candidate = np.asarray(design, dtype=np.float64)
    if (
        candidate.shape != lower.shape
        or not np.all(np.isfinite(candidate))
        or np.any(candidate < lower)
        or np.any(candidate > upper)
    ):
        return False, None
    evaluation = coerce_evaluation(evaluator.evaluate(candidate[None, :]), 1)
    residual = np.concatenate(
        (evaluation.performance_deficit[0], evaluation.physical_feasibility_deficit[0])
    )
    return bool(np.all(residual <= 0.0)), residual


def _evaluation_series(result: ComponentOptimizationResult) -> EvaluationSeries:
    """Count the B-space evaluations of each A-space iteration.

    Parameters
    ----------
    result : ComponentOptimizationResult
        A-space component search with saved evaluation metadata.

    Returns
    -------
    EvaluationSeries
        Count per iteration (NaN when missing), observed subtotal, and the end of exploration.
    """
    counts = np.full(len(result.iterations), np.nan)
    subtotal: int | None = None
    exploration_end: int | None = None
    for index, record in enumerate(result.iterations):
        if record.phase == "exploration":
            exploration_end = index
        metadata = record.evaluation_metadata
        if isinstance(metadata, CompensationEvaluationMetadata):
            values = np.asarray(metadata.number_of_evaluations)
            counts[index] = float(np.sum(values))
            subtotal = int(np.sum(values)) + (0 if subtotal is None else subtotal)
    return EvaluationSeries(counts, subtotal, exploration_end)


def _cheapest_shared_designs(family: Sequence[ComponentFamily], variant: int) -> FloatArray:
    """Return the A-space coordinates that one product receives in the cheapest family.

    Parameters
    ----------
    family : sequence of ComponentFamily
        Family searches of the shared components, in design-column order.
    variant : int
        Zero-based product row.

    Returns
    -------
    ndarray of shape (10,)
        Shared coordinates of the product.

    Raises
    ------
    UavFamilyError
        If a shared component has no finite family cost.
    """
    shared = np.empty(int(np.count_nonzero(A_SPACE_MASK)))
    for component_family in family:
        best = component_family.cheapest()
        if best is None or best.optimization.design is None:
            raise UavFamilyError(
                f"the shared component {component_family.name} has no finite family cost"
            )
        columns = list(QUADROTOR_COMPONENTS[component_family.name].indices)
        group = best.assignment.groups[variant]
        width = len(columns)
        shared[columns] = best.optimization.design[group * width : (group + 1) * width]
    return shared


def compensation_study(
    problem: UavProblem,
    evaluators: Sequence[MappingEvaluator],
    seeds: FloatArray,
    settings: UavFamilyOptions,
    rng: np.random.Generator,
    start_state: Mapping[str, object],
) -> CompensationStudy:
    """Develop solution-compensation spaces and search their family (step 4).

    The A-space holds the early-decision variables: the coordinates of the motor, frame,
    electronic speed controller (ESC), and battery, which the products can share. The B-space
    holds the late-decision (compensation) variables: the propeller coordinates, which stay
    free for each product. The study runs four steps:

    1. For each product, it grows component solution spaces in the A-space. An A-space design
       is accepted when a bounded B-space search finds a propeller that makes the full design
       valid (:class:`~designoptpy.sso.CompensationEvaluator`). Such a design is compensable.
    2. It searches the family assignments of the shared components.
    3. It fixes the cheapest shared design of each product and searches a qualified propeller
       start. If none qualifies, it proposes a full-design recovery and keeps it only when it
       also qualifies with the shared coordinates restored. Then it grows the propeller
       solution space of each product. Each propeller search restarts from ``start_state``.
    4. It searches the family assignments of the propeller.

    Parameters
    ----------
    problem : UavProblem
        Product definitions.
    evaluators : sequence of MappingEvaluator
        Full-design deficit evaluator of each product.
    seeds : ndarray of shape (n_products, 13)
        Qualified seed of each product (step 1).
    settings : UavFamilyOptions
        Study settings.
    rng : numpy.random.Generator
        Generator of the run for the seed searches and the A-space searches.
    start_state : mapping
        Bit-generator state of the run start. Every propeller search uses a new generator in
        this state, so every product sees the same random sequence.

    Returns
    -------
    CompensationStudy
        Spaces, seeds, recoveries, the family search, and evaluation counts.

    Raises
    ------
    UavFamilyError
        If a shared component has no finite family cost, if only a recovery that changes the
        shared components qualifies, or if no propeller start and no recovery qualifies.

    Notes
    -----
    A label of an A-space design comes from a bounded B-space search. An accepted label is
    verified by a found propeller, but a rejected label can be a search miss. A recovery that
    changes a shared component would invalidate the family costs and the designs of the other
    products, so the study rejects it with an error instead of accepting an invalid family.
    """
    started = time.perf_counter()
    _, component_options = sso_options(settings, save_evaluation_metadata=True)
    _, b_options = sso_options(settings)
    repair = functools.partial(
        repair_seed,
        options=ScipyMinimizeOptions(
            method="SLSQP", scipy_options={"maxiter": settings.seed_repair_iterations}
        ),
        maximum_evaluations=settings.seed_repair_maximum_evaluations,
    )
    shared_names = COMPONENT_NAMES[:-1]
    a_layout = component_layout(shared_names)
    lower, upper = problem.design_lower, problem.design_upper
    a_space_box = Box(lower[A_SPACE_MASK], upper[A_SPACE_MASK])
    dimension = lower.size
    # Step 1: solution-compensation spaces of the shared components.
    seed_searches: list[UavSeedSearchResult] = []
    a_spaces: list[ComponentOptimizationResult] = []
    for variant, name in enumerate(problem.variant_names):
        attempts = settings.compensation_seed_attempts or 10 * dimension
        seed_search = uav_seed_search(
            evaluators[variant],
            lower,
            upper,
            maximum_attempts=attempts,
            number_seeds=dimension,
            sampler=_latin_hypercube(rng),
            repair=repair,
        )
        seed_searches.append(seed_search)
        evaluator = CompensationEvaluator(
            base_evaluator=evaluators[variant],
            a_space_mask=A_SPACE_MASK,
            design_space_lower=lower,
            design_space_upper=upper,
            b_space_initial_design=seeds[variant],
            optimizer=scipy_compensation_optimizer,
            optimizer_options={
                "minimize_options": {
                    "maxiter": settings.compensation_max_iterations,
                    "ftol": 1e-2,
                },
                "maximum_evaluations": settings.compensation_maximum_evaluations,
            },
            maximum_closest_evaluated=1,
            append_new_closest=True,
            include_invalid_in_closest=False,
            use_b_space_center=False,
            a_space_distance_metric="chebyshev",
            precomputed_optimal_sample=seed_search.seeds if seed_search.accepted else None,
        )
        print(f"Compensation solution space of {name}: started.", flush=True)
        search_started = time.perf_counter()
        a_spaces.append(
            optimize_components(
                evaluator,
                seeds[variant][A_SPACE_MASK],
                a_space_box,
                a_layout,
                options=component_options,
                rng=rng,
            )
        )
        print(
            f"Compensation solution space of {name}: {time.perf_counter() - search_started:.1f} s.",
            flush=True,
        )
    # Step 2: family of the shared components.
    shared_family = component_family_search(
        problem,
        [
            tuple(candidate_regions(space)[index] for space in a_spaces)
            for index in range(len(shared_names))
        ],
        shared_names,
        settings,
    )
    # Step 3: propeller starts with the shared family fixed, then propeller spaces.
    b_lower, b_upper = lower[~A_SPACE_MASK], upper[~A_SPACE_MASK]
    b_seeds: list[UavSeedSearchResult] = []
    recoveries: list[RecoveryEvidence | None] = []
    b_spaces: list[ComponentOptimizationResult] = []
    for variant, name in enumerate(problem.variant_names):
        shared = _cheapest_shared_designs(shared_family, variant)
        b_evaluator = _fixed_a_space_evaluator(
            problem, variant, shared, settings.feasibility_data_folder
        )
        b_seed = uav_seed_search(
            b_evaluator,
            b_lower,
            b_upper,
            maximum_attempts=settings.compensation_seed_attempts or 10 * b_lower.size,
            number_seeds=1,
            sampler=_latin_hypercube(rng),
            repair=repair,
        )
        b_seeds.append(b_seed)
        recovery: RecoveryEvidence | None = None
        if b_seed.accepted:
            b_start = b_seed.seeds[0]
        else:
            print(
                f"No valid propeller seed for {name}; searching a full-design recovery near "
                "the shared design.",
                flush=True,
            )
            fallback = (
                b_seed.best_candidate
                if b_seed.best_candidate is not None
                else (b_lower + b_upper) / 2.0
            )
            recovery = _propose_recovery(evaluators[variant], problem, shared, fallback, settings)
            if recovery.shared_restored_valid and recovery.shared_restored is not None:
                b_start = recovery.shared_restored[~A_SPACE_MASK]
            elif recovery.valid and recovery.shared_coordinates_changed:
                raise UavFamilyError(
                    f"product {name} has only a recovery that changes shared components; "
                    "the family must be searched again before it can be accepted"
                )
            else:
                raise UavFamilyError(f"no qualified propeller start was found for {name}")
        recoveries.append(recovery)
        generator = np.random.Generator(np.random.PCG64())
        generator.bit_generator.state = copy.deepcopy(dict(start_state))
        print(f"Propeller solution space of {name}: started.", flush=True)
        b_spaces.append(
            optimize_components(
                b_evaluator,
                b_start,
                Box(b_lower, b_upper),
                ComponentLayout((np.arange(b_lower.size),), dimension=b_lower.size),
                options=b_options,
                rng=generator,
            )
        )
    # Step 4: family of the propeller.
    propeller_family = component_family_search(
        problem,
        [tuple(candidate_regions(space)[0] for space in b_spaces)],
        COMPONENT_NAMES[-1:],
        settings,
    )
    return CompensationStudy(
        tuple(seed_searches),
        tuple(a_spaces),
        tuple(b_seeds),
        tuple(recoveries),
        tuple(b_spaces),
        FamilySearch("compensation", (*shared_family, *propeller_family)),
        tuple(_evaluation_series(space) for space in a_spaces),
        time.perf_counter() - started,
    )


def _propose_recovery(
    evaluator: MappingEvaluator,
    problem: UavProblem,
    shared: FloatArray,
    b_start: FloatArray,
    settings: UavFamilyOptions,
) -> RecoveryEvidence:
    """Search a valid full design near the shared design and check it with sharing restored.

    Parameters
    ----------
    evaluator : MappingEvaluator
        Full-design deficit evaluator of the product.
    problem : UavProblem
        Product definitions with the design bounds.
    shared : ndarray of shape (10,)
        Selected shared coordinates.
    b_start : ndarray of shape (3,)
        Propeller start.
    settings : UavFamilyOptions
        Study settings: ``recovery_maximum_evaluations``, ``constraint_tolerance``.

    Returns
    -------
    RecoveryEvidence
        Proposal, its check, and the check with the shared coordinates restored.

    Notes
    -----
    The search minimizes the squared change of the shared coordinates, scaled by their bound
    widths, subject to every deficit (pattern search, then SLSQP on the original problem; see
    :func:`hybrid_family_optimizer`). Only the check with the shared coordinates restored can
    accept the recovery into the existing family.
    """
    lower, upper = problem.design_lower, problem.design_upper
    scale = upper[A_SPACE_MASK] - lower[A_SPACE_MASK]
    start = np.empty(lower.size)
    start[A_SPACE_MASK] = shared
    start[~A_SPACE_MASK] = b_start

    def change(design: FloatArray) -> float:
        """Return the scaled squared change of the shared coordinates.

        Parameters
        ----------
        design : FloatArray
            Full design of shape ``(13,)``.

        Returns
        -------
        float
            Sum of squared scaled changes.
        """
        return float(np.sum(((design[A_SPACE_MASK] - shared) / scale) ** 2))

    def deficits(design: FloatArray) -> FloatArray:
        """Return the finite performance and physical deficits of one full design.

        Parameters
        ----------
        design : FloatArray
            Full design of shape ``(13,)``.

        Returns
        -------
        FloatArray
            Deficits; ``-inf`` (inactive) becomes ``-1`` and ``+inf`` (rejected) ``+1``.
        """
        evaluation = coerce_evaluation(evaluator.evaluate(design[None, :]), 1)
        values = np.concatenate(
            (evaluation.performance_deficit[0], evaluation.physical_feasibility_deficit[0])
        )
        return np.where(np.isinf(values), np.sign(values), values)

    search = hybrid_family_optimizer(
        change,
        start,
        lower,
        upper,
        deficits,
        max_evaluations=settings.recovery_maximum_evaluations,
        constraint_tolerance=settings.constraint_tolerance,
        refinement_iterations=settings.refinement_iterations,
        history_limit=settings.search_history_limit,
    )
    candidate = start if search.design is None else np.asarray(search.design)
    valid, _ = qualify_design(evaluator, candidate, lower, upper)
    restored: FloatArray | None = None
    restored_valid = False
    changed = False
    if np.all(np.isfinite(candidate)) and np.all((candidate >= lower) & (candidate <= upper)):
        changed = not np.array_equal(candidate[A_SPACE_MASK], shared)
        restored = candidate.copy()
        restored[A_SPACE_MASK] = shared
        restored_valid, _ = qualify_design(evaluator, restored, lower, upper)
    return RecoveryEvidence(candidate, valid, restored, restored_valid, changed, search)


def commonality_heuristic(
    problem: UavProblem,
    regions_by_component: Sequence[tuple[RegionQuery, ...]],
    settings: UavFamilyOptions,
    finders: Mapping[ComponentName, CommonDesignFinder] | None = None,
) -> tuple[CliqueGroupingResult, ...]:
    """Estimate the fewest designs of each component with the clique heuristic (step 5).

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the design bounds.
    regions_by_component : sequence of tuple of RegionQuery
        Component region of each product, one tuple per component type.
    settings : UavFamilyOptions
        Study settings of the commonality checks.
    finders : mapping of ComponentName to CommonDesignFinder, optional
        Commonality finder of each component type. :func:`run` passes the memoizing finders
        of step 3, so step 5 reads the answers of step 3 and searches only the subsets that
        step 3 did not search; its run time then counts only those searches. ``None`` passes
        the options record of :func:`common_design_options`, a standalone search.

    Returns
    -------
    tuple of CliqueGroupingResult
        One verified group cover per component type.

    Notes
    -----
    A clique is a group of products that are pairwise compatible. Each accepted group still
    needs a verified common design, because pairwise compatibility does not imply a common
    intersection. The commonality checks pass the hull facet rows of step 3 to the
    linear-program test, so steps 3, 5, and 6 decide a group with the same regions and rows.
    The heuristic does not prove that its number of designs is the smallest possible.
    """
    return tuple(
        clique_compatible_groups(
            regions,
            common_design=common_design_options(problem, name, settings, with_constraint=True)
            if finders is None
            else finders[name],
        )
        for name, regions in zip(COMPONENT_NAMES, regions_by_component, strict=True)
    )


@dataclass(frozen=True, slots=True, eq=False)
class QuartileSummary(ImmutableArrayRecord):
    """Store the minimum, quartiles, median, maximum, and interquartile range of observations.

    Attributes
    ----------
    minimum, quartile1, median, quartile3, maximum : float
        Order statistics; the quartiles use the midpoint (Hazen) percentile rule.
    interquartile_range : float
        ``quartile3 - quartile1``.
    total : float
        Sum of the observations.
    """

    minimum: float
    quartile1: float
    median: float
    quartile3: float
    maximum: float
    interquartile_range: float
    total: float


@dataclass(frozen=True, slots=True, eq=False)
class AssignmentDiversity(ImmutableArrayRecord):
    """Store how many different assignments the finite runs found.

    Attributes
    ----------
    number_distinct : int
        Distinct assignments among the finite runs.
    most_frequent : tuple of int
        Most frequent assignment; ties keep the earliest finite run.
    most_frequent_count : int
        Runs with that assignment.
    number_finite_runs : int
        Runs with a finite cost.
    most_frequent_percent : float
        ``100 * most_frequent_count / number_finite_runs``.
    """

    number_distinct: int
    most_frequent: tuple[int, ...]
    most_frequent_count: int
    number_finite_runs: int
    most_frequent_percent: float


@dataclass(frozen=True, slots=True, eq=False)
class ExhaustiveGap(ImmutableArrayRecord):
    """Compare the metaheuristic runs with the cheapest exhaustive assignment.

    Attributes
    ----------
    hit_count : int
        Runs within ``cost_tolerance`` of the exhaustive cost.
    hit_percent : float
        ``100 * hit_count / number_runs``; failed runs count in the denominator.
    cost_tolerance : float
        ``1e-8 * max(1, |exhaustive cost|)``.
    median_gap_percent, percentile95_gap_percent, worst_gap_percent : float
        Relative cost gaps of the finite runs, in percent. A negative gap beats the bounded
        exhaustive search.
    """

    hit_count: int
    hit_percent: float
    cost_tolerance: float
    median_gap_percent: float
    percentile95_gap_percent: float
    worst_gap_percent: float


@dataclass(frozen=True, slots=True, eq=False)
class RunStatistics(ImmutableArrayRecord):
    """Summarize the metaheuristic runs of one component type.

    Attributes
    ----------
    ranked_runs : tuple of int
        Zero-based run indices from best to worst (see :func:`rank_runs`).
    median_run, worst_run : int
        Median-ranked and worst run.
    number_finite_runs : int
        Runs with a finite cost.
    finite_percent : float
        ``100 * number_finite_runs / number_runs``.
    best_cost : float
        Smallest finite cost, NaN without one.
    best_cost_tolerance : float
        ``1e-8 * max(1, |best_cost|)``, NaN without a finite cost.
    best_cost_hit_count : int
        Runs within that tolerance of the best cost.
    best_cost_hit_percent : float
        ``100 * best_cost_hit_count / number_runs``.
    cost_summary : QuartileSummary or None
        Finite costs; ``None`` without one.
    finite_cost_assignment_summary : QuartileSummary
        Finite-cost assignments per run.
    runtime_summary : QuartileSummary
        Run times in seconds.
    diversity : AssignmentDiversity or None
        Assignments of the finite runs; ``None`` without one.
    exhaustive_gap : ExhaustiveGap or None
        Comparison with the exhaustive search; ``None`` without finite costs on both sides.
    """

    ranked_runs: tuple[int, ...]
    median_run: int
    worst_run: int
    number_finite_runs: int
    finite_percent: float
    best_cost: float
    best_cost_tolerance: float
    best_cost_hit_count: int
    best_cost_hit_percent: float
    cost_summary: QuartileSummary | None
    finite_cost_assignment_summary: QuartileSummary
    runtime_summary: QuartileSummary
    diversity: AssignmentDiversity | None
    exhaustive_gap: ExhaustiveGap | None


@dataclass(frozen=True, slots=True, eq=False)
class ComponentMetaheuristic(ImmutableArrayRecord):
    """Store the repeated genetic algorithm runs of one component type (step 6).

    Attributes
    ----------
    name : str
        Component type.
    runs : tuple of MetaheuristicFamilyResult
        Every run in run order.
    elapsed_seconds : ndarray of shape (n_runs,)
        Run time of each run.
    finite_cost_assignments : ndarray of shape (n_runs,)
        Distinct assignments with a verified finite cost that each run solved.
    statistics : RunStatistics
        Summary of the runs.
    """

    name: ComponentName
    runs: tuple[MetaheuristicFamilyResult, ...] = field(metadata={"immutable": "opaque"})
    elapsed_seconds: FloatArray
    finite_cost_assignments: NDArray[np.int64]
    statistics: RunStatistics

    @property
    def best(self) -> FamilyOptimizationCandidate:
        """Return the selected assignment of the best-ranked run.

        No call-time inputs.

        Returns
        -------
        FamilyOptimizationCandidate
            Assignment and verified design of the first run of ``statistics.ranked_runs``;
            its cost is infinite when every run failed.
        """
        return self.runs[self.statistics.ranked_runs[0]].candidate


def run_cost(run: MetaheuristicFamilyResult) -> float:
    """Return the verified cost of the selected assignment of one run, ``inf`` when none.

    Parameters
    ----------
    run : MetaheuristicFamilyResult
        One genetic algorithm run.

    Returns
    -------
    float
        Finite verified cost or positive infinity.
    """
    optimization = run.candidate.optimization
    if optimization.design is None or not np.isfinite(optimization.cost):
        return np.inf
    return float(optimization.cost)


def rank_runs(costs: FloatArray, counts: NDArray[np.int64]) -> tuple[int, ...]:
    """Return run indices from best to worst.

    Parameters
    ----------
    costs : ndarray of shape (n_runs,)
        Run costs; nonfinite costs rank after all finite costs.
    counts : ndarray of shape (n_runs,)
        Finite-cost assignments of each run.

    Returns
    -------
    tuple of int
        Zero-based run indices.

    Notes
    -----
    Costs within ``1e-8 * max(1, |best|)`` of the best cost count as equal. Equal costs prefer
    fewer finite-cost assignments (less search work), then the earlier run.
    """
    ranked = np.where(np.isfinite(costs), costs, np.inf)
    if np.any(np.isfinite(ranked)):
        best = float(np.min(ranked))
        ranked = np.where(np.abs(ranked - best) <= 1e-8 * max(1.0, abs(best)), best, ranked)
    order = np.lexsort((np.arange(costs.size), counts, ranked))
    return tuple(int(index) for index in order)


def quartile_summary(values: FloatArray) -> QuartileSummary:
    """Return the quartile summary of a nonempty finite sample.

    Parameters
    ----------
    values : ndarray of shape (n,)
        Finite observations, ``n >= 1``.

    Returns
    -------
    QuartileSummary
        Order statistics with midpoint (Hazen) percentiles.
    """
    quartiles = np.percentile(values, [25.0, 50.0, 75.0], method="hazen")
    return QuartileSummary(
        float(np.min(values)),
        float(quartiles[0]),
        float(quartiles[1]),
        float(quartiles[2]),
        float(np.max(values)),
        float(quartiles[2] - quartiles[0]),
        float(np.sum(values)),
    )


def run_statistics(
    runs: Sequence[MetaheuristicFamilyResult],
    elapsed: FloatArray,
    counts: NDArray[np.int64],
    exhaustive_cost: float | None,
) -> RunStatistics:
    """Summarize the runs of one component type against the exhaustive search.

    Parameters
    ----------
    runs : sequence of MetaheuristicFamilyResult
        Runs in run order.
    elapsed : ndarray of shape (n_runs,)
        Run times in seconds.
    counts : ndarray of shape (n_runs,)
        Finite-cost assignments per run.
    exhaustive_cost : float or None
        Cheapest finite exhaustive cost; ``None`` when unavailable.

    Returns
    -------
    RunStatistics
        Ranks, counts, quartiles, diversity, and the exhaustive gap.

    Notes
    -----
    Failed runs (nonfinite cost) count in every percentage; cost summaries use finite runs
    only.
    """
    costs = np.array([run_cost(run) for run in runs])
    finite = np.isfinite(costs)
    number_runs = costs.size
    ranked = rank_runs(costs, counts)
    best_cost = float(np.min(costs[finite])) if np.any(finite) else np.nan
    tolerance = 1e-8 * max(1.0, abs(best_cost)) if np.any(finite) else np.nan
    hits = finite & (np.abs(costs - best_cost) <= tolerance) if np.any(finite) else finite
    diversity: AssignmentDiversity | None = None
    if np.any(finite):
        assignments = [
            runs[int(index)].candidate.assignment.groups for index in np.flatnonzero(finite)
        ]
        distinct = list(dict.fromkeys(assignments))
        frequencies = [assignments.count(item) for item in distinct]
        most = int(np.argmax(frequencies))
        diversity = AssignmentDiversity(
            len(distinct),
            distinct[most],
            frequencies[most],
            len(assignments),
            100.0 * frequencies[most] / len(assignments),
        )
    gap: ExhaustiveGap | None = None
    if exhaustive_cost is not None and np.isfinite(exhaustive_cost) and np.any(finite):
        gap_tolerance = 1e-8 * max(1.0, abs(exhaustive_cost))
        gaps = 100.0 * (costs[finite] - exhaustive_cost) / max(abs(exhaustive_cost), 1e-300)
        percentiles = np.percentile(gaps, [50.0, 95.0], method="hazen")
        gap_hits = int(np.sum(finite & (np.abs(costs - exhaustive_cost) <= gap_tolerance)))
        gap = ExhaustiveGap(
            gap_hits,
            100.0 * gap_hits / number_runs,
            gap_tolerance,
            float(percentiles[0]),
            float(percentiles[1]),
            float(np.max(gaps)),
        )
    return RunStatistics(
        ranked,
        ranked[(len(ranked) + 1) // 2 - 1],
        ranked[-1],
        int(np.sum(finite)),
        100.0 * float(np.sum(finite)) / number_runs,
        best_cost,
        tolerance,
        int(np.sum(hits)),
        100.0 * float(np.sum(hits)) / number_runs,
        quartile_summary(costs[finite]) if np.any(finite) else None,
        quartile_summary(counts.astype(np.float64)),
        quartile_summary(elapsed),
        diversity,
        gap,
    )


def metaheuristic_study(
    problem: UavProblem,
    regions_by_component: Sequence[tuple[RegionQuery, ...]],
    exhaustive: FamilySearch,
    settings: UavFamilyOptions,
    entropy: int,
) -> tuple[ComponentMetaheuristic, ...]:
    """Repeat the genetic algorithm family search of each component type (step 6).

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the cost parameters.
    regions_by_component : sequence of tuple of RegionQuery
        Component region of each product, one tuple per component type.
    exhaustive : FamilySearch
        Exhaustive component family (step 3), the reference of the comparison.
    settings : UavFamilyOptions
        Study settings: runs, population, generations, allowances, and tolerance.
    entropy : int
        Entropy of the study (:func:`unit_stream`). Run ``r`` of component ``c`` draws from
        ``unit_stream(entropy, METAHEURISTIC_STREAM, c, r)``.

    Returns
    -------
    tuple of ComponentMetaheuristic
        Runs and statistics of each component type.

    Notes
    -----
    A genetic algorithm evolves a population of assignments over generations, so it searches
    the assignments without enumerating them. Each proposed assignment gets a commonality
    check and the cost search of step 3 (:func:`hybrid_family_optimizer`). Repeated runs show
    how reproducible the random search is; they prove no global optimum. Each run has its own
    stream, so no run depends on the draws of another run. One call of
    :func:`~designoptpy.sso.family.optimize_component_product_family_metaheuristic_runs` runs
    the runs of one component one after another and records the time of each run. The runs
    still run in this process: a run result holds local functions of the cost search, so a
    worker process could not return it. The family check of
    these runs uses the tolerance ``constraint_tolerance``, while step 3 uses the library
    default ``1e-6``, so the two searches can judge a pattern differently. Both pass the same
    hull rows to the linear-program test. With ``share_metaheuristic_answers``, the runs of one
    component share one memoizing finder (:func:`memoized_common_design`) and the solved
    assignments of their call (``share_solved_assignments``). A later run then repeats no
    commonality search and no cost solve of an earlier run; its run time counts only its new
    work.
    """
    studies: list[ComponentMetaheuristic] = []
    genetic = AssignmentGeneticOptions(
        population_size=settings.metaheuristic_population_size,
        generations=settings.metaheuristic_generations,
    )
    number_runs = settings.number_metaheuristic_runs
    for component, (name, regions, family) in enumerate(
        zip(COMPONENT_NAMES, regions_by_component, exhaustive.components, strict=True)
    ):
        common_design: CommonDesignOptions | CommonDesignFinder = common_design_options(
            problem, name, settings, with_constraint=False
        )
        if settings.share_metaheuristic_answers:
            # The family run adds the hull constraint and its tolerance to an options record,
            # but a finder must carry them itself.
            common_design = memoized_common_design(
                replace(
                    common_design_options(problem, name, settings, with_constraint=True),
                    feasibility_tolerance=settings.constraint_tolerance,
                )
            )
        runs = optimize_component_product_family_metaheuristic_runs(
            _cost_function(problem, name),
            regions,
            rngs=[
                unit_stream(entropy, METAHEURISTIC_STREAM, component, index)
                for index in range(number_runs)
            ],
            share_solved_assignments=settings.share_metaheuristic_answers,
            metaheuristic_options=genetic,
            optimizer=hybrid_family_optimizer,
            optimizer_options={
                "max_evaluations": settings.family_maximum_evaluations,
                "constraint_tolerance": settings.constraint_tolerance,
                "constraint_backoff": settings.constraint_backoff,
                "refinement_iterations": settings.refinement_iterations,
                "history_limit": settings.search_history_limit,
            },
            constraint_function=hull_constraint(name, data_folder=settings.feasibility_data_folder),
            common_design=common_design,
            feasibility_tolerance=settings.constraint_tolerance,
            run_started=functools.partial(_print_run_start, name, number_runs),
        )
        elapsed = np.array([run.diagnostics.elapsed_seconds for run in runs], dtype=np.float64)
        counts = np.array(
            [
                sum(1 for answer in run.assignment_results if np.isfinite(answer.cost))
                for run in runs
            ],
            dtype=np.int64,
        )
        best_exhaustive = family.cheapest()
        statistics = run_statistics(
            runs,
            elapsed,
            counts,
            None if best_exhaustive is None else float(best_exhaustive.optimization.cost),
        )
        studies.append(ComponentMetaheuristic(name, runs, elapsed, counts, statistics))
    return tuple(studies)


def _print_run_start(name: ComponentName, number_runs: int, index: int) -> None:
    """Print the progress line of one genetic algorithm run of step 6 when it starts.

    Parameters
    ----------
    name : ComponentName
        Component type of the run.
    number_runs : int
        Runs per component.
    index : int
        Zero-based run index.

    Returns
    -------
    None
        No return value; the line goes to standard output at once.
    """
    print(f"Metaheuristic: component {name}, run {index + 1} of {number_runs}.", flush=True)


@dataclass(frozen=True, slots=True, eq=False)
class StartRecord(ImmutableArrayRecord):
    """Store one start of an independent-design search (step 7).

    Attributes
    ----------
    name : str
        Start name: ``"seed"``, ``"stored"``, ``"box"``, ``"box-unshared"``, ``"component"``,
        ``"component-unshared"``, ``"metaheuristic"``, ``"compensation"``, or
        ``"compensation-unshared"``.
    design : ndarray of shape (13,) or None
        Start design; ``None`` when unavailable.
    status : {"searched", "invalid", "duplicate", "unavailable"}
        Outcome of the start.
    start_residual : ndarray or None
        Deficits of the start; ``None`` when not checked.
    start_cost : float or None
        Total production cost of a valid start.
    duplicate_of : int or None
        Index of the equal earlier start.
    result : ndarray of shape (13,) or None
        Kept design of the search: the result when it is valid and costs no more, else the
        start.
    cost : float or None
        Cost of the kept design.
    candidate_valid, candidate_accepted : bool
        Whether the search result is valid, and whether it replaced the start.
    search : PatternSearchResult or None
        Pattern-search result.
    elapsed_seconds : float or None
        Run time of the search.
    """

    name: str
    design: FloatArray | None
    status: StartStatus
    start_residual: FloatArray | None = None
    start_cost: float | None = None
    duplicate_of: int | None = None
    result: FloatArray | None = None
    cost: float | None = None
    candidate_valid: bool = False
    candidate_accepted: bool = False
    search: PatternSearchResult | None = field(default=None, metadata={"immutable": "opaque"})
    elapsed_seconds: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class IndependentDesigns(ImmutableArrayRecord):
    """Store the independent design of each product (step 7).

    Attributes
    ----------
    designs : ndarray of shape (n_products, 13)
        Kept design of each product.
    total_costs : ndarray of shape (n_products,)
        Total production cost of each kept design.
    performance : ndarray of shape (n_products, 10)
        Production cost of each component, then the five performance measures.
    physical_feasibility : ndarray of shape (n_products, 5)
        Hull deficits of each kept design.
    start_names : tuple of str
        Start of each kept design.
    starts : tuple of tuple of StartRecord
        Evidence of every start of every product.
    component_total_costs : ndarray of shape (5,)
        Cost of each component over all products plus one complexity cost per product.
    """

    designs: FloatArray
    total_costs: FloatArray
    performance: FloatArray
    physical_feasibility: FloatArray
    start_names: tuple[str, ...]
    starts: tuple[tuple[StartRecord, ...], ...]
    component_total_costs: FloatArray


def member_designs(
    problem: UavProblem, choices: Sequence[FamilyOptimizationCandidate | None]
) -> FloatArray:
    """Return the full design that each product receives in one family.

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the design bounds.
    choices : sequence of FamilyOptimizationCandidate or None
        Selected assignment of each component, in design-column order.

    Returns
    -------
    ndarray of shape (n_products, 13)
        Member designs; all NaN when a component has no selected finite assignment, because
        the family then gives no full design.
    """
    designs = np.full((len(problem.variant_names), problem.design_lower.size), np.nan)
    for name, choice in zip(COMPONENT_NAMES, choices, strict=True):
        if choice is None or choice.optimization.design is None:
            return np.full_like(designs, np.nan)
        columns = list(QUADROTOR_COMPONENTS[name].indices)
        width = len(columns)
        for variant, group in enumerate(choice.assignment.groups):
            designs[variant, columns] = choice.optimization.design[
                group * width : (group + 1) * width
            ]
    return designs


def independent_starts(
    problem: UavProblem,
    seeds: FloatArray,
    families: Sequence[FamilySearch],
    metaheuristic: Sequence[ComponentMetaheuristic] | None,
) -> tuple[tuple[str, FloatArray], ...]:
    """Return the named starts of the independent-design searches.

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the stored designs.
    seeds : ndarray of shape (n_products, 13)
        Qualified seeds.
    families : sequence of FamilySearch
        Box, component, and (when run) compensation family searches, in this order.
    metaheuristic : sequence of ComponentMetaheuristic or None
        Metaheuristic study, or ``None`` when it did not run.

    Returns
    -------
    tuple of (str, ndarray)
        Start name and the start of each product, ``(n_products, 13)``. A NaN row marks an
        unavailable start. The order is the seed, the stored design, the cheapest and the
        unshared family of each family search, and the best metaheuristic family after the
        component search.
    """
    starts: list[tuple[str, FloatArray]] = [
        ("seed", seeds),
        ("stored", problem.initial_designs),
    ]
    for family in families:
        starts.append(
            (
                family.kind,
                member_designs(problem, [component.cheapest() for component in family.components]),
            )
        )
        starts.append(
            (
                f"{family.kind}-unshared",
                member_designs(
                    problem,
                    [component.cheapest(unshared=True) for component in family.components],
                ),
            )
        )
        if family.kind == "component" and metaheuristic is not None:
            starts.append(
                (
                    "metaheuristic",
                    member_designs(problem, [component.best for component in metaheuristic]),
                )
            )
    return tuple(starts)


class _ProductModel:
    """Evaluate the cost and the constraints of one product with one model call per design.

    Pattern search asks for the objective and the constraints of the same design in two
    calls. The object keeps the responses of the last design, so the model runs once. This
    reuse of a computed result is memoization.
    """

    def __init__(self, problem: UavProblem, variant: int, data_folder: Path | None) -> None:
        """Store the product data of the model.

        Parameters
        ----------
        problem : UavProblem
            Product definitions.
        variant : int
            Zero-based product row.
        data_folder : pathlib.Path or None
            Catalogue folder of the model. Its facets load once here: the searches call the
            model with one row at a time, and a file check per call would dominate. A
            catalogue file that changes during the search is not detected.

        Returns
        -------
        None
            No return value.
        """
        self.problem = problem
        self.variant = variant
        self.hulls = {
            name: component_hull_facets(name, data_folder=data_folder) for name in COMPONENT_NAMES
        }
        self._key = b""
        self._costs = np.zeros(len(COMPONENT_NAMES))
        self._performance = np.zeros(5)
        self._physical = np.zeros(len(COMPONENT_NAMES))

    def responses(self, design: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return the component production costs, performance, and hull deficits of a design.

        Parameters
        ----------
        design : FloatArray
            Positive finite design of shape ``(13,)``.

        Returns
        -------
        tuple of FloatArray
            Production costs ``(5,)``, performance measures ``(5,)``, and hull deficits
            ``(5,)``.
        """
        row = np.ascontiguousarray(design, dtype=np.float64)
        key = row.tobytes()
        if key != self._key:
            result = drone_individual_design_model(
                row[None, :],
                payload_mass=float(self.problem.payloads[self.variant]),
                number_units=int(self.problem.number_units[self.variant]),
                economies_of_scale_factor=self.problem.economies_of_scale_factor,
                battery_voltage=self.problem.battery_voltage,
                hulls=self.hulls,
            )
            self._key = key
            self._costs = result.performance[0, : len(COMPONENT_NAMES)]
            self._performance = result.performance[0, len(COMPONENT_NAMES) :]
            self._physical = result.physical_feasibility[0]
        return self._costs, self._performance, self._physical

    def cost(self, points: FloatArray) -> FloatArray:
        """Return the total production cost of each design row.

        Parameters
        ----------
        points : FloatArray
            Design matrix of shape ``(n, 13)``.

        Returns
        -------
        FloatArray
            Total cost of each row, shape ``(n,)``.
        """
        return np.array([float(np.sum(self.responses(point)[0])) for point in points])

    def constraints(self, points: FloatArray) -> FloatArray:
        """Return the active requirement deficits and the hull deficits of each design row.

        Parameters
        ----------
        points : FloatArray
            Design matrix of shape ``(n, 13)``.

        Returns
        -------
        FloatArray
            Lower-limit deficits ``limit - measure`` of the finite lower limits, upper-limit
            deficits ``measure - limit`` of the finite upper limits, then the hull deficits;
            nonpositive values meet the requirements.
        """
        lower = self.problem.performance_lower[self.variant]
        upper = self.problem.performance_upper[self.variant]
        rows = []
        for point in points:
            _, performance, physical = self.responses(point)
            rows.append(
                np.concatenate(
                    (
                        (lower - performance)[np.isfinite(lower)],
                        (performance - upper)[np.isfinite(upper)],
                        physical,
                    )
                )
            )
        return np.vstack(rows)


def independent_designs(
    problem: UavProblem,
    evaluators: Sequence[MappingEvaluator],
    starts: Sequence[tuple[str, FloatArray]],
    settings: UavFamilyOptions,
) -> IndependentDesigns:
    """Find the cheapest independent design of each product from several valid starts (step 7).

    An independent design is the cheapest valid design of one product that shares no
    component. For each product, the function runs four steps:

    1. It takes the starts of :func:`independent_starts`.
    2. It skips a start that is unavailable, not valid, or equal to an earlier start.
    3. It minimizes the total production cost from each other start with pattern search,
       subject to the requirements and the hulls. Each search keeps its start unless its
       result is valid and costs the same or less.
    4. It keeps the cheapest design of all searches; equal costs keep the earlier start.

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the cost parameters.
    evaluators : sequence of MappingEvaluator
        Deficit evaluator of each product; it qualifies every start and result.
    starts : sequence of (str, ndarray)
        Named starts; the first is the seed.
    settings : UavFamilyOptions
        Study settings: ``individual_maximum_evaluations`` and ``constraint_tolerance``.

    Returns
    -------
    IndependentDesigns
        Kept designs, costs, responses, start evidence, and the component cost totals.

    Raises
    ------
    UavFamilyError
        If the seed of a product is not a valid design with a finite cost.

    Notes
    -----
    Pattern search is local: it ends at the minimum of the basin of attraction of its start,
    the set of starts that lead to this minimum. The seed comes from a repair that depends on
    the requirements, so a search from the seed alone can end more expensive than a valid
    design that the run already holds. The cheapest result of several local searches from
    different starts is a multi-start search. Every search returns a valid design that costs
    no more than its start, so an independent design never costs more than any valid start.
    A cheaper reference makes the family comparison less favorable, but truer. The search does
    not prove a global minimum: every search is local and bounded.
    """
    lower = problem.design_lower
    count = len(problem.variant_names)
    designs = np.zeros((count, lower.size))
    totals = np.zeros(count)
    performance = np.zeros((count, 2 * len(COMPONENT_NAMES)))
    physical = np.zeros((count, len(COMPONENT_NAMES)))
    names: list[str] = []
    evidence: list[tuple[StartRecord, ...]] = []
    for variant, product in enumerate(problem.variant_names):
        started = time.perf_counter()
        model = _ProductModel(problem, variant, settings.feasibility_data_folder)
        records: list[StartRecord] = []
        for name, start_designs in starts:
            design = np.array(start_designs[variant], dtype=np.float64)
            if not np.all(np.isfinite(design)):
                records.append(StartRecord(name, None, "unavailable"))
                continue
            earlier = next(
                (
                    index
                    for index, record in enumerate(records)
                    if record.design is not None and np.array_equal(record.design, design)
                ),
                None,
            )
            if earlier is not None:
                records.append(StartRecord(name, design, "duplicate", duplicate_of=earlier))
                continue
            records.append(_search_from_start(name, design, evaluators[variant], model, settings))
        if records[0].status != "searched":
            raise UavFamilyError(f"the seed of {product} must be a valid design with a cost")
        # A strict comparison keeps the earlier start of equal costs.
        best, best_cost = 0, np.inf if records[0].cost is None else records[0].cost
        for index, record in enumerate(records):
            if record.status == "searched" and record.cost is not None and record.cost < best_cost:
                best, best_cost = index, record.cost
        kept = records[best]
        if kept.result is None or kept.cost is None:
            raise UavFamilyError(f"the kept design of {product} has no cost")
        designs[variant] = kept.result
        totals[variant] = kept.cost
        costs, measures, deficits = model.responses(kept.result)
        performance[variant] = np.concatenate((costs, measures))
        physical[variant] = deficits
        names.append(kept.name)
        evidence.append(tuple(records))
        searched = sum(1 for record in records if record.status == "searched")
        print(
            f"Independent design of {product}: {searched} of {len(records)} starts searched; "
            f"kept the result from the {kept.name} start, cost {kept.cost:.10g} "
            f"(from the seed alone: {records[0].cost:.10g}); "
            f"{time.perf_counter() - started:.1f} s.",
            flush=True,
        )
    component_totals = np.sum(performance[:, : len(COMPONENT_NAMES)], axis=0) + (
        problem.complexity_cost * count
    )
    return IndependentDesigns(
        designs, totals, performance, physical, tuple(names), tuple(evidence), component_totals
    )


def _search_from_start(
    name: str,
    design: FloatArray,
    evaluator: MappingEvaluator,
    model: _ProductModel,
    settings: UavFamilyOptions,
) -> StartRecord:
    """Qualify one start and, when it is valid, minimize the cost from it.

    Parameters
    ----------
    name : str
        Start name.
    design : ndarray of shape (13,)
        Finite start design.
    evaluator : MappingEvaluator
        Deficit evaluator of the product.
    model : _ProductModel
        Cost and constraint model of the product.
    settings : UavFamilyOptions
        Study settings.

    Returns
    -------
    StartRecord
        ``"invalid"`` for a start that does not qualify; ``"searched"`` with the kept design
        otherwise. The search result replaces the start only when it is valid and costs the
        same or less.
    """
    lower, upper = model.problem.design_lower, model.problem.design_upper
    valid, residual = qualify_design(evaluator, design, lower, upper)
    if not valid:
        return StartRecord(name, design, "invalid", start_residual=residual)
    start_cost = float(model.cost(design[None, :])[0])
    if not np.isfinite(start_cost):
        return StartRecord(name, design, "invalid", start_residual=residual)
    started = time.perf_counter()
    search = pattern_search(
        OptimizationProblem(
            objective=model.cost,
            initial_design=design,
            bounds=Bounds(lower, upper),
            constraints=NonlinearConstraints(
                inequality=model.constraints, tolerance=settings.constraint_tolerance
            ),
            name="independent design",
        ),
        options=PatternSearchOptions(
            max_iterations=100 * design.size,
            max_evaluations=_UNLIMITED_EVALUATIONS
            if settings.individual_maximum_evaluations is None
            else settings.individual_maximum_evaluations,
            history_limit=settings.search_history_limit,
        ),
    )
    candidate = np.asarray(search.point, dtype=np.float64).reshape(-1)
    candidate_valid, _ = qualify_design(evaluator, candidate, lower, upper)
    candidate_cost = float(model.cost(candidate[None, :])[0]) if candidate_valid else np.inf
    accepted = candidate_valid and np.isfinite(candidate_cost) and candidate_cost <= start_cost
    return StartRecord(
        name,
        design,
        "searched",
        start_residual=residual,
        start_cost=start_cost,
        result=candidate if accepted else design,
        cost=candidate_cost if accepted else start_cost,
        candidate_valid=candidate_valid,
        candidate_accepted=bool(accepted),
        search=search,
        elapsed_seconds=time.perf_counter() - started,
    )


@dataclass(frozen=True, slots=True, eq=False)
class SearchCostSummary(ImmutableArrayRecord):
    """Compare the cheapest family of one family search with the independent designs.

    Attributes
    ----------
    kind : {"box", "component", "compensation"}
        Family search.
    total : float or None
        Sum of the cheapest finite cost of each component; ``None`` when a component has none.
    component_minimum : tuple of (float or None)
        Cheapest finite cost of each component.
    unavailable_components : tuple of str
        Components without a finite cost.
    relative_difference : float or None
        ``(total - individual total) / individual total * 100``; negative values are savings.
        ``None`` when a total is unavailable or the individual total is zero.
    """

    kind: FamilyKind
    total: float | None
    component_minimum: tuple[float | None, ...]
    unavailable_components: tuple[str, ...]
    relative_difference: float | None


@dataclass(frozen=True, slots=True, eq=False)
class CostSummary(ImmutableArrayRecord):
    """Compare the family cost of each search with the independent designs.

    Attributes
    ----------
    individual_total : float or None
        Total cost of the independent designs, including one complexity cost per product and
        component; ``None`` unless every component total is finite.
    searches : tuple of SearchCostSummary
        Box, component, and (when run) compensation summaries.
    """

    individual_total: float | None
    searches: tuple[SearchCostSummary, ...]

    def search(self, kind: FamilyKind) -> SearchCostSummary:
        """Return the summary of one family search.

        Parameters
        ----------
        kind : {"box", "component", "compensation"}
            Family search.

        Returns
        -------
        SearchCostSummary
            Summary of that search.

        Raises
        ------
        KeyError
            If the search did not run.
        """
        for summary in self.searches:
            if summary.kind == kind:
                return summary
        raise KeyError(kind)


def cost_summary(families: Sequence[FamilySearch], independent: IndependentDesigns) -> CostSummary:
    """Compare the cheapest family of each search with the independent designs and print it.

    Parameters
    ----------
    families : sequence of FamilySearch
        Family searches to compare.
    independent : IndependentDesigns
        Independent designs of step 7.

    Returns
    -------
    CostSummary
        Totals and relative differences.

    Notes
    -----
    A missing component cost cannot be replaced by a number without claiming a cost that no
    search found, so the total stays unavailable. A zero individual total also leaves the
    difference unavailable.
    """
    totals = independent.component_total_costs
    individual = float(np.sum(totals)) if np.all(np.isfinite(totals)) else None
    summaries: list[SearchCostSummary] = []
    for family in families:
        minima = tuple(
            None if (best := component.cheapest()) is None else float(best.optimization.cost)
            for component in family.components
        )
        missing = tuple(
            component.name
            for component, value in zip(family.components, minima, strict=True)
            if value is None
        )
        total = None if missing else float(sum(value for value in minima if value is not None))
        difference = (
            None
            if total is None or individual is None or individual == 0.0
            else (total - individual) / individual * 100.0
        )
        summaries.append(SearchCostSummary(family.kind, total, minima, missing, difference))
        if difference is None:
            reason = (
                f" (no finite assignment cost for {', '.join(missing)})"
                if missing
                else " (individual total unavailable or zero)"
            )
            print(f"Relative cost difference ({family.kind} vs individual): unavailable{reason}")
        else:
            print(
                f"Relative cost difference ({family.kind} vs individual): {difference:.6g} % "
                f"(family {total:.10g}, individual {individual:.10g})"
            )
    return CostSummary(individual, tuple(summaries))


@dataclass(frozen=True, slots=True, eq=False)
class UavFamilyResult(ImmutableArrayRecord):
    """Store the key results of one run of the study.

    Attributes
    ----------
    options : UavFamilyOptions
        Settings of the run.
    run_folder : pathlib.Path or None
        Folder of the recorded run; ``None`` without files.
    status : {"model-preview", "complete"}
        ``"model-preview"`` when only the stored designs were evaluated.
    problem : UavProblem
        Product definitions.
    stored_performance, stored_physical_feasibility : ndarray of shape (5, 5)
        Model responses of the stored designs, one product per row. The preview does not
        qualify them.
    seeds : tuple of UavSeedSearchResult or None
        Step 1.
    solution_spaces : tuple of ProductSolutionSpaces or None
        Step 2.
    box_family, component_family : FamilySearch or None
        Step 3.
    compensation : CompensationStudy or None
        Step 4; ``None`` when it did not run.
    commonality_heuristic : tuple of CliqueGroupingResult or None
        Step 5; ``None`` when it did not run.
    metaheuristic : tuple of ComponentMetaheuristic or None
        Step 6; ``None`` when it did not run.
    independent : IndependentDesigns or None
        Step 7.
    cost_summary : CostSummary or None
        Family cost of each search against the independent designs.
    step_seconds : mapping of str to float
        Run time of each step and of the figures.
    elapsed_seconds : float
        Run time of the whole run.
    figures : tuple
        Summary figures kept open (``keep_figures=True`` of :func:`run`); empty otherwise.
        Case figures are never kept.

    Notes
    -----
    The record holds live objects (regions, solver records) without a file form. A run with a
    run folder saves their numerical outcomes in ``Results.json`` and the checkpoints
    (:mod:`uav_product_family_results`); :func:`redraw_figures` draws the figures from them.
    """

    options: UavFamilyOptions
    run_folder: Path | None
    status: Literal["model-preview", "complete"]
    problem: UavProblem
    stored_performance: FloatArray
    stored_physical_feasibility: FloatArray
    seeds: tuple[UavSeedSearchResult, ...] | None = None
    solution_spaces: tuple[ProductSolutionSpaces, ...] | None = None
    box_family: FamilySearch | None = None
    component_family: FamilySearch | None = None
    compensation: CompensationStudy | None = None
    commonality_heuristic: tuple[CliqueGroupingResult, ...] | None = None
    metaheuristic: tuple[ComponentMetaheuristic, ...] | None = None
    independent: IndependentDesigns | None = None
    cost_summary: CostSummary | None = None
    step_seconds: Mapping[str, float] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    figures: tuple[object, ...] = field(default=(), metadata={"immutable": "opaque"})

    @property
    def families(self) -> tuple[FamilySearch, ...]:
        """Return the family searches that ran: box, component, and compensation.

        No call-time inputs.

        Returns
        -------
        tuple of FamilySearch
            Family searches in this order; empty for a preview.
        """
        searches = [self.box_family, self.component_family]
        if self.compensation is not None:
            searches.append(self.compensation.family)
        return tuple(search for search in searches if search is not None)


def print_commonality_report(
    family: FamilySearch, heuristic: Sequence[CliqueGroupingResult]
) -> None:
    """Print the exhaustive and the heuristic commonality results of each component.

    Parameters
    ----------
    family : FamilySearch
        Exhaustive component family (step 3).
    heuristic : sequence of CliqueGroupingResult
        Clique heuristic (step 5).

    Returns
    -------
    None
        The function prints only.

    Notes
    -----
    The exhaustive row is the finite assignment with the fewest designs; the heuristic row
    stays an estimate.
    """
    for component, grouping in zip(family.components, heuristic, strict=True):
        print(f"Component: {component.name}")
        _print_pattern_counts(component)
        fewest = min(
            component.finite_candidates,
            key=lambda candidate: candidate.assignment.number_of_groups,
            default=None,
        )
        print(
            f"  Heuristic assignment: {list(grouping.assignment.groups)}; "
            f"stop {grouping.stop_reason}"
        )
        print(
            "  Exhaustive assignment with the fewest designs: "
            f"{'N/A' if fewest is None else list(fewest.assignment.groups)}"
        )


def _print_pattern_counts(component: ComponentFamily) -> None:
    """Print the feasible, failed, and unresolved patterns of one component family.

    Parameters
    ----------
    component : ComponentFamily
        Component family with a commonality validation.

    Returns
    -------
    None
        The function prints only; a box family prints nothing.
    """
    validation = component.validation
    if validation is None:
        return
    print(
        f"  Patterns: feasible {validation.patterns.shape[0]}; "
        f"failed {validation.failed_patterns.shape[0]}; "
        f"unresolved {validation.unresolved_patterns.shape[0]}; "
        f"checks {validation.number_evaluations}; pruned {validation.number_pruned}; "
        f"stop {validation.stop_reason}"
    )


def print_metaheuristic_report(
    family: FamilySearch, study: Sequence[ComponentMetaheuristic]
) -> None:
    """Compare the metaheuristic runs with the exhaustive family search of each component.

    Parameters
    ----------
    family : FamilySearch
        Exhaustive component family (step 3).
    study : sequence of ComponentMetaheuristic
        Metaheuristic study (step 6).

    Returns
    -------
    None
        The function prints only.

    Notes
    -----
    Cost summaries use the finite runs; hit percentages divide by all runs. The exhaustive
    result is the bounded reference, not a certified optimum.
    """
    for component, runs in zip(family.components, study, strict=True):
        statistics = runs.statistics
        exhaustive = component.cheapest()
        best = runs.best
        print(f"Component: {component.name}")
        print(
            f"  Metaheuristic best (run {statistics.ranked_runs[0] + 1} of {len(runs.runs)}): "
            f"{list(best.assignment.groups)}; cost {_value_text(best.optimization.cost)}"
        )
        print(
            "  Exhaustive best: "
            f"{'N/A' if exhaustive is None else list(exhaustive.assignment.groups)}; cost "
            f"{'N/A' if exhaustive is None else _value_text(exhaustive.optimization.cost)}"
        )
        print(
            f"  Finite-cost runs: {statistics.number_finite_runs}/{len(runs.runs)} "
            f"({statistics.finite_percent:.1f}%); best-cost hits "
            f"{statistics.best_cost_hit_count}/{len(runs.runs)}"
        )
        if statistics.cost_summary is not None:
            summary = statistics.cost_summary
            print(
                f"  Cost: best {summary.minimum:.10g}; median {summary.median:.10g}; "
                f"worst {summary.maximum:.10g}; IQR {summary.interquartile_range:.6g}"
            )
        if statistics.diversity is not None:
            diversity = statistics.diversity
            print(
                f"  Assignment diversity: {diversity.number_distinct} distinct; most frequent "
                f"{list(diversity.most_frequent)} in {diversity.most_frequent_count}/"
                f"{diversity.number_finite_runs} runs"
            )
        runtime = statistics.runtime_summary
        print(f"  Runtime (s): total {runtime.total:.3g}; median {runtime.median:.3g}")
        if statistics.exhaustive_gap is not None:
            gap = statistics.exhaustive_gap
            print(
                f"  Exhaustive-best hits: {gap.hit_count}/{len(runs.runs)}; gap (%) median "
                f"{gap.median_gap_percent:.3g}, 95th percentile "
                f"{gap.percentile95_gap_percent:.3g}, worst {gap.worst_gap_percent:.3g}"
            )


def _value_text(value: float) -> str:
    """Format a cost for a report; ``"N/A"`` for an unavailable (nonfinite) cost.

    Parameters
    ----------
    value : float
        Cost.

    Returns
    -------
    str
        Ten significant digits, or ``"N/A"``.
    """
    return f"{value:.10g}" if np.isfinite(value) else "N/A"


def preview_stored_designs(
    problem: UavProblem, data_folder: Path | None
) -> tuple[FloatArray, FloatArray]:
    """Evaluate the stored design of each product and print its responses.

    Parameters
    ----------
    problem : UavProblem
        Product definitions with the stored designs.
    data_folder : pathlib.Path or None
        Catalogue folder of the model.

    Returns
    -------
    performance, physical_feasibility : tuple of ndarray of shape (5, 5)
        Model responses, one product per row. The preview qualifies no design.
    """
    performance = np.zeros((len(problem.variant_names), 5))
    physical = np.zeros((len(problem.variant_names), len(COMPONENT_NAMES)))
    for variant, name in enumerate(problem.variant_names):
        result = quadrotor_uav_model(
            problem.initial_designs[variant : variant + 1],
            float(problem.payloads[variant]),
            feasibility_data_folder=data_folder,
            battery_voltage=problem.battery_voltage,
        )
        performance[variant] = result.performance[0]
        physical[variant] = result.physical_feasibility[0]
        print(
            f"Stored design of {name}: thrust-to-weight {performance[variant, 0]:.3g}, hover "
            f"time {performance[variant, 1]:.3g} min, speed {performance[variant, 2]:.3g} m/s, "
            f"clearance {performance[variant, 3]:.3g} m, package size "
            f"{performance[variant, 4]:.3g} inch; largest hull deficit "
            f"{np.max(physical[variant]):.3g}."
        )
    return performance, physical


def run(
    options: UavFamilyOptions | None = None,
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> UavFamilyResult:
    """Run the product-family study: steps 1 to 7, the cost summary, and the figures.

    Parameters
    ----------
    options : UavFamilyOptions or None, default=None
        Settings of the run. ``None`` runs the full study; :data:`FAST_FIRST_RUN` holds small
        budgets.
    results_folder : str or pathlib.Path or None, default="RESULTS"
        Parent of a new ``uav_product_family/<timestamp>`` run folder; a relative path starts
        at the current folder. The run folder records the console output in
        ``Console Output.txt``, one checkpoint ``checkpoint-product-<p>.json`` per finished
        product, and ``Results.json``, and saves the summary figures and, with
        :attr:`UavFamilyOptions.case_figures`, the case figures in the formats of
        :attr:`UavFigureOptions.formats` (PNG and PDF files by default). ``None`` writes no
        file.
    show_figures : bool, default=True
        Display the summary figures at the end of the run, after the run folder closes.
        Without ``keep_figures``, the display blocks until the user closes the windows, and
        then the figures close.
    keep_figures : bool, default=False
        Keep the summary figures open after the function returns, also when they are saved,
        and return them in :attr:`UavFamilyResult.figures`. With ``show_figures``, the windows
        open without blocking. Without it, nothing displays until the caller calls
        ``plt.show()``.

    Returns
    -------
    UavFamilyResult
        Key results of every step, the step times, and the summary figures kept open.

    Raises
    ------
    FileNotFoundError, ValueError
        If a catalogue file of ``feasibility_data_folder`` is absent or malformed. The run
        folder is not created.
    UavFamilyError
        If a seed does not qualify, or if the compensation study cannot keep its family.

    Notes
    -----
    Each product of step 2 and each genetic run of step 6 draws from its own stream of
    ``random_seed``; the seed and A-space searches of step 4 draw from one study stream of
    ``random_seed`` in step order (:func:`unit_stream`).

    The run draws figures only when :attr:`UavFamilyOptions.create_figures` holds and the run
    saves, shows, or keeps them. The summary figures show, for each component, the solution
    spaces, the family cost against the number of component designs, and with step 6 the run
    distributions. ``results_folder``, ``show_figures``, and ``keep_figures`` decide whether
    they are saved, shown, and kept. The case figures are only saved (see
    :attr:`UavFamilyOptions.case_figures`). :attr:`UavFamilyOptions.figures` sets their sizes
    and display toggles. The preview draws no figure. ``step_seconds["figures"]`` exists only
    when the run drew figures.

    ``Results.json`` holds the settings (the catalogue as ``"bundled"`` or ``"custom"``, never a
    path) and the results: the status, the products, and the stored-design responses; a
    complete run adds the seeds, the step times, the cost summary, and the figure data. The
    preview writes it at its end. A complete run writes it after the cost summary, before the
    figures, so a figure failure cannot lose the data of a redraw, and, when it draws figures,
    again after them with ``step_seconds["figures"]`` and the final run time. Each checkpoint
    holds its own product: the seeds, its box space, its component regions as polytopes, its
    run times, and its two run histories. With workers, the checkpoints are written in
    completion order; the file set and the numbers do not depend on the worker count.

    The windows open only after the run folder closes. While the run folder is open, it
    captures the console output of the whole process. Showing after it closes makes
    ``Console Output.txt`` complete before any window opens, and releases the console for
    the time that the windows are open.

    The run time grows with the SSO iterations and samples, the padding, and the planar cut
    counts; the component searches of step 2 take most of it. Step 4 adds a second set of
    component searches whose evaluations each run a B-space search.
    """
    settings = UavFamilyOptions() if options is None else options
    # A figure is useful only when the run saves, shows, or keeps it, and create_figures=False
    # turns every figure off.
    draw_figures = settings.create_figures and (
        results_folder is not None or show_figures or keep_figures
    )
    started = time.perf_counter()
    # The catalogue facets load before the run folder opens, so a missing catalogue creates
    # no folder. They load once; a file that changes during the run is not detected.
    hulls = {
        name: component_hull_facets(name, data_folder=settings.feasibility_data_folder)
        for name in COMPONENT_NAMES
    }
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(folder_name="uav_product_family", results_folder=Path(results_folder))
    ) as archive:
        run_folder = None if archive is None else archive.path
        if run_folder is not None:
            print(f"Run folder: {run_folder}", flush=True)
        problem = uav_problem(battery_voltage=settings.battery_voltage)
        performance, physical = preview_stored_designs(problem, settings.feasibility_data_folder)
        result = UavFamilyResult(
            settings, run_folder, "model-preview", problem, performance, physical
        )
        if not settings.run_optimization:
            print("Preview only. Set run_optimization=True to run steps 1 to 7.")
            if run_folder is not None:
                write_uav_results(run_folder, result, elapsed_seconds=time.perf_counter() - started)
            return replace(result, elapsed_seconds=time.perf_counter() - started)
        print(
            f"Steps 1 to 7 start for {len(problem.variant_names)} products. Each box and "
            f"component solution space search runs {settings.maximum_iterations} exploration "
            f"and {settings.maximum_iterations} consolidation iterations with "
            f"{settings.number_samples} samples per iteration. For a short first run, stop "
            "with Ctrl+C and call run(FAST_FIRST_RUN)."
            + (
                ""
                if settings.create_figures
                else " The run draws no figure (create_figures=False)."
            )
            + (
                ""
                if run_folder is None
                else " The run records Console Output.txt, a checkpoint per product, Results.json"
                + (", and the figures" if draw_figures else "")
                + " in the run folder."
            ),
            flush=True,
        )
        evaluators = tuple(
            uav_variant_evaluator(problem, variant, hulls=hulls)
            for variant in range(len(problem.variant_names))
        )
        seed_sequence = np.random.SeedSequence(settings.random_seed)
        # An integer seed, or the integer entropy that SeedSequence drew for None.
        entropy = seed_sequence.entropy
        assert isinstance(entropy, int)
        rng = np.random.default_rng(seed_sequence)
        start_state: Mapping[str, object] = copy.deepcopy(rng.bit_generator.state)
        steps: dict[str, float] = {}

        # Step 1: one qualified seed per product, before any search.
        step_started = time.perf_counter()
        seeds = qualify_seeds(problem, evaluators, settings)
        seed_designs = np.vstack([search.seeds[0] for search in seeds])
        steps["seeds"] = time.perf_counter() - step_started
        print(f"Step 1: qualified the seeds in {steps['seeds']:.1f} s.", flush=True)

        # Step 2: box and component solution spaces of each product.
        step_started = time.perf_counter()

        def checkpoint(index: int, space: ProductSolutionSpaces) -> None:
            """Write the checkpoint of one finished product into the run folder.

            Parameters
            ----------
            index : int
                Zero-based product index.
            space : ProductSolutionSpaces
                Box and component search of the product.

            Returns
            -------
            None
                No return value.
            """
            assert run_folder is not None
            write_product_checkpoint(
                run_folder,
                index + 1,
                problem.variant_names[index],
                seed_designs,
                space,
                options=settings,
                elapsed_seconds=time.perf_counter() - started,
            )

        spaces = grow_solution_spaces(
            problem,
            evaluators,
            seed_designs,
            settings,
            entropy,
            on_product=None if run_folder is None else checkpoint,
        )
        steps["solution_spaces"] = time.perf_counter() - step_started
        print(f"Step 2: grew the solution spaces in {steps['solution_spaces']:.1f} s.", flush=True)
        regions = [
            tuple(candidate_regions(space.component)[index] for space in spaces)
            for index in range(len(COMPONENT_NAMES))
        ]

        # Step 3: family design in the box and in the component spaces. One memoizing finder
        # per component serves the commonality searches of steps 3 and 5.
        step_started = time.perf_counter()
        finders = {
            name: memoized_common_design(
                common_design_options(problem, name, settings, with_constraint=True)
            )
            for name in COMPONENT_NAMES
        }
        box_family = box_family_search(problem, spaces, settings)
        component_family = FamilySearch(
            "component",
            component_family_search(problem, regions, COMPONENT_NAMES, settings, finders),
        )
        steps["family"] = time.perf_counter() - step_started
        print(f"Step 3: searched the families in {steps['family']:.1f} s.", flush=True)

        # Step 4 (optional): solution-compensation spaces.
        compensation: CompensationStudy | None = None
        if settings.use_compensation:
            step_started = time.perf_counter()
            compensation = compensation_study(
                problem, evaluators, seed_designs, settings, rng, start_state
            )
            steps["compensation"] = time.perf_counter() - step_started

        # Step 5 (optional): fewest designs by the clique heuristic.
        heuristic: tuple[CliqueGroupingResult, ...] | None = None
        if settings.run_commonality_heuristic:
            step_started = time.perf_counter()
            heuristic = commonality_heuristic(problem, regions, settings, finders)
            steps["commonality_heuristic"] = time.perf_counter() - step_started
            print(
                f"Step 5: estimated the fewest designs in {steps['commonality_heuristic']:.1f} s.",
                flush=True,
            )

        # Step 6 (optional): repeated genetic algorithm family searches.
        metaheuristic: tuple[ComponentMetaheuristic, ...] | None = None
        if settings.run_metaheuristic:
            step_started = time.perf_counter()
            metaheuristic = metaheuristic_study(
                problem, regions, component_family, settings, entropy
            )
            steps["metaheuristic"] = time.perf_counter() - step_started

        # Step 7: independent designs from several valid starts, the cost reference.
        step_started = time.perf_counter()
        families: list[FamilySearch] = [box_family, component_family]
        if compensation is not None:
            families.append(compensation.family)
        independent = independent_designs(
            problem,
            evaluators,
            independent_starts(problem, seed_designs, families, metaheuristic),
            settings,
        )
        steps["independent"] = time.perf_counter() - step_started
        print(f"Step 7: optimized the independent designs in {steps['independent']:.1f} s.")

        # Reports and the cost summary.
        if heuristic is not None:
            print_commonality_report(component_family, heuristic)
        if metaheuristic is not None:
            print_metaheuristic_report(component_family, metaheuristic)
        summary = cost_summary(families, independent)
        result = replace(
            result,
            status="complete",
            seeds=seeds,
            solution_spaces=spaces,
            box_family=box_family,
            component_family=component_family,
            compensation=compensation,
            commonality_heuristic=heuristic,
            metaheuristic=metaheuristic,
            independent=independent,
            cost_summary=summary,
        )
        figures: tuple[Figure, ...] = ()
        figure_data = uav_figure_data(result) if draw_figures or run_folder is not None else None
        if run_folder is not None:
            # Before the figures: a figure failure must not lose the data of a redraw.
            write_uav_results(
                run_folder,
                replace(result, step_seconds=steps),
                elapsed_seconds=time.perf_counter() - started,
                figure_data=figure_data,
            )
        if draw_figures:
            assert figure_data is not None
            step_started = time.perf_counter()
            # Matplotlib loads only when the run draws figures.
            if TYPE_CHECKING or __package__:
                from .uav_product_family_figures import draw_family_figures
            else:
                from uav_product_family_figures import draw_family_figures
            # The case figures are only saved, so they need the run folder.
            case = settings.case_figures and run_folder is not None
            figures = draw_family_figures(
                figure_data,
                save_folder=run_folder,
                assignment_figures=case,
                search_metric_figures=case,
                # A shown summary figure must stay open after the run folder closes.
                keep_figures=show_figures or keep_figures,
                options=settings.figures,
            )
            steps["figures"] = time.perf_counter() - step_started
            if run_folder is not None:
                # The final write adds the figure time and the final run time.
                write_uav_results(
                    run_folder,
                    replace(result, step_seconds=steps),
                    elapsed_seconds=time.perf_counter() - started,
                    figure_data=figure_data,
                )
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.")
    # The run folder is closed, so its console log is complete before any window opens.
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return replace(
        result,
        step_seconds=steps,
        elapsed_seconds=elapsed,
        figures=figures if keep_figures else (),
    )


def redraw_figures(
    results_file: str | Path,
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    case_figures: bool = True,
    options: UavFigureOptions | None = None,
    input_limits: InputLimits | None = None,
) -> tuple[Figure, ...]:
    """Draw the figures of a saved run again from its ``Results.json``, without any search.

    Parameters
    ----------
    results_file : str or pathlib.Path
        ``Results.json`` of a complete run, written by this study or by DesignOptRs.
    results_folder : str or pathlib.Path or None, default="RESULTS"
        Parent of a new ``uav_product_family/<timestamp>`` run folder that receives the console
        output and the figure files; ``None`` writes no file. The redraw writes no
        ``Results.json`` and no checkpoint.
    show_figures : bool, default=True
        Display the summary figures after the run folder closes, as :func:`run` does.
    keep_figures : bool, default=False
        Keep the summary figures open and return them.
    case_figures : bool, default=True
        Also draw the case figures (assignment and convergence figures); they need a run
        folder, because each one is saved and closed at once.
    options : UavFigureOptions or None, default=None
        Display settings of the redraw; ``None`` uses ``UavFigureOptions()``. The saved settings
        of the run are informative only.
    input_limits : InputLimits or None, default=None
        Limits of the file reader; ``None`` uses ``InputLimits()`` (50 MiB).

    Returns
    -------
    tuple of Figure
        Summary figures kept open; empty without ``keep_figures``.

    Raises
    ------
    ValueError
        If the file is not a valid results file, holds no figure data (a preview or an
        unfinished run), or holds malformed figure data. The file is read before any folder is
        created, so a bad file creates no folder.

    Notes
    -----
    The figure data holds every value that a figure draws, so the redraw gives the figure files
    of the run (the formats follow ``options``).
    """
    data = read_uav_figure_data(results_file, input_limits=input_limits)
    settings = UavFigureOptions() if options is None else options
    figures: tuple[Figure, ...] = ()
    # Matplotlib loads only when figures are drawn.
    if TYPE_CHECKING or __package__:
        from .uav_product_family_figures import draw_family_figures
    else:
        from uav_product_family_figures import draw_family_figures
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(folder_name="uav_product_family", results_folder=Path(results_folder))
    ) as archive:
        run_folder = None if archive is None else archive.path
        if run_folder is not None:
            print(f"Run folder: {run_folder}", flush=True)
        print(f"Redrawing the figures of {results_file}.", flush=True)
        case = case_figures and run_folder is not None
        figures = draw_family_figures(
            data,
            save_folder=run_folder,
            assignment_figures=case,
            search_metric_figures=case,
            keep_figures=show_figures or keep_figures,
            options=settings,
        )
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return figures if keep_figures else ()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the quadrotor product-family study, record it below RESULTS, and show its "
            "summary figures."
        )
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the small settings of FAST_FIRST_RUN instead of the full study",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="worker processes of step 2 (default 1); the results do not depend on it",
    )
    parser.add_argument(
        "--redraw",
        metavar="RESULTS_FILE",
        default=None,
        help="draw the figures of a saved Results.json again and run no step",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="write no file: no run folder, console log, or figure file",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="do not display the summary figures at the end of the run",
    )
    arguments = parser.parse_args()
    if arguments.redraw is not None:
        # A redraw runs no step, so a study option would be silently unused.
        for flag, given in (
            ("--fast-first-run", arguments.fast_first_run),
            ("--workers", arguments.workers is not None),
        ):
            if given:
                parser.error(f"--redraw draws saved results and runs no step; remove {flag}")
        redraw_figures(
            arguments.redraw,
            results_folder=None if arguments.no_save else "RESULTS",
            show_figures=not arguments.no_show,
        )
    else:
        # The library writes progress records but adds no log handlers. Display the INFO
        # records, one per SSO iteration, while the searches run.
        logging.basicConfig(level=logging.INFO)
        run(
            replace(
                FAST_FIRST_RUN if arguments.fast_first_run else UavFamilyOptions(),
                workers=1 if arguments.workers is None else arguments.workers,
            ),
            results_folder=None if arguments.no_save else "RESULTS",
            show_figures=not arguments.no_show,
        )
