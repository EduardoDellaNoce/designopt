# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare three start-reuse policies of the compensation search on the cinematic quadrotor.

Terms. The 13 design variables of the quadrotor split into two groups. The A-space holds the
early-decision variables: motor, frame, electronic speed controller (ESC), and battery (columns
0 to 9). A compensation search keeps them fixed. The B-space holds the late-decision
(compensation) variables: propeller diameter, pitch, and mass of four propellers (columns 10 to
12), which the search changes. A design is good when it meets all five performance requirements
(thrust-to-weight ratio, hover time, maximum speed, propeller clearance, and package size), and
physically feasible when its component properties lie inside the five catalogue hulls. A valid
design is good and physically feasible. A valid design found for a fixed A-space design is a
witness: it proves that the B-space can compensate that A-space design. A witnessed false
negative is an A-space design for which a policy search failed although the independent check
found a witness.

What a call does. :func:`run` repeats the formula study of
``simple_examples/benchmarking_solution_compensation_spaces.py`` on one physical problem, the
cinematic product of ``application_examples/uav_seed_search.py`` (payload 500 g, battery
voltage 24 V). Every compensation search is bounded by one sampling box. The call runs:

1. Shared stages, once: the initialization (a minimization of the performance score from the
   stored start over the whole design space), the center check (one evaluation of the center of
   the sampling box), and the preparation (solves from Latin hypercube starts in the sampling
   box; the valid results are the prepared designs).
2. For each run: Latin hypercube A-space designs in the sampling box, the independent witness
   search of each one, and the three policies Old, ModeA, and ModeB on the same designs.

It prints the stage ledger (the model rows of each shared stage), one line per run, and the
summary table of the formula study (counts, model rows, statistics, and the witnessed false
negatives), and it draws the model rows of each policy per run.

By default, a call records the study in a new ``RESULTS/uav_compensation_benchmark/<timestamp>``
folder below the current folder: ``Console Output.txt``, a copy of the console output; the
figure ``Cinematic-ModelEvaluations.png`` and ``.pdf``; and ``Results.json`` with the settings,
the problem record (with the catalogue facets), the solver budgets, the shared work, and every
run. The file is replaced after each finished run (a checkpoint with ``complete`` false) and
written a last time with ``complete`` true. After the run folder closes, the call shows the
figure. ``results_folder=None`` writes no file, ``show_figures=False`` opens no window, and
``keep_figures=True`` keeps the figure open after the call.

Theory.

1. Shared stages. Their rows do not belong to one policy, so the ledger counts them apart from
   the policy rows: initialization rows, one center-check row, and the preparation rows (the
   rows of each solve plus one check row per solve). The policy cells of the summary hold only
   the policy rows.
2. Policy start. When the center of the sampling box is valid, it is the given start of every
   policy; otherwise the optimized initialization design is. The initialization solves over the
   whole design space, but every compensation search is bounded by the sampling box, and a
   compensation evaluator rejects a B-space start outside its bounds. Every policy therefore
   starts from the projection of the selected design onto the box: the nearest point of the box
   (componentwise clipping), which keeps every coordinate that already lies inside. Only the
   B-space columns of the start reach the search; the A-space columns come from each A-space
   design. With the bundled data, the center is not valid, and the optimized design lies outside
   the box in columns 0, 2, 6, 7, 9, and 12, so the default run starts from its projection.
   Neither the optimized design nor its projection is valid; a policy refines an invalid start.
3. Policies and stopping rules. Old reuses no earlier result: its starts are the B-space values
   of the prepared designs and the B-space center. Its solves use the default score of
   :class:`~designoptpy.sso.CompensationScoring` (the negative weighted geometric mean of the
   margins for a good design, the weighted norm of the violations for a bad design) with the
   objective limit 0: a physically feasible design with a negative score is good, so each Old
   solve stops at the first valid iterate. The formula study ranks Old with the worst-case score
   instead; here every policy uses the default score. ModeA stores the prepared designs and the
   valid results of earlier A-space designs, and reuses the one stored design nearest in the
   A-space. ModeB reuses every stored design, also the results of failed searches, and refines at
   most three starts. ModeA and ModeB use the looser SLSQP tolerance 1e-3 of the formula study.
4. Independent check. The witness search draws uniform B-space values for each A-space design in
   the B-space columns of the sampling box, up to a budget, and uses no solver. A witness proves
   that a valid design exists; a miss is inconclusive. ``N`` uniform samples miss a good region
   that fills the fraction ``p`` of the B-space with the probability ``(1 - p)**N``.
5. Solver limits. An iteration or evaluation limit is a stopping control of a solve, not a hard
   cap of the model rows of a search; the measured model rows are the cost record. Smaller limits
   or fewer starts can miss valid designs and change the comparison.

Limits: one product, one sampling box, and few A-space designs by default. A failed search
proves nothing.

A bounded call without files, whose result the reader can inspect::

    from examples.research_studies.uav_compensation_benchmark import FAST_FIRST_RUN, run

    study = run(**FAST_FIRST_RUN, results_folder=None, show_figures=False)
    study.shared_work.number_of_evaluations, study.benchmark.policy_totals("ModeB")
    study.benchmark.runs[0].policies[0].evaluation_metadata.termination

Run time (measured on 2026-11-26 on a development computer that parallel work loaded, so the
values are upper estimates): ``run(**FAST_FIRST_RUN)`` took about 1 s as a call, and about 11 s
as a direct script run with the interpreter start and the imports (the shortest of nine runs).
The default run took 489 s as one direct script run: the preparation used 40,847 model rows (13
valid designs from 45 of 130 starts), and the run of five A-space designs took 259 s. Direct
execution runs the default study; ``--fast-first-run`` runs the reduced settings of
:data:`FAST_FIRST_RUN`, ``--no-save`` writes no file, and ``--no-show`` opens no window.
Importing the module runs no search and does not import Matplotlib.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, TypedDict

import numpy as np

from designoptpy.core import DesignEvaluation, DesignEvaluator, coerce_evaluation
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.sampling import latin_hypercube_sample
from designoptpy.core.validation import validate_integer
from designoptpy.sso import CompensationEvaluator, CompensationScoring

# This study reuses modules of two other example folders. Three import contexts must work:
# the type checker, a package import (examples.research_studies.uav_compensation_benchmark),
# and direct execution of this file.
if TYPE_CHECKING:
    # mypy resolves the example folders as top-level packages (mypy_path "examples").
    from application_examples.quadrotor_uav import (
        QUADROTOR_COMPONENTS,
        ComponentName,
        component_hull_facets,
    )
    from application_examples.uav_seed_search import uav_problem, uav_variant_evaluator
    from matplotlib.figure import Figure
    from simple_examples.benchmark_streams import RngStreamIdentity, rng_stream_identity
    from simple_examples.benchmarking_solution_compensation_spaces import (
        DEFAULT_TOLERANCE,
        OLD_OBJECTIVE_LIMIT,
        POLICY_NAMES,
        PREPARATION_STARTS_PER_VARIABLE,
        REUSE_TOLERANCE,
        WITNESS_BATCH_SIZE,
        CompensationBenchmarkResult,
        CompensationRunResult,
        LimitedSolve,
        LimitedSolveOutput,
        PolicyName,
        PolicyRunResult,
        PreparationResult,
        StudySolver,
        plot_policy_evaluations,
        print_compensation_summary,
        search_compensation_witnesses,
        slsqp_solver,
        summarize_policy_run,
    )
elif __package__:
    from ..application_examples.quadrotor_uav import (
        QUADROTOR_COMPONENTS,
        ComponentName,
        component_hull_facets,
    )
    from ..application_examples.uav_seed_search import uav_problem, uav_variant_evaluator
    from ..simple_examples.benchmark_streams import RngStreamIdentity, rng_stream_identity
    from ..simple_examples.benchmarking_solution_compensation_spaces import (
        DEFAULT_TOLERANCE,
        OLD_OBJECTIVE_LIMIT,
        POLICY_NAMES,
        PREPARATION_STARTS_PER_VARIABLE,
        REUSE_TOLERANCE,
        WITNESS_BATCH_SIZE,
        CompensationBenchmarkResult,
        CompensationRunResult,
        LimitedSolve,
        LimitedSolveOutput,
        PolicyName,
        PolicyRunResult,
        PreparationResult,
        StudySolver,
        plot_policy_evaluations,
        print_compensation_summary,
        search_compensation_witnesses,
        slsqp_solver,
        summarize_policy_run,
    )
else:
    # Direct execution puts only this folder on sys.path. Add the folder that holds the
    # examples package, then import the sibling folders by their package names. Only a process
    # that runs this file as a script changes sys.path.
    sys.path.insert(1, str(Path(__file__).resolve().parents[2]))
    from examples.application_examples.quadrotor_uav import (
        QUADROTOR_COMPONENTS,
        ComponentName,
        component_hull_facets,
    )
    from examples.application_examples.uav_seed_search import uav_problem, uav_variant_evaluator
    from examples.simple_examples.benchmark_streams import RngStreamIdentity, rng_stream_identity
    from examples.simple_examples.benchmarking_solution_compensation_spaces import (
        DEFAULT_TOLERANCE,
        OLD_OBJECTIVE_LIMIT,
        POLICY_NAMES,
        PREPARATION_STARTS_PER_VARIABLE,
        REUSE_TOLERANCE,
        WITNESS_BATCH_SIZE,
        CompensationBenchmarkResult,
        CompensationRunResult,
        LimitedSolve,
        LimitedSolveOutput,
        PolicyName,
        PolicyRunResult,
        PreparationResult,
        StudySolver,
        plot_policy_evaluations,
        print_compensation_summary,
        search_compensation_witnesses,
        slsqp_solver,
        summarize_policy_run,
    )

#: Row of the cinematic product in uav_problem().
CINEMATIC_VARIANT: Final[int] = 1
#: Benchmark key of the records, the streams, and the figure file.
BENCHMARK_KEY: Final[str] = "Cinematic"
#: Readable name of the product in the summary and the figure.
DISPLAY_NAME: Final[str] = "Cinematic quadrotor"
#: Formula identity of quadrotor_uav_model: ideal hover energy and the no-load voltage speed bound.
MODEL_IDENTITY: Final[str] = "quadrotor-ideal-energy-voltage-speed-bound"
#: Motor, frame, ESC, and battery columns stay fixed (A-space); the propeller columns compensate
#: (B-space).
A_SPACE_MASK: Final[tuple[bool, ...]] = (True,) * 10 + (False,) * 3
#: Lower corner of the sampling box, the bounds of every compensation search and of the
#: preparation.
SAMPLING_BOX_LOWER: Final[tuple[float, ...]] = (
    1325.231848,
    33.815329,
    18.384829,
    5.141787,
    89.729117,
    45.275623,
    12.299566,
    4508.216981,
    178.121932,
    330.328100,
    4.505450,
    2.224962,
    12.444915,
)
#: Upper corner of the sampling box.
SAMPLING_BOX_UPPER: Final[tuple[float, ...]] = (
    2390.840258,
    88.211969,
    53.380562,
    6.899681,
    192.847688,
    71.328773,
    75.274424,
    5373.572994,
    305.568191,
    465.201903,
    5.178247,
    4.778235,
    67.009956,
)

_RUN_NAME: Final[str] = "uav_compensation_benchmark"
_N_VARIABLES: Final[int] = len(A_SPACE_MASK)
# Saved figure size in centimeters and its formats: those of the formula study.
_FIGURE_SIZE_CM: Final[tuple[float, float]] = (16.0, 12.0)
_FIGURE_FORMATS: Final[tuple[str, ...]] = ("png", "pdf")

type Caps = tuple[int | None, int | None, int | None]


class UavCompensationSettings(TypedDict, total=False):
    """Name the study keywords of :func:`run`.

    Each key is a keyword of :func:`run` with the same meaning and type. A typed dictionary
    declares the value type of each key, so ``run(**settings)`` passes type-checked keywords.
    :class:`UavCompensationStudy` stores every key after the defaults. The output keywords
    ``results_folder``, ``show_figures``, and ``keep_figures`` are not keys.
    """

    n_runs: int
    n_points_per_run: int
    n_witness_samples: int
    seed: int
    initialization_max_iterations: int
    initialization_max_evaluations: int
    n_preparation_starts: int | None
    preparation_max_iterations: int
    preparation_max_evaluations: int
    compensation_max_iterations: int
    compensation_max_evaluations: int
    policy_maximum_optimizations: Caps
    solver: StudySolver
    feasibility_data_folder: str | Path | None


#: Reduced settings of a fast first run: one run with one A-space design, two witness samples,
#: one preparation start, and small solver limits. The counts of such a run show the mechanics,
#: not the comparison.
FAST_FIRST_RUN: Final[UavCompensationSettings] = {
    "n_runs": 1,
    "n_points_per_run": 1,
    "n_witness_samples": 2,
    "initialization_max_iterations": 1,
    "initialization_max_evaluations": 30,
    "n_preparation_starts": 1,
    "preparation_max_iterations": 1,
    "preparation_max_evaluations": 30,
    "compensation_max_iterations": 1,
    "compensation_max_evaluations": 12,
    "policy_maximum_optimizations": (1, 1, 1),
}


@dataclass(frozen=True, slots=True, eq=False)
class UavCompensationProblem(ImmutableArrayRecord):
    """Store the replayable definition of the cinematic compensation problem.

    Attributes
    ----------
    variant_name : str
        Product name, ``"Cinematic"``.
    payload : float
        Payload in grams.
    battery_voltage : float
        Battery voltage in volts.
    model_identity : str
        Formula identity of the quadrotor model (:data:`MODEL_IDENTITY`).
    design_lower, design_upper : FloatArray, shape (13,)
        Bounds of the whole design space; the initialization solves inside them.
    sampling_box_lower, sampling_box_upper : FloatArray, shape (13,)
        Sampling box, inside the design bounds; it bounds the preparation and every
        compensation search.
    a_space_mask : BoolArray, shape (13,)
        True for each A-space variable.
    performance_lower, performance_upper : FloatArray, shape (5,)
        Performance requirement limits; ``+inf`` marks an absent upper limit.
    stored_initial_design : FloatArray, shape (13,)
        Stored start of the product; the initialization starts from it.
    catalogue_facets : Mapping of ComponentName to (points, normals)
        Facet points and inward unit normals of the five catalogue hulls that the evaluator
        uses.
    """

    variant_name: str
    payload: float
    battery_voltage: float
    model_identity: str
    design_lower: FloatArray
    design_upper: FloatArray
    sampling_box_lower: FloatArray
    sampling_box_upper: FloatArray
    a_space_mask: BoolArray
    performance_lower: FloatArray
    performance_upper: FloatArray
    stored_initial_design: FloatArray
    catalogue_facets: Mapping[ComponentName, tuple[FloatArray, FloatArray]] = field(
        metadata={"immutable": "opaque"}
    )


@dataclass(frozen=True, slots=True, eq=False)
class StageSolverLimits(ImmutableArrayRecord):
    """Store the solver limits of one stage.

    Attributes
    ----------
    max_iterations : int
        Iteration limit of each solve (SLSQP ``maxiter`` for the default solver).
    max_evaluations : int
        Limit on the evaluation requests of each solve.
    number_of_variables : int
        Variables that the solves of the stage change: 13 for a whole design, 3 for the
        B-space.
    """

    max_iterations: int
    max_evaluations: int
    number_of_variables: int


@dataclass(frozen=True, slots=True, eq=False)
class UavSolverBudgets(ImmutableArrayRecord):
    """Store the effective solver limits of every stage.

    Attributes
    ----------
    initialization : StageSolverLimits
        Limits of the initialization solve (13 variables).
    preparation : StageSolverLimits
        Limits of each preparation solve (13 variables).
    compensation : StageSolverLimits
        Limits of each policy solve (3 variables).
    preparation_starts : int
        Resolved number of preparation starts.
    policy_maximum_optimizations : tuple of (int or None)
        Refinement caps of Old, ModeA, and ModeB (:data:`POLICY_NAMES` order); ``None`` refines
        every start.
    """

    initialization: StageSolverLimits
    preparation: StageSolverLimits
    compensation: StageSolverLimits
    preparation_starts: int
    policy_maximum_optimizations: Caps


@dataclass(frozen=True, slots=True, eq=False)
class UavSharedWork(ImmutableArrayRecord):
    """Store the shared stages: initialization, center check, policy start, and their rows.

    Attributes
    ----------
    initialization : LimitedSolveOutput
        Stop reason and evaluation count of the initialization solve.
    initialization_design : FloatArray, shape (13,)
        Design that the initialization returned.
    center_design : FloatArray, shape (13,)
        Center of the sampling box.
    center_valid : bool
        True when the center is a valid design (every deficit at or below zero).
    initial_design : FloatArray, shape (13,)
        Selected design: the center when it is valid, else the optimized design.
    initial_design_source : {"center", "optimized"}
        Which design was selected.
    policy_start : FloatArray, shape (13,)
        ``np.clip(initial_design, box lower, box upper)``: the given start of every policy.
    projected_columns : IntArray, shape (k,)
        Zero-based columns where ``policy_start`` differs from ``initial_design``; empty when the
        selected design lies inside the sampling box.
    initialization_evaluations : int
        Model rows of the initialization solve.
    center_check_evaluations : int
        Model rows of the center check, 1.
    preparation_evaluations : int
        Model rows of the preparation: the rows of every solve plus one check row per solve.
    """

    initialization: LimitedSolveOutput = field(metadata={"immutable": "opaque"})
    initialization_design: FloatArray
    center_design: FloatArray
    center_valid: bool
    initial_design: FloatArray
    initial_design_source: Literal["center", "optimized"]
    policy_start: FloatArray
    projected_columns: IntArray
    initialization_evaluations: int
    center_check_evaluations: int
    preparation_evaluations: int

    @property
    def number_of_evaluations(self) -> int:
        """Return the model rows of the shared stages.

        No explicit inputs.

        Returns
        -------
        int
            Sum of the initialization, center-check, and preparation rows.
        """
        return (
            self.initialization_evaluations
            + self.center_check_evaluations
            + self.preparation_evaluations
        )


@dataclass(frozen=True, slots=True, eq=False)
class UavCompensationStudy(ImmutableArrayRecord):
    """Store a complete drone compensation study.

    Attributes
    ----------
    settings : UavCompensationSettings
        Every study keyword after the defaults.
    problem : UavCompensationProblem
        The problem record with the full design bounds and the catalogue facets.
    solver_budgets : UavSolverBudgets
        Effective solver limits of every stage.
    shared_work : UavSharedWork
        Shared stages and their model rows.
    benchmark : CompensationBenchmarkResult
        Record of the formula study: preparation, runs, and policy results. Its
        ``design_space_lower`` and ``design_space_upper`` hold the sampling box, the bounds of
        every compensation search and of the preparation.
    run_folder : pathlib.Path or None
        Folder of the written files, or ``None``.
    elapsed_seconds : float
        Wall time of the call up to the ``Elapsed time`` line, in seconds.
    figures : tuple of matplotlib.figure.Figure
        The kept figure; empty unless ``keep_figures``.
    """

    settings: UavCompensationSettings = field(metadata={"immutable": "opaque"})
    problem: UavCompensationProblem
    solver_budgets: UavSolverBudgets
    shared_work: UavSharedWork
    benchmark: CompensationBenchmarkResult
    run_folder: Path | None
    elapsed_seconds: float
    figures: tuple[Figure, ...] = field(metadata={"immutable": "opaque"})


def _checked_caps(caps: object) -> Caps:
    """Return three refinement caps after their checks.

    Parameters
    ----------
    caps : object
        Candidate tuple of three entries, each ``None`` or a nonnegative integer.

    Returns
    -------
    tuple of (int or None)
        The caps with built-in integers.

    Raises
    ------
    TypeError
        If ``caps`` is not a tuple of three entries, or an entry is neither ``None`` nor an
        integer.
    ValueError
        If an entry is a negative integer.
    """
    if not isinstance(caps, tuple) or len(caps) != 3:
        raise TypeError("policy_maximum_optimizations must be a tuple of three caps.")
    checked = [
        None
        if cap is None
        else validate_integer(cap, f"policy_maximum_optimizations[{index}]", minimum=0)
        for index, cap in enumerate(caps)
    ]
    return (checked[0], checked[1], checked[2])


def _is_valid(evaluation: DesignEvaluation) -> bool:
    """Return whether a one-row evaluation is a valid design.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Evaluation of one design.

    Returns
    -------
    bool
        True when every performance and physical feasibility deficit is at or below zero. A
        ``+inf`` deficit (a model rejection) fails; ``DesignEvaluation`` admits no NaN.
    """
    return bool(
        np.all(evaluation.performance_deficit <= 0)
        and np.all(evaluation.physical_feasibility_deficit <= 0)
    )


def uav_policy_evaluators(
    base_evaluator: DesignEvaluator,
    prepared_designs: FloatArray,
    initial_design: FloatArray,
    *,
    policy_maximum_optimizations: Caps = (None, None, 3),
    max_iterations: int = 1000,
    max_evaluations: int = 3000,
    solver: StudySolver = slsqp_solver,
) -> dict[PolicyName, CompensationEvaluator]:
    """Build new compensation evaluators of Old, ModeA, and ModeB for one run.

    Every evaluator shares the base evaluator, the A-space mask :data:`A_SPACE_MASK`, the
    sampling box as its bounds, the given start ``initial_design``, and the default score
    :class:`~designoptpy.sso.CompensationScoring`. Every other evaluator field keeps its default:
    no stored design passes from one call to the next, a valid start skips the refinement, and
    the B-space center is the last start. The policies differ as follows:

    - ``"Old"``: no reuse of evaluated designs; the B-space columns of the prepared designs are
      additional starts; the solves stop at the objective limit
      ``OLD_OBJECTIVE_LIMIT`` (0) with the tolerance ``DEFAULT_TOLERANCE`` (1e-6).
    - ``"ModeA"``: stores the prepared designs and reuses the one nearest stored valid design;
      tolerance ``REUSE_TOLERANCE`` (1e-3).
    - ``"ModeB"``: reuses every stored design, also invalid ones; tolerance ``REUSE_TOLERANCE``.

    Parameters
    ----------
    base_evaluator : DesignEvaluator
        Full-design evaluator of the cinematic product.
    prepared_designs : FloatArray, shape (k, 13)
        Finite prepared designs; ``k`` may be zero.
    initial_design : FloatArray, shape (13,)
        Finite given start inside the sampling box; :func:`run` passes
        ``shared_work.policy_start``. The evaluators use its B-space columns.
    policy_maximum_optimizations : tuple of (int or None), default=(None, None, 3)
        Refinement caps of Old, ModeA, and ModeB; ``None`` refines every start.
    max_iterations : int, default=1000
        Positive iteration limit of each policy solve.
    max_evaluations : int, default=3000
        Positive limit on the evaluation requests of each policy solve.
    solver : StudySolver, default=slsqp_solver
        Point solver of every policy solve.

    Returns
    -------
    dict of PolicyName to CompensationEvaluator
        ``"Old"``, ``"ModeA"``, and ``"ModeB"``, in the order of :data:`POLICY_NAMES`.

    Raises
    ------
    TypeError
        If the caps are not a tuple of three entries, a limit is not an integer, or ``solver``
        is not callable.
    ValueError
        If ``prepared_designs`` is not a finite ``(k, 13)`` matrix, ``initial_design`` is not a
        finite vector of 13 values inside the sampling box, a cap is negative, or a limit is
        below 1.

    Notes
    -----
    The box rule is stricter than :class:`~designoptpy.sso.CompensationEvaluator`, which checks
    only the B-space part of the start. A start that the caller did not project is rejected, so
    the study record never shows a start that the search did not use.
    """
    prepared = np.asarray(prepared_designs, dtype=float)
    if prepared.ndim != 2 or prepared.shape[1] != _N_VARIABLES or not np.all(np.isfinite(prepared)):
        raise ValueError("prepared_designs must be a finite matrix with 13 columns.")
    start = np.asarray(initial_design, dtype=float)
    lower = np.array(SAMPLING_BOX_LOWER)
    upper = np.array(SAMPLING_BOX_UPPER)
    if (
        start.shape != (_N_VARIABLES,)
        or not np.all(np.isfinite(start))
        or np.any(start < lower)
        or np.any(start > upper)
    ):
        raise ValueError("initial_design must be a finite design inside the sampling box.")
    caps = _checked_caps(policy_maximum_optimizations)
    mask = np.array(A_SPACE_MASK)
    stored = prepared if prepared.shape[0] else None

    def limited(tolerance: float, objective_limit: float = -math.inf) -> LimitedSolve:
        """Return the limited solver of one policy.

        Parameters
        ----------
        tolerance : float
            Solver tolerance of the policy.
        objective_limit : float, default=-inf
            Score below which a physically feasible design ends a solve.

        Returns
        -------
        LimitedSolve
            The solver with the policy limits.
        """
        return LimitedSolve(
            solver=solver,
            max_iterations=max_iterations,
            max_evaluations=max_evaluations,
            tolerance=tolerance,
            objective_limit=objective_limit,
        )

    # The first six fields are common to the three policies; the others set the policy.
    return {
        "Old": CompensationEvaluator(
            base_evaluator=base_evaluator,
            a_space_mask=mask,
            design_space_lower=lower,
            design_space_upper=upper,
            b_space_initial_design=start,
            scoring=CompensationScoring(),
            optimizer=limited(DEFAULT_TOLERANCE, OLD_OBJECTIVE_LIMIT),
            use_closest_evaluated=False,
            additional_initial_designs=None if stored is None else stored[:, ~mask],
            maximum_optimizations=caps[0],
        ),
        "ModeA": CompensationEvaluator(
            base_evaluator=base_evaluator,
            a_space_mask=mask,
            design_space_lower=lower,
            design_space_upper=upper,
            b_space_initial_design=start,
            scoring=CompensationScoring(),
            optimizer=limited(REUSE_TOLERANCE),
            maximum_closest_evaluated=1,
            include_invalid_in_closest=False,
            precomputed_optimal_sample=stored,
            maximum_optimizations=caps[1],
        ),
        "ModeB": CompensationEvaluator(
            base_evaluator=base_evaluator,
            a_space_mask=mask,
            design_space_lower=lower,
            design_space_upper=upper,
            b_space_initial_design=start,
            scoring=CompensationScoring(),
            optimizer=limited(REUSE_TOLERANCE),
            maximum_closest_evaluated=None,
            include_invalid_in_closest=True,
            precomputed_optimal_sample=stored,
            maximum_optimizations=caps[2],
        ),
    }


# --- Results file ------------------------------------------------------------------------------


def _vector(values: FloatArray) -> list[RunResultsValue]:
    """Return a vector as a list of floats.

    Parameters
    ----------
    values : FloatArray, shape (n,)
        Vector to convert.

    Returns
    -------
    list of float
        The values; NaN and infinities stay floats, and the results writer tags them.
    """
    return [float(value) for value in values]


def _matrix(values: FloatArray) -> list[RunResultsValue]:
    """Return a matrix as a list of float rows.

    Parameters
    ----------
    values : FloatArray, shape (n, m)
        Matrix to convert.

    Returns
    -------
    list of list of float
        One list per row.
    """
    return [_vector(row) for row in values]


def _caps_record(caps: Caps) -> list[RunResultsValue]:
    """Return the refinement caps with ``+inf`` for an unlimited cap.

    Parameters
    ----------
    caps : tuple of (int or None)
        Caps of Old, ModeA, and ModeB.

    Returns
    -------
    list
        Integers, and ``math.inf`` for ``None`` (every start is refined).
    """
    return [math.inf if cap is None else cap for cap in caps]


def _stream_record(stream: RngStreamIdentity) -> dict[str, RunResultsValue]:
    """Return the plain record of one stream identity.

    Parameters
    ----------
    stream : RngStreamIdentity
        Stream identity.

    Returns
    -------
    dict
        ``benchmark_key``, ``run``, ``purpose``, and ``seed``.
    """
    return {
        "benchmark_key": stream.benchmark_key,
        "run": stream.run,
        "purpose": stream.purpose,
        "seed": stream.seed,
    }


def _policy_record(result: PolicyRunResult) -> dict[str, RunResultsValue]:
    """Return the plain record of one policy in one run.

    Parameters
    ----------
    result : PolicyRunResult
        Policy result of one run.

    Returns
    -------
    dict
        ``valid``, ``number_of_evaluations``, ``false_negative_samples`` (zero-based),
        ``termination`` and ``attempted_refinements`` of the evaluator metadata, and the
        deficits of the selected designs.
    """
    metadata = result.evaluation_metadata
    return {
        "valid": [bool(value) for value in result.valid],
        "number_of_evaluations": [int(value) for value in result.number_of_evaluations],
        "false_negative_samples": [int(value) for value in result.false_negative_samples],
        "termination": list(metadata.termination),
        "attempted_refinements": [int(value) for value in metadata.attempted_refinements],
        "performance_deficit": _matrix(result.performance_deficit),
        "physical_feasibility_deficit": _matrix(result.physical_feasibility_deficit),
    }


def _run_record(run: CompensationRunResult) -> dict[str, RunResultsValue]:
    """Return the plain record of one finished run.

    Parameters
    ----------
    run : CompensationRunResult
        Finished run.

    Returns
    -------
    dict
        ``run``, ``elapsed_seconds``, ``stream``, ``a_space_samples``, ``witness_search`` (the
        flags, the rows, and per A-space design its witness design and deficits or ``None``),
        and ``policies`` (one record per policy name).
    """
    witness = run.witness_search
    designs: list[RunResultsValue] = []
    performance: list[RunResultsValue] = []
    physical: list[RunResultsValue] = []
    for item in witness.witnesses:
        designs.append(None if item is None else _vector(item.design))
        performance.append(None if item is None else _vector(item.performance_deficit))
        physical.append(None if item is None else _vector(item.physical_feasibility_deficit))
    policies: dict[str, RunResultsValue] = {
        result.policy: _policy_record(result) for result in run.policies
    }
    return {
        "run": run.run,
        "elapsed_seconds": run.elapsed_seconds,
        "stream": _stream_record(run.stream),
        "a_space_samples": _matrix(run.a_space_samples),
        "witness_search": {
            "witness_found": [bool(value) for value in witness.witness_found],
            "number_of_evaluations": [int(value) for value in witness.number_of_evaluations],
            "witness_designs": designs,
            "witness_performance_deficits": performance,
            "witness_physical_feasibility_deficits": physical,
        },
        "policies": policies,
    }


def _benchmark_record(
    benchmark: CompensationBenchmarkResult, n_runs: int
) -> dict[str, RunResultsValue]:
    """Return the plain record of the benchmark with the keys of the formula study.

    Parameters
    ----------
    benchmark : CompensationBenchmarkResult
        The benchmark with its finished runs.
    n_runs : int
        Requested number of runs; the policy totals hold ``None`` for each unfinished run.

    Returns
    -------
    dict
        ``benchmark_key``, ``display_name``, ``a_space_mask``, ``design_space`` and
        ``performance_limits`` (each ``{"lower", "upper"}``), ``n_runs``, ``completed_runs``,
        ``elapsed_seconds``, ``preparation``, ``policy_totals``, and ``runs``.

    Notes
    -----
    The keys are those of one benchmark entry of the results file of the formula study, so a
    reader can process both files with one code path. Keep both lists in agreement.
    """
    preparation = benchmark.preparation
    solves: list[RunResultsValue] = [
        None
        if solve is None
        else {
            "stop_reason": solve.stop_reason,
            "number_of_evaluations": solve.number_of_evaluations,
        }
        for solve in preparation.solves
    ]
    totals: dict[str, RunResultsValue] = {}
    for policy in POLICY_NAMES:
        policy_totals = benchmark.policy_totals(policy)
        entry: dict[str, RunResultsValue] = {}
        for name, values in (
            ("valid_count", policy_totals.valid_count),
            ("valid_evaluations", policy_totals.valid_evaluations),
            ("failed_search_count", policy_totals.failed_search_count),
            ("failed_search_evaluations", policy_totals.failed_search_evaluations),
            ("false_negative_count", policy_totals.false_negative_count),
        ):
            padded: list[RunResultsValue] = [int(value) for value in values]
            padded.extend([None] * (n_runs - len(padded)))
            entry[name] = padded
        totals[policy] = entry
    runs: list[RunResultsValue] = [_run_record(run) for run in benchmark.runs]
    return {
        "benchmark_key": benchmark.benchmark_key,
        "display_name": benchmark.display_name,
        "a_space_mask": [bool(value) for value in benchmark.a_space_mask],
        "design_space": {
            "lower": _vector(benchmark.design_space_lower),
            "upper": _vector(benchmark.design_space_upper),
        },
        "performance_limits": {
            "lower": _vector(benchmark.performance_lower),
            "upper": _vector(benchmark.performance_upper),
        },
        "n_runs": n_runs,
        "completed_runs": len(benchmark.runs),
        "elapsed_seconds": benchmark.elapsed_seconds,
        "preparation": {
            "stream": _stream_record(preparation.stream),
            "n_starts": int(preparation.starts.shape[0]),
            "target": "all" if preparation.target is None else preparation.target,
            "n_solved": preparation.n_solved,
            "number_of_evaluations": preparation.number_of_evaluations,
            "elapsed_seconds": preparation.elapsed_seconds,
            "starts": _matrix(preparation.starts),
            "prepared_designs": _matrix(preparation.prepared_designs),
            "solves": solves,
        },
        "policy_totals": totals,
        "runs": runs,
    }


def _problem_record(problem: UavCompensationProblem) -> dict[str, RunResultsValue]:
    """Return the plain record of the problem, with the catalogue facets.

    Parameters
    ----------
    problem : UavCompensationProblem
        Problem record.

    Returns
    -------
    dict
        Every field; ``catalogue_facets`` maps each component to its property names, facet
        points, and inward normals.
    """
    facets: dict[str, RunResultsValue] = {}
    for component, (points, normals) in problem.catalogue_facets.items():
        properties: list[RunResultsValue] = list(QUADROTOR_COMPONENTS[component].properties)
        facets[component] = {
            "properties": properties,
            "points": _matrix(points),
            "normals": _matrix(normals),
        }
    return {
        "variant_name": problem.variant_name,
        "payload": problem.payload,
        "battery_voltage": problem.battery_voltage,
        "model_identity": problem.model_identity,
        "design_lower": _vector(problem.design_lower),
        "design_upper": _vector(problem.design_upper),
        "sampling_box_lower": _vector(problem.sampling_box_lower),
        "sampling_box_upper": _vector(problem.sampling_box_upper),
        "a_space_mask": [bool(value) for value in problem.a_space_mask],
        "performance_lower": _vector(problem.performance_lower),
        "performance_upper": _vector(problem.performance_upper),
        "stored_initial_design": _vector(problem.stored_initial_design),
        "catalogue_facets": facets,
    }


def _limits_record(limits: StageSolverLimits) -> dict[str, RunResultsValue]:
    """Return the plain record of the solver limits of one stage.

    Parameters
    ----------
    limits : StageSolverLimits
        Limits of one stage.

    Returns
    -------
    dict
        ``max_iterations``, ``max_evaluations``, and ``number_of_variables``.
    """
    return {
        "max_iterations": limits.max_iterations,
        "max_evaluations": limits.max_evaluations,
        "number_of_variables": limits.number_of_variables,
    }


def _study_results(
    problem: UavCompensationProblem,
    budgets: UavSolverBudgets,
    shared: UavSharedWork,
    benchmark: CompensationBenchmarkResult,
    n_runs: int,
    *,
    complete: bool,
) -> dict[str, RunResultsValue]:
    """Return the ``results`` mapping of ``Results.json``.

    Parameters
    ----------
    problem : UavCompensationProblem
        Problem record.
    budgets : UavSolverBudgets
        Effective solver limits.
    shared : UavSharedWork
        Shared stages.
    benchmark : CompensationBenchmarkResult
        Benchmark with the finished runs.
    n_runs : int
        Requested number of runs.
    complete : bool
        True for the final document, False for a checkpoint.

    Returns
    -------
    dict
        ``complete``, ``policy_names``, ``problem``, ``solver_budgets``, ``shared_work``, and
        ``benchmark``.
    """
    policy_names: list[RunResultsValue] = list(POLICY_NAMES)
    return {
        "complete": complete,
        "policy_names": policy_names,
        "problem": _problem_record(problem),
        "solver_budgets": {
            "initialization": _limits_record(budgets.initialization),
            "preparation": _limits_record(budgets.preparation),
            "compensation": _limits_record(budgets.compensation),
            "preparation_starts": budgets.preparation_starts,
            "policy_maximum_optimizations": _caps_record(budgets.policy_maximum_optimizations),
        },
        "shared_work": {
            "initialization": {
                "stop_reason": shared.initialization.stop_reason,
                "number_of_evaluations": shared.initialization.number_of_evaluations,
            },
            "initialization_design": _vector(shared.initialization_design),
            "center_design": _vector(shared.center_design),
            "center_valid": shared.center_valid,
            "initial_design": _vector(shared.initial_design),
            "initial_design_source": shared.initial_design_source,
            "policy_start": _vector(shared.policy_start),
            "projected_columns": [int(value) for value in shared.projected_columns],
            "initialization_evaluations": shared.initialization_evaluations,
            "center_check_evaluations": shared.center_check_evaluations,
            "preparation_evaluations": shared.preparation_evaluations,
            "number_of_evaluations": shared.number_of_evaluations,
        },
        "benchmark": _benchmark_record(benchmark, n_runs),
    }


# --- Study -------------------------------------------------------------------------------------


def _prepare_sampling_box(
    evaluate_full: Callable[[FloatArray], DesignEvaluation],
    seed: int,
    n_starts: int,
    limits: StageSolverLimits,
    solver: StudySolver,
) -> PreparationResult:
    """Solve from Latin hypercube starts in the sampling box and keep the valid results.

    Parameters
    ----------
    evaluate_full : callable
        Evaluates one whole design with the model (one row).
    seed : int
        Study seed of the preparation stream.
    n_starts : int
        Nonnegative number of starts.
    limits : StageSolverLimits
        Limits of each preparation solve.
    solver : StudySolver
        Point solver.

    Returns
    -------
    PreparationResult
        Starts, solves, prepared designs, model rows (solve rows plus one check row per
        solve), and time.

    Raises
    ------
    ValueError
        If the solver returns a nonfinite design or one outside the sampling box.

    Notes
    -----
    The rules of the formula study apply: the stream ``(seed, "Cinematic", 1, "preparation")``
    draws the starts; the loop stops before the next start once 13 designs (one per variable)
    are prepared; each result is evaluated again (one row) and kept only when it is valid.
    """
    started = time.perf_counter()
    lower = np.array(SAMPLING_BOX_LOWER)
    upper = np.array(SAMPLING_BOX_UPPER)
    generator, stream = rng_stream_identity(seed, BENCHMARK_KEY, 1, "preparation")
    target = _N_VARIABLES
    starts = (
        latin_hypercube_sample(Box(lower, upper), n_starts, rng=generator)
        if n_starts > 0
        else np.empty((0, _N_VARIABLES))
    )
    solve = LimitedSolve(
        solver=solver,
        max_iterations=limits.max_iterations,
        max_evaluations=limits.max_evaluations,
        tolerance=DEFAULT_TOLERANCE,
    )
    prepared: list[FloatArray] = []
    solves: list[LimitedSolveOutput | None] = [None] * n_starts
    n_solved = 0
    number_of_evaluations = 0
    for index in range(n_starts):
        if len(prepared) >= target:
            break
        step = solve(
            evaluate_full,
            starts[index],
            lower,
            upper,
            scoring=CompensationScoring(),
            noisy_repeats=False,
        )
        output = step.optimizer_output
        assert isinstance(output, LimitedSolveOutput)  # LimitedSolve always sets it.
        solves[index] = output
        n_solved += 1
        design = np.asarray(step.design, dtype=float)
        if (
            design.shape != (_N_VARIABLES,)
            or not np.all(np.isfinite(design))
            or np.any(design < lower)
            or np.any(design > upper)
        ):
            raise ValueError("the preparation solver returned a design outside the sampling box.")
        # The check adds one model row, so a prepared design never rests on solver data.
        check = evaluate_full(design)
        number_of_evaluations += output.number_of_evaluations + 1
        if _is_valid(check):
            prepared.append(design)
    return PreparationResult(
        stream=stream,
        starts=starts,
        target=target,
        n_solved=n_solved,
        prepared_designs=np.array(prepared).reshape(len(prepared), _N_VARIABLES),
        solves=tuple(solves),
        number_of_evaluations=number_of_evaluations,
        elapsed_seconds=time.perf_counter() - started,
    )


def _benchmark_result(
    problem: UavCompensationProblem,
    preparation: PreparationResult,
    runs: list[CompensationRunResult],
) -> CompensationBenchmarkResult:
    """Collect the preparation and the finished runs into the record of the formula study.

    Parameters
    ----------
    problem : UavCompensationProblem
        Problem record.
    preparation : PreparationResult
        Preparation.
    runs : list of CompensationRunResult
        Finished runs, in run order.

    Returns
    -------
    CompensationBenchmarkResult
        The record with the sampling box as its design space and the work time of the
        preparation and the runs.
    """
    return CompensationBenchmarkResult(
        benchmark_key=BENCHMARK_KEY,
        display_name=DISPLAY_NAME,
        a_space_mask=problem.a_space_mask,
        design_space_lower=problem.sampling_box_lower,
        design_space_upper=problem.sampling_box_upper,
        performance_lower=problem.performance_lower,
        performance_upper=problem.performance_upper,
        preparation=preparation,
        runs=tuple(runs),
        elapsed_seconds=preparation.elapsed_seconds + sum(run.elapsed_seconds for run in runs),
    )


def run(
    *,
    n_runs: int = 1,
    n_points_per_run: int = 5,
    n_witness_samples: int = 1000,
    seed: int = 13,
    initialization_max_iterations: int = 1000,
    initialization_max_evaluations: int = 3000,
    n_preparation_starts: int | None = None,
    preparation_max_iterations: int = 1000,
    preparation_max_evaluations: int = 3000,
    compensation_max_iterations: int = 1000,
    compensation_max_evaluations: int = 3000,
    policy_maximum_optimizations: Caps = (None, None, 3),
    solver: StudySolver = slsqp_solver,
    feasibility_data_folder: str | Path | None = None,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> UavCompensationStudy:
    """Run the shared stages and the three policies on the cinematic quadrotor.

    The function prints the witness-search budget, then runs the initialization, the center
    check, and the preparation, and prints the stage ledger
    ``Shared setup used <total> model rows: initialization <a>, center check 1, preparation <b>
    (<k> valid designs from <s> of <S> starts).``. For each run it prints
    ``Run <r>/<n>... finished in <t> s.``. It then prints the summary of the formula study,
    draws the figure (when it is saved, shown, or kept), prints ``Elapsed time: <t> s.``, and
    writes ``Results.json``. The module docstring explains the stages, the policy start, and the
    policies.

    Parameters
    ----------
    n_runs : int, default=1
        Positive number of runs.
    n_points_per_run : int, default=5
        Positive number of Latin hypercube A-space designs per run.
    n_witness_samples : int, default=1000
        Nonnegative witness-search budget of B-space rows per A-space design. Zero turns the
        independent check off, so no witnessed false negative can appear.
    seed : int, default=13
        Base of every stream identity, an integer in ``[0, 2**32)``.
    initialization_max_iterations, initialization_max_evaluations : int, default=1000, 3000
        Positive iteration and evaluation limits of the initialization solve.
    n_preparation_starts : int or None, default=None
        Nonnegative number of preparation starts; ``None`` uses 10 per design variable (130).
    preparation_max_iterations, preparation_max_evaluations : int, default=1000, 3000
        Positive limits of each preparation solve.
    compensation_max_iterations, compensation_max_evaluations : int, default=1000, 3000
        Positive limits of each policy solve.
    policy_maximum_optimizations : tuple of (int or None), default=(None, None, 3)
        Refinement caps of Old, ModeA, and ModeB per A-space design: a nonnegative integer, or
        ``None`` to refine every start.
    solver : StudySolver, default=slsqp_solver
        Point solver of every solve.
    feasibility_data_folder : str, pathlib.Path, or None, default=None
        Existing folder with the five ``<component>_facets.csv`` catalogue files. ``None`` uses the
        bundled catalogue.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new run folder ``<results_folder>/uav_compensation_benchmark/<timestamp>``.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, ``Cinematic-ModelEvaluations.png`` and ``.pdf``, and
        ``Results.json`` (settings, problem with the catalogue facets, solver budgets, shared
        work, and every run; replaced after each finished run). None writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes and wait until the user closes its window
        (without ``keep_figures``).
    keep_figures : bool, default=False
        Keep the figure open after the call and return it.

    Returns
    -------
    UavCompensationStudy
        The settings, the problem, the solver budgets, the shared work, the benchmark record,
        the run folder, the time, and the kept figure.

    Raises
    ------
    TypeError
        If a count, a limit, or ``seed`` is not an integer (a Boolean or a float is not one),
        the caps are not a tuple of three entries, ``solver`` is not callable, or a switch is
        not a Boolean.
    ValueError
        If a count, a limit, ``seed``, or a cap is outside its domain, or a solver returns a
        design outside its bounds.
    FileNotFoundError
        If ``feasibility_data_folder`` is not an existing folder, or a catalogue file is missing.
        Every input check, also the catalogue read, runs before the run folder exists.

    Notes
    -----
    The defaults are the solver defaults of the formula study (1000 iterations, 3000
    evaluations per solve). Tradeoff: smaller limits, fewer starts, smaller caps, and a smaller
    witness budget reduce the work. They can also change the counts and costs, and a smaller
    witness budget can hide witnessed false negatives. Each checkpoint rewrites the whole
    results file, so its write work grows with the number of finished runs; it buys a file that
    always holds every finished run.
    """
    started = time.perf_counter()
    n_runs = validate_integer(n_runs, "n_runs", minimum=1)
    n_points_per_run = validate_integer(n_points_per_run, "n_points_per_run", minimum=1)
    n_witness_samples = validate_integer(n_witness_samples, "n_witness_samples", minimum=0)
    seed = validate_integer(seed, "seed", minimum=0)
    if seed >= 2**32:
        raise ValueError("seed must be below 2**32.")
    limits = {
        name: validate_integer(value, name, minimum=1)
        for name, value in (
            ("initialization_max_iterations", initialization_max_iterations),
            ("initialization_max_evaluations", initialization_max_evaluations),
            ("preparation_max_iterations", preparation_max_iterations),
            ("preparation_max_evaluations", preparation_max_evaluations),
            ("compensation_max_iterations", compensation_max_iterations),
            ("compensation_max_evaluations", compensation_max_evaluations),
        )
    }
    if n_preparation_starts is not None:
        n_preparation_starts = validate_integer(
            n_preparation_starts, "n_preparation_starts", minimum=0
        )
    caps = _checked_caps(policy_maximum_optimizations)
    if not callable(solver):
        raise TypeError("solver must be callable.")
    if feasibility_data_folder is not None and not Path(feasibility_data_folder).is_dir():
        raise FileNotFoundError(
            f"feasibility_data_folder is not a folder: {feasibility_data_folder}"
        )
    for name, flag in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a Boolean.")

    settings: UavCompensationSettings = {
        "n_runs": n_runs,
        "n_points_per_run": n_points_per_run,
        "n_witness_samples": n_witness_samples,
        "seed": seed,
        "initialization_max_iterations": limits["initialization_max_iterations"],
        "initialization_max_evaluations": limits["initialization_max_evaluations"],
        "n_preparation_starts": n_preparation_starts,
        "preparation_max_iterations": limits["preparation_max_iterations"],
        "preparation_max_evaluations": limits["preparation_max_evaluations"],
        "compensation_max_iterations": limits["compensation_max_iterations"],
        "compensation_max_evaluations": limits["compensation_max_evaluations"],
        "policy_maximum_optimizations": caps,
        "solver": solver,
        "feasibility_data_folder": feasibility_data_folder,
    }
    budgets = UavSolverBudgets(
        initialization=StageSolverLimits(
            limits["initialization_max_iterations"],
            limits["initialization_max_evaluations"],
            _N_VARIABLES,
        ),
        preparation=StageSolverLimits(
            limits["preparation_max_iterations"],
            limits["preparation_max_evaluations"],
            _N_VARIABLES,
        ),
        compensation=StageSolverLimits(
            limits["compensation_max_iterations"],
            limits["compensation_max_evaluations"],
            _N_VARIABLES - sum(A_SPACE_MASK),
        ),
        preparation_starts=(
            PREPARATION_STARTS_PER_VARIABLE * _N_VARIABLES
            if n_preparation_starts is None
            else n_preparation_starts
        ),
        policy_maximum_optimizations=caps,
    )
    settings_record: dict[str, RunResultsValue] = {
        "n_runs": n_runs,
        "n_points_per_run": n_points_per_run,
        "n_witness_samples": n_witness_samples,
        "seed": seed,
        **{name: value for name, value in limits.items()},
        "n_preparation_starts": n_preparation_starts,
        "policy_maximum_optimizations": _caps_record(caps),
        "solver": getattr(solver, "__qualname__", type(solver).__qualname__),
        "feasibility_data_folder": "bundled" if feasibility_data_folder is None else "custom",
        "witness_batch_size": WITNESS_BATCH_SIZE,
    }

    # Step 1: the problem, the catalogue facets (read once), and the evaluator.
    product = uav_problem()
    folder = None if feasibility_data_folder is None else Path(feasibility_data_folder)
    components: tuple[ComponentName, ...] = tuple(QUADROTOR_COMPONENTS)
    hulls = {
        component: component_hull_facets(component, data_folder=folder) for component in components
    }
    base = uav_variant_evaluator(product, CINEMATIC_VARIANT, hulls=hulls)
    problem = UavCompensationProblem(
        variant_name=product.variant_names[CINEMATIC_VARIANT],
        payload=float(product.payloads[CINEMATIC_VARIANT]),
        battery_voltage=float(product.battery_voltage),
        model_identity=MODEL_IDENTITY,
        design_lower=product.design_lower,
        design_upper=product.design_upper,
        sampling_box_lower=np.array(SAMPLING_BOX_LOWER),
        sampling_box_upper=np.array(SAMPLING_BOX_UPPER),
        a_space_mask=np.array(A_SPACE_MASK),
        performance_lower=product.performance_lower[CINEMATIC_VARIANT],
        performance_upper=product.performance_upper[CINEMATIC_VARIANT],
        stored_initial_design=product.initial_designs[CINEMATIC_VARIANT],
        catalogue_facets=hulls,
    )
    box_lower = problem.sampling_box_lower
    box_upper = problem.sampling_box_upper
    mask = problem.a_space_mask
    # A box outside the design bounds would be a defect of the constants.
    assert np.all(problem.design_lower <= box_lower) and np.all(box_upper <= problem.design_upper)

    def evaluate_full(design: FloatArray) -> DesignEvaluation:
        """Evaluate one whole design with the model: one row per call.

        Parameters
        ----------
        design : FloatArray, shape (13,)
            Design inside the design bounds.

        Returns
        -------
        DesignEvaluation
            One-row evaluation.
        """
        return coerce_evaluation(base.evaluate(design[None, :]), 1)

    figure: Figure | None = None
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive(_RUN_NAME, results_folder=Path(results_folder))
        ) as archive:
            run_folder = None if archive is None else archive.path
            if run_folder is not None:
                print(f"Run folder: {run_folder}", flush=True)
            print(
                f"Witness-search budget: at most {n_runs * n_points_per_run * n_witness_samples} "
                f"evaluated designs ({n_runs} runs x {n_points_per_run} A-space designs x "
                f"{n_witness_samples} B-space samples). A search without a witness proves "
                "nothing.",
                flush=True,
            )
            print(f"{DISPLAY_NAME}: initialization, center check, and preparation...", flush=True)

            # Step 2: initialization over the whole design space.
            step = LimitedSolve(
                solver=solver,
                max_iterations=budgets.initialization.max_iterations,
                max_evaluations=budgets.initialization.max_evaluations,
                tolerance=DEFAULT_TOLERANCE,
            )(
                evaluate_full,
                problem.stored_initial_design,
                problem.design_lower,
                problem.design_upper,
                scoring=CompensationScoring(),
                noisy_repeats=False,
            )
            initialization = step.optimizer_output
            assert isinstance(initialization, LimitedSolveOutput)  # LimitedSolve always sets it.
            optimized = np.asarray(step.design, dtype=float)
            if (
                optimized.shape != (_N_VARIABLES,)
                or not np.all(np.isfinite(optimized))
                or np.any(optimized < problem.design_lower)
                or np.any(optimized > problem.design_upper)
            ):
                raise ValueError(
                    "the initialization solver returned a design outside the design bounds."
                )

            # Step 3: center check, then the policy start: the projection onto the box.
            center = box_lower / 2 + box_upper / 2
            center_valid = _is_valid(evaluate_full(center))
            if center_valid:
                initial_design = center
                source: Literal["center", "optimized"] = "center"
                print(
                    "The center of the sampling box is a valid design; every policy starts "
                    "from it.",
                    flush=True,
                )
            else:
                initial_design = optimized
                source = "optimized"
                print(
                    "The center of the sampling box is not a valid design; every policy starts "
                    "from the optimized initialization design.",
                    flush=True,
                )
            policy_start = np.clip(initial_design, box_lower, box_upper)
            projected_columns = np.flatnonzero(policy_start != initial_design).astype(np.int64)
            if projected_columns.size:
                print(
                    "The initial design lies outside the sampling box in columns "
                    f"{projected_columns.tolist()}; every policy starts from its projection "
                    "onto the box.",
                    flush=True,
                )

            # Step 4: preparation on the sampling box.
            preparation = _prepare_sampling_box(
                evaluate_full, seed, budgets.preparation_starts, budgets.preparation, solver
            )
            shared = UavSharedWork(
                initialization=initialization,
                initialization_design=optimized,
                center_design=center,
                center_valid=center_valid,
                initial_design=initial_design,
                initial_design_source=source,
                policy_start=policy_start,
                projected_columns=projected_columns,
                initialization_evaluations=initialization.number_of_evaluations,
                center_check_evaluations=1,
                preparation_evaluations=preparation.number_of_evaluations,
            )
            print(
                f"Shared setup used {shared.number_of_evaluations} model rows: initialization "
                f"{shared.initialization_evaluations}, center check 1, preparation "
                f"{shared.preparation_evaluations} "
                f"({preparation.prepared_designs.shape[0]} valid designs from "
                f"{preparation.n_solved} of {preparation.starts.shape[0]} starts).",
                flush=True,
            )

            # Step 5: the runs. Each run draws its A-space designs and its witness samples from
            # its own stream, and builds new policy evaluators.
            runs: list[CompensationRunResult] = []
            for run_number in range(1, n_runs + 1):
                run_started = time.perf_counter()
                print(f"Run {run_number}/{n_runs}...", end="", flush=True)
                generator, stream = rng_stream_identity(
                    seed, BENCHMARK_KEY, run_number, "witness-samples"
                )
                a_samples = latin_hypercube_sample(
                    Box(box_lower[mask], box_upper[mask]), n_points_per_run, rng=generator
                )
                witness = search_compensation_witnesses(
                    base,
                    mask,
                    box_lower[~mask],
                    box_upper[~mask],
                    a_samples,
                    n_witness_samples,
                    rng=generator,
                )
                evaluators = uav_policy_evaluators(
                    base,
                    preparation.prepared_designs,
                    policy_start,
                    policy_maximum_optimizations=caps,
                    max_iterations=budgets.compensation.max_iterations,
                    max_evaluations=budgets.compensation.max_evaluations,
                    solver=solver,
                )
                policies = tuple(
                    summarize_policy_run(
                        policy, evaluators[policy].evaluate(a_samples), witness.witness_found
                    )
                    for policy in POLICY_NAMES
                )
                elapsed_run = time.perf_counter() - run_started
                runs.append(
                    CompensationRunResult(
                        run=run_number,
                        stream=stream,
                        a_space_samples=a_samples,
                        witness_search=witness,
                        policies=policies,
                        elapsed_seconds=elapsed_run,
                    )
                )
                print(f" finished in {elapsed_run:.1f} s.", flush=True)
                if run_folder is not None:
                    # Checkpoint: the file always holds every finished run.
                    write_run_results(
                        run_folder,
                        run_name=_RUN_NAME,
                        elapsed_seconds=time.perf_counter() - started,
                        settings=settings_record,
                        results=_study_results(
                            problem,
                            budgets,
                            shared,
                            _benchmark_result(problem, preparation, runs),
                            n_runs,
                            complete=False,
                        ),
                    )

            benchmark = _benchmark_result(problem, preparation, runs)
            print_compensation_summary((benchmark,))
            if run_folder is not None or show_figures or keep_figures:
                import matplotlib.pyplot as plt

                from designoptpy.core.plotting.figures import save_print_figure

                # Interactive mode would display the figure when it is created, also without a
                # window request; plt.ioff() turns it off for the drawing.
                with plt.ioff():
                    figure = plot_policy_evaluations(benchmark)
                if run_folder is not None:
                    save_print_figure(
                        figure,
                        run_folder / f"{BENCHMARK_KEY}-ModelEvaluations",
                        size=_FIGURE_SIZE_CM,
                        print_format=_FIGURE_FORMATS,
                    )
            elapsed = time.perf_counter() - started
            print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
            if run_folder is not None:
                write_run_results(
                    run_folder,
                    run_name=_RUN_NAME,
                    elapsed_seconds=elapsed,
                    settings=settings_record,
                    results=_study_results(
                        problem, budgets, shared, benchmark, n_runs, complete=True
                    ),
                )
        # Show the figure after the run folder closes; while it is open, the run folder
        # captures the console output of the process.
        if figure is not None and show_figures:
            import matplotlib.pyplot as plt

            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
    except BaseException:
        # A failed call returns no figure, so the figure that it created does not stay open.
        if figure is not None:
            import matplotlib.pyplot as plt

            plt.close(figure)
        raise
    kept: tuple[Figure, ...] = ()
    if figure is not None:
        if keep_figures:
            kept = (figure,)
        else:
            import matplotlib.pyplot as plt

            plt.close(figure)
    return UavCompensationStudy(
        settings=settings,
        problem=problem,
        solver_budgets=budgets,
        shared_work=shared,
        benchmark=benchmark,
        run_folder=run_folder,
        elapsed_seconds=elapsed,
        figures=kept,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare the compensation policies on the cinematic quadrotor, record the study "
            "below RESULTS in the current folder, and show the figure."
        )
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the reduced settings of FAST_FIRST_RUN instead of the default study",
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display the INFO records.
    logging.basicConfig(level=logging.INFO)
    study_settings: UavCompensationSettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    run(
        **study_settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
