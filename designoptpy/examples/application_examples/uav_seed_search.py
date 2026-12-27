# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Find qualified quadrotor starting designs (seeds) with a phase I repair.

A seed is a starting design that meets every requirement of one product. Solution space and
product-family searches start from such a design. This module holds the product definitions
(:func:`uav_problem`), the deficit evaluator of one product (:func:`uav_variant_evaluator`),
and the seed search (:func:`uav_seed_search`). ``uav_product_family.py`` runs the
product-family study from these seeds.

Qualification. A deficit ``g_i(x)`` is at or below zero when requirement ``i`` holds. A design
qualifies when it lies inside the bounds and every deficit that the evaluator returns is at or
below zero. ``-inf`` is a satisfied inactive limit; ``+inf`` (a model rejection) and NaN never
qualify. :func:`uav_seed_search` checks each start first, repairs only a start that fails, and
then checks the repaired design again with the same rule. The solver status never qualifies a
design; only this independent check does.

Phase I repair. :func:`repair_seed` solves the feasibility problem

    minimize s  subject to  g_i(x) <= s for every i,  lower <= x <= upper,

from the start ``(x0, max g_i(x0))``, which satisfies every constraint. This is the standard
phase I problem of constrained optimization. A feasible pair with ``s < 0`` meets every
requirement with a margin of at least ``-s``. Rounding at a boundary can cause the strict
check to fail. The repair therefore maximizes the margin and can move away from the start.
The repair scales the coordinates to ``[0, 1]`` by the
bounds, because the unscaled coordinates span four orders of magnitude. It uses SciPy
Sequential Least Squares Programming (SLSQP), a sequential quadratic programming (SQP)
algorithm. SQP can start on the constraint boundary and follows the active constraints.
An unfinished solve can violate ``g_i(x) <= s`` even when ``s`` is negative. The repair keeps
the in-bounds design with the smallest observed maximum bridged deficit across all evaluations,
including derivative probes. This preserves a qualified candidate if a later step loses it.

Thrust bridge. The quadrotor model returns zero speed when the thrust ``T`` is below the
weight ``W``, so the speed deficit has no gradient there. A flat region without a gradient is
a plateau. On this plateau :func:`bridged_deficits` adds the thrust shortfall ``1 - T/W`` to a
positive speed deficit. The sum is continuous at ``T/W = 1`` and decreases as thrust grows, so
a gradient-based repair can climb off the plateau. The term only raises a deficit that is
already positive, so the set of qualified designs does not change. This continuation is the
bridge across the plateau. The solver also needs finite values, so the bridge replaces
``-inf`` by ``-1`` and ``+inf`` by ``+1``; their signs do not change.

Limits. The repair is local. Its result can be unqualified, and an exhausted start budget does
not prove that no qualified design exists.

Output. :func:`run` checks the stored starting design of each product, repairs a design that
fails, and prints one line per product when its search ends. Then it prints the outcome of each
product: qualified as stored, qualified after the repair, or no qualified seed, with the
largest deficit of the stored start. Importing the module reads no catalogue files and runs no
search. :func:`run`, imported or direct, records its console output in a new
``RESULTS/uav_seed_search/<timestamp>`` folder below the current folder. To write no file, call
``run(results_folder=None)`` or run ``python uav_seed_search.py --no-save``. Direct execution
also displays the INFO progress records of each product search.
"""

from __future__ import annotations

import argparse
import functools
import logging
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designoptpy.core import DesignEvaluation, DesignEvaluator, coerce_evaluation
from designoptpy.core.arrays import ImmutableArrayRecord, as_float_array, as_samples
from designoptpy.core.io import RunArchive
from designoptpy.point import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationResult,
    scipy_minimize,
)

# The package root exports the SciPy adapter functions; their options records stay in the
# adapters module, as the designoptpy-point README states.
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.sso import MappingEvaluationMetadata, MappingEvaluator

if TYPE_CHECKING or __package__:
    from .quadrotor_uav import (
        QUADROTOR_COMPONENTS,
        ComponentName,
        component_hull_facets,
        quadrotor_uav_model,
    )
else:
    from quadrotor_uav import (
        QUADROTOR_COMPONENTS,
        ComponentName,
        component_hull_facets,
        quadrotor_uav_model,
    )

type FloatArray = NDArray[np.float64]

_LOGGER = logging.getLogger(__name__)

#: Default solver controls of :func:`repair_seed`: SLSQP with at most 60 iterations.
DEFAULT_REPAIR_OPTIONS = ScipyMinimizeOptions(method="SLSQP", scipy_options={"maxiter": 60})


@dataclass(frozen=True, slots=True, eq=False)
class UavProblem(ImmutableArrayRecord):
    """Store the quadrotor product definitions: bounds, requirements, starts, and costs.

    The seed search reads the bounds, the requirements, the payloads, and the stored starts. The
    product-family study of ``uav_product_family.py`` also reads the cost parameters.

    Attributes
    ----------
    design_lower, design_upper : ndarray of shape (13,)
        Design bounds in the column order and units of :func:`quadrotor_uav_model`.
    performance_lower, performance_upper : ndarray of shape (5, 5)
        Requirement limits, one product per row. The columns are thrust-to-weight ``[-]``,
        hover time ``[min]``, speed ``[m/s]``, propeller clearance ``[m]``, and package size
        ``[inch]``.
    payloads : ndarray of shape (5,)
        Payload of each product in grams.
    variant_names : tuple of str
        Product names in row order.
    initial_designs : ndarray of shape (5, 13)
        Stored starting design of each product. The name does not qualify a design; the seed
        search checks it.
    battery_voltage : float
        Supply voltage in volts that the evaluators pass to :func:`quadrotor_uav_model`.
    number_units : ndarray of shape (5,)
        Production volume of each product: the number of aircraft built.
    economies_of_scale_factor : float
        Exponent ``e`` of the demand scaling of the production cost ``n * c(x) * n**e`` of a
        component design with demand ``n`` and unit cost ``c(x)``. A negative value lowers the
        unit cost as the demand grows.
    complexity_cost : ndarray of shape (5,)
        Cost of each distinct component design, one value per component type in the order
        motor, frame, electronic speed controller (ESC), battery, propeller.
    """

    design_lower: FloatArray
    design_upper: FloatArray
    performance_lower: FloatArray
    performance_upper: FloatArray
    payloads: FloatArray
    variant_names: tuple[str, ...]
    initial_designs: FloatArray
    battery_voltage: float
    number_units: FloatArray
    economies_of_scale_factor: float
    complexity_cost: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class SeedRepair(ImmutableArrayRecord):
    """Store the outcome of one phase I repair.

    Attributes
    ----------
    design : ndarray of shape (d,)
        Repaired design in physical coordinates. The seed search checks it independently.
    largest_deficit : float
        Largest bridged deficit measured at ``design``. A negative value is a margin.
    solver_result : OptimizationResult or None
        Complete solver result in scaled coordinates, with ``s`` as the last coordinate.
        The final solver point can differ from the design selected for the independent check.
        ``None`` for a custom repair that runs no solver.
    """

    design: FloatArray
    largest_deficit: float
    solver_result: OptimizationResult | None = None


@dataclass(frozen=True, slots=True, eq=False)
class UavSeedSearchResult(ImmutableArrayRecord):
    """Store the seeds and the evidence of one seed search.

    Attributes
    ----------
    seeds : ndarray of shape (n_accepted, d)
        Qualified designs, one per row. Zero rows when no design qualified.
    attempts : int
        Number of starts that the search checked.
    accepted : int
        Number of qualified designs, equal to ``len(seeds)``.
    remaining : int
        Number of requested seeds that the search did not find.
    complete : bool
        True when the search found every requested seed.
    initial_residuals : tuple of (ndarray or None)
        Deficits of each start, performance first and physical feasibility second. ``None``
        for a start that the preliminary checks rejected without a model evaluation.
    residuals : tuple of (ndarray or None)
        Deficits of the accepted start or of the repaired design, one entry per attempt.
    repairs : tuple of (SeedRepair or None)
        Repair of each attempt; ``None`` when the start qualified without a repair.
    best_candidate : ndarray of shape (d,) or None
        In-bound evaluated design that minimizes ``max(0, largest deficit)``; ties keep the
        earlier design. It can be unqualified. An unqualified design with a ``+inf`` or NaN deficit
        never becomes the best candidate. ``None`` when no usable design was evaluated.
    elapsed_seconds : float
        Wall-clock time of the search.
    """

    seeds: FloatArray
    attempts: int
    accepted: int
    remaining: int
    complete: bool
    initial_residuals: tuple[FloatArray | None, ...]
    residuals: tuple[FloatArray | None, ...]
    repairs: tuple[SeedRepair | None, ...]
    best_candidate: FloatArray | None
    elapsed_seconds: float


#: Repair of one failed start: ``repair(evaluator, start, lower, upper) -> SeedRepair``.
type SeedRepairFunction = Callable[
    [DesignEvaluator, FloatArray, FloatArray, FloatArray], SeedRepair
]
#: Start sampler: ``sampler(lower, upper, count)`` returns start rows inside the bounds.
type StartSampler = Callable[[FloatArray, FloatArray, int], ArrayLike]


def uav_problem(*, battery_voltage: float = 24.0) -> UavProblem:
    """Return the bounds, requirements, payloads, stored starts, and costs of five quadrotors.

    The products are an indoor, a cinematic, a racer, a surveyor, and a spot-sprayer
    quadrotor. The payload is the carried mass.

    ============  ===========  ================  ================  ===========  ============
    Product       Payload [g]  Thrust-to-weight  Hover time [min]  Speed [m/s]  Package size
    ============  ===========  ================  ================  ===========  ============
    Indoor        100          >= 1.5            >= 30             >= 10        <= 10 inch
    Cinematic     500          >= 3              >= 45             >= 20
    Racer         100          >= 5              >= 15             >= 60
    Surveyor      300          >= 2              >= 50             >= 25
    Spot-sprayer  3000         >= 1.5            >= 15             >= 10
    ============  ===========  ================  ================  ===========  ============

    Every product also needs a nonnegative propeller clearance.

    Parameters
    ----------
    battery_voltage : float, default=24.0
        Positive finite supply voltage in volts. The evaluators of
        :func:`uav_variant_evaluator` pass it to :func:`quadrotor_uav_model`.

    Returns
    -------
    UavProblem
        Design bounds, payloads, requirement limits, and stored starting designs of the five
        products.

    Raises
    ------
    ValueError
        If ``battery_voltage`` is not a positive finite real scalar.

    Notes
    -----
    The design columns are those of :func:`quadrotor_uav_model`.

    The racer speed and the surveyor hover time are chosen for the no-load speed bound of
    :func:`quadrotor_uav_model`, which lowers the thrust of a motor with a low speed
    constant. The racer is still the fastest product and the surveyor the longest-flying one.

    Production and cost parameters: the products are built in the volumes 60,000, 90,000,
    30,000, 20,000, and 15,000. The economies-of-scale exponent is ``-0.01``, and each distinct
    component design adds the complexity cost 3,500,000. Motors and propellers have four times
    the product demand (see :data:`~quadrotor_uav.QUADROTOR_COMPONENTS`).
    """

    voltage = as_float_array(battery_voltage, name="battery_voltage")
    if voltage.ndim != 0 or not np.isfinite(voltage) or voltage <= 0.0:
        raise ValueError("battery_voltage must be a positive finite real scalar")
    inf = np.inf
    return UavProblem(
        design_lower=np.array(
            [220, 7, 2.5, 1, 25, 19, 3.5, 440, 30, 13, 1.2, 0.5, 0.7], dtype=np.float64
        ),
        design_upper=np.array(
            [22000, 111, 450, 11, 550, 121, 321, 6100, 625, 710, 17.5, 8.5, 280],
            dtype=np.float64,
        ),
        performance_lower=np.array(
            [
                [1.5, 30.0, 10.0, 0.0, 0.0],  # indoor
                [3.0, 45.0, 20.0, 0.0, 0.0],  # cinematic
                [5.0, 15.0, 60.0, 0.0, 0.0],  # racer
                [2.0, 50.0, 25.0, 0.0, 0.0],  # surveyor
                [1.5, 15.0, 10.0, 0.0, 0.0],  # spot-sprayer
            ]
        ),
        performance_upper=np.array(
            [
                [inf, inf, inf, inf, 10.0],  # indoor
                [inf, inf, inf, inf, inf],  # cinematic
                [inf, inf, inf, inf, inf],  # racer
                [inf, inf, inf, inf, inf],  # surveyor
                [inf, inf, inf, inf, inf],  # spot-sprayer
            ]
        ),
        payloads=np.array([100.0, 500.0, 100.0, 300.0, 3000.0]),
        variant_names=("Indoor", "Cinematic", "Racer", "Surveyor", "Spot-sprayer"),
        initial_designs=np.array(
            [
                [10600, 24, 14, 3, 80, 30, 15, 750, 70, 85, 2, 1, 5],  # indoor
                [4000, 36, 20, 5, 120, 40, 20, 2600, 210, 250, 5, 3, 20],  # cinematic
                [1800, 60, 50, 5, 120, 60, 27, 2600, 210, 250, 5, 3, 20],  # racer
                [5200, 30, 20, 5, 120, 40, 20, 5000, 300, 400, 5, 3, 20],  # surveyor
                [500, 69, 300, 9, 440, 60, 27, 5500, 300, 500, 9, 5, 100],  # spot-sprayer
            ],
            dtype=np.float64,
        ),
        battery_voltage=float(voltage),
        number_units=np.array([60000.0, 90000.0, 30000.0, 20000.0, 15000.0]),
        economies_of_scale_factor=-0.01,
        complexity_cost=np.full(5, 3_500_000.0),
    )


def uav_variant_evaluator(
    problem: UavProblem,
    variant: int,
    *,
    feasibility_data_folder: Path | None = None,
    hulls: Mapping[ComponentName, tuple[FloatArray, FloatArray]] | None = None,
) -> MappingEvaluator:
    """Return the deficit evaluator of one product.

    The evaluator runs :func:`quadrotor_uav_model` with the payload and the battery voltage
    of the product. It turns the five performance measures into deficits with the product
    limits, and the five catalogue-hull scores into deficits with the upper limit zero.

    Parameters
    ----------
    problem : UavProblem
        Product definitions from :func:`uav_problem`.
    variant : int
        Zero-based product row of ``problem``.
    feasibility_data_folder : pathlib.Path or None, default=None
        Passed to :func:`quadrotor_uav_model`.
    hulls : mapping or None, default=None
        Passed to :func:`quadrotor_uav_model`. Preloaded facets make one-row evaluations
        faster, but the evaluator then does not detect a catalogue file that changes during
        the run.

    Returns
    -------
    MappingEvaluator
        Evaluator whose ``evaluate`` method returns performance deficits, physical
        deficits, and the raw measures in its :class:`MappingEvaluationMetadata` metadata.

    Raises
    ------
    ValueError
        If ``variant`` is not an integer row index of the problem.

    Notes
    -----
    The model call is a :func:`functools.partial` of a module-level function, not a local
    closure, so the evaluator can be pickled and sent to a worker process.
    """

    count = len(problem.variant_names)
    if isinstance(variant, bool) or not isinstance(variant, (int, np.integer)):
        raise ValueError("variant must be an integer product row")
    if not 0 <= variant < count:
        raise ValueError(f"variant must lie in [0, {count - 1}]")
    responses = functools.partial(
        _product_responses,
        payload=float(problem.payloads[variant]),
        battery_voltage=problem.battery_voltage,
        feasibility_data_folder=feasibility_data_folder,
        hulls=hulls,
    )
    return MappingEvaluator(
        responses,
        performance_lower=problem.performance_lower[variant],
        performance_upper=problem.performance_upper[variant],
    )


def _product_responses(
    designs: FloatArray,
    *,
    payload: float,
    battery_voltage: float,
    feasibility_data_folder: Path | None,
    hulls: Mapping[ComponentName, tuple[FloatArray, FloatArray]] | None,
) -> tuple[FloatArray, FloatArray]:
    """Return the (n_samples, 5) performance and catalogue hull scores of one product."""
    result = quadrotor_uav_model(
        designs,
        payload,
        feasibility_data_folder=feasibility_data_folder,
        battery_voltage=battery_voltage,
        hulls=hulls,
    )
    return result.performance, result.physical_feasibility


def bridged_deficits(evaluation: DesignEvaluation) -> FloatArray:
    """Return the finite phase I deficits of evaluated quadrotor designs with the thrust bridge.

    Where ``T/W < 1`` and the speed deficit is positive, the function adds ``1 - T/W`` to the
    speed deficit. Then it replaces ``-inf`` by ``-1`` and ``+inf`` by ``+1``. The module
    docstring explains why.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Evaluation of quadrotor designs. Its metadata must be a
        :class:`MappingEvaluationMetadata` whose first performance measure is thrust-to-weight.
        The third performance deficit must be the speed deficit. This is the column order of
        :func:`quadrotor_uav_model`.

    Returns
    -------
    ndarray of shape (n_samples, n_performance + n_physical)
        Finite deficits: the bridged performance deficits, then the physical deficits.

    Raises
    ------
    TypeError
        If the metadata is not a :class:`MappingEvaluationMetadata`.
    ValueError
        If the evaluation has fewer than three performance deficits or no performance measure.
    """

    output = evaluation.metadata
    if not isinstance(output, MappingEvaluationMetadata):
        raise TypeError("evaluation metadata must be a MappingEvaluationMetadata")
    performance = np.array(evaluation.performance_deficit, dtype=np.float64)
    if performance.shape[1] < 3 or output.performance_measure.shape[1] < 1:
        raise ValueError("the evaluation must hold the quadrotor performance columns")
    thrust_to_weight = output.performance_measure[:, 0]
    on_plateau = (thrust_to_weight < 1.0) & (performance[:, 2] > 0.0)
    performance[on_plateau, 2] += 1.0 - thrust_to_weight[on_plateau]
    deficit = np.hstack((performance, evaluation.physical_feasibility_deficit))
    deficit[deficit == -np.inf] = -1.0
    deficit[deficit == np.inf] = 1.0
    return deficit


def repair_seed(
    evaluator: DesignEvaluator,
    start: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    *,
    options: ScipyMinimizeOptions | None = None,
    maximum_evaluations: int | None = None,
) -> SeedRepair:
    """Solve the phase I feasibility problem from one start.

    The function minimizes the largest bridged deficit ``s`` of :func:`bridged_deficits` over
    the design box, in coordinates scaled to ``[0, 1]`` (see "Phase I repair" in the module
    docstring).

    Parameters
    ----------
    evaluator : DesignEvaluator
        Quadrotor deficit evaluator, for example from :func:`uav_variant_evaluator`. Its
        metadata must satisfy :func:`bridged_deficits`.
    start : ndarray of shape (d,)
        Finite starting design in physical coordinates. A coordinate outside the bounds is
        moved to the nearest bound.
    lower, upper : ndarray of shape (d,)
        Finite design bounds with ``lower < upper``.
    options : ScipyMinimizeOptions or None, default=None
        SciPy solver controls. None uses :data:`DEFAULT_REPAIR_OPTIONS`. Pass a record through
        ``functools.partial`` to change them in :func:`uav_seed_search`.
    maximum_evaluations : int or None, default=None
        Most objective and constraint callback rows of the repair, an integer of at least 1,
        counted by :class:`~designoptpy.point.EvaluationBudget`. The count includes the
        finite-difference probes and the rows that reuse a recent deficit. Only a constraint
        row can evaluate the model, so the model evaluations of the solve stay within the cap;
        the evaluation of the start before the solve is not counted. None sets no cap, so the
        iteration limit alone bounds the work. Before a batch that would exceed the cap, the
        solver stops with the status ``MAX_EVALUATIONS`` and its last accepted iterate.

    Returns
    -------
    SeedRepair
        Best evaluated design in physical coordinates, its largest bridged deficit,
        and the solver result.

    Raises
    ------
    ValueError
        If the start is not a finite real vector with one value per bound, if the bounds are
        invalid, or if ``maximum_evaluations`` is not ``None`` or a positive integer.

    Notes
    -----
    SLSQP estimates the constraint derivatives by forward differences: one row per design
    coordinate and one step in ``s``, which leaves the design unchanged. The constraint
    callback keeps the deficits of the last ``d + 2`` distinct rows and reuses them for an
    identical row, which is exact for a deterministic model. The step in ``s`` therefore costs
    no model evaluation, and each iteration costs about ``d + 1`` model evaluations. The
    solver status never qualifies the returned design; the caller checks it.
    """

    lower_bound, upper_bound = _bounds(lower, upper)
    initial = np.asarray(start)
    if (
        initial.dtype.kind not in "iuf"
        or initial.shape != lower_bound.shape
        or not np.all(np.isfinite(initial))
    ):
        raise ValueError("start must be a finite real vector with one value per bound")
    if maximum_evaluations is not None and (
        isinstance(maximum_evaluations, (bool, np.bool_))
        or not isinstance(maximum_evaluations, (int, np.integer))
        or maximum_evaluations < 1
    ):
        raise ValueError("maximum_evaluations must be a positive integer or None")
    controls = DEFAULT_REPAIR_OPTIONS if options is None else options
    width = upper_bound - lower_bound
    dimension = width.size
    # Deficits of the most recent distinct rows, keyed by their exact bits, oldest first. One
    # forward-difference sweep evaluates the base row and d perturbed rows, then asks for the
    # base row again when it perturbs s; d + 2 rows cover that sweep.
    recent: dict[bytes, FloatArray] = {}
    best_design: FloatArray | None = None
    best_deficit = np.inf

    def deficits(scaled: FloatArray) -> FloatArray:
        """Return the bridged deficits of one scaled row; reuse a row with the same bits."""
        nonlocal best_design, best_deficit
        key = np.ascontiguousarray(scaled, dtype=np.float64).tobytes()
        if key in recent:
            return recent[key]
        # coerce_evaluation converts every documented evaluator result form to DesignEvaluation.
        design = lower_bound + scaled * width
        raw = evaluator.evaluate(design[None, :])
        evaluation = coerce_evaluation(raw, 1)
        deficit: FloatArray = bridged_deficits(evaluation)[0]
        worst = float(np.max(deficit))
        if worst < best_deficit and np.all((lower_bound <= design) & (design <= upper_bound)):
            best_design = design
            best_deficit = worst
        if len(recent) >= dimension + 2:
            del recent[next(iter(recent))]
        recent[key] = deficit
        return deficit

    def largest_deficit(points: FloatArray) -> FloatArray:
        """Return the objective ``s``, the last coordinate of each scaled row."""
        return points[:, -1]

    def margin_constraints(points: FloatArray) -> FloatArray:
        """Return ``g_i(x) - s`` for each scaled row; nonpositive values are feasible."""
        return np.vstack([deficits(point[:dimension]) - point[-1] for point in points])

    # Step 1: scale the start to [0, 1] and set s to its largest deficit.
    start_scaled = np.clip((initial.astype(np.float64) - lower_bound) / width, 0.0, 1.0)
    start_point = np.append(start_scaled, np.max(deficits(start_scaled)))
    # Step 2: minimize s subject to g_i(x) - s <= 0 inside the scaled box.
    problem = OptimizationProblem(
        objective=largest_deficit,
        initial_design=start_point,
        bounds=Bounds(
            np.append(np.zeros(dimension), -np.inf), np.append(np.ones(dimension), np.inf)
        ),
        constraints=NonlinearConstraints(inequality=margin_constraints),
        evaluation_budget=None
        if maximum_evaluations is None
        else EvaluationBudget(total=int(maximum_evaluations)),
        name="quadrotor phase I repair",
    )
    result = scipy_minimize(problem, options=controls)
    # Step 3: propose the best observed row. The caller checks the original requirements.
    if best_design is None:
        return SeedRepair(lower_bound + start_scaled * width, float(start_point[-1]), result)
    return SeedRepair(best_design, best_deficit, result)


def uav_seed_search(
    evaluator: DesignEvaluator,
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    maximum_attempts: int,
    number_seeds: int,
    initial_samples: ArrayLike | None = None,
    sampler: StartSampler | None = None,
    repair: SeedRepairFunction | None = None,
) -> UavSeedSearchResult:
    """Find qualified quadrotor starting designs (seeds) within a declared budget.

    The function takes the starts in ``initial_samples``, or ``maximum_attempts`` starts from
    ``sampler``, and uses at most ``maximum_attempts`` of them. It stops when ``number_seeds``
    designs qualify or the starts are used up. The module docstring defines qualification.

    Parameters
    ----------
    evaluator : DesignEvaluator
        Deficit evaluator. The default repair reads its :class:`MappingEvaluationMetadata`
        metadata in the :func:`quadrotor_uav_model` column order (thrust-to-weight first,
        speed third); see :func:`bridged_deficits`.
    lower, upper : array_like of shape (d,)
        Finite design bounds with ``lower < upper``.
    maximum_attempts : int
        Largest number of starts, a nonnegative integer.
    number_seeds : int
        Number of qualified designs to collect, a positive integer.
    initial_samples : array_like of shape (n_starts, d) or None, default=None
        Starts, one per row. Give exactly one of ``initial_samples`` and ``sampler``.
    sampler : callable or None, default=None
        Called as ``sampler(lower, upper, maximum_attempts)`` with copies of the bounds;
        returns start rows inside the bounds.
    repair : callable or None, default=None
        Called as ``repair(evaluator, start, lower, upper)`` for a start that fails; returns a
        :class:`SeedRepair`. None selects :func:`repair_seed` with
        :data:`DEFAULT_REPAIR_OPTIONS`. Use ``functools.partial(repair_seed, options=...)`` to
        change the solver controls.

    Returns
    -------
    UavSeedSearchResult
        Qualified seeds, the search evidence, the best candidate, and the elapsed time.

    Raises
    ------
    ValueError
        If ``maximum_attempts`` or ``number_seeds`` is not a valid integer (an invalid
        budget), or if the bounds are invalid. Also if neither or both of ``initial_samples``
        and ``sampler`` are given. Also if the start rows do not have one column per bound, or
        if the default repair receives a nonfinite start.

    Notes
    -----
    The search has three steps for each start:

    1. Check the start. A start that qualifies needs no repair.
    2. Repair a start that fails with ``repair``.
    3. Check the repaired design with the same independent rule as the start.
    """

    started = time.perf_counter()
    if not _is_integer(maximum_attempts, 0) or not _is_integer(number_seeds, 1):
        raise ValueError(
            "invalid budget: maximum_attempts must be a nonnegative integer and "
            "number_seeds a positive integer"
        )
    lower_bound, upper_bound = _bounds(lower, upper)
    if (initial_samples is None) == (sampler is None):
        raise ValueError("give exactly one of initial_samples and sampler")
    raw_samples = (
        initial_samples
        if sampler is None
        else sampler(lower_bound.copy(), upper_bound.copy(), int(maximum_attempts))
    )
    samples = as_samples(raw_samples, name="start samples", finite=False)
    if samples.shape[1] != lower_bound.size:
        raise ValueError("start samples must have one column per design bound")
    repair_function = repair_seed if repair is None else repair

    seeds: list[FloatArray] = []
    initial_residuals: list[FloatArray | None] = []
    residuals: list[FloatArray | None] = []
    repairs: list[SeedRepair | None] = []
    best: FloatArray | None = None
    best_violation = np.inf
    for start in samples[: int(maximum_attempts)]:
        # Step 1: check the start; only a start that fails needs a repair.
        candidate = start.copy()
        accepted, residual = _qualify_design(evaluator, candidate, lower_bound, upper_bound)
        initial_residuals.append(residual)
        best, best_violation = _keep_best(candidate, accepted, residual, best, best_violation)
        repair_record: SeedRepair | None = None
        if not accepted:
            # Steps 2 and 3: repair the start, then check the repaired design independently.
            repair_record = repair_function(evaluator, candidate, lower_bound, upper_bound)
            candidate = np.array(repair_record.design, dtype=np.float64)
            accepted, residual = _qualify_design(evaluator, candidate, lower_bound, upper_bound)
        repairs.append(repair_record)
        residuals.append(residual)
        best, best_violation = _keep_best(candidate, accepted, residual, best, best_violation)
        if accepted:
            seeds.append(candidate)
            if len(seeds) >= number_seeds:
                break
    accepted_count = len(seeds)
    return UavSeedSearchResult(
        seeds=np.array(seeds, dtype=np.float64).reshape(accepted_count, lower_bound.size),
        attempts=len(repairs),
        accepted=accepted_count,
        remaining=max(0, int(number_seeds) - accepted_count),
        complete=accepted_count >= number_seeds,
        initial_residuals=tuple(initial_residuals),
        residuals=tuple(residuals),
        repairs=tuple(repairs),
        best_candidate=best,
        elapsed_seconds=time.perf_counter() - started,
    )


def run(
    *,
    feasibility_data_folder: Path | None = None,
    results_folder: str | Path | None = "RESULTS",
) -> tuple[UavSeedSearchResult, ...]:
    """Check the stored starting design of each product, repair a failing one, print the outcome.

    Each product gets one attempt from its stored starting design and needs one seed. The
    module docstring describes the console output.

    Parameters
    ----------
    feasibility_data_folder : pathlib.Path or None, default=None
        Catalogue folder, passed to :func:`~quadrotor_uav.component_hull_facets`. None uses
        the catalogue snapshots beside ``quadrotor_uav.py``.
    results_folder : str or pathlib.Path or None, default="RESULTS"
        Parent of a new ``uav_seed_search/<timestamp>`` run folder; a relative path starts at
        the current folder. The run folder records the console output in
        ``Console Output.txt``. ``None`` writes no file.

    Returns
    -------
    tuple of UavSeedSearchResult
        One search result per product, in the product order of :func:`uav_problem`.

    Raises
    ------
    FileNotFoundError, ValueError
        If a catalogue file of ``feasibility_data_folder`` is absent or malformed. The run
        folder is not created.

    Notes
    -----
    The function writes one INFO progress record before and one after each product search to
    the logger of this module. It loads the catalogue facets once, before the run folder
    opens. The repairs call the model with one row at a time, so one load saves many file
    reads; a catalogue file that changes during the run is not detected.
    """

    problem = uav_problem()
    # The catalogue facets load before the run folder opens, so a missing catalogue creates
    # no folder.
    hulls = {
        name: component_hull_facets(name, data_folder=feasibility_data_folder)
        for name in QUADROTOR_COMPONENTS
    }
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(folder_name="uav_seed_search", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        results: list[UavSeedSearchResult] = []
        for variant, name in enumerate(problem.variant_names):
            _LOGGER.info("Checking the stored starting design of product %s", name)
            evaluator = uav_variant_evaluator(problem, variant, hulls=hulls)
            result = uav_seed_search(
                evaluator,
                problem.design_lower,
                problem.design_upper,
                maximum_attempts=1,
                number_seeds=1,
                initial_samples=problem.initial_designs[variant : variant + 1],
            )
            _LOGGER.info(
                "Product %s: %d seed(s) after %d attempt(s) in %.2f s",
                name,
                result.accepted,
                result.attempts,
                result.elapsed_seconds,
            )
            results.append(result)
            print(
                f"Product {name}: {result.accepted} seed(s) after {result.attempts} attempt(s)",
                flush=True,
            )
        # Outcome of each product: its stored start, and the repair when that start failed.
        for name, search in zip(problem.variant_names, results, strict=True):
            start_residual = search.initial_residuals[0]
            repaired = search.repairs[0] is not None
            if search.complete:
                outcome = "qualified after the repair" if repaired else "qualified as stored"
            else:
                outcome = "no qualified seed after the repair"
            start_deficit = (
                "unavailable" if start_residual is None else f"{float(np.max(start_residual)):.4g}"
            )
            print(f"{name}: {outcome}; largest deficit of the stored start {start_deficit}")
    return tuple(results)


def _qualify_design(
    evaluator: DesignEvaluator, design: FloatArray, lower: FloatArray, upper: FloatArray
) -> tuple[bool, FloatArray | None]:
    """Apply the qualification rule of the module docstring to one design.

    Returns
    -------
    accepted : bool
        True when the design qualifies.
    residual : ndarray of shape (n_performance + n_physical,) or None
        Performance deficits followed by physical deficits. ``None`` when a nonreal,
        nonfinite, misshaped, or out-of-bound design is rejected before any evaluation.
    """

    if (
        design.dtype.kind not in "iuf"
        or design.shape != lower.shape
        or not np.all(np.isfinite(design))
        or np.any(design < lower)
        or np.any(design > upper)
    ):
        return False, None
    evaluation = coerce_evaluation(evaluator.evaluate(design.astype(np.float64)[None, :]), 1)
    residual = np.concatenate(
        (evaluation.performance_deficit[0], evaluation.physical_feasibility_deficit[0])
    )
    return bool(np.all(residual <= 0.0)), residual


def _keep_best(
    candidate: FloatArray,
    accepted: bool,
    residual: FloatArray | None,
    best: FloatArray | None,
    best_violation: float,
) -> tuple[FloatArray | None, float]:
    """Return the better of ``best`` and ``candidate`` with its violation.

    The violation is ``max(0, largest deficit)``, so every qualified design has violation zero
    and the first one is kept; ties keep the earlier design. A design without a residual, or an
    unqualified design with a ``+inf`` or NaN deficit, never replaces ``best``. The test
    ``residual < inf`` is false for both ``+inf`` and NaN; without it, ``max`` would ignore a
    NaN and give it violation zero.
    """

    if residual is None or (not accepted and not np.all(residual < np.inf)):
        return best, best_violation
    violation = max(0.0, float(np.max(residual))) if residual.size else 0.0
    if violation < best_violation:
        return candidate.copy(), violation
    return best, best_violation


def _bounds(lower: ArrayLike, upper: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Return the bounds flattened to two finite (d,) vectors with ``lower < upper``.

    Raises
    ------
    ValueError
        If numeric text cannot be converted, flattened bounds have unequal or zero
        length, values are complex or nonfinite, or strict ordering fails.
    TypeError
        If a supplied value does not support numeric conversion.
    """

    lower_bound = as_float_array(lower, name="lower").reshape(-1)
    upper_bound = as_float_array(upper, name="upper").reshape(-1)
    if (
        lower_bound.size == 0
        or lower_bound.shape != upper_bound.shape
        or not np.all(np.isfinite(lower_bound) & np.isfinite(upper_bound))
        or np.any(lower_bound >= upper_bound)
    ):
        raise ValueError(
            "lower and upper must be finite vectors of equal length with lower < upper"
        )
    return lower_bound, upper_bound


def _is_integer(value: object, minimum: int) -> bool:
    """Return True for a Python or NumPy integer (not a Boolean) of at least ``minimum``."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, np.integer))
        and int(value) >= minimum
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Check the stored starting design of each drone product, repair the ones that "
            "fail, and record the run below RESULTS."
        )
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="write no file: no run folder and no console log",
    )
    arguments = parser.parse_args()
    # Display the INFO progress records of each product search while it runs.
    logging.basicConfig(level=logging.INFO)
    run(results_folder=None if arguments.no_save else "RESULTS")
