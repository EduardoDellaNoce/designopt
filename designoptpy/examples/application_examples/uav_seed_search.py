# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Find qualified quadrotor starting designs (seeds) with a phase I repair.

A seed is a starting design that meets every requirement of one product. Solution-space and
product-family searches start from such a design. :func:`uav_seed_search` checks each start
first, repairs only a start that fails, and then checks the repaired design again.
:func:`uav_problem` holds the product definitions: the design bounds, the payload and the
requirement limits of five products, their stored starting designs, and their production and
cost parameters. :func:`uav_variant_evaluator` builds the deficit evaluator of one product
from :func:`quadrotor_uav_model`.

Running the module checks the stored starting design of each product, repairs the designs that
fail, and prints the outcome. Importing the module reads no catalogue files and runs no search.

This module contains the seed search and the product definitions, including the cost parameters
of the product family. ``uav_product_family.py`` runs the product-family study; the seeds of
this module are its starting designs.

:func:`run`, imported or direct, records its console output in a new
``RESULTS/uav_seed_search/<timestamp>`` folder below the current folder. To write no file, call
``run(results_folder=None)`` or run ``python uav_seed_search.py --no-save``.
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

#: Default solver controls of :func:`repair_seed`: SciPy Sequential Least Squares Programming
#: (SLSQP) with at most 60 iterations. The iteration limit sets the work unless the call also
#: sets ``maximum_evaluations``, a cap on the objective and constraint callback rows. On the
#: five stored starts of :func:`uav_problem`, 60 SLSQP iterations used 755 to 1017 model
#: evaluations; Racer, Surveyor, and Spot-sprayer reached the iteration limit with qualified
#: designs.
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
        Solver objective ``s`` at the returned design: the largest bridged deficit that the
        solver accepted. A negative value is a margin; it does not qualify the design.
    solver_result : OptimizationResult or None
        Complete solver result in scaled coordinates, with ``s`` as the last coordinate.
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
        In-bound evaluated design with the smallest largest deficit. It can be unqualified.
        ``None`` when no design was evaluated.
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
    quadrotor. A quadrotor is an aircraft with four rotors; the payload is its carried mass.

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
    Design columns: motor speed constant ``[rpm/V]``, maximum current ``[A]``, and mass
    ``[g]``; frame size ``[inch]`` and mass ``[g]``; electronic speed controller (ESC) current
    rating ``[A]`` and mass ``[g]``; battery capacity ``[mAh]``, maximum discharge current
    ``[A]``, and mass ``[g]``; propeller diameter ``[inch]``, pitch ``[inch]``, and mass of
    four propellers ``[g]``.

    The racer speed and the surveyor hover time suit the model with the no-load rotor-speed cap
    of :func:`quadrotor_uav_model`. The cap lowers the thrust of a motor with a low speed
    constant. With a faster racer (75 m/s) and a longer surveyor hover time (90 min), the
    solution spaces of these products were too small to share a frame with the other
    products. The racer still is the fastest product and the surveyor the longest-flying
    product: the cinematic product needs 45 min.

    Production and cost parameters: the products are built in the volumes 60,000, 90,000,
    30,000, 20,000, and 15,000. The economies-of-scale exponent is ``-0.01``, and each distinct
    component design adds the complexity cost 3,500,000. A product has four motors and four
    propellers (see :data:`~quadrotor_uav.QUADROTOR_COMPONENTS`), so these components have four
    times the product demand.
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
    feasibility_data_folder : pathlib.Path, optional
        Alternate catalogue folder, passed to :func:`quadrotor_uav_model`.
    hulls : mapping, optional
        Preloaded catalogue facets of the five components, passed to
        :func:`quadrotor_uav_model`. ``None`` (default) checks the catalogue files in every
        evaluation. Preloaded facets make one-row evaluations faster, but the evaluator then
        does not detect a catalogue file that changes during the run.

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
    The model call is a :func:`functools.partial` of the module-level function
    :func:`_product_responses`, not a local closure. The evaluator can therefore be pickled
    and sent to a worker process (``workers`` of the product-family study).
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
    """Return the quadrotor performance measures and catalogue-hull scores of one product.

    Parameters
    ----------
    designs : FloatArray
        Finite real quadrotor design matrix of shape (n_samples, 13), in quadrotor_uav_model
        column order.
    payload : float
        Payload of the product in grams.
    battery_voltage : float
        Supply voltage in volts.
    feasibility_data_folder : pathlib.Path or None
        Alternate catalogue folder, passed to :func:`quadrotor_uav_model`.
    hulls : mapping or None
        Preloaded catalogue facets, passed to :func:`quadrotor_uav_model`.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Performance matrix of shape (n_samples, 5) and catalogue-hull scores of shape
        (n_samples, 5).
    """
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

    For each row, the function adds the thrust shortfall ``1 - T/W`` to the speed deficit.
    This happens when the thrust-to-weight ratio ``T/W`` is below one and the speed deficit is
    already positive. Then the function replaces ``-inf`` deficits by ``-1`` and ``+inf``
    deficits by ``+1``.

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

    Notes
    -----
    The quadrotor model returns zero speed when the thrust ``T`` is below the weight ``W``,
    so the speed deficit has no gradient there. A flat region without a gradient is a
    plateau. On this plateau the bridge adds the thrust shortfall ``1 - T/W`` to a positive
    speed deficit. The sum is continuous at ``T/W = 1`` and decreases as thrust grows, so a
    gradient-based repair can climb off the plateau. The term only raises a deficit that is
    already positive, so the set of qualified designs does not change. This continuation is
    a bridge across the plateau.

    An inactive limit gives a ``-inf`` deficit, and a rejected design gives ``+inf``. The
    solver needs finite values, so these become ``-1`` and ``+1``. Their signs, and therefore
    the qualification of the design, do not change.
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
    the design box. The search runs in coordinates scaled to ``[0, 1]`` and starts from the
    scaled start and ``s = max g_i(start)``.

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
    options : ScipyMinimizeOptions, optional
        SciPy solver controls. ``None`` uses :data:`DEFAULT_REPAIR_OPTIONS`: SLSQP with at
        most 60 iterations. Pass a record through ``functools.partial`` to change them in
        :func:`uav_seed_search`.
    maximum_evaluations : int or None, default=None
        Most objective and constraint callback rows of the repair, counted at the accounting
        boundary of the point solvers (:class:`~designoptpy.point.EvaluationBudget`), an
        integer of at least 1. ``None`` sets no cap, so the iteration limit alone bounds the
        work. A row that reuses a recent deficit still counts. An exhausted allowance stops
        the repair with the status ``MAX_EVALUATIONS`` and its last accepted iterate; the
        independent check still decides whether that design qualifies.

    Returns
    -------
    SeedRepair
        Solver design in physical coordinates, the solver objective ``s``, and the solver
        result.

    Raises
    ------
    ValueError
        If the start is not a finite real vector with one value per bound, if the bounds are
        invalid, or if ``maximum_evaluations`` is not ``None`` or a positive integer.

    Notes
    -----
    A deficit ``g_i(x)`` is nonpositive when requirement ``i`` holds. The repair solves the
    feasibility problem

        minimize s  subject to  g_i(x) <= s for every i,  lower <= x <= upper,

    from the start ``(x0, max g_i(x0))``, which satisfies every constraint. Each solver step
    lowers the largest deficit ``s``. A result with ``s < 0`` meets every requirement with the
    margin ``-s``. This formulation is the standard phase I problem of constrained
    optimization: it finds a feasible point before any objective is optimized. When ``-s``
    exceeds the solver constraint tolerance, the independent check accepts the design. A
    design exactly on a boundary can fail that strict check by rounding, so the repair
    maximizes the margin instead of the closeness to the start.

    The repair scales the coordinates to ``[0, 1]`` by the bounds, because the unscaled
    coordinates span four orders of magnitude. It uses SciPy SLSQP through
    :func:`designoptpy.point.scipy_minimize`. SLSQP is a sequential quadratic programming
    (SQP) algorithm. SQP can start on the constraint boundary and follows the active
    constraints.

    SLSQP estimates the constraint derivatives by forward differences: one row per design
    coordinate and one step in ``s``, which leaves the design unchanged. The constraint
    callback keeps the deficits of the last ``d + 2`` distinct rows and reuses them for an
    identical row (exact reuse of a deterministic model), so the step in ``s`` costs no model
    evaluation. Each iteration then costs about ``d + 1`` model evaluations. The iteration
    limit ``maxiter`` sets the work, unless ``maximum_evaluations`` caps the callback rows
    first. The cap counts every objective and constraint row that SciPy and the adapter
    request, including the finite-difference probes and the rows that reuse a recent deficit.
    Only a constraint row can evaluate the model, so the model evaluations of the solve stay
    within the cap; the evaluation of the start in step 1 runs before the solve and is not
    counted. Before a batch that would exceed the cap, the adapter stops SciPy and returns
    ``MAX_EVALUATIONS``. On the five stored starts of
    :func:`uav_problem`, the default 60 iterations used 755 to 1017 model evaluations. The
    Racer, Surveyor, and Spot-sprayer repairs reached the iteration limit with qualified
    designs. The independent check, not the solver status or the work limit, decides whether
    a repaired design qualifies.

    The repair is local. Its result can be unqualified, and the solver status never qualifies
    a design. The repaired design moves away from the start while its margin grows.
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

    def deficits(scaled: FloatArray) -> FloatArray:
        """Return the bridged deficits of one scaled row, reusing a recent identical row.

        Parameters
        ----------
        scaled : FloatArray
            One design vector of shape (d,) in normalized box coordinates, normally in [0, 1].

        Returns
        -------
        FloatArray
            One-dimensional performance and physical deficit vector for the reconstructed
            physical design.
            A row with the same bits as one of the last ``d + 2`` evaluated rows reuses its
            array. Infinite rejection signals are bridged to finite values for the repair solver.
        """
        key = np.ascontiguousarray(scaled, dtype=np.float64).tobytes()
        if key in recent:
            return recent[key]
        # coerce_evaluation converts every documented evaluator result form to DesignEvaluation.
        raw = evaluator.evaluate((lower_bound + scaled * width)[None, :])
        evaluation = coerce_evaluation(raw, 1)
        deficit: FloatArray = bridged_deficits(evaluation)[0]
        if len(recent) >= dimension + 2:
            del recent[next(iter(recent))]
        recent[key] = deficit
        return deficit

    def largest_deficit(points: FloatArray) -> FloatArray:
        """Return the objective ``s``, the last coordinate of each scaled row.

        Parameters
        ----------
        points : FloatArray
            Scaled candidate matrix of shape (n_samples, d + 1). Its final coordinate is the
            auxiliary scalar s.

        Returns
        -------
        FloatArray
            Final coordinate s for each row, with shape (n_samples,).
            The phase I problem minimizes this upper bound on all bridged deficits.
        """
        return points[:, -1]

    def margin_constraints(points: FloatArray) -> FloatArray:
        """Return ``g_i(x) - s`` for each scaled row; nonpositive values are feasible.

        Parameters
        ----------
        points : FloatArray
            Scaled candidate matrix of shape (n_samples, d + 1), including the final auxiliary
            scalar s.

        Returns
        -------
        FloatArray
            Inequality matrix of shape (n_samples, n_deficits), with entries g_i(x) - s.
            Nonpositive entries make s an upper bound on each reconstructed design's deficit.
        """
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
    # Step 3: return the design in physical coordinates; the caller checks it.
    design = lower_bound + result.point[:dimension] * width
    return SeedRepair(design, float(result.objective_value), result)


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
    ``sampler``. It checks each start first. It repairs only a start that fails, and then
    checks the repaired design again. It stops when ``number_seeds`` designs qualify or the
    starts are used up. A design qualifies when it lies inside the bounds and every returned
    deficit is nonpositive.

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
    initial_samples : array_like of shape (n_starts, d), optional
        Starts, one per row. Give either ``initial_samples`` or ``sampler``.
    sampler : callable, optional
        Called as ``sampler(lower, upper, maximum_attempts)``; returns start rows inside the
        bounds.
    repair : callable, optional
        Called as ``repair(evaluator, start, lower, upper)`` for a start that fails; returns a
        :class:`SeedRepair`. ``None`` selects :func:`repair_seed` with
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

    1. The search checks the start: it must be finite, inside the bounds, and give only
       nonpositive deficits. A start that qualifies needs no repair.
    2. The search repairs a start that fails with ``repair``. The default is the phase I
       repair of :func:`repair_seed`.
    3. The search checks the repaired design with the same independent rule as the start.

    Solver status never qualifies a design; only the independent check does. The best
    candidate is the evaluated in-bound design with the smallest largest deficit. A design
    with a ``+inf`` deficit, a model rejection, or a NaN deficit, malformed model data, never
    becomes the best candidate.

    The repair is local. An exhausted start budget does not prove that no qualified design
    exists.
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
    default phase I repair runs only for a stored design that fails its requirements.

    Parameters
    ----------
    feasibility_data_folder : pathlib.Path or None, default=None
        Alternate catalogue folder, passed to :func:`quadrotor_uav_model`; ``None`` uses the
        adjacent catalogue snapshots.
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
    The function prints the run folder, one line per product when its search ends, and then
    the outcome of each product: qualified as stored, qualified after the repair, or no
    qualified seed, with the largest deficit of the stored start. It also writes one INFO
    progress record before and one after each product search to the logger of this module.

    It loads the catalogue facets once, before the run folder opens, so a missing catalogue
    creates no folder. The repairs call the model with one row at a time, so one load saves
    many file reads; a catalogue file that changes during the run is not detected.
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
    """Check the bounds and every returned deficit of one design.

    Parameters
    ----------
    evaluator : DesignEvaluator
        Deficit evaluator.
    design : ndarray of shape (d,)
        Candidate design in physical coordinates.
    lower, upper : ndarray of shape (d,)
        Validated design bounds.

    Returns
    -------
    accepted : bool
        True only when every deficit is nonpositive. ``-inf`` is a satisfied inactive limit;
        ``+inf`` never qualifies.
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
    """Keep the evaluated design with the smallest largest deficit.

    A design without a residual failed the preliminary checks. An unqualified design with a
    ``+inf`` deficit is a model rejection, and a NaN deficit is malformed model data. None of
    them replaces the best design. The test ``residual < inf``
    is false for both ``+inf`` and NaN; without it, ``max`` would ignore a NaN and give it
    violation zero. The violation is ``max(0, largest deficit)``, so every qualified design has
    violation zero and the first one is kept.

    Parameters
    ----------
    candidate : FloatArray
        Current evaluated design vector of shape (d,), in physical coordinates.
    accepted : bool
        Whether the independent design check qualified candidate.
    residual : FloatArray | None
        One-dimensional bridged deficit vector, or None when preliminary checks rejected the
        design.
    best : FloatArray | None
        Previously retained design vector, or None when no usable design has been retained.
    best_violation : float
        Nonnegative retained max(0, largest deficit), initially positive infinity.

    Returns
    -------
    tuple[FloatArray | None, float]
        Retained design and its violation. A strict improvement copies candidate; ties keep
        the earlier design.
        Unavailable residuals and nonfinite rejected evaluations keep the prior pair.
    """

    if residual is None or (not accepted and not np.all(residual < np.inf)):
        return best, best_violation
    violation = max(0.0, float(np.max(residual))) if residual.size else 0.0
    if violation < best_violation:
        return candidate.copy(), violation
    return best, best_violation


def _bounds(lower: ArrayLike, upper: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Flatten and validate finite design bounds with lower < upper in every coordinate.

    Parameters
    ----------
    lower : object
        Real array-like lower bounds, flattened to a nonempty vector of length d.
    upper : object
        Real array-like upper bounds, flattened to the same length, finite and strictly
        above lower.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Finite floating lower and upper vectors, each with shape (d,).
        Input dimensions are flattened; this helper does not require an initially
        one-dimensional array.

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
    """Return True for an integer (not a Boolean) of at least ``minimum``.

    Parameters
    ----------
    value : object
        Candidate Python value. Python and NumPy integers are recognized; Boolean values are
        rejected.
    minimum : int
        Inclusive integer lower bound used in the comparison.

    Returns
    -------
    bool
        True only for a recognized non-Boolean integer at least minimum.
    """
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
