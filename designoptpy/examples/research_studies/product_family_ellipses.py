# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare three product-family searches on four products with ellipse solution spaces.

Problem: a product family is a set of products (product variants) that can share component
designs. Four products use one component with two design variables ``x = (x_1, x_2)`` in the
design space ``[0, 1]^2``. The component solution space of each product is the inside of a
rotated ellipse (:data:`DEFAULT_ELLIPSES`). An *assignment* gives each product a group label. The
products of one group share one component design, a *component variant*, so that design must lie
inside the ellipses of all members. A *sharing pattern* is a set of products, written as a 0/1
mask over the products, for example ``1011``. A *witness* is one design verified inside the
solution space of every product of a pattern.

Cost: :func:`family_cost` adds ``0.1`` per component variant (:data:`COMPONENT_OVERHEAD`) to the
size ``||x_g|| / sqrt(2)`` of each group design, counted once per product that uses it. Fewer
component variants save overhead. A shared design must satisfy every member, so it can sit farther
from the origin, where the size term is larger. The cost is an illustrative tradeoff, not a
calibrated production cost.

The study compares three ways to choose the assignment:

1. Heuristic: a clique search covers the products with few groups, and one cost solve optimizes
   the shared designs of that one assignment. It proves that its groups can share a design. It
   does not prove that fewer groups are impossible or that its assignment is the cheapest.
   When the clique search finds no witnessed group for a product and the witness search of the
   product alone also misses, no assignment covers every product. The heuristic then names that
   product as unresolved and runs no cost solve; the other methods still run.
2. Exhaustive: the commonality validation searches a witness for every sharing pattern, level by
   level. Every assignment whose groups are witnessed patterns is then optimized, and the
   cheapest verified cost wins. A pattern is *certified infeasible* when a proof shows that its
   solution spaces share no point (here: empty common bounds). A *search miss* (an *unresolved*
   pattern) found neither a witness nor a proof, so it proves nothing. Every enumerated
   assignment is optimized, but each cost solve is local, so no global optimum is certified.
3. Metaheuristic: a genetic algorithm searches the assignments, and each proposed assignment gets
   its own cost solve. Several independent runs show the spread of a random search.

What the study shows with the defaults: the assignment with the fewest component variants is not
the cheapest one (the heuristic finds 2 variants at about 2.034; the cheapest enumerated
assignment has 3 variants at about 1.951). Exhaustive enumeration grows with the Bell number of
the product count and needs a limit (``maximum_assignments``). The genetic algorithm reaches the
best assignment in some runs only.

Constraint back-off: the family workflows verify every solver design with an exact membership
check, without an allowance. The cheapest design of a group lies on an ellipse boundary, and
the solver stops there with a tiny violation, so the check would reject it and keep the verified
start design. :func:`backoff_slsqp_optimizer` therefore asks the solver for ``c(x) + d <= 0``
instead of ``c(x) <= 0``, with ``d = constraint_backoff`` (constraint tightening). The workflow
still verifies the original problem, so the result signals stay truthful. Tradeoff: an accepted
design lies inside the boundary by about the back-off, so it costs slightly more than a boundary
design (to first order, the back-off times the constraint multiplier).

The sampling box of each ellipse (:func:`ellipse_sampling_box`) is its tight axis-aligned
bounding box, clipped to the design space. The tight half-width along a coordinate axis is the
support function of the ellipse in that axis direction.

A call of :func:`run`, and also direct execution, prints the problem, the progress and result of
each method, and a summary. It records the console output in a new
``RESULTS/product_family_ellipses/<timestamp>`` folder below the current folder (``Console
Output.txt``), saves the three figures ``ellipse_regions.png``, ``family_designs.png``, and
``exhaustive_costs.png`` there, and writes the settings and numerical results to ``Results.json``.
The study rewrites ``Results.json`` after each method with ``results["complete"]`` false (a
checkpoint) and a last time with ``results["complete"]`` true. At the end it shows the figures
and waits until the windows close. ``results_folder=None``, or the script option ``--no-save``,
writes no file; ``show_figures=False``, or ``--no-show``, opens no window.

Printed product numbers and figure labels are one-based ("product 1"). Arrays, pattern masks, and
assignment group labels are zero-based, as the library returns them; mask ``1011`` selects
products 1, 3, and 4, and the groups ``(0, 1, 1, 1)`` put products 2 to 4 in one group.

Interactive use from the ``designoptpy`` folder (importing the module runs nothing):

.. code-block:: python

    from examples.research_studies.product_family_ellipses import run

    result = run(run_metaheuristic=False, results_folder=None, keep_figures=True)
    print(result.exhaustive.best.assignment.groups, result.exhaustive.best.optimization.cost)
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box, Ellipsoid, ellipse_2d
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso import AnalyticalRegion
from designoptpy.sso.family import (
    AssignmentGeneticOptions,
    AssignmentScheme,
    CliqueGroupingResult,
    CommonalityValidationResult,
    ExhaustiveFamilyResult,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    SubproblemResult,
    bell_number,
    clique_compatible_groups,
    find_common_design,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic_runs,
    scipy_bounded_optimizer,
    validate_component_commonality,
    vectors_for_assignment_schemes,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _read_only(values: list[list[float]]) -> FloatArray:
    """Return ``values`` as a read-only float array, so a module constant cannot change.

    Parameters
    ----------
    values : list[list[float]]
        Nested numbers of one rectangular shape.

    Returns
    -------
    FloatArray
        Read-only float64 copy of ``values``.
    """
    array = np.array(values, dtype=np.float64)
    array.setflags(write=False)
    return array


#: Design space ``[0, 1]^2`` of the component.
DESIGN_SPACE: Final[Box] = Box(np.zeros(2), np.ones(2))
#: Default ellipses, shape ``(4, 5)``, one row ``[center_x, center_y, a, b, angle]`` per product:
#: the center, the two semi-axes, and the counterclockwise angle in radians.
DEFAULT_ELLIPSES: Final[FloatArray] = _read_only(
    [
        [0.50, 0.80, 0.30, 0.10, math.pi / 12.0],
        [0.70, 0.50, 0.30, 0.12, 0.0],
        [0.65, 0.50, 0.45, 0.18, math.pi / 3.0],
        [0.45, 0.45, 0.40, 0.15, 3.0 * math.pi / 4.0],
    ]
)
#: Cost of one component variant in :func:`family_cost`.
COMPONENT_OVERHEAD: Final[float] = 0.1

_RUN_NAME: Final = "product_family_ellipses"
_ELLIPSES_MESSAGE: Final = (
    "ellipses must be a finite real matrix with five columns and at least one row"
)
_DESIGN_MESSAGE: Final = (
    "design must be a finite vector whose width divides evenly into the assignment groups"
)
_GROUP_MARKERS: Final = ("o", "s", "^", "D")
# The clique search raises this error when its last fallback, one product alone, has no witness.
_NO_SINGLETON_WITNESS: Final = "common_design search could not establish a feasible singleton"


def ellipse_sampling_box(ellipse: Ellipsoid, design_space: Box) -> Box:
    """Return the tight axis-aligned bounding box of an ellipse, clipped to a design space.

    The box first spans ``center - h`` to ``center + h`` in each coordinate, where ``h_i`` is the
    largest extent of the ellipse along coordinate axis ``i``. Each face of this box touches the
    ellipse at one point, so the box is tight. Clipping then replaces every limit outside the
    design space by the design-space limit, so sampling inside the box stays inside the design
    space.

    The half-width of coordinate ``i`` is ``h_i = sqrt(sum_j (R_ij a_j)^2)``, the Euclidean norm of
    row ``i`` of ``R diag(a)``, with the rotation ``R`` and the semi-axes ``a``. In two dimensions,
    with the angle ``theta``, this is ``h_1 = sqrt((a_1 cos(theta))^2 + (a_2 sin(theta))^2)`` and
    ``h_2 = sqrt((a_1 sin(theta))^2 + (a_2 cos(theta))^2)``. The formula holds in any dimension, so
    the function accepts records of :func:`~designoptpy.core.geometry.ellipse_2d` and
    :func:`~designoptpy.core.geometry.ellipsoid_3d` alike.

    Parameters
    ----------
    ellipse : Ellipsoid
        Ellipse or ellipsoid record with center ``c``, semi-axes ``a``, and rotation ``R``.
    design_space : Box
        Finite design-space box of the same dimension.

    Returns
    -------
    Box
        Clipped bounding box. A box that only touches the design space has equal limits in one
        coordinate, which is valid.

    Raises
    ------
    ValueError
        If the design-space dimension differs from the ellipse dimension, or if the bounding
        box does not overlap the design space (a clipped lower limit above its upper limit).

    Notes
    -----
    Theory: the ellipse is the set ``{c + R diag(a) u : ||u|| <= 1}``. Its largest extent along
    the unit axis ``e_i`` is ``max over ||u|| <= 1 of e_i^T R diag(a) u = ||diag(a) R^T e_i||``,
    by the Cauchy-Schwarz inequality. This largest extent in a direction is the *support
    function* of the ellipse in that direction. The maximizing ``u`` gives the one point where
    the face touches the ellipse. Clipping keeps every ellipse point that lies inside the design
    space, so the clipped box still contains the whole part of the ellipse inside the domain.

    Numerical domain: the domain of ``Ellipsoid``, ordinary engineering magnitudes in double
    precision. Beyond about ``1e154``, the squares inside ``numpy.linalg.norm`` overflow, NumPy
    warns ("overflow encountered in multiply"), and the half-width is ``+inf``. Clipping then
    returns the finite design-space limits in that coordinate, which is still the correct
    clipped box, so no error follows.

    Examples
    --------
    >>> import math
    >>> from designoptpy.core.geometry import ellipse_2d
    >>> box = ellipse_sampling_box(ellipse_2d((0.5, 0.5), (0.4, 0.2), math.pi / 4), DESIGN_SPACE)
    >>> box.lower.round(6).tolist(), box.upper.round(6).tolist()
    ([0.183772, 0.183772], [0.816228, 0.816228])
    """
    if design_space.dimension != ellipse.dimension:
        raise ValueError("design_space dimension must match the ellipse dimension")
    # Row i of R @ diag(semi_axes) is rotation[i, :] * semi_axes (broadcasting over columns).
    half_widths = np.linalg.norm(ellipse.rotation * ellipse.semi_axes, axis=1)
    lower = np.maximum(ellipse.center - half_widths, design_space.lower)
    upper = np.minimum(ellipse.center + half_widths, design_space.upper)
    # Check before Box construction, because Box raises its own message for lower > upper.
    if np.any(lower > upper):
        raise ValueError("the bounding box of the ellipse does not overlap design_space")
    return Box(lower, upper)


def ellipse_score(samples: FloatArray, ellipse: Ellipsoid) -> FloatArray:
    """Return the ellipse score ``r(x)^2 - 1`` of each sample row.

    ``r(x)^2 = ||diag(1 / a) R^T (x - c)||^2`` is the squared normalized radius of the row. The
    score is negative inside the ellipse, zero on its boundary, and positive outside.

    Parameters
    ----------
    samples : FloatArray
        Finite design matrix of shape ``(n_samples, dimension)``, one design per row.
    ellipse : Ellipsoid
        Ellipse record of the product.

    Returns
    -------
    FloatArray
        One score per row, shape ``(n_samples,)``.

    Raises
    ------
    ValueError
        As :meth:`~designoptpy.core.geometry.Ellipsoid.normalized_radius_squared`, for a sample
        matrix of the wrong width or a radius that is not finite.
    """
    return ellipse.normalized_radius_squared(samples) - 1.0


def _checked_ellipses(ellipses: ArrayLike) -> FloatArray:
    """Return the ellipse rows as a float64 matrix after the shape and value checks.

    Parameters
    ----------
    ellipses : array_like
        Rows ``[center_x, center_y, a, b, angle]``.

    Returns
    -------
    FloatArray
        Float64 matrix of shape ``(n, 5)`` with ``n >= 1``, finite values, and positive
        semi-axis columns 2 and 3 (zero-based).

    Raises
    ------
    ValueError
        If the rows are not a finite real matrix with five columns and at least one row, or a
        semi-axis is not positive.
    """
    try:
        rows = np.asarray(ellipses)
    except (TypeError, ValueError) as error:
        raise ValueError(_ELLIPSES_MESSAGE) from error
    if rows.dtype.kind not in "iuf" or rows.ndim != 2 or rows.shape[1] != 5 or rows.shape[0] < 1:
        raise ValueError(_ELLIPSES_MESSAGE)
    rows = rows.astype(np.float64)
    if not np.all(np.isfinite(rows)):
        raise ValueError(_ELLIPSES_MESSAGE)
    if not np.all(rows[:, 2:4] > 0.0):
        raise ValueError("ellipse semi-axes must be positive")
    return rows


def ellipse_regions(ellipses: ArrayLike) -> tuple[AnalyticalRegion, ...]:
    """Return one analytical component solution space per ellipse row.

    Row ``i`` becomes the ellipse ``ellipse_2d(row[:2], row[2:4], row[4])`` and the region with
    the declared bounds :data:`DESIGN_SPACE`, the score :func:`ellipse_score`, and the sampling
    box :func:`ellipse_sampling_box`. The sampling box also limits membership (the default
    ``consider_sampling_box=True``). The tight box contains the ellipse, so a point is inside the
    region exactly when it is inside the ellipse and inside the design space.

    Parameters
    ----------
    ellipses : array_like
        Matrix of shape ``(n, 5)``, ``n >= 1``, one row ``[center_x, center_y, a, b, angle]`` per
        product: finite real values, positive semi-axes ``a`` and ``b``, and the
        counterclockwise angle in radians.

    Returns
    -------
    tuple[AnalyticalRegion, ...]
        One region per row, in product order.

    Raises
    ------
    ValueError
        If ``ellipses`` is not a finite real matrix with five columns and at least one row, a
        semi-axis is not positive, or an ellipse lies outside the design space (its bounding box
        does not overlap ``[0, 1]^2``; the message names the one-based product number).

    Notes
    -----
    The ellipse travels in ``score_parameters``, so each region keeps its own record. The box
    also makes the common bounds of a group a valid proof: two ellipses whose boxes do not meet
    cannot share a design.
    """
    rows = _checked_ellipses(ellipses)
    regions: list[AnalyticalRegion] = []
    for index, row in enumerate(rows):
        ellipse = ellipse_2d(row[:2], row[2:4], float(row[4]))
        try:
            box = ellipse_sampling_box(ellipse, DESIGN_SPACE)
        except ValueError as error:
            raise ValueError(
                f"ellipse {index + 1} lies outside the design space [0, 1]^2"
            ) from error
        regions.append(
            AnalyticalRegion(
                DESIGN_SPACE,
                score_function=ellipse_score,
                score_parameters=(ellipse,),
                sampling_bounds=box,
            )
        )
    return tuple(regions)


def family_cost(design: ArrayLike, assignment: AssignmentScheme) -> float:
    """Return the illustrative family cost ``0.1 k + (1 / sqrt(2)) sum_g n_g ||x_g||``.

    The design holds one block per group, in group-label order:
    ``[x_group_0, y_group_0, x_group_1, y_group_1, ...]``. The block width is ``design.size / k``.
    ``k`` is the number of groups (component variants) and ``n_g`` the number of products in
    group ``g``.

    Parameters
    ----------
    design : array_like
        Finite one-dimensional packed design. Its size is a positive multiple of ``k``.
    assignment : AssignmentScheme
        Canonical assignment of the products to ``k`` groups.

    Returns
    -------
    float
        Finite cost of at least ``0.1 k`` for design values of ordinary magnitude.

    Raises
    ------
    ValueError
        If ``design`` is not a finite real vector whose size is a positive multiple of
        ``assignment.number_of_groups``.

    Notes
    -----
    The overhead :data:`COMPONENT_OVERHEAD` per component variant rewards sharing. The size term
    counts each product that uses a design (demand weighting). The division by ``sqrt(2)`` puts
    each product's size term in ``[0, 1]``, because ``||x|| <= sqrt(2)`` in ``[0, 1]^2``. A smaller
    design is cheaper, so each group prefers the point of its shared region nearest the origin.

    Numerical domain: design magnitudes below about ``1e150``. Beyond that, the squares inside
    ``numpy.linalg.norm`` can overflow, and the cost becomes ``+inf``. The designs of the study
    lie in or near ``[0, 1]^2``, far inside this domain.
    """
    groups = assignment.number_of_groups
    values = np.asarray(design)
    if (
        groups < 1
        or values.ndim != 1
        or values.dtype.kind not in "iuf"
        or values.size == 0
        or values.size % groups != 0
        or not np.all(np.isfinite(values))
    ):
        raise ValueError(_DESIGN_MESSAGE)
    blocks = values.astype(np.float64).reshape(groups, -1)
    users = np.bincount(np.asarray(assignment.groups), minlength=groups)
    size = float(np.sum(users * np.linalg.norm(blocks, axis=1))) / math.sqrt(2.0)
    return float(COMPONENT_OVERHEAD * groups + size)


def _checked_backoff(constraint_backoff: object) -> float:
    """Return the constraint back-off as a float after the kind and domain checks.

    Parameters
    ----------
    constraint_backoff : object
        Candidate back-off value.

    Returns
    -------
    float
        The value as a finite, nonnegative float.

    Raises
    ------
    TypeError
        If the value is a Boolean or not a real number.
    ValueError
        If the value is not finite or negative.
    """
    if isinstance(constraint_backoff, (bool, np.bool_)) or not isinstance(
        constraint_backoff, (int, float, np.integer, np.floating)
    ):
        raise TypeError("constraint_backoff must be a real number")
    value = float(constraint_backoff)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("constraint_backoff must be finite and nonnegative")
    return value


def backoff_slsqp_optimizer(
    objective: Callable[[FloatArray], float],
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    equality_constraint: Callable[[FloatArray], FloatArray] | None = None,
    *,
    constraint_backoff: float = 0.0,
    options: Mapping[str, object] | None = None,
) -> SubproblemResult:
    """Minimize a bounded design with SciPy SLSQP after tightening every inequality.

    The function passes ``constraint(x) + constraint_backoff`` instead of ``constraint(x)`` to
    :func:`~designoptpy.sso.family.scipy_bounded_optimizer`, which runs SciPy Sequential Least
    Squares Programming (SLSQP). A solver design that satisfies the tightened inequality
    ``c(x) + d <= 0`` keeps the margin ``d`` from the original boundary ``c(x) = 0``. The
    objective, the bounds, the start, and the equality constraint reach the solver unchanged.
    ``constraint_backoff=0.0`` gives plain SLSQP.

    The function has the call shape of ``scipy_bounded_optimizer``: six positional inputs and
    keyword-only settings. The family functions accept it through ``optimizer=`` and its settings
    through ``optimizer_options=`` (for example ``{"constraint_backoff": 1e-4, "options":
    {"maxiter": 100}}``).

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Scalar objective of one design vector.
    initial_design : FloatArray
        Start vector in bound order.
    lower_bounds, upper_bounds : FloatArray
        Bound vectors of the start vector's width.
    constraint : Callable[[FloatArray], FloatArray] | None
        Inequality residual vector, feasible at or below zero, or ``None`` (nothing to tighten).
    equality_constraint : Callable[[FloatArray], FloatArray] | None, default=None
        Equality residual vector, feasible at zero, or ``None``. It is not tightened.
    constraint_backoff : float, default=0.0
        Finite, nonnegative margin ``d`` added to every inequality residual.
    options : Mapping[str, object] | None, default=None
        SLSQP controls of ``scipy_bounded_optimizer``: ``maxiter``, ``ftol``, ``eps``, ``disp``,
        and ``finite_diff_rel_step``.

    Returns
    -------
    SubproblemResult
        Proposed design, its objective, and the SciPy result as output. The proposal is not
        verified here.

    Raises
    ------
    TypeError
        If ``constraint_backoff`` is a Boolean or not a real number, or ``options`` is not a
        mapping.
    ValueError
        If ``constraint_backoff`` is negative or not finite, or as ``scipy_bounded_optimizer``
        for the bounds, the start, or the solver controls.

    Notes
    -----
    Reason: the family workflows verify every proposal with an exact region-membership check;
    bounds and membership have no allowance. The cheapest design of a group lies on a region
    boundary. SLSQP stops there with a tiny positive violation, so the exact check rejects the
    proposal, and the verified start design (the witness) stays. The back-off moves the solver
    design inside. Only the solver sees the tightened problem: the workflow verifies the start
    and the proposal against the original regions and constraints.

    The family inequality of each group is the membership-signed cumulative score of its member
    regions (:func:`~designoptpy.sso.family.component_cumulative_score`). Its value is at most
    zero exactly when every member region accepts the block. A residual at most ``-d`` therefore
    means that every member accepts the block and the variant-score aggregate of the member
    margins (default rule: their geometric mean) is at least ``d``. It does not bound each
    member margin separately. A proposal that still fails the exact check is rejected, and the
    verified start stays. The workflow passes the solver inequality already with finite
    placeholders (``-inf`` as ``-1``, ``+inf`` as ``+1``), so every residual that this function
    shifts is finite.

    Unlike the back-off of ``designoptpy.point.solve`` and of the drone product-family study, the
    bounds stay unchanged. SLSQP keeps the bounds, and the verification checks them exactly.

    Tradeoff: an accepted design lies inside the boundary by about the back-off, so it costs
    slightly more than a boundary design (to first order, the back-off times the constraint
    multiplier).
    """
    backoff = _checked_backoff(constraint_backoff)
    tightened: Callable[[FloatArray], FloatArray] | None = None
    if constraint is not None:
        inequality = constraint

        def shifted(design: FloatArray) -> FloatArray:
            """Return the inequality residuals plus the back-off.

            Parameters
            ----------
            design : FloatArray
                Design vector supplied by the solver.

            Returns
            -------
            FloatArray
                ``constraint(design) + constraint_backoff`` as a float vector.
            """
            return np.asarray(inequality(design), dtype=np.float64) + backoff

        tightened = shifted
    return scipy_bounded_optimizer(
        objective,
        initial_design,
        lower_bounds,
        upper_bounds,
        tightened,
        equality_constraint,
        options=options,
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class EllipseFamilyResult(ImmutableArrayRecord):
    """Results of the ellipse product-family study.

    Attributes
    ----------
    ellipses : FloatArray
        Read-only copy of the input rows ``[center_x, center_y, a, b, angle]``, shape ``(n, 5)``.
    regions : tuple[AnalyticalRegion, ...]
        Ellipse regions of the products, kept as the given objects (opaque metadata).
    heuristic_grouping : CliqueGroupingResult | None
        Complete clique cover with its witnesses, envelope bounds, and counters
        (``diagnostics``); ``None`` when the heuristic was disabled, and also when the clique
        search stopped at a product without a witness (``heuristic_unresolved`` not empty),
        because the stopped search returns no cover.
    heuristic_optimization : ExhaustiveFamilyResult | None
        Cost solve of the one heuristic assignment; ``None`` when the heuristic was disabled,
        and also when the heuristic has no assignment of every product
        (``heuristic_unresolved`` not empty), because a partial assignment has no cost.
    heuristic_unresolved : tuple[int, ...]
        Zero-based products whose witness search alone missed, after such a product stopped
        the clique search; ``()`` when the heuristic covered every product or was disabled. A
        search miss proves nothing: the product can still have a feasible design.
    commonality : CommonalityValidationResult | None
        Witnessed, certified-infeasible, and unresolved sharing patterns; ``None`` when the
        exhaustive search was disabled.
    exhaustive : ExhaustiveFamilyResult | None
        Cost solve of every assignment whose groups are witnessed patterns; ``None`` when the
        exhaustive search was disabled.
    metaheuristic_runs : tuple[MetaheuristicFamilyResult, ...]
        One record per genetic-algorithm run, in run order; ``()`` when the metaheuristic was
        disabled. Each record keeps the genetic output (``metaheuristic_output``), the
        conclusive answers of the run (``assignment_results`` and ``subset_results``), the
        counters (``diagnostics``), and ``final_status``. ``"certified-infeasible"`` there is a
        proof; ``"search-miss"`` proves nothing.
    heuristic_seconds : float | None
        Wall-clock time (``time.perf_counter``) of the grouping plus its cost solve; ``None``
        when the heuristic was disabled.
    exhaustive_seconds : float | None
        Wall-clock time of the pattern validation, the packing, and all cost solves; ``None``
        when the exhaustive search was disabled.
    metaheuristic_seconds : float | None
        Wall-clock time of all genetic-algorithm runs; ``None`` when the metaheuristic was
        disabled.
    elapsed_seconds : float
        Wall-clock time of the call after the input checks, from just before the run folder
        opens up to the printed ``Elapsed time`` line.

    Notes
    -----
    Every cost solve keeps the solver output (``SubproblemResult.output``) and the
    verification evidence (``SubproblemResult.evidence``) of the start design and the solver
    design. A finite cost belongs to a design that passed the exact verification.
    """

    ellipses: FloatArray
    regions: tuple[AnalyticalRegion, ...] = field(metadata={"immutable": "opaque"})
    heuristic_grouping: CliqueGroupingResult | None = field(
        default=None, metadata={"immutable": "opaque"}
    )
    heuristic_optimization: ExhaustiveFamilyResult | None = field(
        default=None, metadata={"immutable": "opaque"}
    )
    heuristic_unresolved: tuple[int, ...] = ()
    commonality: CommonalityValidationResult | None = field(
        default=None, metadata={"immutable": "opaque"}
    )
    exhaustive: ExhaustiveFamilyResult | None = field(
        default=None, metadata={"immutable": "opaque"}
    )
    metaheuristic_runs: tuple[MetaheuristicFamilyResult, ...] = field(
        default=(), metadata={"immutable": "opaque"}
    )
    heuristic_seconds: float | None = None
    exhaustive_seconds: float | None = None
    metaheuristic_seconds: float | None = None
    elapsed_seconds: float

    @property
    def sampling_boxes(self) -> tuple[Box, ...]:
        """Return the sampling box of each region, in product order.

        No call-time inputs.

        Returns
        -------
        tuple[Box, ...]
            The tight bounding box of each ellipse, clipped to the design space.
        """
        return tuple(region.sampling_box for region in self.regions)

    @property
    def failed_runs(self) -> tuple[bool, ...]:
        """Return whether each genetic-algorithm run failed to reach a verified design.

        No call-time inputs.

        Returns
        -------
        tuple[bool, ...]
            One flag per run: true when the cost of the selected assignment is not finite.
            For a family with at least one product, a flag is true exactly when the run's
            ``final_status`` is not ``"feasible"``.
        """
        return tuple(
            not math.isfinite(run.candidate.optimization.cost) for run in self.metaheuristic_runs
        )


def _verified(candidate: FamilyOptimizationCandidate | None) -> bool:
    """Return whether a candidate has a verified design with a finite cost.

    Parameters
    ----------
    candidate : FamilyOptimizationCandidate | None
        Candidate to test, or ``None``.

    Returns
    -------
    bool
        True when the candidate has a design and a finite cost.
    """
    return (
        candidate is not None
        and candidate.optimization.design is not None
        and math.isfinite(candidate.optimization.cost)
    )


def _products(members: Sequence[int]) -> str:
    """Return zero-based product indices as one-based text such as ``"1, 3, 4"``.

    Parameters
    ----------
    members : Sequence[int]
        Zero-based product indices.

    Returns
    -------
    str
        One-based product numbers separated by commas.
    """
    return ", ".join(str(member + 1) for member in members)


def _mask_products(pattern: Sequence[bool] | np.ndarray) -> str:
    """Return the one-based products of a pattern row, for example ``"1, 3, 4"`` for ``1011``.

    Parameters
    ----------
    pattern : Sequence[bool] | numpy.ndarray
        One pattern row; entry ``i`` selects product ``i + 1``.

    Returns
    -------
    str
        One-based numbers of the selected products.
    """
    return _products([index for index, selected in enumerate(pattern) if selected])


def _outcome(result: SubproblemResult) -> str:
    """Return the verified cost of one cost solve and which design the workflow kept.

    Parameters
    ----------
    result : SubproblemResult
        Verified result of one assignment.

    Returns
    -------
    str
        ``cost ... (solver design accepted)``, ``cost ... (start design kept; ...)`` with the
        rejection reason or "solver design not cheaper", or ``no verified design (...)`` with
        the reason of the evidence.
    """
    evidence = result.evidence
    if result.design is None or not math.isfinite(result.cost):
        reason = None if evidence is None else evidence.reason
        return f"no verified design ({reason or 'unavailable'})"
    cost = f"cost {result.cost:.6f}"
    if evidence is None:
        return f"{cost} (verification evidence unavailable)"
    if evidence.source == "candidate":
        return f"{cost} (solver design accepted)"
    proposal = evidence.candidate
    if proposal is None:
        return f"{cost} (start design kept; no solver design)"
    if not proposal.accepted:
        return f"{cost} (start design kept; solver design rejected: {proposal.rejection_reason})"
    return f"{cost} (start design kept; solver design not cheaper)"


def _blocks(design: FloatArray, assignment: AssignmentScheme) -> FloatArray:
    """Return a packed family design as one row per group.

    Parameters
    ----------
    design : FloatArray
        Packed design, one block per group in group-label order.
    assignment : AssignmentScheme
        Assignment whose groups define the blocks.

    Returns
    -------
    FloatArray
        Matrix of shape ``(k, block_width)``.
    """
    return np.reshape(design, (assignment.number_of_groups, -1))


def _candidate_record(candidate: FamilyOptimizationCandidate) -> dict[str, object]:
    """Return the plain ``Results.json`` values of one verified cost solve.

    Parameters
    ----------
    candidate : FamilyOptimizationCandidate
        Assignment and its verified cost solve.

    Returns
    -------
    dict[str, object]
        ``assignment`` (zero-based labels), ``design`` (packed design or ``None``), ``cost``
        (float, possibly ``math.inf``), ``source`` (``"candidate"``, ``"incumbent"``,
        ``"none"``, or ``None`` without evidence), and ``rejection_reason`` (the proposal's
        reason or ``None``).
    """
    optimization = candidate.optimization
    evidence = optimization.evidence
    proposal = None if evidence is None else evidence.candidate
    return {
        "assignment": list(candidate.assignment.groups),
        "design": optimization.design,
        "cost": float(optimization.cost),
        "source": None if evidence is None else evidence.source,
        "rejection_reason": None if proposal is None else proposal.rejection_reason,
    }


def _draw_outlines(axes: Axes, ellipses: FloatArray, *, labeled: bool) -> None:
    """Draw the outline of each ellipse, with a product label when requested.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    ellipses : FloatArray
        Ellipse rows ``[center_x, center_y, a, b, angle]``.
    labeled : bool
        True adds the legend label ``product <i>``, the gid ``product-region-<i>``, and the
        product number at the center (gid ``product-label-<i>``); ``i`` is zero-based in the
        gids and one-based in the texts.

    Returns
    -------
    None
        No return value.
    """
    from matplotlib import patheffects

    from designoptpy.core.plotting.geometry import plot_ellipse_2d
    from designoptpy.core.plotting.style import darker_color, is_light_color, item_color

    for index, row in enumerate(ellipses):
        color = item_color(index)
        # A light color (cyan, yellow) gets a darker outline, as the library views do.
        # Item colors repeat after four products, so products 5 to 8 are also dashed.
        edge = darker_color(color, 0.7) if is_light_color(color) else color
        plot_ellipse_2d(
            axes,
            row[:2],
            row[2:4],
            float(row[4]),
            facecolor="none",
            edgecolor=edge,
            linewidth=1.8,
            linestyle="-" if index < 4 else "--",
            # An artist without a label stays out of the legend.
            label=f"product {index + 1}" if labeled else None,
            gid=f"product-region-{index}" if labeled else None,
        )
        if labeled:
            axes.text(
                float(row[0]),
                float(row[1]),
                f"{index + 1}",
                color=edge,
                ha="center",
                va="center",
                gid=f"product-label-{index}",
                # A white halo keeps the number readable on top of other outlines.
                path_effects=[patheffects.withStroke(linewidth=3, foreground="white")],
            )


def _format_design_axes(axes: Axes) -> None:
    """Apply the shared limits, scale, and labels of a design-space panel.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Panel to format.

    Returns
    -------
    None
        No return value.
    """
    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 1.0)
    # Both coordinates are design values of one unit, so the axes use one screen scale.
    axes.set_aspect("equal")
    axes.grid(True)
    axes.set_xlabel("$x_{1}$")
    axes.set_ylabel("$x_{2}$")


def _draw_region_figure(ellipses: FloatArray, boxes: Sequence[Box]) -> Figure:
    """Draw figure 1: the ellipses with their sampling boxes.

    Parameters
    ----------
    ellipses : FloatArray
        Ellipse rows ``[center_x, center_y, a, b, angle]``.
    boxes : Sequence[Box]
        Sampling box of each ellipse, in product order.

    Returns
    -------
    Figure
        Figure of size 6.4 by 5.6 inches. Gids: ``product-region-<i>``, ``product-label-<i>``,
        and ``sampling-box-<i>`` (zero-based ``i``).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_size

    figure = plt.figure(figsize=figure_size("square"))
    try:
        axes = figure.subplots()
        _draw_outlines(axes, ellipses, labeled=True)
        for index, box in enumerate(boxes):
            axes.add_patch(
                Rectangle(
                    (float(box.lower[0]), float(box.lower[1])),
                    float(box.upper[0] - box.lower[0]),
                    float(box.upper[1] - box.lower[1]),
                    fill=False,
                    edgecolor=NEUTRAL_COLOR,
                    linestyle="--",
                    linewidth=0.8,
                    label="sampling box (tight, clipped)" if index == 0 else None,
                    gid=f"sampling-box-{index}",
                )
            )
        _format_design_axes(axes)
        axes.set_title("Product solution spaces\nand their sampling boxes")
        axes.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    except BaseException:
        plt.close(figure)
        raise
    return figure


def _draw_design_figure(
    ellipses: FloatArray,
    panels: Sequence[tuple[str, str, FamilyOptimizationCandidate | None]],
) -> Figure:
    """Draw figure 2: the selected group designs of each enabled method, one panel each.

    Parameters
    ----------
    ellipses : FloatArray
        Ellipse rows ``[center_x, center_y, a, b, angle]``.
    panels : Sequence[tuple[str, str, FamilyOptimizationCandidate | None]]
        One ``(method key, method name, selected candidate or None)`` per panel, in panel order.

    Returns
    -------
    Figure
        Figure of size ``(4.2 m + 1.6, 4.8)`` inches for ``m`` panels. Gids: ``panel-<method>``
        for each axes and ``design-<method>-<g>`` for the marker of group ``g``.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.style import GOOD_COLOR, NEUTRAL_COLOR

    figure = plt.figure(figsize=(4.2 * len(panels) + 1.6, 4.8))
    try:
        axes_row = figure.subplots(1, len(panels), squeeze=False, sharex=True, sharey=True)[0]
        for axes, (method, name, candidate) in zip(axes_row, panels, strict=True):
            axes.set_gid(f"panel-{method}")
            _draw_outlines(axes, ellipses, labeled=False)
            if candidate is not None and _verified(candidate):
                design = candidate.optimization.design
                assert design is not None
                blocks = _blocks(design, candidate.assignment)
                for group, members in enumerate(candidate.assignment.memberships):
                    # Green marks a verified, accepted design; the marker shape is the
                    # second cue of the group beside the color.
                    axes.plot(
                        [float(blocks[group, 0])],
                        [float(blocks[group, 1])],
                        linestyle="none",
                        marker=_GROUP_MARKERS[group % len(_GROUP_MARKERS)],
                        markersize=9,
                        color=GOOD_COLOR,
                        markerfacecolor=GOOD_COLOR,
                        markeredgecolor=NEUTRAL_COLOR,
                        markeredgewidth=0.8,
                        label=f"product{'' if len(members) == 1 else 's'} {_products(members)}",
                        gid=f"design-{method}-{group}",
                    )
                detail = (
                    f"groups {candidate.assignment.groups}, cost {candidate.optimization.cost:#.4g}"
                )
                axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
            else:
                detail = "no verified design"
            _format_design_axes(axes)
            axes.set_title(f"{name}\n{detail}")
    except BaseException:
        plt.close(figure)
        raise
    return figure


def _draw_cost_figure(
    exhaustive: ExhaustiveFamilyResult,
    heuristic: FamilyOptimizationCandidate | None,
    runs: Sequence[MetaheuristicFamilyResult] | None,
) -> Figure:
    """Draw figure 3: the cost of each enumerated assignment against its number of groups.

    Parameters
    ----------
    exhaustive : ExhaustiveFamilyResult
        Exhaustive result with at least one finite-cost candidate.
    heuristic : FamilyOptimizationCandidate | None
        Heuristic candidate, drawn as a star when its cost is finite; ``None`` draws no star.
    runs : Sequence[MetaheuristicFamilyResult] | None
        Genetic-algorithm runs, whose finite costs are drawn as crosses; ``None`` draws none.

    Returns
    -------
    Figure
        Figure of size 6.4 by 4.4 inches. Gids: ``assignment-costs``, ``minimum-cost-line``,
        ``heuristic-cost``, and ``metaheuristic-costs``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_size, item_color

    costed = [candidate for candidate in exhaustive.candidates if _verified(candidate)]
    counts = [candidate.assignment.number_of_groups for candidate in costed]
    costs = [candidate.optimization.cost for candidate in costed]
    # The lowest verified cost of each number of component variants.
    minima: dict[int, float] = {}
    for count, cost in zip(counts, costs, strict=True):
        minima[count] = min(cost, minima.get(count, math.inf))
    figure = plt.figure(figsize=figure_size("landscape"))
    try:
        axes = figure.subplots()
        axes.plot(
            counts,
            costs,
            linestyle="none",
            marker="o",
            color=item_color(0),
            label="enumerated assignments",
            gid="assignment-costs",
        )
        ordered = sorted(minima)
        axes.plot(
            ordered,
            [minima[count] for count in ordered],
            linestyle="-",
            color=item_color(0),
            label="minimum per count",
            gid="minimum-cost-line",
        )
        if heuristic is not None and _verified(heuristic):
            axes.plot(
                [heuristic.assignment.number_of_groups],
                [heuristic.optimization.cost],
                linestyle="none",
                marker="*",
                markersize=14,
                color=NEUTRAL_COLOR,
                label="heuristic",
                gid="heuristic-cost",
            )
        if runs is not None:
            finite = [run.candidate for run in runs if _verified(run.candidate)]
            if finite:
                axes.plot(
                    [candidate.assignment.number_of_groups for candidate in finite],
                    [candidate.optimization.cost for candidate in finite],
                    linestyle="none",
                    marker="x",
                    markersize=8,
                    markeredgewidth=1.5,
                    color=item_color(3),
                    label="genetic algorithm runs",
                    gid="metaheuristic-costs",
                )
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes.grid(True)
        axes.set_xlabel("number of component variants")
        axes.set_ylabel("verified family cost")
        axes.set_title("Cost of each enumerated assignment")
        axes.legend()
    except BaseException:
        plt.close(figure)
        raise
    return figure


def _checked_flag(value: object, name: str) -> bool:
    """Return a Boolean input unchanged after the kind check.

    Parameters
    ----------
    value : object
        Candidate flag.
    name : str
        Input name for the error message.

    Returns
    -------
    bool
        The flag.

    Raises
    ------
    TypeError
        If the value is not a Boolean.
    """
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a Boolean")
    return bool(value)


def _seed(rng: np.random.Generator | int | None) -> int | None:
    """Return the integer seed of ``rng`` for ``Results.json``, or ``None``.

    Parameters
    ----------
    rng : numpy.random.Generator | int | None
        The ``rng`` argument of :func:`run`.

    Returns
    -------
    int | None
        ``rng`` as an integer when it is a Python or NumPy integer that is not a Boolean;
        otherwise ``None``, because a generator or fresh entropy has no seed to record.
    """
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, (bool, np.bool_)):
        return int(rng)
    return None


def run(
    *,
    ellipses: ArrayLike = DEFAULT_ELLIPSES,
    run_heuristic: bool = True,
    run_exhaustive: bool = True,
    run_metaheuristic: bool = True,
    number_runs: int = 5,
    population_size: int = 3,
    generations: int = 10,
    solver_iterations: int = 100,
    constraint_backoff: float = 1e-4,
    maximum_assignments: int = 5000,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> EllipseFamilyResult:
    """Compare the heuristic, exhaustive, and genetic family searches on ellipse products.

    The call checks every input, builds one ellipse region per row, and runs the enabled methods
    in the order heuristic, exhaustive, metaheuristic. Every cost solve uses
    :func:`backoff_slsqp_optimizer` with :func:`family_cost`; the witness searches keep the
    library defaults. The call prints the problem, each method, and a summary, draws the three
    figures, writes ``Results.json`` with a run folder, and returns every result record. The
    defaults are the full comparison: all three methods and five genetic-algorithm runs.

    Parameters
    ----------
    ellipses : array_like, default=DEFAULT_ELLIPSES
        Matrix of shape ``(n, 5)``, ``n >= 1``, one row ``[center_x, center_y, a, b, angle]`` per
        product: finite real values, positive semi-axes, the angle in radians
        (counterclockwise). Each ellipse must overlap the design space ``[0, 1]^2``.
    run_heuristic : bool, default=True
        Run the clique heuristic and the cost solve of its assignment.
    run_exhaustive : bool, default=True
        Run the pattern validation and the cost solve of every witnessed assignment.
    run_metaheuristic : bool, default=True
        Run the genetic-algorithm search ``number_runs`` times.
    number_runs : int, default=5
        Positive number of independent genetic-algorithm runs.
    population_size : int, default=3
        Number of assignments in each genetic generation, an integer of at least 2.
    generations : int, default=10
        Positive number of genetic generations of each run.
    solver_iterations : int, default=100
        Positive SLSQP iteration limit of every cost solve.
    constraint_backoff : float, default=1e-4
        Finite, nonnegative margin that :func:`backoff_slsqp_optimizer` adds to every solver
        inequality. ``0.0`` gives plain SLSQP.
    maximum_assignments : int, default=5000
        Positive limit of the exhaustive enumeration: both the number of assignments ``B(n)``
        and the number of sharing patterns ``2^n - 1`` must not exceed it. Checked only when
        ``run_exhaustive`` is true.
    rng : numpy.random.Generator | int | None, default=4
        Seed or generator of the genetic algorithm, converted once with
        ``numpy.random.default_rng``. The default seed makes the default run reproducible.
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new ``<results_folder>/product_family_ellipses/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives ``Console
        Output.txt``, the three figures as Portable Network Graphics (PNG) files at 200 dots per
        inch, and ``Results.json``. ``None`` writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the windows close, and then closes the figures.
    keep_figures : bool, default=False
        Leave the figures open in pyplot after the call returns. With ``show_figures``, the
        windows open and the call returns without waiting.

    Returns
    -------
    EllipseFamilyResult
        The regions, the result record of each enabled method, the method times, and the
        elapsed time.

    Raises
    ------
    TypeError
        If a flag is not a Boolean, an integer input is not an integer (also a Boolean or a
        float), ``constraint_backoff`` is not a real number, or ``rng`` has a wrong type.
    ValueError
        If ``ellipses`` is malformed or an ellipse lies outside the design space, an integer
        input is below its minimum, ``constraint_backoff`` is negative or not finite, ``rng`` is
        a negative seed, or the exhaustive enumeration exceeds ``maximum_assignments``. Every
        input error raises before the run folder exists and before any model work.

    Notes
    -----
    Enumeration guard: ``n`` products have ``B(n)`` assignments (the Bell number) and
    ``2^n - 1`` sharing patterns. The guard checks both against ``maximum_assignments`` before
    any work. ``B(8) = 4140`` is the largest Bell number below the default limit; nine products
    (``B(9) = 21147``) need a larger limit.

    Constraint back-off: the exact membership check of the family workflows rejects the solver
    designs that stop on an ellipse boundary with a tiny violation, and then keeps the verified
    start. The back-off moves these designs inside. Tradeoff: an accepted design costs slightly
    more than a boundary design (to first order, the back-off times the constraint multiplier).

    Random streams: run ``i`` uses child stream ``i`` of ``generator.spawn(number_runs)``, so a
    run's stream does not depend on the number of runs. The heuristic, the pattern validation,
    and every cost solve draw no random numbers.

    What each method proves: a witnessed group or pattern proves that its products can share a
    design. A certified-infeasible pattern proves that they cannot. A search miss proves
    nothing; an assignment with an unresolved group is not optimized. Every reported cost
    belongs to a verified design, but each cost solve is local, so no result certifies a global
    optimum. The genetic algorithm can stop before it finds the best assignment.

    Incomplete heuristic: the clique search raises ``ValueError`` when it finds no witnessed
    group for a product and the witness search of the product alone also misses. The call does
    not treat that stop as an error. It searches each product alone again and reports the
    products without a witness (``heuristic_unresolved``). It runs no heuristic cost solve and
    continues with the other methods.
    """
    rows = _checked_ellipses(ellipses)
    regions = ellipse_regions(rows)
    count = len(regions)
    flags = {
        name: _checked_flag(value, name)
        for name, value in (
            ("run_heuristic", run_heuristic),
            ("run_exhaustive", run_exhaustive),
            ("run_metaheuristic", run_metaheuristic),
            ("show_figures", show_figures),
            ("keep_figures", keep_figures),
        )
    }
    runs_count = validate_integer(number_runs, "number_runs", minimum=1)
    population = validate_integer(population_size, "population_size", minimum=2)
    generation_count = validate_integer(generations, "generations", minimum=1)
    iterations = validate_integer(solver_iterations, "solver_iterations", minimum=1)
    limit = validate_integer(maximum_assignments, "maximum_assignments", minimum=1)
    genetic = AssignmentGeneticOptions(population_size=population, generations=generation_count)
    backoff = _checked_backoff(constraint_backoff)
    generator = np.random.default_rng(rng)
    # The enumeration guard: B(n) assignments and 2^n - 1 sharing patterns, before any work.
    bell = 0
    patterns = 0
    if flags["run_exhaustive"]:
        bell = bell_number(count)
        patterns = 2**count - 1
        if bell > limit or patterns > limit:
            raise ValueError(
                f"exhaustive search of {count} products needs {bell} assignments and "
                f"{patterns} sharing patterns, more than maximum_assignments={limit}; "
                "increase maximum_assignments or set run_exhaustive=False"
            )
    solver_options: dict[str, object] = {
        "constraint_backoff": backoff,
        "options": {"maxiter": iterations},
    }
    settings: dict[str, object] = {
        "run_heuristic": flags["run_heuristic"],
        "run_exhaustive": flags["run_exhaustive"],
        "run_metaheuristic": flags["run_metaheuristic"],
        "number_runs": runs_count,
        "population_size": population,
        "generations": generation_count,
        "solver_iterations": iterations,
        "constraint_backoff": backoff,
        "maximum_assignments": limit,
        "seed": _seed(rng),
    }
    boxes = tuple(region.sampling_box for region in regions)
    results: dict[str, object] = {
        "complete": False,
        "ellipses": rows,
        "sampling_boxes": [{"lower": box.lower, "upper": box.upper} for box in boxes],
        "heuristic": None,
        "exhaustive": None,
        "metaheuristic": None,
    }
    grouping: CliqueGroupingResult | None = None
    heuristic: ExhaustiveFamilyResult | None = None
    heuristic_unresolved: tuple[int, ...] = ()
    commonality: CommonalityValidationResult | None = None
    exhaustive: ExhaustiveFamilyResult | None = None
    runs: tuple[MetaheuristicFamilyResult, ...] = ()
    heuristic_seconds: float | None = None
    exhaustive_seconds: float | None = None
    metaheuristic_seconds: float | None = None
    figures: list[Figure] = []

    started = time.perf_counter()
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(_RUN_NAME, results_folder=Path(results_folder))
    ) as archive:
        folder = None if archive is None else archive.path

        def checkpoint() -> None:
            """Write ``Results.json`` with the results so far, when a run folder exists.

            No call-time inputs.

            Returns
            -------
            None
                No return value. The file is replaced atomically.
            """
            if folder is not None:
                write_run_results(
                    folder,
                    run_name=_RUN_NAME,
                    elapsed_seconds=time.perf_counter() - started,
                    settings=settings,
                    results=results,
                )

        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        print(
            f"Product family of {count} products with ellipse solution spaces in the design "
            "space [0, 1]^2 (products numbered from 1).",
            flush=True,
        )
        for index, (row, box) in enumerate(zip(rows, boxes, strict=True)):
            print(
                f"  product {index + 1}: center ({row[0]:.4f}, {row[1]:.4f}), semi-axes "
                f"({row[2]:.4f}, {row[3]:.4f}), angle {math.degrees(row[4]):.1f} deg, "
                f"sampling box [{box.lower[0]:.4f}, {box.lower[1]:.4f}] to "
                f"[{box.upper[0]:.4f}, {box.upper[1]:.4f}]",
                flush=True,
            )
        print(
            f"Family cost: {COMPONENT_OVERHEAD:g} per component variant plus the sum over groups "
            "of (products in the group) * ||design|| / sqrt(2).",
            flush=True,
        )
        print(
            f"Cost solver: SLSQP, at most {iterations} iterations, constraint back-off "
            f"{backoff:g}.",
            flush=True,
        )

        # Step 2: clique cover, then one cost solve of its assignment from its witnesses.
        if flags["run_heuristic"]:
            print("Heuristic: clique cover of the pairwise compatibility graph.", flush=True)
            method_started = time.perf_counter()
            try:
                grouping = clique_compatible_groups(regions)
            except ValueError as error:
                # A product without a witnessed group, whose search alone also misses, stops the
                # clique search with this error, and the search returns no cover. The stop is a
                # search miss, not an input error: the study reports it and runs the other methods.
                if str(error) != _NO_SINGLETON_WITNESS:
                    raise
                # The default witness search is deterministic, so a new search of each product
                # alone finds the products without a witness. An ellipse region never gets a
                # proof of infeasibility alone: its sampling box is never empty, and the
                # linear-program test applies only to planar and box regions.
                heuristic_unresolved = tuple(
                    index
                    for index, region in enumerate(regions)
                    if find_common_design([region]).search_miss
                )
                if not heuristic_unresolved:
                    raise
            if grouping is not None:
                # Without an evaluation budget or a cancellation, a returned cover is complete.
                assert grouping.complete
                diagnostics = grouping.diagnostics
                # A search miss found neither a witness nor a proof; it proves nothing.
                misses = diagnostics.search_misses
                print(
                    f"  method {diagnostics.selected_method}, "
                    f"{diagnostics.common_design_evaluations} common-design searches ({misses} "
                    f"search miss{'' if misses == 1 else 'es'}), groups "
                    f"{grouping.assignment.groups} = {grouping.assignment.number_of_groups} "
                    "component variants",
                    flush=True,
                )
                lower = np.concatenate([bounds[0] for bounds in grouping.bounds])
                upper = np.concatenate([bounds[1] for bounds in grouping.bounds])
                start = np.concatenate(grouping.designs)
                heuristic = optimize_component_product_family_exhaustive(
                    family_cost,
                    regions,
                    assignment_schemes=(grouping.assignment,),
                    assignment_bounds=((lower, upper),),
                    initial_designs=(start,),
                    optimizer=backoff_slsqp_optimizer,
                    optimizer_options=solver_options,
                )
                heuristic_seconds = time.perf_counter() - method_started
                candidate = heuristic.candidates[0]
                line = f"  {_outcome(candidate.optimization)}"
                if _verified(candidate):
                    assert candidate.optimization.design is not None
                    blocks = _blocks(candidate.optimization.design, candidate.assignment)
                    line += ", designs " + " ".join(
                        f"[{block[0]:.4f}, {block[1]:.4f}]" for block in blocks
                    )
                print(f"{line}; {heuristic_seconds:.1f} s", flush=True)
                record = {
                    **_candidate_record(candidate),
                    "covered_products": list(grouping.variant_indices or ()),
                    "unresolved_products": list(grouping.unresolved_variants),
                    "selected_method": diagnostics.selected_method,
                    "common_design_searches": diagnostics.common_design_evaluations,
                    "search_misses": diagnostics.search_misses,
                }
            else:
                # No assignment covers every product, and the cost workflow rejects a partial
                # one. The stopped clique search returns no counters, so they are unavailable.
                heuristic_seconds = time.perf_counter() - method_started
                print(
                    "  unresolved (search miss, proves nothing): products "
                    f"{_products(heuristic_unresolved)}; the heuristic has no "
                    f"assignment of every product; {heuristic_seconds:.1f} s",
                    flush=True,
                )
                record = {
                    "assignment": None,
                    "design": None,
                    "cost": math.inf,
                    "source": None,
                    "rejection_reason": None,
                    "covered_products": [],
                    "unresolved_products": list(heuristic_unresolved),
                    "selected_method": None,
                    "common_design_searches": None,
                    "search_misses": None,
                }
            results["heuristic"] = {**record, "seconds": heuristic_seconds}
            checkpoint()

        # Step 3: validate every sharing pattern, then optimize every witnessed assignment.
        if flags["run_exhaustive"]:
            print(
                f"Exhaustive: {count} products have B({count}) = {bell} assignments and "
                f"{patterns} sharing patterns (limit {limit}).",
                flush=True,
            )
            method_started = time.perf_counter()
            commonality = validate_component_commonality(regions)
            print(
                f"  sharing patterns: {commonality.patterns.shape[0]} witnessed, "
                f"{commonality.failed_patterns.shape[0]} certified infeasible, "
                f"{commonality.unresolved_patterns.shape[0]} unresolved, "
                f"{commonality.number_pruned} pruned, {commonality.number_evaluations} checks",
                flush=True,
            )
            for pattern in commonality.failed_patterns:
                print(f"  certified infeasible: products {_mask_products(pattern)}", flush=True)
            for pattern in commonality.unresolved_patterns:
                print(
                    "  unresolved (search miss, proves nothing): products "
                    f"{_mask_products(pattern)}",
                    flush=True,
                )
            # Value inputs 0 and 1 are the packed bounds, value input 2 the packed witnesses.
            assignments: tuple[AssignmentScheme, ...] = ()
            packed: tuple[tuple[np.ndarray, ...], ...] = ()
            if commonality.patterns.shape[0]:
                vectorization = vectors_for_assignment_schemes(
                    commonality.patterns,
                    commonality.lower_bounds,
                    commonality.upper_bounds,
                    commonality.designs,
                )
                assignments = vectorization.assignments
                packed = vectorization.values_by_assignment
            print(
                f"  {len(assignments)} assignments have only witnessed groups; an assignment "
                "with an unresolved group is not optimized.",
                flush=True,
            )
            exhaustive = optimize_component_product_family_exhaustive(
                family_cost,
                regions,
                assignment_schemes=assignments,
                assignment_bounds=[(values[0], values[1]) for values in packed],
                initial_designs=[values[2] for values in packed],
                optimizer=backoff_slsqp_optimizer,
                optimizer_options=solver_options,
            )
            exhaustive_seconds = time.perf_counter() - method_started
            for candidate in exhaustive.candidates:
                print(
                    f"  groups {candidate.assignment.groups}: "
                    f"{candidate.assignment.number_of_groups} component variants, "
                    f"{_outcome(candidate.optimization)}",
                    flush=True,
                )
            best_index: int | None = None
            try:
                best = exhaustive.best
            except ValueError:
                print(
                    f"  best: no assignment has a verified design; {exhaustive_seconds:.1f} s",
                    flush=True,
                )
            else:
                best_index = next(
                    index
                    for index, candidate in enumerate(exhaustive.candidates)
                    if candidate is best
                )
                print(
                    f"  best: groups {best.assignment.groups} = "
                    f"{best.assignment.number_of_groups} component variants, cost "
                    f"{best.optimization.cost:.6f}; {exhaustive_seconds:.1f} s",
                    flush=True,
                )
            results["exhaustive"] = {
                "bell_number": bell,
                "patterns": {
                    "witnessed": commonality.patterns,
                    "failed": commonality.failed_patterns,
                    "unresolved": commonality.unresolved_patterns,
                    "checks": commonality.number_evaluations,
                    "pruned": commonality.number_pruned,
                },
                "candidates": [_candidate_record(c) for c in exhaustive.candidates],
                "best_index": best_index,
                "seconds": exhaustive_seconds,
            }
            checkpoint()

        # Step 4: independent genetic-algorithm runs, one child stream each.
        if flags["run_metaheuristic"]:
            print(
                f"Genetic algorithm: {runs_count} independent runs, population {population}, "
                f"{generation_count} generations.",
                flush=True,
            )

            def run_started(index: int) -> None:
                """Print that a genetic-algorithm run starts.

                Parameters
                ----------
                index : int
                    Zero-based run index.

                Returns
                -------
                None
                    No return value.
                """
                print(f"  run {index + 1} of {runs_count} started", flush=True)

            method_started = time.perf_counter()
            runs = optimize_component_product_family_metaheuristic_runs(
                family_cost,
                regions,
                rngs=generator.spawn(runs_count),
                metaheuristic_options=genetic,
                optimizer=backoff_slsqp_optimizer,
                optimizer_options=solver_options,
                run_started=run_started,
            )
            metaheuristic_seconds = time.perf_counter() - method_started
            run_records: list[dict[str, object]] = []
            for index, family_run in enumerate(runs):
                candidate = family_run.candidate
                diagnostics = family_run.diagnostics
                seconds = diagnostics.elapsed_seconds
                if _verified(candidate):
                    print(
                        f"  run {index + 1}: groups {candidate.assignment.groups}, cost "
                        f"{candidate.optimization.cost:.6f}, "
                        f"{diagnostics.assignment_evaluations} assignment solves, "
                        f"{diagnostics.common_design_evaluations} common-design searches, "
                        + ("time unavailable" if seconds is None else f"{seconds:.1f} s"),
                        flush=True,
                    )
                else:
                    print(
                        f"  run {index + 1}: failed, no verified design "
                        f"({family_run.final_status})",
                        flush=True,
                    )
                run_records.append(
                    {
                        "assignment": list(candidate.assignment.groups),
                        "design": candidate.optimization.design,
                        "cost": float(candidate.optimization.cost),
                        "failed": not math.isfinite(candidate.optimization.cost),
                        "final_status": family_run.final_status,
                        "assignment_evaluations": diagnostics.assignment_evaluations,
                        "common_design_evaluations": diagnostics.common_design_evaluations,
                        "search_misses": diagnostics.search_misses,
                        "cache_hits": diagnostics.cache_hits,
                        "conclusive_assignments": len(family_run.assignment_results),
                        "conclusive_subsets": len(family_run.subset_results),
                        "seconds": seconds,
                    }
                )
            # The reference cost is the exhaustive best when it exists, else the best run.
            run_costs = [
                run.candidate.optimization.cost for run in runs if _verified(run.candidate)
            ]
            exhaustive_best = (
                None
                if exhaustive is None or not any(_verified(c) for c in exhaustive.candidates)
                else exhaustive.best.optimization.cost
            )
            reference = (
                exhaustive_best
                if exhaustive_best is not None
                else (min(run_costs) if run_costs else None)
            )
            if reference is None:
                print("  no run reached a finite cost", flush=True)
            else:
                tolerance = 1e-8 * max(1.0, abs(reference))
                # A one-sided test: every cost solve is local, so a run can beat the
                # exhaustive best, and it then counts as reaching it.
                reached = sum(1 for cost in run_costs if cost <= reference + tolerance)
                target = "exhaustive best cost" if exhaustive_best is not None else "best run cost"
                print(
                    f"  {reached} of {runs_count} runs reached the {target} {reference:.6f} "
                    f"(tolerance {tolerance:.3g}).",
                    flush=True,
                )
            results["metaheuristic"] = {
                "population_size": population,
                "generations": generation_count,
                "runs": run_records,
                "seconds": metaheuristic_seconds,
            }
            checkpoint()

        # Step 5: summary of the enabled methods.
        heuristic_candidate = None if heuristic is None else heuristic.candidates[0]
        exhaustive_candidate = (
            exhaustive.best
            if exhaustive is not None and any(_verified(c) for c in exhaustive.candidates)
            else None
        )
        best_run: int | None = None
        for index, family_run in enumerate(runs):
            if _verified(family_run.candidate) and (
                best_run is None
                or family_run.candidate.optimization.cost
                < runs[best_run].candidate.optimization.cost
            ):
                best_run = index
        print("Summary:", flush=True)
        if not any(
            flags[name] for name in ("run_heuristic", "run_exhaustive", "run_metaheuristic")
        ):
            print("  no method ran", flush=True)
        for name, enabled, summarized in (
            ("heuristic", flags["run_heuristic"], heuristic_candidate),
            ("exhaustive best", flags["run_exhaustive"], exhaustive_candidate),
        ):
            if not enabled:
                continue
            if summarized is not None and _verified(summarized):
                print(
                    f"  {name}: {summarized.assignment.number_of_groups} component variants, "
                    f"cost {summarized.optimization.cost:.6f}",
                    flush=True,
                )
            else:
                print(f"  {name}: no verified design", flush=True)
        if flags["run_metaheuristic"]:
            if best_run is None:
                print("  genetic algorithm: no run has a verified design", flush=True)
            else:
                selected = runs[best_run].candidate
                print(
                    f"  genetic algorithm best run: run {best_run + 1}, "
                    f"{selected.assignment.number_of_groups} component variants, cost "
                    f"{selected.optimization.cost:.6f}",
                    flush=True,
                )
        print(
            "Limits: the cost solver is local and certifies no global optimum; a search miss "
            "proves nothing; the genetic algorithm can stop before the best assignment.",
            flush=True,
        )

        # Step 6: the figures are drawn only when they are saved, shown, or kept.
        if folder is not None or flags["show_figures"] or flags["keep_figures"]:
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_style

            # plt.ioff() keeps the figures hidden until the show step, also in interactive
            # sessions. figure_style() gives them the font, sizes, and layout of the library.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    named: list[tuple[str, Figure]] = [
                        ("ellipse_regions.png", _draw_region_figure(rows, boxes))
                    ]
                    figures.append(named[-1][1])
                    panels: list[tuple[str, str, FamilyOptimizationCandidate | None]] = []
                    if flags["run_heuristic"]:
                        panels.append(("heuristic", "heuristic", heuristic_candidate))
                    if flags["run_exhaustive"]:
                        panels.append(("exhaustive", "exhaustive best", exhaustive_candidate))
                    if flags["run_metaheuristic"]:
                        panels.append(
                            (
                                "metaheuristic",
                                f"genetic algorithm, best of {runs_count} runs",
                                None if best_run is None else runs[best_run].candidate,
                            )
                        )
                    if panels:
                        named.append(("family_designs.png", _draw_design_figure(rows, panels)))
                        figures.append(named[-1][1])
                    if exhaustive_candidate is not None and exhaustive is not None:
                        named.append(
                            (
                                "exhaustive_costs.png",
                                _draw_cost_figure(
                                    exhaustive,
                                    heuristic_candidate,
                                    runs if flags["run_metaheuristic"] else None,
                                ),
                            )
                        )
                        figures.append(named[-1][1])
                    if folder is not None:
                        for file_name, figure in named:
                            save_figure(figure, folder / file_name)
                except BaseException:
                    # Figures that fail to draw or save do not stay open.
                    for figure in figures:
                        plt.close(figure)
                    raise

        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        # Step 7: the last file of the run. A failure above leaves the last checkpoint.
        if folder is not None:
            results["complete"] = True
            write_run_results(
                folder,
                run_name=_RUN_NAME,
                elapsed_seconds=elapsed,
                settings=settings,
                results=results,
            )
    if figures:
        import matplotlib.pyplot as plt

        if flags["show_figures"]:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not flags["keep_figures"])
        if not flags["keep_figures"]:
            for figure in figures:
                plt.close(figure)
    return EllipseFamilyResult(
        ellipses=rows,
        regions=regions,
        heuristic_grouping=grouping,
        heuristic_optimization=heuristic,
        heuristic_unresolved=heuristic_unresolved,
        commonality=commonality,
        exhaustive=exhaustive,
        metaheuristic_runs=runs,
        heuristic_seconds=heuristic_seconds,
        exhaustive_seconds=exhaustive_seconds,
        metaheuristic_seconds=metaheuristic_seconds,
        elapsed_seconds=elapsed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare the heuristic, exhaustive, and genetic product-family searches on four "
            "products with ellipse solution spaces, record the run below RESULTS in the current "
            "folder, and show its figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library adds no log handlers. Display its INFO records, if any, while the run works.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
