# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Decide which products can share one component design, and what the sharing costs.

Problem: up to five products use one component with two design variables ``x_1`` and ``x_2``.
Each product accepts the component designs inside its circular component solution space in the
design domain ``[0, 1]^2``. Products that share one component design need a design inside all
of their circles. The lesson finds the shareable product groups, builds the family assignments
from them, and selects the cheapest verified assignment.

Assumptions: product ``i`` accepts ``x`` when ``s_i(x) = ||x - c_i||^2 - r_i^2 <= 0``, with
the centers and radii of :data:`CIRCLE_CENTERS` and :data:`CIRCLE_RADII`. Its sampling bounds are
the box ``[c_i - r_i, c_i + r_i]``. The cost of a family design (:func:`sharing_cost`) adds a
penalty per distinct component variant to the product-weighted size of the designs. It shows a
tradeoff; it is not a calibrated manufacturing cost.

Steps:

1. Common bounds: the intersection of the declared bounds and the membership boxes of all
   products. Empty common bounds prove that no design is shared by all products. All-inclusive
   bounds: the smallest box that contains every sampling box. This envelope is only a sampling
   region; it proves nothing about sharing.
2. Commonality validation: search a shared design for each product subset (a commonality
   pattern), level by level from the singletons upward. A subset with empty common bounds is
   certified infeasible, and its supersets are pruned without a search.
3. Assignments: every assignment whose groups are all witnessed patterns, with the pattern
   bounds and witnesses packed as bounds and start of each assignment.
4. Exhaustive optimization of these assignments with the sharing cost. The workflow verifies the
   start and the solver proposal independently and keeps the proposal only when it is accepted
   with a strictly lower cost.
5. The best verified assignment: the lowest finite cost.

A call of :func:`run`, and also direct execution, prints the circles, the bounds, the validation
status with one line per checked pattern, each assignment with its verification evidence, and
the best assignment. It records the console output in a new
``RESULTS/product_family_component_sharing/<timestamp>`` folder below the current folder and
saves the figure ``component_sharing.png`` there. At the end it shows the figure and waits until
the window closes. ``results_folder=None``, or the script option ``--no-save``, writes no file;
``show_figures=False``, or ``--no-show``, opens no window.

Printed product numbers are one-based ("product 1"). Arrays, pattern masks, and assignment
group labels are zero-based, as the library returns them; mask ``101`` selects products 1 and 3.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.sso import AnalyticalRegion
from designoptpy.sso.family import (
    AssignmentScheme,
    CommonalityValidationResult,
    CommonDesignOptions,
    ExhaustiveFamilyResult,
    all_inclusive_bounds,
    common_bounds,
    optimize_component_product_family_exhaustive,
    validate_component_commonality,
    vectors_for_assignment_schemes,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _read_only(values: list[list[float]] | list[float]) -> FloatArray:
    """Return ``values`` as a read-only float array, so a module constant cannot change.

    Parameters
    ----------
    values : list[list[float]] | list[float]
        Nested numbers of one rectangular shape.

    Returns
    -------
    FloatArray
        Read-only float64 copy of ``values``.
    """
    array = np.array(values, dtype=np.float64)
    array.setflags(write=False)
    return array


#: Circle centers ``c_i``, shape ``(5, 2)``, one row per product.
CIRCLE_CENTERS: Final[FloatArray] = _read_only(
    [[0.3, 0.3], [0.7, 0.7], [0.4, 0.6], [0.6, 0.8], [0.5, 0.5]]
)
#: Circle radii ``r_i``, shape ``(5,)``, one entry per product.
CIRCLE_RADII: Final[FloatArray] = _read_only([0.1, 0.2, 0.3, 0.4, 0.1])

_VARIANTS_MESSAGE: Final = "number_variants must be an integer from 1 through 5"
_BUDGET_MESSAGE: Final = "evaluation_budget must be a nonnegative integer"
_ITERATIONS_MESSAGE: Final = "solver_iterations must be a positive integer"
_MARKERS: Final = ("o", "s", "D", "^")


def circle_score(samples: FloatArray, center: FloatArray, radius: float) -> FloatArray:
    """Return the circle score ``||x - c||^2 - r^2`` of each design row.

    Parameters
    ----------
    samples : FloatArray
        Finite design matrix of shape ``(n_samples, 2)``.
    center : FloatArray
        Circle center ``c`` of shape ``(2,)``.
    radius : float
        Positive circle radius ``r``.

    Returns
    -------
    FloatArray
        One score per row. A score at or below zero is inside the closed circle.
    """
    return np.sum((samples - center[None, :]) ** 2, axis=1) - radius**2


def _checked_number_variants(number_variants: int) -> int:
    """Return ``number_variants`` after the kind and domain checks of the lesson.

    Parameters
    ----------
    number_variants : int
        Candidate number of products.

    Returns
    -------
    int
        The value as a built-in integer in ``[1, 5]``.

    Raises
    ------
    TypeError
        If the value is not an integer (also a Boolean or a float).
    ValueError
        If the value lies outside ``[1, 5]``.
    """
    value = validate_integer(number_variants, "number_variants")
    if not 1 <= value <= len(CIRCLE_RADII):
        raise ValueError(_VARIANTS_MESSAGE)
    return value


def circle_regions(number_variants: int) -> tuple[AnalyticalRegion, ...]:
    """Return the circular component solution spaces of the first products.

    Product ``i`` gets declared bounds ``[0, 1]^2``, the score :func:`circle_score` with its
    center and radius, and sampling bounds ``[c_i - r_i, c_i + r_i]``. The sampling box also
    limits membership, so it is the membership box of the region.

    Parameters
    ----------
    number_variants : int
        Number of products, an integer from 1 through 5.

    Returns
    -------
    tuple[AnalyticalRegion, ...]
        One region per product, in product order.

    Raises
    ------
    TypeError
        If ``number_variants`` is not an integer.
    ValueError
        If ``number_variants`` lies outside ``[1, 5]``.

    Notes
    -----
    The center and radius travel in ``score_parameters``, so each region keeps its own values.
    The circle lies inside its sampling box, so the box changes no membership decision. It
    makes the box intersection of common bounds a valid proof: two circles whose boxes do not
    meet cannot share a design.
    """
    count = _checked_number_variants(number_variants)
    domain = Box(np.zeros(2), np.ones(2))
    return tuple(
        AnalyticalRegion(
            domain,
            score_function=circle_score,
            score_parameters=(CIRCLE_CENTERS[index], float(CIRCLE_RADII[index])),
            sampling_bounds=Box(
                CIRCLE_CENTERS[index] - CIRCLE_RADII[index],
                CIRCLE_CENTERS[index] + CIRCLE_RADII[index],
            ),
        )
        for index in range(count)
    )


def sharing_cost(design: FloatArray, assignment: AssignmentScheme) -> float:
    """Return the illustrative family cost ``k / 5 + (1 / sqrt(2)) * sum_g n_g * ||x_g||``.

    The design holds one block of two coordinates per group, in group-label order. ``k`` is the
    number of groups and ``n_g`` the number of products in group ``g``.

    Parameters
    ----------
    design : FloatArray
        Finite packed design of shape ``(2 * k,)``.
    assignment : AssignmentScheme
        Canonical assignment of the products to ``k`` groups.

    Returns
    -------
    float
        Nonnegative cost. The group-count term penalizes distinct component variants; the
        weighted norm term counts each product that uses a design.

    Notes
    -----
    The weights make both terms of the same order on ``[0, 1]^2``: the largest norm there is
    ``sqrt(2)``. A smaller design is cheaper, so a group prefers the point of its shared region
    nearest to the origin.
    """
    blocks = np.reshape(design, (-1, 2))
    counts = np.bincount(np.asarray(assignment.groups), minlength=blocks.shape[0])
    norms = np.linalg.norm(blocks, axis=1)
    return float(blocks.shape[0] / 5.0 + float(np.sum(counts * norms)) / np.sqrt(2.0))


@dataclass(frozen=True, slots=True, eq=False)
class ComponentSharingResult(ImmutableArrayRecord):
    """Results of the component-sharing lesson.

    Attributes
    ----------
    regions : tuple[AnalyticalRegion, ...]
        Circular regions of the products, kept as the given objects (opaque metadata).
    common_bounds : tuple[FloatArray, FloatArray] | None
        Lower and upper common bounds of all products, or ``None`` when they are empty, which
        proves that no design is shared by all products.
    inclusive_bounds : tuple[FloatArray, FloatArray]
        Lower and upper all-inclusive bounds: the envelope of the sampling boxes.
    commonality : CommonalityValidationResult
        Witnessed, certified-infeasible, and unresolved patterns, with the stop status.
    assignments : tuple[AssignmentScheme, ...]
        Assignments whose groups are all witnessed patterns, in ``"by-groups"`` order.
    optimization : ExhaustiveFamilyResult | None
        Verified candidates of the processed assignments; ``None`` when no assignment exists.
    """

    regions: tuple[AnalyticalRegion, ...] = field(metadata={"immutable": "opaque"})
    common_bounds: tuple[FloatArray, FloatArray] | None
    inclusive_bounds: tuple[FloatArray, FloatArray]
    commonality: CommonalityValidationResult
    assignments: tuple[AssignmentScheme, ...]
    optimization: ExhaustiveFamilyResult | None


def _mask(pattern: BoolArray) -> str:
    """Return a pattern row as a text mask such as ``"101"``.

    Parameters
    ----------
    pattern : BoolArray
        One pattern row; entry ``i`` selects product ``i + 1``.

    Returns
    -------
    str
        One digit per product, ``"1"`` for a selected product.
    """
    return "".join("1" if selected else "0" for selected in pattern)


def _point(values: FloatArray) -> str:
    """Return a design vector as a short text such as ``"(0.3196, 0.3587)"``.

    Parameters
    ----------
    values : FloatArray
        Finite vector.

    Returns
    -------
    str
        Coordinates with four decimals, in parentheses.
    """
    return "(" + ", ".join(f"{value:.4f}" for value in values) + ")"


def _check_candidates(
    optimization: ExhaustiveFamilyResult, regions: tuple[AnalyticalRegion, ...]
) -> None:
    """Check that each reported design lies inside its circles and has the recomputed cost.

    Parameters
    ----------
    optimization : ExhaustiveFamilyResult
        Exhaustive optimization result of the lesson.
    regions : tuple[AnalyticalRegion, ...]
        Regions of the products, in product order.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    RuntimeError
        If a design block lies outside a member circle, or a cost differs from
        :func:`sharing_cost` by more than a relative ``1e-12``. A correct library never raises.
    """
    for candidate in optimization.candidates:
        design = candidate.optimization.design
        if design is None or not np.isfinite(candidate.optimization.cost):
            continue
        blocks = np.reshape(design, (-1, 2))
        for variant, group in enumerate(candidate.assignment.groups):
            if not bool(regions[variant].classify(blocks[group][None, :]).is_inside[0]):
                raise RuntimeError("every reported design must lie inside the circles of its group")
        cost = sharing_cost(design, candidate.assignment)
        if not np.isclose(candidate.optimization.cost, cost, rtol=1e-12, atol=0.0):
            raise RuntimeError("every reported cost must equal the recomputed sharing cost")


def _draw_figure(result: ComponentSharingResult, number_variants: int, path: Path | None) -> Figure:
    """Draw the circles, the two bound boxes, and the verified group designs.

    Parameters
    ----------
    result : ComponentSharingResult
        Results of the lesson.
    number_variants : int
        Number of products, for the title.
    path : Path | None
        PNG file to save at 150 dots per inch, or ``None`` to save nothing.

    Returns
    -------
    Figure
        The pyplot figure. A figure that fails to draw or save is closed before the error
        propagates.

    Notes
    -----
    Artist identifiers (``gid``): ``product-region-<i>`` for each circle (zero-based ``i``),
    ``common-bounds`` and ``inclusive-bounds`` for the two boxes, and ``assignment-designs-<k>``
    for the markers of the ``k``-th processed assignment with a finite verified cost. The axes
    use one screen scale, because both coordinates are design values of one unit.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.core.plotting.style import (
        GOOD_COLOR,
        NEUTRAL_COLOR,
        darker_color,
        figure_size,
        figure_style,
        is_light_color,
        item_color,
    )

    # plt.ioff() keeps the figure hidden until the show step, also in interactive sessions.
    # figure_style() gives the figure the font, sizes, and layout of the library views.
    with plt.ioff(), plt.rc_context(figure_style()):
        figure = plt.figure(figsize=figure_size("square"))
        try:
            axes = figure.subplots()
            for index in range(len(result.regions)):
                color = item_color(index)
                # A light color (cyan, yellow) gets a darker outline, as the library views do.
                # Item colors repeat after four products, so product 5 is also dashed.
                axes.add_patch(
                    Circle(
                        tuple(CIRCLE_CENTERS[index]),
                        float(CIRCLE_RADII[index]),
                        fill=False,
                        edgecolor=darker_color(color, 0.7) if is_light_color(color) else color,
                        linestyle="-" if index < 4 else "--",
                        linewidth=1.5,
                        label=f"product {index + 1}",
                        gid=f"product-region-{index}",
                    )
                )
            if result.common_bounds is not None:
                lower, upper = result.common_bounds
                axes.add_patch(
                    Rectangle(
                        (float(lower[0]), float(lower[1])),
                        float(upper[0] - lower[0]),
                        float(upper[1] - lower[1]),
                        fill=False,
                        edgecolor=NEUTRAL_COLOR,
                        linestyle="-",
                        linewidth=0.8,
                        label="common bounds",
                        gid="common-bounds",
                    )
                )
            lower, upper = result.inclusive_bounds
            axes.add_patch(
                Rectangle(
                    (float(lower[0]), float(lower[1])),
                    float(upper[0] - lower[0]),
                    float(upper[1] - lower[1]),
                    fill=False,
                    edgecolor=NEUTRAL_COLOR,
                    linestyle="--",
                    linewidth=1.0,
                    label="all-inclusive bounds",
                    gid="inclusive-bounds",
                )
            )
            candidates = () if result.optimization is None else result.optimization.candidates
            costed = [
                candidate
                for candidate in candidates
                if candidate.optimization.design is not None
                and np.isfinite(candidate.optimization.cost)
            ]
            for number, candidate in enumerate(costed):
                assert candidate.optimization.design is not None
                blocks = np.reshape(candidate.optimization.design, (-1, 2))
                axes.plot(
                    blocks[:, 0],
                    blocks[:, 1],
                    linestyle="none",
                    marker=_MARKERS[number % len(_MARKERS)],
                    color=GOOD_COLOR,
                    markersize=7,
                    label=(
                        f"groups {candidate.assignment.groups}: "
                        f"cost {candidate.optimization.cost:#.4g}"
                    ),
                    gid=f"assignment-designs-{number}",
                )
            axes.set_xlim(0.0, 1.0)
            axes.set_ylim(0.0, 1.0)
            axes.set_aspect("equal")
            axes.set_xlabel("$x_1$")
            axes.set_ylabel("$x_2$")
            axes.set_title(
                f"Shared component designs of {number_variants} circular solution spaces"
            )
            figure.legend(
                loc="outside upper center",
                ncols=3,
                frameon=False,
                title="common bounds: empty" if result.common_bounds is None else None,
            )
            if path is not None:
                save_figure(figure, path)
        except BaseException:
            # A figure that fails to draw or save does not stay open.
            plt.close(figure)
            raise
    return figure


def run(
    *,
    number_variants: int = 3,
    evaluation_budget: int = 8,
    solver_iterations: int = 5,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ComponentSharingResult:
    """Find the shareable product groups of circular solution spaces and the best assignment.

    The call builds the circles of the first ``number_variants`` products, computes the common
    and all-inclusive bounds, validates every commonality pattern, builds the assignments of
    the witnessed patterns, optimizes them with :func:`sharing_cost`, and prints each result.
    It then draws one figure: the circles, the bound boxes, and the verified group designs of
    every costed assignment.

    Parameters
    ----------
    number_variants : int, default=3
        Number of products, an integer from 1 through 5.
    evaluation_budget : int, default=8
        Nonnegative limit of explicit pattern checks of the validation, and separately of
        processed assignments of the optimization. Pruned patterns are free. ``0`` checks no
        pattern, so no assignment exists and the optimization is skipped.
    solver_iterations : int, default=5
        Positive iteration limit of SciPy sequential least squares programming (SLSQP) in the
        common-design score search and in each cost subproblem.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/product_family_component_sharing/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output, and ``component_sharing.png``, a
        Portable Network Graphics (PNG) file. None writes no file.
    show_figures : bool, default=True
        Show the figure in a window after the run folder closes. Without ``keep_figures``,
        the call waits until the window closes, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns. With ``show_figures``, the
        window opens and the call returns without waiting.

    Returns
    -------
    ComponentSharingResult
        Regions, bounds, the commonality validation, the assignments, and the optimization.

    Raises
    ------
    TypeError
        If an integer input is not an integer (also a Boolean or a float), before the run
        folder exists.
    ValueError
        If ``number_variants`` lies outside ``[1, 5]``, ``evaluation_budget`` is negative, or
        ``solver_iterations`` is below 1, before the run folder exists.
    RuntimeError
        If a reported design lies outside a member circle or its cost differs from the
        recomputed cost. A correct library never raises it.

    Notes
    -----
    With the default inputs, products 1 and 2 have empty common bounds, so the pair ``110`` is
    certified infeasible and the triple ``111`` is pruned without a search. Six checks witness
    ``100``, ``010``, ``001``, ``101``, and ``011``, which give three assignments. SLSQP
    proposals of the cost subproblems tend to end on a circle boundary. The exact membership
    check has no allowance, so such a proposal can be rejected (``"membership"``), and the
    verified start is kept (``"incumbent"``). With five products, eight checks stop the
    validation: the pair of products 1 and 4 stays unresolved, because the circles are disjoint
    but their boxes touch along ``x_2 = 0.4``, so no proof exists.

    Local optimization does not find a global minimum, and a search bound alone proves no
    feasibility. With ``results_folder=None`` and both figure options false, no figure is drawn.
    """
    count = _checked_number_variants(number_variants)
    budget = validate_integer(evaluation_budget, "evaluation_budget")
    if budget < 0:
        raise ValueError(_BUDGET_MESSAGE)
    iterations = validate_integer(solver_iterations, "solver_iterations")
    if iterations < 1:
        raise ValueError(_ITERATIONS_MESSAGE)
    solver_options = {"options": {"maxiter": iterations}}
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("product_family_component_sharing", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        regions = circle_regions(count)
        for index in range(count):
            print(
                f"product {index + 1}: circle center {_point(CIRCLE_CENTERS[index])}, "
                f"radius {CIRCLE_RADII[index]:.1f}",
                flush=True,
            )

        # Step 1: what the bound boxes prove.
        shared = common_bounds(regions)
        inclusive = all_inclusive_bounds(regions)
        if shared is None:
            print(
                "Common bounds: empty. No design is shared by all products (certified).",
                flush=True,
            )
        else:
            print(
                f"Common bounds: {_point(shared[0])} to {_point(shared[1])}. "
                "Every design shared by all products lies in this box; the box alone proves "
                "no shared design.",
                flush=True,
            )
        print(
            f"All-inclusive bounds: {_point(inclusive[0])} to {_point(inclusive[1])}. "
            "This envelope is a sampling region for grouping heuristics; it contains points "
            "outside every circle and proves nothing about sharing.",
            flush=True,
        )

        # Step 2: validate the commonality patterns from the singletons upward.
        commonality = validate_component_commonality(
            regions,
            common_design=CommonDesignOptions(score_optimizer_options=solver_options),
            evaluation_budget=budget,
        )
        print(
            f"Commonality validation: {commonality.number_evaluations} of {budget} checks, "
            f"stop reason {commonality.stop_reason}; "
            f"{commonality.patterns.shape[0]} witnessed, "
            f"{commonality.failed_patterns.shape[0]} certified infeasible, "
            f"{commonality.unresolved_patterns.shape[0]} unresolved, "
            f"{commonality.number_pruned} pruned.",
            flush=True,
        )
        if commonality.next_pattern.shape[0]:
            print(f"  next pattern: {_mask(commonality.next_pattern[0])}", flush=True)
        for pattern, design in zip(commonality.patterns, commonality.designs, strict=True):
            print(f"  {_mask(pattern)}: witnessed at {_point(design)}", flush=True)
        for pattern in commonality.failed_patterns:
            print(f"  {_mask(pattern)}: certified infeasible, witness none", flush=True)
        for pattern in commonality.unresolved_patterns:
            print(f"  {_mask(pattern)}: unresolved (search miss), witness none", flush=True)

        # Step 3: the assignments whose groups are all witnessed patterns, with packed bounds
        # (value inputs 0 and 1) and packed starts (value input 2).
        assignments: tuple[AssignmentScheme, ...] = ()
        packed: tuple[tuple[np.ndarray, ...], ...] = ()
        optimization: ExhaustiveFamilyResult | None = None
        if commonality.patterns.shape[0]:
            vectorization = vectors_for_assignment_schemes(
                commonality.patterns,
                commonality.lower_bounds,
                commonality.upper_bounds,
                commonality.designs,
            )
            assignments = vectorization.assignments
            packed = vectorization.values_by_assignment
        if not assignments:
            print("No assignment is available, so the cost optimization is skipped.", flush=True)
        else:
            # Step 4: optimize every assignment; each candidate keeps its verification evidence.
            optimization = optimize_component_product_family_exhaustive(
                sharing_cost,
                regions,
                assignment_schemes=assignments,
                assignment_bounds=[(values[0], values[1]) for values in packed],
                initial_designs=[values[2] for values in packed],
                optimizer_options=solver_options,
                evaluation_budget=budget,
            )
            _check_candidates(optimization, regions)
            for candidate in optimization.candidates:
                evidence = candidate.optimization.evidence
                if candidate.optimization.design is None or evidence is None:
                    reason = "unknown" if evidence is None else evidence.reason
                    print(
                        f"groups {candidate.assignment.groups}: no verified design ({reason})",
                        flush=True,
                    )
                    continue
                line = (
                    f"groups {candidate.assignment.groups}: verified cost "
                    f"{candidate.optimization.cost:.4f} at "
                    f"{_point(candidate.optimization.design)}, source {evidence.source}"
                )
                proposal = evidence.candidate
                if proposal is not None and not proposal.accepted:
                    line += f"; proposal rejected: {proposal.rejection_reason}"
                print(line, flush=True)
            print(
                f"Assignment traversal: {len(optimization.candidates)} of {len(assignments)} "
                f"processed, stop reason {optimization.stop_reason}",
                flush=True,
            )
            costed = [
                candidate
                for candidate in optimization.candidates
                if candidate.optimization.design is not None
                and np.isfinite(candidate.optimization.cost)
            ]
            if costed:
                best = optimization.best
                assert best.optimization.design is not None
                blocks = np.reshape(best.optimization.design, (-1, 2))
                print(f"Best verified assignment: groups {best.assignment.groups}", flush=True)
                for group, members in enumerate(best.assignment.memberships):
                    products = ", ".join(str(member + 1) for member in members)
                    if len(members) == 1:
                        text = f"  product {products} uses {_point(blocks[group])}"
                    else:
                        text = f"  products {products} share {_point(blocks[group])}"
                    print(text, flush=True)
            else:
                print("No processed assignment has a verified design.", flush=True)
        print(
            "Limits: a search bound alone proves no feasibility. Local optimization does not "
            "find a global minimum. Exact membership checks reject boundary proposals.",
            flush=True,
        )
        result = ComponentSharingResult(
            regions=regions,
            common_bounds=shared,
            inclusive_bounds=inclusive,
            commonality=commonality,
            assignments=assignments,
            optimization=optimization,
        )
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            path = None if archive is None or archive.path is None else archive.path
            figures.append(
                _draw_figure(
                    result, count, None if path is None else path / "component_sharing.png"
                )
            )
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Find which products with circular solution spaces can share one component design, "
            "record the run below RESULTS in the current folder, and show its figure."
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
