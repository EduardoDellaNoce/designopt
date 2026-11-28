# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Optimize shared component designs for products whose solution spaces are boxes.

Problem: up to six products each have a box-shaped solution space in three design variables
(:data:`BOX_LOWER` and :data:`BOX_UPPER`). Two components divide the variables: component 1 uses
``(x_1, x_2)`` and component 2 uses ``x_3`` (:data:`BOX_COMPONENTS`). Products that share one
design of a component need a value inside all of their boxes in the component coordinates. The
lesson finds the shareable product groups of each component, optimizes every allowed
assignment with a sharing cost, and compares the verified costs with an exact reference.

Assumptions: the boxes are exact, so an intersection decides sharing without a search. The cost
of a component design (:func:`box_family_cost`) adds a penalty per distinct component variant to
the product-weighted size of the designs. It is illustrative, not a calibrated cost.

Steps:

1. Box commonality of each component: the patterns whose boxes intersect in every component
   coordinate, with the intersection bounds.
2. The assignments of each component whose groups all equal such patterns, with packed bounds.
3. Greedy box grouping of each component: a quick alternative without optimization. It gives
   the minimum group count only for a one-variable component.
4. Exhaustive optimization of the assignments of both components, components in order, with one
   shared budget of processed assignments.
5. Analytic reference: every box lies in the nonnegative orthant, so each group term
   ``n_g ||x_g||`` is smallest at the lower corner of the group's intersection box. The cost at
   the packed lower bounds (:func:`analytic_minimum_cost`) is therefore the exact minimum of an
   assignment. A verified cost below it is impossible, and the lesson raises if it sees one.

A call of :func:`run`, and also direct execution, prints the boxes, the patterns and
assignments of each component, every verified cost beside its analytic minimum, the traversal
status of each component, and the greedy grouping. It records the console output in a new
``RESULTS/product_family_box_optimization/<timestamp>`` folder below the current folder and
saves the figure ``box_family_designs.png`` there. At the end it shows the figure and waits until
the window closes. ``results_folder=None``, or the script option ``--no-save``, writes no file;
``show_figures=False``, or ``--no-show``, opens no window.

Printed product and component numbers are one-based ("product 1", "component 1"). Arrays,
pattern masks, coordinate indices, and assignment group labels are zero-based, as the library
returns them; mask ``101`` selects products 1 and 3.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.sso.family import (
    AssignmentScheme,
    BoxCommonality,
    BoxExhaustiveResult,
    BoxGrouping,
    box_commonality,
    group_boxes,
    optimize_box_product_family_exhaustive,
    vectors_for_assignment_schemes,
)

if TYPE_CHECKING:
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


#: Lower box corners, shape ``(6, 3)``, one row per product.
BOX_LOWER: Final[FloatArray] = _read_only(
    [
        [0.2, 0.2, 0.2],
        [0.2, 0.5, 0.4],
        [0.2, 0.8, 0.1],
        [0.2, 0.2, 0.3],
        [0.7, 0.2, 0.5],
        [0.25, 0.55, 0.1],
    ]
)
#: Upper box corners, shape ``(6, 3)``, one row per product.
BOX_UPPER: Final[FloatArray] = _read_only(
    [
        [0.8, 0.3, 0.7],
        [0.8, 0.6, 0.5],
        [0.8, 0.9, 0.2],
        [0.3, 0.8, 0.9],
        [0.8, 0.7, 0.7],
        [0.75, 0.85, 0.2],
    ]
)
#: Zero-based design coordinates of each component: component 1 uses ``x_1`` and ``x_2``,
#: component 2 uses ``x_3``.
BOX_COMPONENTS: Final[tuple[tuple[int, ...], ...]] = ((0, 1), (2,))

_VARIANTS_MESSAGE: Final = "number_variants must be an integer from 1 through 6"
_BUDGET_MESSAGE: Final = "evaluation_budget must be a nonnegative integer"
_ITERATIONS_MESSAGE: Final = "solver_iterations must be a positive integer"
_MARKERS: Final = ("o", "s", "D", "^")


def box_family_cost(design: FloatArray, assignment: AssignmentScheme) -> float:
    """Return the illustrative component cost ``k / 6 + sum_g n_g ||x_g|| / (0.8 sqrt(2))``.

    The design holds one block of ``w = len(design) / k`` coordinates per group, in group-label
    order. ``k`` is the number of groups and ``n_g`` the number of products in group ``g``.

    Parameters
    ----------
    design : FloatArray
        Finite packed design of shape ``(k * w,)``.
    assignment : AssignmentScheme
        Canonical assignment of the products to ``k`` groups.

    Returns
    -------
    float
        Nonnegative cost. The group-count term penalizes distinct component variants; the
        weighted norm term counts each product that uses a design.
    """
    blocks = np.reshape(design, (assignment.number_of_groups, -1))
    counts = np.bincount(np.asarray(assignment.groups), minlength=blocks.shape[0])
    norms = np.linalg.norm(blocks, axis=1)
    return float(blocks.shape[0] / 6.0 + float(np.sum(counts * norms)) / (0.8 * np.sqrt(2.0)))


def analytic_minimum_cost(lower: FloatArray, assignment: AssignmentScheme) -> float:
    """Return the exact minimum cost of an assignment: the cost at its packed lower bounds.

    Parameters
    ----------
    lower : FloatArray
        Packed lower bounds of the assignment, one block per group in group-label order: the
        lower corner of each group's box intersection. Every entry is nonnegative.
    assignment : AssignmentScheme
        Canonical assignment of the products.

    Returns
    -------
    float
        :func:`box_family_cost` at ``lower``.

    Notes
    -----
    Inside a group box with nonnegative coordinates, every coordinate is at least its lower
    bound, so the norm ``||x_g||`` is smallest at the lower corner. The group-count term does
    not depend on the design. The sum of the group terms is therefore smallest when every block
    is at its lower corner, and no feasible design of the assignment costs less.
    """
    return box_family_cost(lower, assignment)


@dataclass(frozen=True, slots=True, eq=False)
class BoxFamilyResult(ImmutableArrayRecord):
    """Results of the box-family lesson.

    Attributes
    ----------
    boxes : FloatArray
        Product boxes, shape ``(2, 3, n_products)``: lower and upper bounds, design coordinate,
        product.
    commonality : tuple[BoxCommonality, ...]
        Feasible patterns and intersection bounds of each component.
    assignments : tuple[tuple[AssignmentScheme, ...], ...]
        Assignments of each component in ``"by-groups"`` order.
    assignment_bounds : tuple[tuple[tuple[FloatArray, FloatArray], ...], ...]
        Packed lower and upper bounds of each assignment, nested like ``assignments``.
    optimization : BoxExhaustiveResult
        Verified candidates of the processed assignments of each component.
    heuristic : tuple[BoxGrouping, ...]
        Greedy grouping of each component.
    """

    boxes: FloatArray
    commonality: tuple[BoxCommonality, ...]
    assignments: tuple[tuple[AssignmentScheme, ...], ...]
    assignment_bounds: tuple[tuple[tuple[FloatArray, FloatArray], ...], ...]
    optimization: BoxExhaustiveResult
    heuristic: tuple[BoxGrouping, ...]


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
    """Return a vector as text such as ``"(0.2, 0.5)"``.

    Parameters
    ----------
    values : FloatArray
        Finite vector.

    Returns
    -------
    str
        Coordinates in the shortest general format with up to six significant digits.
    """
    return "(" + ", ".join(f"{value:.6g}" for value in values) + ")"


def _draw_figure(result: BoxFamilyResult, path: Path | None) -> Figure:
    """Draw the component-1 product boxes and the verified group designs of component 1.

    Parameters
    ----------
    result : BoxFamilyResult
        Results of the lesson.
    path : Path | None
        PNG file to save at 200 dots per inch, or ``None`` to save nothing.

    Returns
    -------
    Figure
        The pyplot figure. A figure that fails to draw or save is closed before the error
        propagates.

    Notes
    -----
    Artist identifiers (``gid``): ``product-box-<i>`` for each box (zero-based ``i``) and
    ``assignment-designs-<k>`` for the markers of the ``k``-th processed component-1 assignment
    with a finite verified cost. The axes use one screen scale, because both coordinates are
    design values of one unit.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.core.plotting.style import (
        GOOD_COLOR,
        darker_color,
        figure_size,
        figure_style,
        is_light_color,
        item_color,
    )
    from designoptpy.sso.box_plotting import plot_box

    # plt.ioff() keeps the figure hidden until the show step, also in interactive sessions.
    # figure_style() gives the figure the font, sizes, and layout of the library views.
    with plt.ioff(), plt.rc_context(figure_style()):
        figure = plt.figure(figsize=figure_size("square"))
        try:
            axes = figure.subplots()
            for index in range(result.boxes.shape[2]):
                color = item_color(index)
                # A light color (cyan, yellow) gets a darker outline, as the library views do.
                # Item colors repeat after four products, so products 5 and 6 are also dashed.
                plot_box(
                    axes,
                    result.boxes[:, :, index],
                    dimensions=(0, 1),
                    color=color,
                    alpha=0.15,
                    line_width=1.5,
                    edgecolor=darker_color(color, 0.7) if is_light_color(color) else color,
                    linestyle="-" if index < 4 else "--",
                    label=f"product {index + 1}",
                    gid=f"product-box-{index}",
                )
            costed = [
                candidate
                for candidate in result.optimization.components[0].candidates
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
            axes.set_title("Component 1 boxes and verified shared designs")
            figure.legend(loc="outside upper center", ncols=2, frameon=False)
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
    evaluation_budget: int = 4,
    solver_iterations: int = 5,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> BoxFamilyResult:
    """Find the shareable groups of product boxes and optimize the assignments of two components.

    The call builds the boxes of the first ``number_variants`` products, computes the feasible
    patterns and assignments of each component, the greedy grouping, and the exhaustive
    optimization, and checks every verified cost against its analytic minimum. It then draws one
    figure: the component-1 boxes and the verified group designs of each costed component-1
    assignment.

    Parameters
    ----------
    number_variants : int, default=3
        Number of products, an integer from 1 through 6.
    evaluation_budget : int, default=4
        Nonnegative limit of processed assignments across both components; component 1 runs
        first. ``0`` processes no assignment.
    solver_iterations : int, default=5
        Positive iteration limit of SciPy sequential least squares programming (SLSQP) in each
        cost subproblem.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/product_family_box_optimization/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output, and ``box_family_designs.png``, a
        Portable Network Graphics (PNG) file. None writes no file.
    show_figures : bool, default=True
        Show the figure in a window after the run folder closes. Without ``keep_figures``,
        the call waits until the window closes, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns. With ``show_figures``, the
        window opens and the call returns without waiting.

    Returns
    -------
    BoxFamilyResult
        Boxes, patterns, assignments with packed bounds, the optimization, and the greedy
        grouping.

    Raises
    ------
    TypeError
        If an integer input is not an integer (also a Boolean or a float), before the run
        folder exists.
    ValueError
        If ``number_variants`` lies outside ``[1, 6]``, ``evaluation_budget`` is negative, or
        ``solver_iterations`` is below 1, before the run folder exists.
    RuntimeError
        If a finite verified cost lies more than ``1e-9`` below its analytic minimum. A correct
        library never raises it.

    Notes
    -----
    With three products, component 1 has only the three singleton patterns (the ``x_2``
    intervals are disjoint), so its one assignment is ``(0, 1, 2)``. Component 2 has five
    patterns and three assignments. The four assignments use the default budget of 4 exactly,
    and SLSQP reaches each analytic minimum at the lower corners. With six products, component 1
    has 37 assignments; the budget stops it after 4 (``"evaluation-budget"``), and component 2
    gets no assignment of the shared budget: it reports ``"evaluation-budget"`` with 0
    processed assignments.

    The cost is illustrative. Solver termination is no proof of a global optimum; here only the
    analytic reference proves it. The greedy grouping does not optimize the cost. With
    ``results_folder=None`` and both figure options false, no figure is drawn.
    """
    count = validate_integer(number_variants, "number_variants")
    if not 1 <= count <= BOX_LOWER.shape[0]:
        raise ValueError(_VARIANTS_MESSAGE)
    budget = validate_integer(evaluation_budget, "evaluation_budget")
    if budget < 0:
        raise ValueError(_BUDGET_MESSAGE)
    iterations = validate_integer(solver_iterations, "solver_iterations")
    if iterations < 1:
        raise ValueError(_ITERATIONS_MESSAGE)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("product_family_box_optimization", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        boxes = np.stack((BOX_LOWER[:count].T, BOX_UPPER[:count].T))
        for index in range(count):
            print(
                f"product {index + 1}: box {_point(BOX_LOWER[index])} to "
                f"{_point(BOX_UPPER[index])}",
                flush=True,
            )

        # Steps 1 and 2: the feasible patterns of each component and their assignments with
        # packed bounds (value inputs 0 and 1).
        commonality = box_commonality(boxes, BOX_COMPONENTS)
        vectorization = vectors_for_assignment_schemes(
            [component.patterns for component in commonality],
            [component.lower_bounds for component in commonality],
            [component.upper_bounds for component in commonality],
        )
        assignments = tuple(component.assignments for component in vectorization.components)
        assignment_bounds = tuple(
            tuple((values[0], values[1]) for values in component.values_by_assignment)
            for component in vectorization.components
        )
        for number, (feasible, schemes) in enumerate(
            zip(commonality, assignments, strict=True), start=1
        ):
            print(
                f"Component {number} (coordinates {BOX_COMPONENTS[number - 1]}): "
                f"{feasible.patterns.shape[0]} feasible patterns",
                flush=True,
            )
            for pattern, lower, upper in zip(
                feasible.patterns, feasible.lower_bounds, feasible.upper_bounds, strict=True
            ):
                print(f"  {_mask(pattern)}: {_point(lower)} to {_point(upper)}", flush=True)
            labels = ", ".join(str(scheme.groups) for scheme in schemes)
            noun = "assignment" if len(schemes) == 1 else "assignments"
            print(f"  {len(schemes)} {noun}: {labels}", flush=True)

        # Step 3: the greedy grouping, a quick alternative without optimization.
        heuristic = group_boxes(boxes, BOX_COMPONENTS)

        # Step 4: optimize the assignments of both components with one shared budget.
        optimization = optimize_box_product_family_exhaustive(
            box_family_cost,
            boxes,
            component_indices=BOX_COMPONENTS,
            assignment_schemes_by_component=assignments,
            assignment_bounds_by_component=assignment_bounds,
            optimizer_options={"options": {"maxiter": iterations}},
            evaluation_budget=budget,
        )

        # Step 5: compare every verified cost with its analytic minimum.
        for number, (component, schemes, bounds) in enumerate(
            zip(optimization.components, assignments, assignment_bounds, strict=True), start=1
        ):
            lower_by_scheme = {
                scheme.groups: lower for scheme, (lower, _) in zip(schemes, bounds, strict=True)
            }
            print(f"Component {number} verified costs:", flush=True)
            if not component.candidates:
                print("  no assignment processed", flush=True)
            for candidate in component.candidates:
                cost = candidate.optimization.cost
                if candidate.optimization.design is None or not np.isfinite(cost):
                    print(f"  groups {candidate.assignment.groups}: no verified design", flush=True)
                    continue
                minimum = analytic_minimum_cost(
                    lower_by_scheme[candidate.assignment.groups], candidate.assignment
                )
                if cost < minimum - 1e-9:
                    raise RuntimeError("a verified cost must not fall below the analytic minimum")
                print(
                    f"  groups {candidate.assignment.groups}: verified cost {cost:.6f}, "
                    f"analytic minimum {minimum:.6f}, difference {cost - minimum:.2e}",
                    flush=True,
                )
            print(
                f"Component {number}: {component.stop_reason}, {len(component.candidates)} of "
                f"{len(schemes)} assignments processed",
                flush=True,
            )
        for number, (grouping, component) in enumerate(
            zip(heuristic, optimization.components, strict=True), start=1
        ):
            shared = ", ".join(
                f"{_point(grouping.bounds[0, :, group])} to {_point(grouping.bounds[1, :, group])}"
                for group in range(grouping.bounds.shape[2])
            )
            groups = [
                candidate.assignment.number_of_groups
                for candidate in component.candidates
                if np.isfinite(candidate.optimization.cost)
            ]
            smallest = str(min(groups)) if groups else "none processed"
            print(
                f"Greedy grouping of component {number}: {grouping.assignment.groups}, "
                f"{grouping.assignment.number_of_groups} groups (smallest group count of the "
                f"processed assignments: {smallest}); shared boxes {shared}",
                flush=True,
            )
        print(
            "Limits: the cost is illustrative. Solver termination is no proof of a global "
            "optimum; here only the analytic reference proves it. The greedy grouping does not "
            "optimize the cost.",
            flush=True,
        )
        result = BoxFamilyResult(
            boxes=boxes,
            commonality=commonality,
            assignments=assignments,
            assignment_bounds=assignment_bounds,
            optimization=optimization,
            heuristic=heuristic,
        )
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            path = None if archive is None or archive.path is None else archive.path
            figures.append(
                _draw_figure(result, None if path is None else path / "box_family_designs.png")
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
            "Optimize shared component designs of box solution spaces, record the run below "
            "RESULTS in the current folder, and show its figure."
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
