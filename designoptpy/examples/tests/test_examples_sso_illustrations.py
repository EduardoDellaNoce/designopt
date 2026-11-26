# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the geometry that the SSO illustration studies of ``research_studies`` compute.

The studies draw figures of library mechanics: the visit order of a solution-compensation
evaluator, convex-hull growth and trimming order, the split of a box by a plane, and the
trimming slack. The tests check the numbers behind the figures against hand calculations and
the library rules. Each call passes ``results_folder=None`` and ``show_figures=False``, or
draws on its own figure, so no test writes a file or shows a window.

pytest.mark.parametrize runs a test once for each specified input case.
"""

from __future__ import annotations

import numpy as np

from designoptpy.core.geometry import Box
from designoptpy.sso import ConvexHullRegion
from examples.research_studies.candidate_space_geometry import (
    ORDER_LISTED,
    ORDER_SHUFFLED,
    hull_expansion_vectors,
    load_candidate_space_designs,
    trim_hull_in_order,
)
from examples.research_studies.compensation_evaluation_order import run as run_evaluation_order


def test_next_design_links_to_the_nearest_eligible_evaluated_design() -> None:
    """The warm-start link joins the next design to the nearest design that the store admits.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The study evaluates the first 11 visited designs. By default, only valid evaluated designs
    are eligible warm starts; with ``include_invalid_in_closest=True`` every evaluated design is
    eligible. The link must end at the eligible design with the smallest Euclidean distance to
    the next design, which is the design at visit position 11 (zero-based).

    Regression: the figure links to a design that the warm-start rule cannot use, or to a
    design that is not the nearest one.
    """
    for include_invalid in (False, True):
        result = run_evaluation_order(
            include_invalid_in_closest=include_invalid, results_folder=None, show_figures=False
        )
        assert sorted(result.order.tolist()) == list(range(20))
        expected_evaluated = np.zeros(20, dtype=bool)
        expected_evaluated[result.order[:11]] = True
        np.testing.assert_array_equal(result.is_evaluated, expected_evaluated)
        assert result.next_index == result.order[11]
        eligible = result.is_evaluated if include_invalid else result.is_valid
        assert result.nearest_index is not None
        assert eligible[result.nearest_index]
        distances = np.linalg.norm(result.samples - result.samples[result.next_index], axis=1)
        assert result.nearest_distance is not None
        np.testing.assert_allclose(result.nearest_distance, distances[eligible].min(), rtol=1e-15)
        np.testing.assert_allclose(
            result.nearest_distance, distances[result.nearest_index], rtol=1e-15
        )


def test_no_warm_start_when_no_evaluated_design_is_valid() -> None:
    """Without a valid evaluated design, the next design has no warm start.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Three evaluated designs, all bad or physically infeasible, leave the default store empty.
    The study then reports no warm start instead of an invalid one.

    Regression: an invalid design is reported as a warm start, or the run fails when no start
    exists.
    """
    result = run_evaluation_order(
        evaluated_validity=(False, False, False), results_folder=None, show_figures=False
    )
    assert result.nearest_index is None
    assert result.nearest_distance is None


def test_hull_expansion_vectors_end_at_the_expanded_hull_vertices() -> None:
    """The drawn expansion vectors move each vertex to a vertex of the expanded hull.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The unit square in the domain ``[-1, 2]^2`` has the unit-domain vertices ``1/3`` and
    ``2/3`` and the vertex centroid ``(0.5, 0.5)``. Each vertex moves along the diagonal away
    from the centroid by 0.1 unit-domain widths, 0.3 design units, so each displacement is
    ``0.3 / sqrt(2) * (+-1, +-1)``. No domain face limits the step.

    Regression: the drawn vectors disagree with the expansion that the library applies.
    """
    region = ConvexHullRegion.fit(
        Box(np.full(2, -1.0), np.full(2, 2.0)),
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        np.ones(4, dtype=bool),
    )
    centroid, displacement = hull_expansion_vectors(region, 0.1)
    np.testing.assert_allclose(centroid, [0.5, 0.5], atol=1e-12)
    assert region.vertices is not None
    step = 0.3 / np.sqrt(2.0)
    np.testing.assert_allclose(displacement, step * np.sign(region.vertices - centroid), atol=1e-12)
    expanded = region.expanded(0.1).vertices
    assert expanded is not None
    moved = region.vertices + displacement
    np.testing.assert_allclose(
        moved[np.lexsort(moved.T[::-1])], expanded[np.lexsort(expanded.T[::-1])], atol=1e-12
    )
    np.testing.assert_allclose(np.abs(moved - 0.5), 0.5 + step, atol=1e-12)


def test_both_trimming_orders_exclude_every_rejected_design() -> None:
    """Trimming in the listed and the shuffled order removes all 13 rejected designs.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each order trims a fresh hull of the unit square with the same 13 rejected rows of the
    fixed designs. The orders can keep different good designs, but neither region may keep a
    rejected design.

    Regression: the comparison figure shows a region that does not trim the rejected designs,
    so it compares nothing.
    """
    designs = load_candidate_space_designs()
    is_good = np.ones(designs.shape[0], dtype=bool)
    is_good[list(ORDER_LISTED)] = False
    for order in (ORDER_LISTED, ORDER_SHUFFLED):
        region = trim_hull_in_order(designs, is_good, order, Box(np.zeros(2), np.ones(2)))
        assert not np.any(region.classify(designs[~is_good]).is_inside)
