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
