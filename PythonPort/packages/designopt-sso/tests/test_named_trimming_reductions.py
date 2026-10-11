"""Test numeric and configured function behavior of shared trimming criteria.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso._component_trimming import (
    _named_removal_cost,
    component_trimming_component_choice,
    component_trimming_cost,
)


@pytest.mark.parametrize(
    ("criterion", "expected", "broadcast_expected"),
    [
        ("Number_Inside_Viable", [-1, -2], [-1, -2]),
        ("NumberViable", [-1, -3], [-1, -2]),
        ("NumberInsideExclude", [-1, -1], [-1, -1]),
        ("NumberExclude", [-2, -1], [-2, -1]),
        ("NumberInsideNotExclude", [-1, -3], [-1, -2]),
    ],
)
def test_named_counts_use_each_candidates_component_membership(
    criterion: str, expected: list[int], broadcast_expected: list[int]
) -> None:
    """A component-local mask broadcasts; component-choice masks retain distinct columns.

    Viable rows are 0, 1, and 4; excluded rows are 2, 3, and 5. Proposal zero
    removes rows 0, 2, and 3. Proposal one removes rows 2 and 5. Costs negate
    retained viable counts or removed excluded counts, so larger counts rank first.
    For NumberInsideViable, the respective retained viable rows are {1} and {0, 1},
    giving -1 and -2. NumberViable omits membership; Inside criteria use its mask.
    NumberInsideNotExclude counts retained nonexcluded rows by the same rule.
    """
    points = np.arange(6.0)[:, None]
    viable = np.array([True, True, False, False, True, False])
    exclude = ~viable
    inside_all = np.array([True, True, True, False, False, False])
    inside = np.array([[1, 1], [1, 1], [1, 1], [1, 0], [0, 1], [0, 0]], dtype=bool)
    removal = np.array([[1, 0], [0, 0], [1, 1], [1, 0], [0, 0], [0, 1]], dtype=bool)
    np.testing.assert_allclose(
        _named_removal_cost(criterion, points, viable, exclude, inside, inside_all, removal),
        expected,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _named_removal_cost(criterion, points, viable, exclude, inside[:, :1], inside_all, removal),
        broadcast_expected,
        atol=1e-12,
    )


def test_retained_volume_matches_manual_interval_lengths() -> None:
    """Keeping [0,1] or [0,1,2] has one-dimensional measure one or two."""
    points = np.arange(4.0)[:, None]
    inside = np.ones(4, dtype=bool)
    removal = np.array([[0, 0], [0, 0], [1, 0], [1, 1]], dtype=bool)
    costs = _named_removal_cost(
        "VolumeInsideViable", points, inside, ~inside, inside[:, None], inside, removal
    )
    np.testing.assert_allclose(costs, [-1.0, -2.0], atol=1e-12)


@pytest.mark.parametrize("component_choice", [False, True])
def test_custom_criterion_keeps_its_distinct_adapter_signature(component_choice: bool) -> None:
    """Custom costs see the active proposal subset through each public adapter."""
    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    viable = np.array([True, False, False])
    removal = np.eye(3, dtype=bool)

    def local_cost(
        samples: np.ndarray,
        keep: np.ndarray,
        exclude: np.ndarray,
        membership: np.ndarray,
        joint: np.ndarray,
        proposals: np.ndarray,
    ) -> np.ndarray:
        """Prefer the eligible proposal removing the largest first-coordinate value."""
        assert membership.ndim == 1 and joint.ndim == 1
        np.testing.assert_array_equal(keep, [True, False, False])
        np.testing.assert_array_equal(exclude, [False, True, True])
        np.testing.assert_array_equal(membership, [True, True, False])
        np.testing.assert_array_equal(joint, [True, False, False])
        np.testing.assert_array_equal(proposals, [[False, False], [True, False], [False, True]])
        return -np.sum(samples[:, :1] * proposals, axis=0)

    def component_cost(
        samples: np.ndarray,
        indices: tuple[object, ...],
        keep: np.ndarray,
        exclude: np.ndarray,
        membership: np.ndarray,
        proposals: np.ndarray,
    ) -> np.ndarray:
        """Use per-component membership and the selected variable mappings."""
        assert membership.shape == proposals.shape
        assert len(indices) == proposals.shape[1]
        assert tuple(tuple(selector) for selector in indices) == ((1,), (0, 1))
        np.testing.assert_array_equal(keep, [True, False, False])
        np.testing.assert_array_equal(exclude, [False, True, True])
        np.testing.assert_array_equal(membership, [[True, True], [True, False], [False, True]])
        np.testing.assert_array_equal(proposals, [[False, False], [True, False], [False, True]])
        return -np.sum(samples[:, :1] * proposals, axis=0)

    if component_choice:
        selected = component_trimming_component_choice(
            points,
            ([0], [1], [0, 1]),
            viable,
            ~viable,
            np.array([[True, True, True], [True, True, False], [False, False, True]]),
            removal,
            [True, False, False],
            selection_criteria=(component_cost,),
        )
    else:
        selected = component_trimming_cost(
            points,
            viable,
            ~viable,
            [True, True, False],
            [True, False, False],
            removal,
            [True, False, False],
            selection_criteria=(local_cost,),
        )
    assert selected == 2


@pytest.mark.parametrize("component_choice", [False, True])
def test_named_selection_keeps_first_eligible_tie(component_choice: bool) -> None:
    """Equal reductions preserve the first eligible index, including all-ineligible fallback."""
    points = np.array([[0.0], [1.0]])
    mask = np.ones(2, dtype=bool)
    removal = np.zeros((2, 3), dtype=bool)
    for ineligible, expected in (([True, False, False], 1), ([True, True, True], 0)):
        if component_choice:
            selected = component_trimming_component_choice(
                points,
                ([0], [0], [0]),
                mask,
                ~mask,
                np.ones((2, 3), dtype=bool),
                removal,
                ineligible,
                selection_criteria=("NumberViable",),
            )
        else:
            selected = component_trimming_cost(
                points,
                mask,
                ~mask,
                mask,
                mask,
                removal,
                ineligible,
                selection_criteria=("NumberViable",),
            )
        assert selected == expected
