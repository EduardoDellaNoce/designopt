"""Test the pruned restricted assignment-scheme search.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np

from designopt.sso.family import (
    AssignmentScheme,
    bell_number,
    restricted_assignment_schemes,
)


class RestrictedAssignmentSearchTest(unittest.TestCase):
    """Allowed memberships produce manually calculated canonical partitions."""

    def test_overlapping_pairs_require_an_allowed_remaining_singleton(self) -> None:
        """Pairs 01 and 12 each give one partition when their remaining singleton is allowed."""
        patterns = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 0], [0, 0, 1]], dtype=bool)
        for order in ("by_groups", "rgs"):
            with self.subTest(order=order):
                result = restricted_assignment_schemes(patterns, order=order)  # type: ignore[arg-type]
                self.assertEqual(tuple(scheme.groups for scheme in result), ((0, 0, 1), (0, 1, 1)))

    def test_complete_three_variant_patterns_have_five_manual_partitions(self) -> None:
        """Three variants have one whole group, three pair partitions, and all singletons."""
        patterns = np.array(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
            dtype=bool,
        )
        expected = ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2))
        for order in ("by_groups", "rgs"):
            with self.subTest(order=order):
                result = restricted_assignment_schemes(patterns, order=order)  # type: ignore[arg-type]
                self.assertEqual(tuple(scheme.groups for scheme in result), expected)

    def test_independent_pairs_allow_four_manual_partitions(self) -> None:
        """Each disjoint pair can share or split, giving four combinations."""
        patterns = np.array(
            [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=bool,
        )
        result = restricted_assignment_schemes(patterns)
        self.assertEqual(
            tuple(scheme.groups for scheme in result),
            ((0, 0, 1, 1), (0, 0, 1, 2), (0, 1, 2, 2), (0, 1, 2, 3)),
        )

    def test_normalization_and_infeasible_inputs(self) -> None:
        """Empty rows and duplicates are normalized. Uncovered variants cannot form assignments."""

        normalized = np.array([[1, 1, 0], [0, 0, 1]], dtype=np.bool_)
        redundant = np.array(
            [[0, 0, 0], [1, 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]],
            dtype=np.bool_,
        )
        self.assertEqual(
            restricted_assignment_schemes(redundant),
            (AssignmentScheme((0, 0, 1)),),
        )
        self.assertEqual(
            restricted_assignment_schemes(redundant),
            restricted_assignment_schemes(normalized),
        )
        self.assertEqual(restricted_assignment_schemes(normalized), (AssignmentScheme((0, 0, 1)),))
        self.assertEqual(restricted_assignment_schemes(np.zeros((2, 3), dtype=np.bool_)), ())
        self.assertEqual(restricted_assignment_schemes(np.array([[1, 1, 0]], dtype=np.bool_)), ())
        self.assertEqual(
            restricted_assignment_schemes(np.array([[1]], dtype=np.bool_)),
            (AssignmentScheme((0,)),),
        )
        with self.assertRaisesRegex(ValueError, "order"):
            restricted_assignment_schemes(normalized, order="invalid")  # type: ignore[arg-type]

    def test_pruning_solves_a_case_brute_force_cannot_enumerate(self) -> None:
        """Sixteen variants restricted to sliding windows stay tractable."""

        n_variants = 16
        window = 4
        rows = np.zeros((n_variants - window + 1, n_variants), dtype=np.bool_)
        for start in range(rows.shape[0]):
            rows[start, start : start + window] = True
        self.assertGreater(bell_number(n_variants), 10**9)
        schemes = restricted_assignment_schemes(rows)
        self.assertEqual(
            schemes,
            (AssignmentScheme((0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3)),),
        )


if __name__ == "__main__":
    unittest.main()
