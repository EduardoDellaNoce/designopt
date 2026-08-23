"""Tests for the pruned restricted assignment-scheme search.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import time
import unittest

import numpy as np

from designopt.sso.family import (
    AssignmentScheme,
    all_assignment_schemes,
    bell_number,
    restricted_assignment_schemes,
)
from designopt.sso.family.common import BoolArray


def brute_force_restricted_schemes(
    allowed_patterns: BoolArray,
    *,
    order: str = "by_groups",
) -> tuple[AssignmentScheme, ...]:
    """Filter every canonical scheme against the allowed memberships.

    Parameters
    ----------
    allowed_patterns : BoolArray
        Boolean sharing rows with one variant per column.
    order : str
        Ordering mode forwarded to :func:`all_assignment_schemes`.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        Reference schemes obtained without any pruning.
    """

    allowed = {tuple(np.flatnonzero(row).tolist()) for row in allowed_patterns if bool(np.any(row))}
    return tuple(
        scheme
        for scheme in all_assignment_schemes(allowed_patterns.shape[1], order=order)  # type: ignore[arg-type]
        if all(membership in allowed for membership in scheme.memberships)
    )


class RestrictedAssignmentSearchTest(unittest.TestCase):
    """The pruned generator reproduces the enumerate-and-filter results."""

    def test_matches_brute_force_route_for_random_pattern_sets(self) -> None:
        """Random allowed sets give identical schemes in both order modes."""

        generator = np.random.default_rng(20260819)
        for n_variants in range(1, 7):
            for n_patterns in (1, 3, 6):
                patterns = generator.integers(
                    0,
                    2,
                    size=(n_patterns, n_variants),
                ).astype(np.bool_)
                for order in ("by_groups", "rgs"):
                    with self.subTest(variants=n_variants, patterns=n_patterns, order=order):
                        self.assertEqual(
                            restricted_assignment_schemes(patterns, order=order),  # type: ignore[arg-type]
                            brute_force_restricted_schemes(patterns, order=order),
                        )

    def test_matches_brute_force_route_for_complete_pattern_sets(self) -> None:
        """A complete allowed set reproduces every canonical scheme."""

        for n_variants in range(1, 7):
            patterns = np.array(
                [
                    [bool(index & (1 << position)) for position in range(n_variants)]
                    for index in range(1, 2**n_variants)
                ],
                dtype=np.bool_,
            )
            with self.subTest(variants=n_variants):
                self.assertEqual(
                    restricted_assignment_schemes(patterns),
                    all_assignment_schemes(n_variants),
                )

    def test_normalization_and_infeasible_inputs(self) -> None:
        """Empty and duplicate rows are ignored, and uncovered variants give no scheme."""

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
        start_time = time.perf_counter()
        schemes = restricted_assignment_schemes(rows)
        elapsed = time.perf_counter() - start_time
        self.assertEqual(
            schemes,
            (AssignmentScheme((0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3)),),
        )
        self.assertLess(elapsed, 20.0)


if __name__ == "__main__":
    unittest.main()
