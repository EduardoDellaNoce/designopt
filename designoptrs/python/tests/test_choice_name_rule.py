"""Protect the choice-name rule of the binding: ASCII letter case and `_` against `-` do not count."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import pairwise_distances, score_deficits


class ChoiceNameRuleBehavior(unittest.TestCase):
    """Choice arguments match their canonical names under one rule, as in DesignOptPy."""

    def test_case_and_separator_variants_select_the_canonical_choice(self) -> None:
        """`SqEuclidean` and `Worst_Case` select `sqeuclidean` and `worst-case`; a near miss fails.

        The squared Euclidean distance of `(0, 0)` and `(3, 4)` is 25 for both spellings. The deficit
        row `[0.5, 2.0]` is bad, and its worst-case score is the largest deficit, 2. A name with a space
        keeps the space under the rule, so it names no metric.

        Regression: the binding compared choice names exactly and rejected spellings that DesignOptPy
        accepted.
        """
        first = np.array([[0.0, 0.0]])
        second = np.array([[3.0, 4.0]])
        canonical = pairwise_distances(first, second, metric="sqeuclidean")
        variant = pairwise_distances(first, second, metric="SqEuclidean")  # type: ignore[arg-type]
        np.testing.assert_array_equal(variant, canonical)
        np.testing.assert_array_equal(canonical, np.array([[25.0]]))
        labels, scores = score_deficits(
            np.array([[0.5, 2.0]]), bad_policy="Worst_Case"  # type: ignore[arg-type]
        )
        self.assertEqual(labels.tolist(), [False])
        self.assertEqual(scores.tolist(), [2.0])
        with self.assertRaises(ValueError):
            pairwise_distances(first, second, metric="sq euclidean")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
