"""Test score-directed trimming order and kept-sample leanness guarantees.

The default score preference supplies ascending and descending removal orders.
Component leanness keeps every retained sample. If no safe cut exists, it applies no cut.
Opposite score directions explore different greedy removals.
Both directions preserve the kept-sample guarantee.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np

from designopt.sso import (
    Box,
    BoxSsoOptions,
    ComponentLayout,
    ComponentSsoOptions,
    DesignEvaluation,
    LeannessPolicy,
    PlanarRegion,
    TrimmingOrderMode,
    component_trimming_leanness,
    optimize_box,
    trimming_order,
)
from designopt.sso.batch import sso_stochastic_options


class ThresholdEvaluator:
    """Label designs below one half as acceptable and useful."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return the performance deficit of one sample batch."""

        deficit = samples[:, 0][:, None] - 0.5
        return DesignEvaluation(deficit, np.full_like(deficit, -1.0))


class TrimmingOrderDefaultTests(unittest.TestCase):
    """Verify the documented two-direction score preference."""

    def test_score_order_returns_ascending_and_descending_orders(self) -> None:
        """Scores determine ascending and descending orders for only the excluded rows."""

        # Excluded rows 1, 2 and 4 carry scores 0.3, 0.1 and 0.7, so the
        # ascending order is (2, 1, 4). Independently sorted descending order
        # supplies a second candidate removal pass.
        is_exclude = np.array([False, True, True, False, True])
        score = np.array([0.9, 0.3, 0.1, 0.5, 0.7])
        order = trimming_order(is_exclude, score, mode=TrimmingOrderMode.BOTH)
        np.testing.assert_array_equal(order, np.array([[2, 4], [1, 1], [4, 2]]))
        np.testing.assert_array_equal(order[:, 1], order[::-1, 0])
        np.testing.assert_array_equal(
            trimming_order(is_exclude, score, mode=TrimmingOrderMode.LOW_TO_HIGH),
            order[:, :1],
        )
        np.testing.assert_array_equal(
            trimming_order(is_exclude, score, mode=TrimmingOrderMode.HIGH_TO_LOW),
            order[:, 1:],
        )
        np.testing.assert_array_equal(trimming_order(is_exclude, score), order)

    def test_option_defaults_and_both_spelling_select_both_directions(self) -> None:
        """Default options and the spelling "both" request both score directions."""

        self.assertIs(BoxSsoOptions().trimming_order, TrimmingOrderMode.BOTH)
        self.assertIs(ComponentSsoOptions().trimming_order, TrimmingOrderMode.BOTH)
        self.assertIs(BoxSsoOptions(trimming_order="both").trimming_order, TrimmingOrderMode.BOTH)

    def test_score_spellings_translate_only_in_batch_options(self) -> None:
        """Batch tables translate "score" and "score-both" to BOTH; typed options reject them."""

        for spelling in ("score", "score-both"):
            with self.subTest(spelling=spelling):
                translated = sso_stochastic_options("box", {"TrimmingOrder": spelling})
                self.assertIs(translated.trimming_order, TrimmingOrderMode.BOTH)
                with self.assertRaisesRegex(TypeError, "TrimmingOrderMode"):
                    BoxSsoOptions(trimming_order=spelling)  # type: ignore[arg-type]

    def test_low_level_custom_order_preference_maps_excluded_rows(self) -> None:
        """A Python configured function can provide multiple validated removal permutations."""

        is_exclude = np.array([False, True, True, False, True])
        score = np.array([0.9, 0.3, 0.1, 0.5, 0.7])
        order = trimming_order(
            is_exclude,
            score,
            order_preference=lambda excluded_score: np.column_stack(
                (
                    np.argsort(excluded_score),
                    np.argsort(excluded_score)[::-1],
                )
            ),
        )

        np.testing.assert_array_equal(order, np.array([[2, 4], [1, 1], [4, 2]]))
        with self.assertRaisesRegex(ValueError, "complete permutation"):
            trimming_order(
                is_exclude,
                score,
                order_preference=lambda excluded_score: np.zeros(
                    excluded_score.size,
                    dtype=int,
                ),
            )

    def test_default_box_optimization_orders_both_directions(self) -> None:
        """Pass the two-direction mode through the default box trimming loop."""

        modes: list[object] = []
        widths: list[int] = []

        def orderer(
            is_exclude: object,
            score: object,
            *,
            mode: object,
            rng: np.random.Generator,
        ) -> np.ndarray:
            """Record the requested mode and delegate to the shared orderer."""

            modes.append(mode)
            order = trimming_order(is_exclude, score, mode=mode, rng=rng)  # type: ignore[arg-type]
            widths.append(order.shape[1])
            return order

        def sampler(box: Box, number_samples: int, rng: np.random.Generator) -> np.ndarray:
            """Return a repeatable mixed-performance sample."""

            del box, number_samples, rng
            return np.array([[0.2], [0.4], [0.9]])

        result = optimize_box(
            ThresholdEvaluator(),
            Box(np.array([0.0]), np.array([1.0])),
            Box(np.array([0.0]), np.array([1.0])),
            options=BoxSsoOptions(
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                number_samples=3,
                sampler=sampler,
                trimming_orderer=orderer,  # type: ignore[arg-type]
                apply_leanness=LeannessPolicy.NEVER,
            ),
        )
        self.assertTrue(modes)
        self.assertTrue(all(mode is TrimmingOrderMode.BOTH for mode in modes))
        self.assertTrue(all(width == 2 for width in widths))
        np.testing.assert_array_equal(
            result.candidate_box.classify([[0.2], [0.4], [0.9]])[0], [True, True, False]
        )


class ComponentLeannessGuaranteeTests(unittest.TestCase):
    """Verify that component leanness never removes a kept sample."""

    def setUp(self) -> None:
        """Provide a one-dimensional planar component over the unit interval."""

        self.region = PlanarRegion(Box(np.zeros(1), np.ones(1)))
        self.layout = ComponentLayout((np.array([0]),), 1)

    def _inside(
        self,
        regions: tuple[object, ...],
        layout: ComponentLayout,
        points: np.ndarray,
    ) -> np.ndarray:
        """Return the mask of samples inside every trimmed component."""

        inside = np.ones(points.shape[0], dtype=bool)
        for region, indices in zip(regions, layout.indices, strict=True):
            inside &= region.classify(points[:, indices]).is_inside  # type: ignore[attr-defined]
        return inside

    def test_no_safe_cut_applies_no_trimming(self) -> None:
        """Retain all observed designs and ingest evidence when no kept-safe cut exists."""

        # The rejected sample sits between the two kept samples, so every
        # half-space that removes it also removes one of them.
        points = np.array([[0.2], [0.8], [0.5]])
        is_keep = np.array([True, True, False])
        trimmed = component_trimming_leanness(
            points,
            is_keep,
            np.array([2]),
            self.layout,
            (self.region,),
        )
        np.testing.assert_array_equal(
            self._inside(trimmed, self.layout, points),
            np.array([True, True, True]),
        )
        refreshed = trimmed[0]
        np.testing.assert_allclose(refreshed.bounds.as_array(), [[0.0], [1.0]], atol=1e-12)
        self.assertIsNotNone(refreshed.definition)
        assert refreshed.definition is not None
        for point in ([0.2], [0.5], [0.8]):
            matching = np.all(
                np.isclose(refreshed.definition.samples, point, rtol=0, atol=1e-12), axis=1
            )
            self.assertTrue(np.any(matching))
            self.assertTrue(np.all(refreshed.definition.is_inside[matching]))
        self.assertIsNone(self.region.definition)
        np.testing.assert_array_equal(
            self.region.classify([[0.0], [0.5], [1.0]]).is_inside,
            [True, True, True],
        )

    def test_kept_samples_survive_while_removable_samples_are_trimmed(self) -> None:
        """Remove only the rejected samples that admit a kept-sample-safe cut."""

        # Row 3 lies beyond every kept sample and can be cut away; row 2 is
        # again enclosed by kept samples and must therefore survive.
        points = np.array([[0.2], [0.8], [0.5], [0.95]])
        is_keep = np.array([True, True, False, False])
        trimmed = component_trimming_leanness(
            points,
            is_keep,
            np.array([2, 3]),
            self.layout,
            (self.region,),
        )
        inside = self._inside(trimmed, self.layout, points)
        self.assertTrue(np.all(inside[is_keep]))
        np.testing.assert_array_equal(inside, np.array([True, True, True, False]))

    def test_kept_samples_survive_across_multiple_components(self) -> None:
        """Preserve kept samples when every component may propose its own cut."""

        layout = ComponentLayout((np.array([0]), np.array([1])), 2)
        regions = (self.region, PlanarRegion(Box(np.zeros(1), np.ones(1))))
        points = np.array([[0.2, 0.2], [0.8, 0.8], [0.5, 0.5], [0.95, 0.95]])
        is_keep = np.array([True, True, False, False])
        trimmed = component_trimming_leanness(
            points,
            is_keep,
            np.array([2, 3]),
            layout,
            regions,
        )
        inside = self._inside(trimmed, layout, points)
        self.assertTrue(np.all(inside[is_keep]))
        np.testing.assert_array_equal(inside, np.array([True, True, True, False]))

    def test_empty_order_retains_observed_geometry_and_ingests_evidence(self) -> None:
        """Refresh evidence without removing observed rows or changing the source region."""

        points = np.array([[0.2], [0.8]])
        trimmed = component_trimming_leanness(
            points,
            np.array([True, True]),
            np.empty((0, 0), dtype=int),
            self.layout,
            (self.region,),
        )
        np.testing.assert_array_equal(
            self._inside(trimmed, self.layout, points),
            [True, True],
        )
        refreshed = trimmed[0]
        np.testing.assert_allclose(refreshed.bounds.as_array(), [[0.0], [1.0]], atol=1e-12)
        self.assertIsNotNone(refreshed.definition)
        assert refreshed.definition is not None
        for point in ([0.2], [0.8]):
            matching = np.all(
                np.isclose(refreshed.definition.samples, point, rtol=0, atol=1e-12), axis=1
            )
            self.assertTrue(np.any(matching))
            self.assertTrue(np.all(refreshed.definition.is_inside[matching]))
        self.assertIsNone(self.region.definition)
        np.testing.assert_array_equal(
            self.region.classify([[0.0], [0.5], [1.0]]).is_inside,
            [True, True, True],
        )


if __name__ == "__main__":
    unittest.main()
