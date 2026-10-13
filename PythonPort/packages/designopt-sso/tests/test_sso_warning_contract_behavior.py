"""Test solution space warnings for rejected samples and disabled logging.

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
    optimize_box,
    optimize_components,
)


class AllBadEvaluator:
    """Reject every supplied sample using a positive performance deficit."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return a strictly positive deficit for every supplied sample."""

        return DesignEvaluation(
            np.ones((samples.shape[0], 1)),
            np.empty((samples.shape[0], 0)),
        )


class BadSamplingWarningTests(unittest.TestCase):
    """Unsuitable consolidation samples warn and preserve the candidate space."""

    def test_box_consolidation_warns_and_preserves_candidate_box(self) -> None:
        """The Python log warning replaces ``sso_box_stochastic:BadSampling``."""

        domain = Box(np.zeros(1), np.ones(1))
        initial = Box(np.zeros(1), np.ones(1))
        options = BoxSsoOptions(
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=3,
            number_samples=8,
            logging_level="warn",
        )
        with self.assertLogs("designopt.sso.box", level="WARNING") as captured:
            result = optimize_box(
                AllBadEvaluator(),
                initial,
                domain,
                options=options,
                rng=np.random.default_rng(0),
            )
        self.assertTrue(
            any("unsuitable for trimming" in message for message in captured.output),
        )
        np.testing.assert_allclose(result.candidate_box.as_array(), initial.as_array())
        self.assertEqual(len(result.iterations), 1)
        self.assertEqual(result.iterations[0].number_acceptable_and_useful_designs, 0)
        np.testing.assert_allclose(
            result.iterations[0].measure_after_trim,
            result.iterations[0].measure_before_trim,
        )

    def test_box_warning_is_silenced_by_the_logging_level(self) -> None:
        """``logging_level='off'`` suppresses the diagnostic."""

        domain = Box(np.zeros(1), np.ones(1))
        options = BoxSsoOptions(
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=3,
            number_samples=8,
            logging_level="off",
        )
        with self.assertNoLogs("designopt.sso.box", level="WARNING"):
            optimize_box(
                AllBadEvaluator(),
                Box(np.zeros(1), np.ones(1)),
                domain,
                options=options,
                rng=np.random.default_rng(0),
            )

    def test_component_consolidation_warns_and_preserves_regions(self) -> None:
        """The component workflow reports the same unsuitable-sample branch."""

        domain = Box(np.zeros(1), np.ones(1))
        options = ComponentSsoOptions(
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=3,
            number_samples=8,
            logging_level="warn",
        )
        with self.assertLogs("designopt.sso.component", level="WARNING") as captured:
            result = optimize_components(
                AllBadEvaluator(),
                Box([0.2], [0.8]),
                domain,
                ComponentLayout((np.array([0]),), 1),
                options=options,
                rng=np.random.default_rng(0),
            )
        self.assertTrue(
            any("unsuitable for trimming" in message for message in captured.output),
        )
        self.assertEqual(len(result.iterations), 1)
        np.testing.assert_allclose(
            result.candidate_regions[0].sampling_box.as_array(), [[0.2], [0.8]], atol=1e-12
        )
        np.testing.assert_array_equal(
            result.candidate_regions[0].classify([[0.1], [0.5], [0.9]]).is_inside,
            [False, True, False],
        )


if __name__ == "__main__":
    unittest.main()
