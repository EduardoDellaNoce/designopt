"""Test compensation evaluator starting-point and result-selection policies.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable

import numpy as np

from designopt.sso import (
    CompensationEvaluationOutput,
    CompensationEvaluator,
    CompensationOptimizationStep,
    DesignEvaluation,
)
from designopt.sso.evaluation import _minimum_distance_path


class CompensationEvaluatorBehaviorTests(unittest.TestCase):
    """Check compensation starts, partitioned inputs, and retained evaluation results."""

    def test_sample_and_given_initial_design_sources_are_independent(self) -> None:
        """Full-row B values and configured B starts can be enabled separately.

        A is the caller-fixed coordinate. B is the coordinate adjusted during compensation.
        """

        class TargetEvaluator:
            def __init__(self, target: float) -> None:
                self.target = target

            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    (np.abs(samples[:, 1] - self.target) - 1e-8)[:, None],
                    np.empty((samples.shape[0], 0)),
                )

        sample = CompensationEvaluator(
            TargetEvaluator(0.25),
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            b_space_initial_design=np.array([0.9]),
            accept_full_space_sample=True,
            use_sample_current=True,
            use_given_initial=False,
            use_b_space_center=False,
            use_closest_evaluated=False,
            save_b_space_optimal=True,
            save_number_initial_evaluations=True,
        ).evaluate(np.array([[0.4, 0.25]]))
        assert isinstance(sample.metadata, CompensationEvaluationOutput)
        np.testing.assert_allclose(sample.metadata.b_space_optimal, [[0.25]])
        np.testing.assert_array_equal(sample.metadata.number_initial_evaluations, [1])

        given = CompensationEvaluator(
            TargetEvaluator(0.7),
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            b_space_initial_design=np.array([0.7]),
            accept_full_space_sample=True,
            use_sample_current=False,
            use_given_initial=True,
            use_b_space_center=False,
            use_closest_evaluated=False,
            save_b_space_optimal=True,
            save_number_initial_evaluations=True,
        ).evaluate(np.array([[0.4, 0.25]]))
        assert isinstance(given.metadata, CompensationEvaluationOutput)
        np.testing.assert_allclose(given.metadata.b_space_optimal, [[0.7]])
        np.testing.assert_array_equal(given.metadata.number_initial_evaluations, [1])

    def test_path_ordering_rejects_all_starts_above_the_configured_cap(self) -> None:
        """Three possible starting rows exceed the explicit two-start limit.

        None requests a search from every row. The cap bounds that repeated path work.
        """
        samples = np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "limit"):
            _minimum_distance_path(samples, number_initial_points=None, maximum_initial_points=2)

    def test_path_distances_match_calculated_collinear_segments(self) -> None:
        """Visit each point with normalized segment lengths zero, one quarter, and three quarters.

        Unit-range scaling turns the collinear coordinates into zero, one quarter, and one.
        """

        order, distance = _minimum_distance_path(
            np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]]),
            number_initial_points=3,
            maximum_initial_points=3,
        )

        np.testing.assert_array_equal(np.sort(order), [0, 1, 2])
        np.testing.assert_allclose(np.sort(distance), [0.0, 0.25, 0.75], rtol=1e-12, atol=1e-12)

    def test_full_space_rows_keep_paired_starts_during_path_ordering(self) -> None:
        """Path traversal changes evaluation order without mismatching adjusted B-space values.

        A-space values stay caller-fixed. Each B-space starting value stays paired with its A row.
        """

        class PairedEvaluator:
            """Encode both coordinates in a satisfying response to detect mismatched starts."""

            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    -(1 + samples[:, :1] + samples[:, 1:2]),
                    np.empty((samples.shape[0], 0)),
                )

        base = PairedEvaluator()
        full_samples = np.array([[0.9, 0.2], [0.1, 0.4], [0.5, 0.6]])
        result = CompensationEvaluator(
            base,
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            accept_full_space_sample=True,
            use_sample_current=True,
            use_given_initial=False,
            use_b_space_center=False,
            use_closest_evaluated=False,
            save_a_space_path_order=True,
            save_b_space_optimal=True,
        ).evaluate(full_samples)
        assert isinstance(result.metadata, CompensationEvaluationOutput)
        np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1, 2])
        np.testing.assert_allclose(result.metadata.b_space_optimal[:, 0], full_samples[:, 1])
        np.testing.assert_allclose(result.performance_deficit, [[-2.1], [-1.5], [-2.1]], atol=1e-12)

    def test_zero_optimization_budget_returns_best_initial_design(self) -> None:
        """A zero optimizer budget still evaluates and selects all initial starts."""

        class ScoreEvaluator:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    (1.0 + samples[:, 1] ** 2)[:, None],
                    np.empty((samples.shape[0], 0)),
                )

        result = CompensationEvaluator(
            ScoreEvaluator(),
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            additional_initial_designs=np.array([[0.8], [0.2]]),
            use_closest_evaluated=False,
            use_given_initial=False,
            use_b_space_center=False,
            maximum_optimizations=0,
            save_b_space_optimal=True,
            save_performance_score_optimal=True,
            save_number_initial_evaluations=True,
        ).evaluate(np.array([[0.5]]))
        assert isinstance(result.metadata, CompensationEvaluationOutput)
        np.testing.assert_allclose(result.performance_deficit, [[1.04]])
        np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]])
        np.testing.assert_allclose(result.metadata.performance_score_optimal, [1.04])
        np.testing.assert_array_equal(result.metadata.number_initial_evaluations, [2])

    def test_physical_feasibility_precedes_performance_score(self) -> None:
        """A feasible candidate wins over an infeasible lower-score candidate."""

        class FeasibilityEvaluator:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                b_space = samples[:, 1]
                performance = np.where(b_space > 0.5, 0.1, 1.0)[:, None]
                physical = (b_space - 0.5)[:, None]
                return DesignEvaluation(performance, physical)

        result = CompensationEvaluator(
            FeasibilityEvaluator(),
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            additional_initial_designs=np.array([[0.8], [0.2]]),
            use_closest_evaluated=False,
            use_given_initial=False,
            use_b_space_center=False,
            maximum_optimizations=0,
            save_b_space_optimal=True,
        ).evaluate(np.array([[0.5]]))
        assert isinstance(result.metadata, CompensationEvaluationOutput)
        np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]])
        np.testing.assert_allclose(result.performance_deficit, [[1.0]])
        np.testing.assert_allclose(result.physical_feasibility_deficit, [[-0.3]])

    def test_best_unsuccessful_optimization_is_retained(self) -> None:
        """The best unsuccessful optimization retains the smaller literal deficit."""

        class ScoreEvaluator:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    (1.0 + samples[:, 1] ** 2)[:, None],
                    np.empty((samples.shape[0], 0)),
                )

        def unchanged_optimizer(
            evaluate_b_space: Callable[[np.ndarray], DesignEvaluation],
            initial_design: np.ndarray,
            lower_bound: np.ndarray,
            upper_bound: np.ndarray,
            **_: object,
        ) -> CompensationOptimizationStep:
            del lower_bound, upper_bound
            evaluated = evaluate_b_space(initial_design)
            score = float(evaluated.performance_deficit[0, 0])
            return CompensationOptimizationStep(initial_design.copy(), evaluated, score)

        optimized = CompensationEvaluator(
            ScoreEvaluator(),
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            optimizer=unchanged_optimizer,
            additional_initial_designs=np.array([[0.8], [0.2]]),
            use_closest_evaluated=False,
            use_given_initial=False,
            use_b_space_center=False,
            skip_optimization_if_feasible=False,
            maximum_optimizations=2,
            save_b_space_optimal=True,
        ).evaluate(np.array([[0.5]]))
        assert isinstance(optimized.metadata, CompensationEvaluationOutput)
        np.testing.assert_allclose(optimized.metadata.b_space_optimal, [[0.2]])

    def test_precomputed_nearest_start_retains_target_and_count(self) -> None:
        """Nearest precomputed B witnesses avoid unnecessary initial work."""

        class TargetEvaluator:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    (np.abs(samples[:, 1] - 0.1) - 1e-8)[:, None],
                    np.empty((samples.shape[0], 0)),
                )

        cached = CompensationEvaluator(
            TargetEvaluator(),
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            precomputed_optimal_sample=np.array([[0.0, 0.1], [1.0, 0.9]]),
            use_given_initial=False,
            use_b_space_center=False,
            maximum_closest_evaluated=1,
            save_b_space_optimal=True,
            save_number_initial_evaluations=True,
        ).evaluate(np.array([[0.05]]))
        assert isinstance(cached.metadata, CompensationEvaluationOutput)
        np.testing.assert_allclose(cached.metadata.b_space_optimal, [[0.1]])
        np.testing.assert_array_equal(cached.metadata.number_initial_evaluations, [1])

    def test_no_enabled_compensation_start_is_rejected(self) -> None:
        """Disabling every initial-design source rejects compensation work."""

        class TargetEvaluator:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    (np.abs(samples[:, 1] - 0.1) - 1e-8)[:, None],
                    np.empty((samples.shape[0], 0)),
                )

        no_starts = CompensationEvaluator(
            TargetEvaluator(),
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            use_closest_evaluated=False,
            use_given_initial=False,
            use_b_space_center=False,
        )
        with self.assertRaisesRegex(ValueError, "no B-space initial design"):
            no_starts.evaluate(np.array([[0.5]]))

    def test_constructor_partitions_full_space_inputs(self) -> None:
        """Full-design bounds, initial design, and components split into A/B space.

        A-space columns zero and two remain fixed by the caller.
        B-space column one can change within its bounds.
        Its compensation search starts at the supplied value.
        The Boolean mask assigns these coordinate roles before checking their independent inputs.
        """

        class CountingEvaluator:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    np.zeros((samples.shape[0], 1)),
                    np.empty((samples.shape[0], 0)),
                )

        evaluator = CompensationEvaluator(
            CountingEvaluator(),
            np.array([True, False, True]),
            np.array([0.0, -1.0, 10.0]),
            np.array([2.0, 1.0, 20.0]),
            b_space_initial_design=np.array([1.0, 0.25, 15.0]),
            component_index=[[0, 1], [2]],
        )
        np.testing.assert_allclose(evaluator.a_space_lower_bound, [0.0, 10.0])
        np.testing.assert_allclose(evaluator.a_space_upper_bound, [2.0, 20.0])
        np.testing.assert_allclose(evaluator.a_space_initial_design, [1.0, 15.0])
        self.assertEqual(evaluator.a_space_component_index, ((0,), (1,)))
        np.testing.assert_allclose(evaluator.b_space_lower_bound, [-1.0])
        np.testing.assert_allclose(evaluator.b_space_upper_bound, [1.0])
        np.testing.assert_allclose(evaluator.b_space_initial_design, [0.25])

        b_space_only = CompensationEvaluator(
            CountingEvaluator(),
            np.array([True, False, True]),
            np.array([0.0, -1.0, 10.0]),
            np.array([2.0, 1.0, 20.0]),
            b_space_initial_design=np.array([0.25]),
        )
        self.assertIsNone(b_space_only.a_space_initial_design)
        self.assertEqual(b_space_only.a_space_component_index, ())

    def test_component_index_remapping_drops_b_space_and_empty_components(self) -> None:
        """A-space conversion discards B-space columns and emptied components."""

        class CountingEvaluator:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    np.zeros((samples.shape[0], 1)),
                    np.empty((samples.shape[0], 0)),
                )

        evaluator = CompensationEvaluator(
            CountingEvaluator(),
            np.array([True, False, True, False, True]),
            np.zeros(5),
            np.ones(5),
            component_index=[[1, 3], [0, 4], [2]],
        )
        self.assertEqual(evaluator.a_space_component_index, ((0, 2), (1,)))

        with self.assertRaisesRegex(ValueError, "component indices"):
            CompensationEvaluator(
                CountingEvaluator(),
                np.array([True, False]),
                np.zeros(2),
                np.ones(2),
                component_index=[[0, 2]],
            )


if __name__ == "__main__":
    unittest.main()
