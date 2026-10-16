"""Test product-family combinatorics and batch factories.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.sso import BatchCase, DesignEvaluation, run_batch
from designopt.sso.family import (
    AssignmentScheme,
    BellNumberResult,
    CommonDesignOptions,
    ComponentAssignmentSchemes,
    ComponentAssignmentVectorization,
    OptimizationResult,
    ScoreGroupingMethod,
    assignment_schemes_from_commonality,
    compute_bell_number,
    restricted_assignment_schemes,
    score_compatible_groups,
    vectors_for_assignment_scheme,
    vectors_for_assignment_schemes,
    worst_incompatible_score_groups,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class IntervalRegion:
    """One-dimensional candidate interval inside common design bounds."""

    feasible_lower: float
    feasible_upper: float

    @property
    def lower_bounds(self) -> FloatArray:
        """Return the shared design-space lower bound."""

        return np.array([0.0])

    @property
    def upper_bounds(self) -> FloatArray:
        """Return the shared design-space upper bound."""

        return np.array([3.0])

    def classify(self, designs: FloatArray) -> tuple[NDArray[np.bool_], FloatArray]:
        """Return exact interval membership and signed boundary score."""

        values = np.asarray(designs, dtype=np.float64)[:, 0]
        score = np.maximum(self.feasible_lower - values, values - self.feasible_upper)
        return score <= 0.0, score

    def contains(self, designs: FloatArray) -> NDArray[np.bool_]:
        """Return interval membership for the candidate-region required interface."""

        return self.classify(designs)[0]


class MinimalEvaluator:
    """Small valid evaluator used to verify batch-factory input and result rules."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return one always-satisfied performance requirement."""

        return DesignEvaluation(
            -np.ones((samples.shape[0], 1)),
            np.empty((samples.shape[0], 0)),
            self.marker,
        )


class ProductFamilyCommonalityCompletionTests(unittest.TestCase):
    """Verify multicomponent bounds, assignment grouping, and Bell-number results."""

    def test_bell_result_exposes_row_and_complete_stirling_table(self) -> None:
        """Return fifteen partitions and the Stirling counts for one through four groups.

        Stirling numbers count partitions into a fixed number of nonempty groups.
        The row 1, 7, 6, 1 sums to the Bell number 15. Preceding rows retain
        smaller-set counts; the empty set has one partition.
        """

        result = compute_bell_number(4)
        self.assertIsInstance(result, BellNumberResult)
        self.assertEqual(result.number, 15)
        self.assertEqual(result.stirling_row, (1, 7, 6, 1))
        self.assertEqual(
            result.stirling_table,
            ((1, 0, 0, 0), (1, 1, 0, 0), (1, 3, 1, 0), (1, 7, 6, 1)),
        )
        self.assertEqual(compute_bell_number(0).stirling_table, ((1,),))

    def test_restricted_assignments_support_independent_component_types(self) -> None:
        """A sequence of matrices supplies separate component inputs."""

        patterns = (
            np.array([[1, 1, 0], [0, 0, 1]], dtype=np.bool_),
            np.array([[1, 0, 1], [0, 1, 0]], dtype=np.bool_),
        )
        result = restricted_assignment_schemes(patterns)
        self.assertIsInstance(result, ComponentAssignmentSchemes)
        self.assertEqual(
            result.schemes_by_component,
            ((AssignmentScheme((0, 0, 1)),), (AssignmentScheme((0, 1, 0)),)),
        )

    def test_commonality_filter_supports_per_component_inputs(self) -> None:
        """Validity and candidate schemes are applied independently per component."""

        patterns = (
            np.array([[1, 1, 0], [0, 1, 1]], dtype=np.bool_),
            np.array([[1, 0, 1], [1, 1, 0]], dtype=np.bool_),
        )
        candidates = ComponentAssignmentSchemes(
            (
                (AssignmentScheme((0, 0, 1)), AssignmentScheme((0, 1, 1))),
                (AssignmentScheme((0, 1, 0)), AssignmentScheme((0, 0, 1))),
            )
        )
        result = assignment_schemes_from_commonality(
            patterns,
            is_valid=(np.array([True, False]), np.array([True, False])),
            assignment_schemes=candidates,
            unspecified_are_invalid=False,
        )
        self.assertEqual(
            result.schemes_by_component,
            ((AssignmentScheme((0, 0, 1)),), (AssignmentScheme((0, 1, 0)),)),
        )

    def test_vector_packing_supports_multiple_components_and_inputs(self) -> None:
        """Packed bounds preserve component, scheme, and input dimensions."""

        patterns = (
            np.array([[1, 1, 0], [0, 0, 1]], dtype=np.bool_),
            np.array([[1, 0, 1], [0, 1, 0]], dtype=np.bool_),
        )
        assignments = ComponentAssignmentSchemes(
            (
                (AssignmentScheme((0, 0, 1)),),
                (AssignmentScheme((0, 1, 0)),),
            )
        )
        lower = (np.array([[10, 20], [30, 40]]), np.array([[50], [60]]))
        upper = (np.array([[11, 22], [33, 44]]), np.array([[55], [66]]))
        result = vectors_for_assignment_schemes(
            patterns,
            lower,
            upper,
            assignments=assignments,
        )
        self.assertIsInstance(result, ComponentAssignmentVectorization)
        np.testing.assert_array_equal(
            result.components[0].values_by_assignment[0][0], [10, 20, 30, 40]
        )
        np.testing.assert_array_equal(
            result.components[0].values_by_assignment[0][1], [11, 22, 33, 44]
        )
        np.testing.assert_array_equal(result.components[1].values_by_assignment[0][0], [50, 60])
        singular = vectors_for_assignment_scheme(
            patterns,
            (AssignmentScheme((0, 0, 1)), AssignmentScheme((0, 1, 0))),
            lower,
        )
        self.assertIsInstance(singular, ComponentAssignmentVectorization)
        np.testing.assert_array_equal(
            singular.components[0].values_by_assignment[0][0], [10, 20, 30, 40]
        )
        np.testing.assert_array_equal(singular.components[1].values_by_assignment[0][0], [50, 60])


class ProductFamilyScoreHeuristicCompletionTests(unittest.TestCase):
    """Verify built-in score grouping and supplied score collaborators."""

    def test_score_heuristic_removes_worst_and_forwards_options(self) -> None:
        """The least-compatible variant is removed and every retry is configured."""

        regions = (
            IntervalRegion(0.0, 1.0),
            IntervalRegion(0.5, 1.5),
            IntervalRegion(2.0, 3.0),
        )
        markers: list[int] = []

        def optimizer(
            objective: Callable[[FloatArray], float],
            initial: FloatArray,
            lower: FloatArray,
            upper: FloatArray,
            constraint: Callable[[FloatArray], FloatArray] | None,
            *,
            marker: int,
        ) -> OptimizationResult:
            del initial, constraint
            markers.append(marker)
            candidates = np.array([[0.75], [2.5]])
            candidates = candidates[np.all((candidates >= lower) & (candidates <= upper), axis=1)]
            costs = np.array([objective(candidate) for candidate in candidates])
            index = int(np.argmin(costs))
            return OptimizationResult(candidates[index], float(costs[index]), marker)

        options = CommonDesignOptions(
            check_existing_samples=False,
            score_optimizer=optimizer,
            score_optimizer_options={"marker": 17},
            use_variant_score=False,
        )
        result = worst_incompatible_score_groups(
            regions,
            common_design_options=options,
        )
        self.assertEqual(result.assignment.groups, (0, 0, 1))
        np.testing.assert_allclose(result.designs, [[0.75], [2.5]])
        self.assertTrue(markers)
        self.assertEqual(set(markers), {17})

    def test_reliable_exhaustive_score_search_remains_the_default(self) -> None:
        """The public interface defaults to the explicitly named built-in Python search."""

        regions = (IntervalRegion(0.0, 1.0), IntervalRegion(0.5, 1.5))
        default = score_compatible_groups(regions, rng=np.random.default_rng(4))
        explicit = score_compatible_groups(
            regions,
            method=ScoreGroupingMethod.EXHAUSTIVE,
            rng=np.random.default_rng(4),
        )
        self.assertEqual(default.assignment, explicit.assignment)
        np.testing.assert_allclose(default.designs, explicit.designs)
        self.assertEqual(default.assignment.groups, (0, 0))
        self.assertEqual(len(default.designs), 1)
        self.assertTrue(np.all(np.asarray(default.designs) >= 0.5))
        self.assertTrue(np.all(np.asarray(default.designs) <= 1.0))


class BatchFactoryCompletionTests(unittest.TestCase):
    """Verify evaluator isolation, validation, and early case checking."""

    @staticmethod
    def _runner(*, evaluator: MinimalEvaluator, rng: np.random.Generator) -> str:
        """Return factory identity. Accept the generic batch random number generator (RNG)."""

        del rng
        return evaluator.marker

    def test_factory_that_ignores_the_case_creates_one_evaluator_per_case(self) -> None:
        """A factory that does not use case data still creates an isolated evaluator per case."""

        calls = 0

        def factory(_case: BatchCase) -> MinimalEvaluator:
            nonlocal calls
            calls += 1
            return MinimalEvaluator(f"factory-{calls}")

        cases = (BatchCase("one", "", {}), BatchCase("two", "", {}))
        result = run_batch(cases, self._runner, evaluator_factory=factory)
        self.assertEqual([run.result for run in result.runs], ["factory-1", "factory-2"])

    def test_case_aware_factory_receives_each_batch_case(self) -> None:
        """The built-in Python extension can configure evaluators from case metadata."""

        cases = (BatchCase("one", "", {}), BatchCase("two", "", {}))
        result = run_batch(
            cases,
            self._runner,
            evaluator_factory=lambda case: MinimalEvaluator(case.id),
        )
        self.assertEqual([run.result for run in result.runs], ["one", "two"])

    def test_factory_output_and_case_sequences_are_validated_before_running(self) -> None:
        """Malformed inputs fail before a partial batch can be produced."""

        def forbidden_runner(**kwargs: object) -> None:
            """Reject execution before invalid factory output is validated."""
            raise AssertionError("runner received an invalid evaluator")

        cases = (BatchCase("one", "", {}),)
        with self.assertRaisesRegex(TypeError, "DesignEvaluator"):
            run_batch(cases, forbidden_runner, evaluator_factory=lambda _case: object())

    def test_invalid_case_sequence_is_rejected_before_runner(self) -> None:
        """An invalid later case prevents any partial batch."""

        def forbidden_runner(**kwargs: object) -> None:
            """Fail if initial validation permits a partial run."""
            raise AssertionError("runner was called for an invalid case sequence")

        cases = (BatchCase("one", "", {}),)
        with self.assertRaisesRegex(TypeError, r"cases\[1\]"):
            run_batch([cases[0], object()], forbidden_runner)  # type: ignore[list-item]

    def test_batch_option_names_must_be_strings(self) -> None:
        """Non-string option names are rejected before case construction."""

        with self.assertRaisesRegex(TypeError, "strings"):
            BatchCase("bad", "", {1: True})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
