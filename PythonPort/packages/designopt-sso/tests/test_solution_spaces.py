"""Test stochastic solution space optimization.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from designopt.core import InputLimits
from designopt.sso import (
    BatchCase,
    BoundingBoxRegion,
    Box,
    BoxSsoOptions,
    CandidateRegion,
    CompensationEvaluationOutput,
    CompensationEvaluator,
    CompensationOptimizationStep,
    CompensationScoring,
    ComponentLayout,
    ComponentSsoOptions,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    CutDiagnostics,
    DesignEvaluation,
    DesignVariable,
    LeannessPolicy,
    MappingEvaluator,
    MultiFidelityEvaluator,
    OptimizationPhase,
    PlanarCut,
    PlanarRegion,
    QuantityOfInterest,
    RequirementSpace,
    SamplingControls,
    SamplingResult,
    TrimmingOrderMode,
    TrimmingPasses,
    XRayDomain,
    XRayResourceLimits,
    XRaySession,
    XRayWorkPlan,
    box_measure_minimum_length,
    box_measure_volume,
    deficit_to_label_score,
    grow_box,
    label_evaluation,
    measure_to_deficit,
    optimize_box,
    optimize_components,
    plot_box,
    postprocess_box,
    prune_corner_cuts,
    prune_planar_cuts,
    read_batch_cases,
    sample_all_feasible,
    sample_individual_feasible,
    sample_set_hit_and_run,
    score_threshold_decision,
    trim_box,
    trim_components,
    trimming_order,
)
from designopt.sso._xray_types import _spreadsheet_safe_text
from designopt.sso.evaluation import MultiFidelityOutput
from designopt.sso.models import SsoTerminationReason


class CircleEvaluator:
    """Evaluate squared distance against the squared-radius requirement 0.5.

    The disk has radius sqrt(0.5). Nonpositive deficits satisfy its performance requirement.
    An empty physical-deficit matrix means that no physical requirements were supplied.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Subtract the squared-radius limit from each sample's squared distance."""
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


class SolutionSpaceModelTests(unittest.TestCase):
    def test_box_validation_geometry_and_measure(self) -> None:
        """Classify a rectangle and measure its area and weighted shortest side.

        Side lengths two and four give area eight. Weighting the first side by two gives length one.
        """

        box = Box(np.array([-1.0, 0.0]), np.array([1.0, 4.0]))
        self.assertEqual(box.dimension, 2)
        np.testing.assert_array_equal(box.classify([[0, 2], [2, 2]])[0], [True, False])
        self.assertAlmostEqual(box_measure_volume(box), 8.0, delta=1e-12)
        self.assertAlmostEqual(box_measure_minimum_length(box, weight=[2, 1]), 1.0, delta=1e-12)
        with self.assertRaisesRegex(ValueError, "bounds"):
            Box(np.array([1.0]), np.array([0.0]))

    def test_grow_box_clips_to_domain(self) -> None:
        """Grow each bound by 0.3 and clip it to the unit-square domain.

        Coordinate limits prevent the first lower bound from extending below zero.
        """

        domain = Box(np.zeros(2), np.ones(2))
        grown = grow_box(Box(np.array([0.25, 0.4]), np.array([0.5, 0.6])), domain, 0.3)
        np.testing.assert_allclose(grown.as_array(), [[0, 0.1], [0.8, 0.9]])

    def test_requirement_space_labels(self) -> None:
        """Keep acceptance and usefulness distinct for both requirement spaces.

        Omega2 accepts good performance and marks physical feasibility as useful.
        Omega3 also accepts physically infeasible rows, which remain non-useful evidence.
        Nonpositive deficits satisfy each separate requirement before these labels are combined.
        """

        evaluation = DesignEvaluation(
            np.array([[-1.0], [1.0], [-1.0], [1.0]]),
            np.array([[-1.0], [-1.0], [1.0], [1.0]]),
        )
        omega2 = label_evaluation(evaluation, RequirementSpace.OMEGA_2)
        np.testing.assert_array_equal(omega2.is_acceptable, [True, False, True, False])
        np.testing.assert_array_equal(omega2.is_useful, [True, True, False, False])
        omega3 = label_evaluation(evaluation, RequirementSpace.OMEGA_3)
        np.testing.assert_array_equal(omega3.is_acceptable, [True, False, True, True])
        np.testing.assert_array_equal(omega3.is_useful, [True, True, False, False])
        np.testing.assert_array_equal(omega3.is_physically_feasible, [True, True, False, False])

    def test_measure_deficit_and_score(self) -> None:
        """Normalize deficits to -0.5 and 0.5 and preserve their satisfaction signs.

        Limits [-1, 1] have width two.
        Values zero and two have worst directional distances -1 and 1.
        Division by two gives the normalized deficits; nonpositive values satisfy the requirement.
        """

        deficit, _ = measure_to_deficit([[0.0], [2.0]], -1, 1)
        np.testing.assert_allclose(deficit[:, 0], [-0.5, 0.5])
        labels, scores = deficit_to_label_score(deficit)
        np.testing.assert_array_equal(labels, [True, False])
        self.assertLess(scores[0], 0)
        self.assertGreater(scores[1], 0)

    def test_options_schedule_repeats_last(self) -> None:
        """Reuse the final sample count after the supplied schedule ends.

        A finite schedule controls early iterations and extends its last value to later iterations.
        """

        options = BoxSsoOptions(number_samples=(2, 4))
        self.assertEqual(options.sample_count(OptimizationPhase.EXPLORATION, 5), 4)
        self.assertEqual(options.phase_iterations(), (20, 20))


class TrimmingTests(unittest.TestCase):
    def test_orders_map_back_to_full_indices(self) -> None:
        order = trimming_order(
            [False, True, True],
            [0.0, 3.0, 1.0],
            mode=TrimmingOrderMode.BOTH,
        )
        np.testing.assert_array_equal(order, [[2, 1], [1, 2]])

    def test_trim_box_removes_bad_end(self) -> None:
        samples = np.array([[0.0], [0.5], [1.0]])
        result, measure = trim_box(
            samples,
            np.array([True, True, False]),
            np.array([2]),
            Box(np.array([0.0]), np.array([1.0])),
            slack=0.5,
        )
        self.assertAlmostEqual(result.upper[0], 0.75)
        self.assertAlmostEqual(measure, 0.75)

    def test_component_cut_strategies_are_injectable_and_diagnosed(self) -> None:
        samples = np.array([[0.0, 0.0], [0.2, 0.2], [1.0, 0.8]])
        viable = np.array([True, True, False])
        regions = (
            PlanarRegion(Box(np.zeros(1), np.ones(1))),
            PlanarRegion(Box(np.zeros(1), np.ones(1))),
        )
        layout = ComponentLayout((np.array([0]), np.array([1])), 2)
        cost_calls: list[CutDiagnostics] = []
        choice_calls: list[CutDiagnostics] = []

        def cut_cost(diagnostic: CutDiagnostics) -> tuple[float, ...]:
            cost_calls.append(diagnostic)
            return (float(diagnostic.excluded_removed), diagnostic.component_measure)

        def prefer_later_component(diagnostic: CutDiagnostics) -> tuple[float, ...]:
            choice_calls.append(diagnostic)
            return (float(diagnostic.component_index),)

        result = trim_components(
            samples,
            viable,
            np.array([2]),
            regions,
            layout,
            cut_cost=cut_cost,
            component_choice=prefer_later_component,
        )
        self.assertTrue(cost_calls)
        self.assertTrue(choice_calls)
        self.assertEqual(result.diagnostics[0].component_index, 1)
        self.assertIsNone(result.cuts[0])
        self.assertIsNotNone(result.cuts[1])
        np.testing.assert_array_equal(
            result.regions[0].classify(samples[:, [0]]).is_inside, [True, True, True]
        )
        np.testing.assert_array_equal(
            result.regions[1].classify(samples[:, [1]]).is_inside, [True, True, False]
        )
        self.assertEqual(result.residual_exclusions, 0)

    def test_component_trim_preserves_region_when_no_cut_is_proposed(self) -> None:
        """Multiple trimming passes leave a region unchanged without a proposal."""

        class NoProposalRegion(PlanarRegion):
            """Keep geometry unchanged when the requested exclusion has no proposal."""

            def propose_trimming(
                self,
                samples: object,
                remove_index: int,
                is_keep: object,
            ) -> tuple[np.ndarray, tuple[object, ...]]:
                """Return an empty candidate-removal matrix for the given rows."""

                del remove_index, is_keep
                return np.empty((len(np.asarray(samples)), 0), dtype=bool), ()

        region = NoProposalRegion(Box(np.zeros(1), np.ones(1)))
        result = trim_components(
            np.array([[0.1], [0.4], [0.8]]),
            np.array([True, False, False]),
            np.array([[2, 1], [1, 2]]),
            (region,),
            ComponentLayout((np.array([0]),), 1),
            passes=TrimmingPasses.FULL,
        )

        np.testing.assert_array_equal(
            result.regions[0].classify([[0.1], [0.4], [0.8]]).is_inside,
            [True, True, True],
        )
        self.assertEqual(result.residual_exclusions, 2)


class RegionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bounds = Box(np.zeros(2), np.ones(2))

    def test_bounding_box_fit_and_growth(self) -> None:
        region = BoundingBoxRegion.fit(
            self.bounds,
            np.array([[0.2, 0.3], [0.7, 0.8], [0.9, 0.1]]),
            [True, True, False],
        )
        classification = region.classify([[0.5, 0.5], [0.9, 0.5]])
        np.testing.assert_array_equal(classification.is_inside, [True, False])
        grown = region.expanded(0.2)
        self.assertIsNotNone(grown.box)
        assert grown.box is not None
        np.testing.assert_allclose(grown.box.as_array(), [[0, 0.1], [0.9, 1]])

    def test_convex_hull_membership(self) -> None:
        points = np.array([[0, 0], [1, 0], [0, 1], [0.2, 0.2]])
        region = ConvexHullRegion.fit(self.bounds, points, np.ones(4, dtype=bool))
        classification = region.classify([[0.2, 0.2], [0.8, 0.8]])
        np.testing.assert_array_equal(classification.is_inside, [True, False])

    def test_planar_and_corner_regions(self) -> None:
        planar = PlanarRegion(
            self.bounds,
            (PlanarCut(np.array([0.5, 0.0]), np.array([1.0, 0.0]), np.ones(2)),),
        )
        classification = planar.classify([[0.6, 0.5], [0.4, 0.5]])
        np.testing.assert_array_equal(classification.is_inside, [True, False])
        corner = CornerRemovalRegion(
            self.bounds,
            (CornerCut(np.array([0.5, 0.5]), np.array([True, True])),),
        )
        classification = corner.classify([[0.4, 0.8], [0.8, 0.8]])
        np.testing.assert_array_equal(classification.is_inside, [True, False])

    def test_candidate_cut_redundancy_pruning(self) -> None:
        one_dimensional = Box(np.array([0.0]), np.array([1.0]))
        planar = prune_planar_cuts(
            (
                PlanarCut(np.array([0.2]), np.array([1.0]), np.ones(1)),
                PlanarCut(np.array([0.4]), np.array([1.0]), np.ones(1)),
                PlanarCut(np.array([0.4]), np.array([2.0]), np.full(1, 2.0)),
            ),
            one_dimensional,
        )
        self.assertEqual(len(planar), 1)
        self.assertAlmostEqual(planar[0].threshold, 0.4)
        corner = prune_corner_cuts(
            (
                CornerCut(np.array([0.2, 0.2]), np.array([True, True])),
                CornerCut(np.array([0.5, 0.5]), np.array([True, True])),
                CornerCut(np.array([0.5, 0.5]), np.array([False, True])),
            )
        )
        self.assertEqual(len(corner), 2)
        np.testing.assert_allclose(corner[0].anchor, [0.2, 0.2])

    def test_component_sampling(self) -> None:
        regions = (BoundingBoxRegion(self.bounds, Box(np.array([0.0, 0.0]), np.array([0.5, 1.0]))),)
        layout = ComponentLayout((np.array([0, 1]),), 2)
        result = sample_all_feasible(regions, layout, 30, np.random.default_rng(1))
        self.assertEqual(result.samples.shape, (30, 2))
        self.assertTrue(np.all(regions[0].classify(result.samples).is_inside))
        individual = sample_individual_feasible(regions, layout, 20, np.random.default_rng(2))
        self.assertEqual(individual.samples.shape, (20, 2))
        self.assertTrue(np.all(regions[0].classify(individual.samples).is_inside))
        hit_and_run = sample_set_hit_and_run(regions, layout, 15, np.random.default_rng(4))
        self.assertEqual(hit_and_run.samples.shape, (15, 2))
        self.assertTrue(np.all(regions[0].classify(hit_and_run.samples).is_inside))


class WorkflowTests(unittest.TestCase):
    def test_box_optimizer_reproducible_and_typed(self) -> None:
        domain = Box(np.full(2, -1.0), np.ones(2))
        options = BoxSsoOptions(
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=1,
            number_samples=200,
            save_samples=True,
            save_evaluation=True,
            save_labels=True,
            save_spaces=True,
            apply_leanness=LeannessPolicy.NEVER,
        )
        first = optimize_box(
            CircleEvaluator(),
            np.zeros(2),
            domain,
            options=options,
            rng=np.random.default_rng(3),
        )
        second = optimize_box(
            CircleEvaluator(),
            np.zeros(2),
            domain,
            options=options,
            rng=np.random.default_rng(3),
        )
        np.testing.assert_allclose(first.candidate_box.as_array(), second.candidate_box.as_array())
        self.assertEqual(len(first.iterations), 3)
        self.assertIsNotNone(first.iterations[0].evaluated_samples)
        self.assertTrue(np.all(domain.classify(first.candidate_box.as_array())[0]))
        for record in first.iterations:
            assert record.evaluated_samples is not None
            self.assertGreater(record.evaluated_samples.shape[0], 0)
            self.assertEqual(
                record.evaluated_samples.shape,
                (record.number_evaluated_samples, domain.dimension),
            )
            assert record.evaluation is not None and record.labels is not None
            assert record.box_after_trim is not None
            # This circle relation is the caller-supplied evaluator's analytic input and result
            # rules,
            # independent of the optimizer's geometry and evidence bookkeeping.
            expected_deficit = np.sum(record.evaluated_samples**2, axis=1) - 0.5
            np.testing.assert_allclose(
                record.evaluation.performance_deficit[:, 0],
                expected_deficit,
                rtol=0,
                atol=1e-12,
            )
            np.testing.assert_array_equal(record.labels.is_good_performance, expected_deficit <= 0)
            kept_inside, _ = record.box_after_trim.classify(
                record.evaluated_samples[expected_deficit <= 0]
            )
            self.assertTrue(np.all(kept_inside))
        metrics = postprocess_box(first)
        self.assertEqual(metrics.evaluations.shape, (3,))

    def test_component_optimizer_runs(self) -> None:
        """The component workflow retains viable rows and excludes a separable reject."""

        domain = Box(np.zeros(2), np.ones(2))
        layout = ComponentLayout((np.array([0]), np.array([1])), 2)

        def threshold(samples: np.ndarray) -> DesignEvaluation:
            """Make the first coordinate's upper half unacceptable."""
            return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

        def candidate_samples(
            regions: Sequence[CandidateRegion],
            layout: ComponentLayout,
            count: int,
            rng: np.random.Generator,
            *,
            controls: SamplingControls,
        ) -> SamplingResult:
            """Return three known fractional x positions inside the current box."""
            del layout, count, rng, controls
            interval = regions[0].sampling_box
            x_values = interval.lower[0] + np.array([0.2, 0.4, 0.9]) * interval.lengths[0]
            points = np.column_stack((x_values, np.full(3, 0.3)))
            return SamplingResult(points, np.empty((0, 2)), 3, 1)

        options = ComponentSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=1,
            number_samples=3,
            use_padding=False,
            use_shape_samples_exploration=False,
            use_shape_samples_consolidation=False,
            candidate_sampler=candidate_samples,
            save_samples=True,
            save_evaluation=True,
            apply_leanness=LeannessPolicy.NEVER,
        )
        result = optimize_components(
            threshold,
            domain,
            domain,
            layout,
            options=options,
            rng=np.random.default_rng(5),
        )
        self.assertEqual(len(result.candidate_regions), 2)
        self.assertEqual(len(result.iterations), 2)
        probes = np.array([[0.2, 0.3], [0.4, 0.3], [0.9, 0.3]])
        membership = np.ones(3, dtype=bool)
        for region, indices in zip(result.candidate_regions, layout.indices, strict=True):
            membership &= region.classify(probes[:, indices]).is_inside
            self.assertTrue(np.all(domain.lower[indices] <= region.sampling_box.lower))
            self.assertTrue(np.all(region.sampling_box.upper <= domain.upper[indices]))
        np.testing.assert_array_equal(membership, [True, True, False])
        first_record = result.iterations[0]
        assert first_record.evaluation is not None
        np.testing.assert_allclose(
            first_record.evaluation.performance_deficit[:, 0],
            [-0.3, -0.1, 0.4],
            rtol=0,
            atol=1e-12,
        )

    def test_component_run_with_default_options_approaches_the_exact_product_space(self) -> None:
        """The requirements x0**2 <= 1 and x1**2 <= 0.25 give intervals of length 2 and 1.

        The default run must end without an exception and keep regions near these lengths.
        """

        evaluator = MappingEvaluator(
            lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
            performance_upper=np.array([1.0, 0.25]),
        )
        domain = Box(np.array([-2.0, -1.0]), np.array([2.0, 1.0]))
        layout = ComponentLayout((np.array([0]), np.array([1])), dimension=2)
        result = optimize_components(
            evaluator,
            np.array([0.0, 0.0]),
            domain,
            layout,
            options=ComponentSsoOptions(),
            rng=np.random.default_rng(19),
        )
        assert result.final_component_measure is not None
        np.testing.assert_allclose(result.final_component_measure, [2.0, 1.0], rtol=0.05)

    def test_component_run_with_default_options_runs_to_its_iteration_limit(self) -> None:
        """Updates keep only the coordinate extrema of earlier evidence, so evidence stays bounded.

        Measure estimates then stay within their sample budget for every iteration.
        """

        evaluator = MappingEvaluator(
            lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
            performance_upper=np.array([1.0, 0.25]),
        )
        domain = Box(np.array([-2.0, -1.0]), np.array([2.0, 1.0]))
        layout = ComponentLayout((np.array([0]), np.array([1])), dimension=2)
        options = ComponentSsoOptions()
        result = optimize_components(
            evaluator,
            np.array([0.0, 0.0]),
            domain,
            layout,
            options=options,
            rng=np.random.default_rng(19),
        )
        self.assertEqual(result.termination_reason, SsoTerminationReason.ITERATION_LIMIT)
        # The default total is 40 iterations.
        self.assertEqual(len(result.iterations), 40)

    def test_runs_from_an_infeasible_initial_design_warn_to_check_it(self) -> None:
        """The seed (0.9, 0.9) violates x0**2 <= 0.25 and x1**2 <= 0.25 and lies in a corner.

        No sample near it is acceptable, so both runs end with an invalid consolidation sample.
        """

        evaluator = MappingEvaluator(
            lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
            performance_upper=np.array([0.25, 0.25]),
        )
        domain = Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
        seed = np.array([0.9, 0.9])
        runs = (
            lambda: optimize_box(
                evaluator,
                seed,
                domain,
                options=BoxSsoOptions(number_samples=50, maximum_iterations=10),
                rng=np.random.default_rng(1),
            ),
            lambda: optimize_components(
                evaluator,
                seed,
                domain,
                ComponentLayout((np.array([0]), np.array([1])), dimension=2),
                options=ComponentSsoOptions(number_samples=50, maximum_iterations=10),
                rng=np.random.default_rng(1),
            ),
        )
        for run in runs:
            with self.assertLogs("designopt.sso", level="WARNING") as logs:
                result = run()
            self.assertEqual(result.termination_reason, SsoTerminationReason.INVALID_SAMPLE)
            self.assertTrue(any("initial design" in message for message in logs.output))

    def test_component_run_stops_with_work_limit_when_a_region_cannot_be_measured(
        self,
    ) -> None:
        """Measure estimates with 200,000 samples exceed the 100,000-sample estimate budget.

        No trimmed region can then be measured, so the run keeps the initial point regions.
        """

        evaluator = MappingEvaluator(
            lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
            performance_upper=np.array([1.0, 0.25]),
        )
        domain = Box(np.array([-2.0, -1.0]), np.array([2.0, 1.0]))
        layout = ComponentLayout((np.array([0]), np.array([1])), dimension=2)
        options = ComponentSsoOptions(
            candidate_factories=(partial(CornerRemovalRegion, measure_samples=200_000),) * 2,
            number_samples=50,
            maximum_iterations=6,
        )
        result = optimize_components(
            evaluator,
            np.array([0.0, 0.0]),
            domain,
            layout,
            options=options,
            rng=np.random.default_rng(3),
        )
        self.assertEqual(result.termination_reason, SsoTerminationReason.WORK_LIMIT)
        self.assertFalse(result.iterations[-1].trimming_search_complete)
        assert result.final_component_measure is not None
        np.testing.assert_allclose(result.final_component_measure, [0.0, 0.0], atol=1e-12)

    def test_box_run_continues_after_an_incomplete_trim_and_reports_work_limit(self) -> None:
        """A one-pass cap leaves the first trim incomplete; the second trim completes.

        The run uses both scheduled iterations and reports the incomplete trim
        instead of the iteration limit.
        """

        def evaluator(samples: np.ndarray) -> DesignEvaluation:
            """Accept designs below 0.5."""
            return DesignEvaluation(samples - 0.5, np.empty((len(samples), 0)))

        options = BoxSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=0,
            maximum_trimming_passes=1,
            trimming_passes="full",
            adaptive_growth=False,
            apply_leanness=LeannessPolicy.NEVER,
            sampler=lambda box, count, rng: box.interpolate(np.array([[0.2], [0.8]])),
        )
        result = optimize_box(
            evaluator,
            Box([0.0], [1.0]),
            Box([0.0], [1.0]),
            options=options,
            rng=np.random.default_rng(0),
        )
        self.assertEqual(len(result.iterations), 2)
        self.assertFalse(result.iterations[0].trimming_search_complete)
        self.assertTrue(result.iterations[1].trimming_search_complete)
        self.assertEqual(result.termination_reason, SsoTerminationReason.WORK_LIMIT)

    def test_multifidelity_substitution(self) -> None:
        low = CircleEvaluator()

        class High:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    np.full((samples.shape[0], 1), -2.0),
                    np.empty((samples.shape[0], 0)),
                )

        evaluator = MultiFidelityEvaluator(
            low, High(), lambda samples, result: result.performance_deficit[:, 0] > 0
        )
        output = evaluator.evaluate(np.array([[0.0, 0.0], [1.0, 1.0]]))
        np.testing.assert_allclose(output.performance_deficit[:, 0], [-0.5, -2.0])

    def test_multifidelity_calls_every_decision_with_sample_and_evaluation(self) -> None:
        """Every decision is called as ``decision(samples, low_evaluation)``.

        The second row requests the high-fidelity result from its design coordinate.
        Selection therefore depends on the design input, not only the low-fidelity response.
        The built-in threshold decision has the same signature. Its band [-1, 1] contains
        only the first row's low-fidelity score 0. A single-argument decision is not adapted.
        """

        class Fixed:
            def __init__(self, offset: float) -> None:
                self.offset = offset

            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    samples[:, :1] + self.offset,
                    -samples[:, :1] - self.offset,
                )

        seen: dict[str, np.ndarray] = {}

        def decision(samples: np.ndarray, evaluation: DesignEvaluation) -> np.ndarray:
            seen["samples"] = samples
            return np.asarray(samples[:, 0] > 1.0, dtype=bool)

        design_sample = np.array([[0.0], [2.0]])
        output = MultiFidelityEvaluator(Fixed(0.0), Fixed(10.0), decision).evaluate(design_sample)
        np.testing.assert_allclose(output.performance_deficit, [[0.0], [12.0]])
        np.testing.assert_allclose(output.physical_feasibility_deficit, [[0.0], [-12.0]])
        assert isinstance(output.metadata, MultiFidelityOutput)
        np.testing.assert_array_equal(output.metadata.is_uncertain, [False, True])
        np.testing.assert_allclose(seen["samples"], design_sample)

        threshold = MultiFidelityEvaluator(
            Fixed(0.0),
            Fixed(10.0),
            partial(score_threshold_decision, performance_threshold=1.0),
        ).evaluate(design_sample)
        np.testing.assert_allclose(threshold.performance_deficit, [[10.0], [2.0]])

        with self.assertRaises(TypeError):
            MultiFidelityEvaluator(
                Fixed(0.0),
                Fixed(10.0),
                lambda evaluation: np.asarray(evaluation.performance_deficit[:, 0] > 1.0),
            ).evaluate(design_sample)

    def test_multifidelity_threshold_weights_and_independent_bounds(self) -> None:
        """Threshold decisions honor weights and one-sided bound overrides."""

        evaluation = DesignEvaluation(
            np.array([[0.1, 0.1], [-0.3, -0.3], [0.8, 0.8]]),
            np.array([[-2.0], [0.0], [2.0]]),
        )
        samples = np.zeros((3, 1))
        unweighted = score_threshold_decision(samples, evaluation, performance_threshold=0.2)
        weighted = score_threshold_decision(
            samples,
            evaluation,
            performance_threshold=0.2,
            performance_deficit_weight=[10.0, 1.0],
        )
        one_sided = score_threshold_decision(
            samples,
            evaluation,
            physical_lower_threshold=-0.1,
            physical_upper_threshold=0.1,
        )
        np.testing.assert_array_equal(unweighted, [True, False, False])
        np.testing.assert_array_equal(weighted, [False, False, False])
        np.testing.assert_array_equal(one_sided, [False, True, False])

    def test_multifidelity_threshold_rejects_invalid_contracts(self) -> None:
        """Negative, reversed, missing-column, and mis-sized options fail early."""

        samples = np.zeros((2, 1))
        evaluation = DesignEvaluation(np.zeros((2, 1)), np.empty((2, 0)))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            score_threshold_decision(samples, evaluation, performance_threshold=-1.0)
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            score_threshold_decision(samples, evaluation, performance_threshold=(2.0, 1.0))
        with self.assertRaisesRegex(ValueError, "at least one deficit"):
            score_threshold_decision(samples, evaluation, physical_threshold=0.1)
        with self.assertRaisesRegex(ValueError, "weights"):
            score_threshold_decision(
                samples,
                evaluation,
                performance_threshold=0.1,
                performance_deficit_weight=[1.0, 2.0],
            )

    def test_compensation_orders_and_optimizes_b_space(self) -> None:
        """Keep caller-fixed A rows paired with their adjusted B-space result.

        The controlled optimizer returns B = 1. A = 0 then satisfies A + B = 1;
        A = 0.5 retains a deficit near 0.5. One attempt per row bounds the work,
        so returned compensation need not satisfy every row.
        """

        class FullEvaluator:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                target = samples[:, 0] + samples[:, 1] - 1.0
                performance = np.abs(target)[:, None] - 1e-8
                physical = (samples[:, 1] - 1.0)[:, None]
                return DesignEvaluation(performance, physical, samples.copy())

        calls: list[np.ndarray] = []

        def optimizer(
            evaluate_b_space: Callable[[NDArray[np.float64]], DesignEvaluation],
            initial_design: NDArray[np.float64],
            lower_bound: NDArray[np.float64],
            upper_bound: NDArray[np.float64],
            **_: object,
        ) -> CompensationOptimizationStep:
            del initial_design, lower_bound, upper_bound
            calls.append(np.array([1.0]))
            evaluation = evaluate_b_space(np.array([1.0]))
            _, score = deficit_to_label_score(evaluation.performance_deficit)
            return CompensationOptimizationStep(np.array([1.0]), evaluation, float(score[0]), "ok")

        evaluator = CompensationEvaluator(
            FullEvaluator(),
            np.array([True, False]),
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
            b_space_initial_design=np.array([0.0]),
            optimizer=optimizer,
            use_b_space_center=False,
            skip_optimization_if_feasible=False,
            maximum_optimizations=1,
            append_new_closest=True,
            save_a_space_path_order=True,
            save_a_space_path_distance=True,
            save_b_space_optimal=True,
            save_performance_score_optimal=True,
            save_optimization_method_output=True,
            save_base_evaluator_output_optimization=True,
            save_base_evaluator_output_optimal=True,
            save_number_initial_evaluations=True,
        )
        result = evaluator.evaluate(np.array([[0.0], [0.5]]))
        self.assertEqual(result.performance_deficit.shape, (2, 1))
        np.testing.assert_allclose(
            result.performance_deficit[:, 0], [-1e-8, 0.5 - 1e-8], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            result.physical_feasibility_deficit[:, 0], [0.0, 0.0], rtol=0, atol=1e-12
        )
        self.assertEqual(len(calls), 2)
        self.assertIsInstance(result.metadata, CompensationEvaluationOutput)
        assert isinstance(result.metadata, CompensationEvaluationOutput)
        self.assertEqual(result.metadata.samples[0].optimizer_outputs, ("ok",))
        np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1])
        self.assertEqual(result.metadata.b_space_optimal.shape, (2, 1))
        np.testing.assert_allclose(
            result.metadata.b_space_optimal, [[1.0], [1.0]], rtol=0, atol=1e-12
        )
        self.assertEqual(result.metadata.performance_score_optimal.shape, (2,))
        self.assertEqual(result.metadata.number_initial_evaluations.shape, (2,))
        self.assertEqual(len(result.metadata.base_evaluator_output_optimal), 2)
        self.assertIsNotNone(evaluator.precomputed_optimal_sample)
        assert evaluator.precomputed_optimal_sample is not None
        self.assertEqual(evaluator.precomputed_optimal_sample.shape, (1, 2))

    def test_compensation_full_space_requires_opt_in(self) -> None:
        evaluator = CompensationEvaluator(
            CircleEvaluator(),
            np.array([True, False]),
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
        )
        with self.assertRaisesRegex(ValueError, "full-space"):
            evaluator.evaluate(np.zeros((1, 2)))

    def test_compensation_passes_scoring_repeats_and_optimizer_options(self) -> None:
        """Every optimizer receives the evaluator's scoring and repeat policy and its options.

        Bound options are preserved in the rich trace. Options cannot also set the two
        values that the evaluator passes.
        """

        class FullEvaluator:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    (samples[:, 1] - 0.25)[:, None],
                    np.empty((samples.shape[0], 0)),
                    samples.copy(),
                )

        calls: list[tuple[int, CompensationScoring, bool]] = []
        scoring = CompensationScoring(performance_weight=np.array([2.0]))

        def optimizer(
            evaluate_b_space: Callable[[NDArray[np.float64]], DesignEvaluation],
            initial_design: NDArray[np.float64],
            lower_bound: NDArray[np.float64],
            upper_bound: NDArray[np.float64],
            *,
            scoring: CompensationScoring,
            noisy_repeats: bool,
            marker: int,
        ) -> CompensationOptimizationStep:
            del initial_design, lower_bound, upper_bound
            calls.append((marker, scoring, noisy_repeats))
            design = np.array([0.25])
            evaluated = evaluate_b_space(design)
            return CompensationOptimizationStep(design, evaluated, -0.0, marker)

        evaluator = CompensationEvaluator(
            FullEvaluator(),
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            b_space_initial_design=np.array([0.8]),
            optimizer=optimizer,
            optimizer_options={"marker": 31},
            scoring=scoring,
            noisy_repeats=True,
            use_b_space_center=False,
            skip_optimization_if_feasible=False,
            maximum_optimizations=1,
            save_optimization_method_output=True,
        )
        result = evaluator.evaluate(np.array([[0.5]]))
        self.assertEqual(calls, [(31, scoring, True)])
        assert isinstance(result.metadata, CompensationEvaluationOutput)
        self.assertEqual(result.metadata.samples[0].optimizer_outputs, (31,))
        for name in ("scoring", "noisy_repeats"):
            with self.assertRaisesRegex(ValueError, name):
                CompensationEvaluator(
                    FullEvaluator(),
                    np.array([True, False]),
                    np.zeros(2),
                    np.ones(2),
                    optimizer=optimizer,
                    optimizer_options={"marker": 31, name: None},
                )

    def test_compensation_retention_controls_absent_and_empty_metadata(self) -> None:
        """Declared empty schemas retain axes while disabled metadata remains ``None``."""

        evaluator = CompensationEvaluator(
            CircleEvaluator(),
            np.array([True, False]),
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
            requirement_widths=(1, 0),
        )
        result = evaluator.evaluate(np.zeros((0, 1)))
        self.assertEqual(result.performance_deficit.shape, (0, 1))
        self.assertEqual(result.physical_feasibility_deficit.shape, (0, 0))
        assert isinstance(result.metadata, CompensationEvaluationOutput)
        self.assertIsNone(result.metadata.a_space_path_order)
        self.assertIsNone(result.metadata.b_space_optimal)
        self.assertIsNone(result.metadata.number_initial_evaluations)
        self.assertEqual(result.metadata.samples, ())

        retained = CompensationEvaluator(
            CircleEvaluator(),
            np.array([True, False]),
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
            save_a_space_path_order=True,
            save_b_space_optimal=True,
            save_optimization_method_output=True,
            save_number_initial_evaluations=True,
            requirement_widths=(1, 0),
        ).evaluate(np.zeros((0, 1)))
        self.assertEqual(retained.performance_deficit.shape, (0, 1))
        self.assertEqual(retained.physical_feasibility_deficit.shape, (0, 0))
        assert isinstance(retained.metadata, CompensationEvaluationOutput)
        self.assertEqual(retained.metadata.a_space_path_order.shape, (0,))
        self.assertEqual(retained.metadata.b_space_optimal.shape, (0, 1))
        self.assertEqual(retained.metadata.optimization_method_output, ())
        self.assertEqual(retained.metadata.number_initial_evaluations.shape, (0,))

        one_field = CompensationEvaluator(
            CircleEvaluator(),
            np.array([True, False]),
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
            save_b_space_optimal=True,
        ).evaluate(np.array([[0.0]]))
        assert isinstance(one_field.metadata, CompensationEvaluationOutput)
        np.testing.assert_allclose(one_field.metadata.b_space_optimal, [[0.0]])
        self.assertIsNone(one_field.metadata.performance_score_optimal)
        self.assertIsNone(one_field.metadata.optimization_method_output)
        self.assertIsNone(one_field.metadata.base_evaluator_output_optimal)
        self.assertIsNone(one_field.metadata.number_initial_evaluations)

    def test_compensation_path_search_honors_passes_and_distance_options(self) -> None:
        """Multiple starting-point passes reduce the worst path segment."""

        from designopt.sso.evaluation import _minimum_distance_path

        samples = np.array([[8.0, 7.0], [9.0, 1.0], [8.0, 0.0], [5.0, 2.0], [2.0, 6.0]])
        one_order, one_distance = _minimum_distance_path(
            samples,
            number_initial_points=1,
            normalize_dimensions=False,
        )
        all_order, all_distance = _minimum_distance_path(
            samples,
            number_initial_points=None,
            normalize_dimensions=False,
            metric="minkowski",
            distance_options={"p": 2.0},
        )
        self.assertEqual(set(one_order), set(range(len(samples))))
        self.assertEqual(len(one_order), len(samples))
        self.assertAlmostEqual(float(one_distance[0]), 0.0, delta=1e-12)
        np.testing.assert_allclose(
            one_distance[1:],
            np.linalg.norm(np.diff(samples[one_order], axis=0), axis=1),
            rtol=0,
            atol=1e-12,
        )
        self.assertEqual(set(all_order), {0, 1, 2, 3, 4})
        self.assertEqual(len(all_order), 5)
        self.assertAlmostEqual(float(np.max(all_distance)), np.sqrt(37.0), delta=1e-12)
        self.assertAlmostEqual(float(all_distance[0]), 0.0, delta=1e-12)
        np.testing.assert_allclose(
            all_distance[1:],
            np.linalg.norm(np.diff(samples[all_order], axis=0), axis=1),
            rtol=0,
            atol=1e-12,
        )
        self.assertLess(np.max(all_distance), np.max(one_distance))


class UtilityTests(unittest.TestCase):
    def test_batch_csv_exact_id_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.csv"
            path.write_text("ID,ReferenceID,seed,grid\na,r,3,true\n", encoding="utf-8")
            cases = read_batch_cases(path)
        self.assertEqual(cases, (BatchCase("a", "r", {"seed": 3, "grid": True}),))

    def test_batch_csv_resource_limits(self) -> None:
        """Batch tables reject row and cell-text overflow before case parsing."""

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.csv"
            path.write_text("ID,ReferenceID\na,r\nb,r\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "1-row limit"):
                read_batch_cases(path, limits=InputLimits(maximum_rows=1))
            with self.assertRaisesRegex(ValueError, "character"):
                read_batch_cases(
                    path,
                    limits=InputLimits(maximum_string_length=1),
                )

    def test_headless_xray_and_plot(self) -> None:
        domain = XRayDomain(
            CircleEvaluator(),
            (
                DesignVariable("x", -1, 1, -0.2, 0.2),
                DesignVariable("y", -1, 1, -0.2, 0.2),
            ),
            (QuantityOfInterest("radius", upper=0.5),),
            desired_pairs=((0, 1),),
        )
        session = XRaySession(domain)
        projections = session.evaluate_projections(number_samples=20, rng=np.random.default_rng(1))
        self.assertEqual(projections[0].samples.shape, (20, 2))
        figure, axes = plt.subplots()
        self.addCleanup(plt.close, figure)
        artists = plot_box(axes, domain.solution_box)
        self.assertTrue(artists)
        vertices = np.vstack(
            [
                axes.transData.inverted().transform(
                    artist.get_transform().transform(artist.get_path().vertices)
                )
                for artist in artists
            ]
        )
        self.assertTrue(np.all(vertices >= [-0.2 - 1e-12, -0.2 - 1e-12]))
        self.assertTrue(np.all(vertices <= [0.2 + 1e-12, 0.2 + 1e-12]))
        for corner in ([-0.2, -0.2], [-0.2, 0.2], [0.2, -0.2], [0.2, 0.2]):
            self.assertTrue(
                np.any(np.all(np.isclose(vertices, corner, rtol=0, atol=1e-12), axis=1))
            )

    def _xray_session(self) -> XRaySession:
        domain = XRayDomain(
            CircleEvaluator(),
            (
                DesignVariable("x", -1, 1, -0.2, 0.2),
                DesignVariable("y", -1, 1, -0.2, 0.2),
            ),
            (QuantityOfInterest("radius", upper=0.5),),
            desired_pairs=((0, 1),),
        )
        return XRaySession(domain)

    def test_export_npz_contains_requirement_violated_and_evaluation_data(self) -> None:
        session = self._xray_session()
        projections = session.evaluate_projections(number_samples=25, rng=np.random.default_rng(2))
        with tempfile.TemporaryDirectory() as directory:
            path = session.export_npz(Path(directory) / "data.npz")
            with np.load(path) as archive:
                keys = set(archive.files)
                self.assertIn("projection_0_requirement_violated", keys)
                self.assertIn("projection_0_performance_deficit", keys)
                self.assertIn("design_variable_names", keys)
                self.assertIn("qoi_names", keys)
                np.testing.assert_array_equal(
                    archive["design_variable_names"], np.array(["x", "y"])
                )
                self.assertEqual(archive["projection_0_requirement_violated"].shape, (25,))
                self.assertEqual(archive["projection_0_performance_deficit"].shape, (25, 1))
                np.testing.assert_array_equal(
                    archive["projection_0_requirement_violated"],
                    projections[0].requirement_violated,
                )
                np.testing.assert_allclose(
                    archive["projection_0_performance_deficit"],
                    session.evaluation_data[0].performance_deficit,
                    rtol=0,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    archive["projection_0_samples"], projections[0].samples, rtol=0, atol=1e-12
                )

    def test_export_npz_contains_optimization_data_after_optimize(self) -> None:
        session = self._xray_session()
        options = BoxSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=1,
            number_samples=40,
            apply_leanness=LeannessPolicy.NEVER,
        )
        optimization = session.optimize(options=options, rng=np.random.default_rng(4))
        with tempfile.TemporaryDirectory() as directory:
            path = session.export_npz(Path(directory) / "data.npz")
            with np.load(path) as archive:
                self.assertIn("optimization_candidate_box", archive.files)
                self.assertEqual(
                    int(archive["optimization_number_iterations"]), len(optimization.iterations)
                )
                self.assertIn("optimization_phase", archive.files)
                self.assertIn("optimization_purity", archive.files)
                np.testing.assert_allclose(
                    archive["optimization_candidate_box"],
                    optimization.candidate_box.as_array(),
                    rtol=0,
                    atol=1e-12,
                )
                np.testing.assert_array_equal(
                    archive["optimization_phase"],
                    [str(item.phase) for item in optimization.iterations],
                )
                np.testing.assert_allclose(
                    archive["optimization_purity"],
                    [item.purity for item in optimization.iterations],
                    rtol=0,
                    atol=1e-12,
                )

    def test_export_results_table_writes_csv_with_classification(self) -> None:
        session = self._xray_session()
        projections = session.evaluate_projections(number_samples=15, rng=np.random.default_rng(5))
        with tempfile.TemporaryDirectory() as directory:
            path = session.export_results_table(Path(directory) / "results.csv")
            with path.open(encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
        header, body = rows[0], rows[1:]
        self.assertTrue(
            {"x", "y", "deficit_radius", "classification", "is_physically_feasible"}.issubset(
                header
            )
        )
        self.assertTrue(all(len(row) == len(header) for row in body))
        self.assertEqual(len(body), 15)
        expected_classification = [
            "Good" if is_good else "Bad" for is_good in projections[0].is_good
        ]
        self.assertEqual(
            [row[header.index("classification")] for row in body], expected_classification
        )
        self.assertTrue(set(row[header.index("classification")] for row in body) <= {"Good", "Bad"})

    def test_xray_export_limits_preserve_an_existing_destination(self) -> None:
        """Validate the row limit before opening or replacing the output file."""

        session = self._xray_session()
        session.evaluate_projections(number_samples=3, rng=np.random.default_rng(55))
        session.domain.resource_limits = XRayResourceLimits(maximum_output_rows=2)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "results.csv"
            target.write_text("prior\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "maximum_output_rows"):
                session.export_results_table(target)
            self.assertEqual(target.read_text(encoding="utf-8"), "prior\n")
            self.assertEqual(tuple(Path(directory).glob(".*.tmp")), ())

    def test_xray_resource_limits_reject_work_before_allocation(self) -> None:
        """Oversized plans fail before submitting any rows to the evaluator."""

        def reject_submission(samples: np.ndarray) -> DesignEvaluation:
            """Fail loudly if rejected projection work reaches the supplied function or object."""
            self.fail("preflight submitted evaluator rows")

        limits = XRayResourceLimits(
            maximum_samples_per_plot=10,
            maximum_total_projection_samples=12,
        )
        with self.assertRaisesRegex(ValueError, "number_samples_per_plot"):
            XRayDomain(
                reject_submission,
                (
                    DesignVariable("x", -1, 1, -0.2, 0.2),
                    DesignVariable("y", -1, 1, -0.2, 0.2),
                ),
                desired_pairs=((0, 1),),
                number_samples_per_plot=11,
                resource_limits=limits,
            )

        domain = XRayDomain(
            reject_submission,
            (
                DesignVariable("x", -1, 1, -0.2, 0.2),
                DesignVariable("y", -1, 1, -0.2, 0.2),
                DesignVariable("z", -1, 1, -0.2, 0.2),
            ),
            desired_pairs=((0, 1), (0, 2), (1, 2)),
            number_samples_per_plot=4,
            resource_limits=limits,
        )
        self.assertEqual(domain.validate_projection_workload(), 12)
        with self.assertRaisesRegex(ValueError, "projection samples"):
            XRaySession(domain).evaluate_projections(number_samples=5)

    def test_xray_work_plan_covers_evaluations_figures_memory_and_exports(self) -> None:
        """Initial and effective plans preserve work units and limit retained output."""

        domain = XRayDomain(
            CircleEvaluator(),
            (
                DesignVariable("x", -1, 1, -0.2, 0.2),
                DesignVariable("y", -1, 1, -0.2, 0.2),
                DesignVariable("z", -1, 1, -0.2, 0.2),
            ),
            (QuantityOfInterest("radius", upper=0.5),),
            desired_pairs=((0, 1), (0, 2)),
            number_samples_per_plot=4,
        )
        plan = domain.plan_workload()
        self.assertIsInstance(plan, XRayWorkPlan)
        self.assertEqual(plan.selected_pair_count, 2)
        self.assertEqual(plan.samples, 8)
        self.assertEqual(plan.evaluations, 8)
        self.assertEqual(plan.figures, 2)
        # Eight retained rows contain three float64 coordinates and one deficit.
        minimum_numeric_bytes = 8 * (3 + 1) * np.dtype(np.float64).itemsize
        self.assertGreaterEqual(plan.memory_bytes, minimum_numeric_bytes)
        self.assertEqual(plan.export_rows, 8)
        self.assertGreaterEqual(plan.export_bytes, minimum_numeric_bytes)
        self.assertEqual(dict(plan.as_mapping())["sample_count"], 8)
        session = XRaySession(domain)
        session.evaluate_projections(rng=np.random.default_rng(44))
        effective_plan = session.last_work_plan
        self.assertIsInstance(effective_plan, XRayWorkPlan)
        self.assertEqual(effective_plan.samples, 8)
        self.assertEqual(
            effective_plan.evaluations,
            sum(evaluation.performance_deficit.shape[0] for evaluation in session.evaluation_data),
        )
        self.assertEqual(effective_plan.figures, len(session.projections))
        self.assertEqual(effective_plan.export_rows, 8)
        retained_numeric_bytes = sum(
            evaluation.performance_deficit.nbytes + evaluation.physical_feasibility_deficit.nbytes
            for evaluation in session.evaluation_data
        )
        retained_projection_bytes = sum(
            projection.samples.nbytes
            + projection.score.nbytes
            + projection.is_good.nbytes
            + projection.is_feasible.nbytes
            + projection.requirement_violated.nbytes
            for projection in session.projections
        )
        self.assertEqual(effective_plan.retained_numeric_bytes, retained_numeric_bytes)
        self.assertGreaterEqual(
            effective_plan.memory_bytes, retained_numeric_bytes + retained_projection_bytes
        )
        self.assertGreaterEqual(effective_plan.memory_bytes, plan.memory_bytes)
        self.assertGreaterEqual(effective_plan.export_bytes, plan.export_bytes)
        domain.resource_limits = XRayResourceLimits(
            maximum_memory_estimate_bytes=minimum_numeric_bytes - 1
        )
        with self.assertRaisesRegex(ValueError, "allocation"):
            domain.plan_workload()
        domain.resource_limits = XRayResourceLimits(maximum_output_bytes=minimum_numeric_bytes - 1)
        with self.assertRaisesRegex(ValueError, "export"):
            domain.plan_workload()

    def test_xray_optimization_plan_preflights_schedule_and_memory(self) -> None:
        """Optimizer work is rejected before evaluator submission when it exceeds policy."""

        session = self._xray_session()
        plan = session.plan_optimization(
            BoxSsoOptions(
                maximum_exploration_iterations=2,
                maximum_consolidation_iterations=1,
                exploration_samples=(10, 20),
                consolidation_samples=30,
            )
        )
        self.assertEqual(plan.iterations, 3)
        self.assertEqual(plan.evaluations, 60)
        self.assertEqual(plan.largest_batch_size, 30)
        self.assertGreater(plan.memory_bytes, 0)
        self.assertFalse(plan.hard_deadline_enforced)

        session.domain.resource_limits = XRayResourceLimits(maximum_total_evaluations=59)
        with self.assertRaisesRegex(ValueError, "evaluator rows"):
            session.plan_optimization(
                BoxSsoOptions(
                    maximum_exploration_iterations=2,
                    maximum_consolidation_iterations=1,
                    exploration_samples=(10, 20),
                    consolidation_samples=30,
                )
            )

    def test_xray_limit_increases_require_reviewed_overrides(self) -> None:
        """Advanced increases need the exact confirmation and remain capped."""

        with self.assertRaisesRegex(ValueError, "trusted advanced override"):
            XRayResourceLimits(maximum_pairs=513)
        with self.assertRaisesRegex(ValueError, "confirmation text"):
            XRayResourceLimits().with_trusted_advanced_override(
                {"maximum_pairs": 513},
                confirmation="yes",
            )
        raised = XRayResourceLimits().with_trusted_advanced_override(
            {"maximum_pairs": 513},
            confirmation=XRayResourceLimits.TRUSTED_ADVANCED_CONFIRMATION,
        )
        self.assertEqual(raised.maximum_pairs, 513)
        with self.assertRaisesRegex(ValueError, "explicit destination"):
            raised.with_trusted_advanced_override(
                {"maximum_output_rows": 2_000_001},
                confirmation=XRayResourceLimits.TRUSTED_ADVANCED_CONFIRMATION,
            )
        with self.assertRaisesRegex(ValueError, "absolute cap"):
            raised.with_trusted_advanced_override(
                {"maximum_wall_time_seconds": 100_000.0},
                confirmation=XRayResourceLimits.TRUSTED_ADVANCED_CONFIRMATION,
            )

    def test_xray_projection_evaluation_is_cancellable_and_transactional(self) -> None:
        """Cancellation between pairs preserves prior results and reports progress."""

        from designopt.sso import XRayEvaluationCancelledError

        domain = XRayDomain(
            CircleEvaluator(),
            (
                DesignVariable("x", -1, 1, -0.2, 0.2),
                DesignVariable("y", -1, 1, -0.2, 0.2),
                DesignVariable("z", -1, 1, -0.2, 0.2),
            ),
            desired_pairs=((0, 1), (0, 2), (1, 2)),
        )
        session = XRaySession(domain)
        prior_projections = session.evaluate_projections(
            number_samples=2,
            rng=np.random.default_rng(7),
        )
        prior_evaluations = session.evaluation_data
        cancelled = False
        progress: list[tuple[int, int]] = []

        def record_progress(completed: int, total: int) -> None:
            nonlocal cancelled
            progress.append((completed, total))
            cancelled = True

        with self.assertRaises(XRayEvaluationCancelledError):
            session.evaluate_projections(
                number_samples=3,
                cancel_requested=lambda: cancelled,
                progress_callback=record_progress,
                rng=np.random.default_rng(8),
            )
        self.assertEqual(progress, [(1, 3)])
        self.assertIs(session.projections, prior_projections)
        self.assertIs(session.evaluation_data, prior_evaluations)

    def test_export_results_table_neutralizes_formula_like_headers(self) -> None:
        domain = XRayDomain(
            CircleEvaluator(),
            (
                DesignVariable("=external()", -1, 1, -0.2, 0.2),
                DesignVariable("@command", -1, 1, -0.2, 0.2),
            ),
            (QuantityOfInterest("+radius", upper=0.5),),
            desired_pairs=((0, 1),),
        )
        session = XRaySession(domain)
        session.evaluate_projections(number_samples=2, rng=np.random.default_rng(6))
        with tempfile.TemporaryDirectory() as directory:
            path = session.export_results_table(Path(directory) / "results.csv")
            with path.open(encoding="utf-8") as stream:
                header = next(csv.reader(stream))
        self.assertEqual(header[0], "'=external()")
        self.assertEqual(header[1], "'@command")
        self.assertEqual(header[2], "deficit_+radius")

    def test_spreadsheet_text_policy_covers_all_formula_prefixes_and_csv_round_trips(
        self,
    ) -> None:
        """Every dangerous prefix is escaped without corrupting ordinary Unicode comma-separated
        values (CSV) text.
        """

        dangerous = (
            "=formula()",
            "+command",
            "-1+2",
            "@name",
            "\tformula",
            "\rformula",
            "\nformula",
            "   =space-prefixed",
        )
        self.assertEqual(
            tuple(_spreadsheet_safe_text(value) for value in dangerous),
            tuple(f"'{value}" for value in dangerous),
        )
        safe = ("Δ-response", "comma,value", 'quoted "value"', "line\nbreak", " ordinary")
        self.assertEqual(tuple(_spreadsheet_safe_text(value) for value in safe), safe)

    def test_export_results_table_requires_evaluated_projections(self) -> None:
        session = self._xray_session()
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(RuntimeError, "evaluated projections"),
        ):
            session.export_results_table(Path(directory) / "results.csv")


if __name__ == "__main__":
    unittest.main()
