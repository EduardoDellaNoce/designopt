"""Test solution space optimization (SSO) budgets, strategies, geometry, and option behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np

from designopt.sso import (
    BoundingBoxRegion,
    Box,
    BoxSsoOptions,
    ComponentLayout,
    ComponentSsoOptions,
    ComponentTrimResult,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    DesignEvaluation,
    LeannessPolicy,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    SamplingControls,
    SamplingResult,
    ShapeSamplingControls,
    ShapeType,
    TrimmingOrderMode,
    component_trimming_component_choice,
    component_trimming_cost,
    component_trimming_optimal_choice,
    corner_removal_candidates,
    optimize_box,
    optimize_components,
    planar_trimming_candidates,
    plot_candidate_space_1d,
    plot_candidate_space_2d,
    plot_candidate_space_3d,
    postprocess_components,
    sample_all_feasible,
    sample_individual_feasible,
    sample_set_hit_and_run,
    trim_components,
)
from designopt.sso.regions.geometry import geometry_change


class CountingThresholdEvaluator:
    """Record batch sizes and label designs by their first coordinate."""

    def __init__(self, *, all_acceptable: bool = False) -> None:
        """Initialize an evaluator with optional all-acceptable performance."""

        self.all_acceptable = all_acceptable
        self.batch_sizes: list[int] = []

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return performance and physical deficits for one sample batch."""

        self.batch_sizes.append(samples.shape[0])
        performance = (
            np.full(samples.shape[0], -1.0) if self.all_acceptable else samples[:, 0] - 0.5
        )
        physical = samples[:, 0] - 0.5 if self.all_acceptable else np.full(samples.shape[0], -1.0)
        return DesignEvaluation(performance[:, None], physical[:, None])


class FixedComponentSampler:
    """Return repeatable evaluated and padding designs."""

    def __init__(self, *, padding: np.ndarray | None = None) -> None:
        """Store an optional fixed padding array."""

        self.padding = np.empty((0, 2)) if padding is None else padding

    def __call__(
        self,
        regions: Sequence[object],
        layout: ComponentLayout,
        number_samples: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Generate alternating accepted and rejected evaluated rows."""

        del regions, rng, controls
        base = np.array([[0.2, 0.2], [0.8, 0.8]])
        samples = np.resize(base, (number_samples, layout.dimension))
        return SamplingResult(samples, self.padding.copy(), number_samples, 1)


class RecordingComponentTrimmer:
    """Record trimming inputs while preserving all candidate regions."""

    def __init__(self) -> None:
        """Initialize empty call storage."""

        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def __call__(
        self,
        samples: object,
        is_viable: object,
        order: object,
        regions: Sequence[object],
        layout: ComponentLayout,
        **kwargs: object,
    ) -> ComponentTrimResult:
        """Record sample and viability arrays and return unchanged regions."""

        del order, layout, kwargs
        points = np.asarray(samples, dtype=float)
        viable = np.asarray(is_viable, dtype=bool)
        self.calls.append((points.copy(), viable.copy()))
        measures = np.asarray(
            [
                region.sampling_box.measure if region.measure is None else float(region.measure)
                for region in regions
            ]
        )
        return ComponentTrimResult(tuple(regions), measures, tuple(None for _ in regions))


class SsoOptionBehaviorTests(unittest.TestCase):
    """Verify derived option values and strict validation."""

    def test_function_budget_derives_complete_phase_batches(self) -> None:
        """Split evaluation budgets by phase and never count partial batches."""

        options = BoxSsoOptions(
            exploration_samples=10,
            consolidation_samples=20,
            maximum_function_evaluations=100,
        )
        self.assertEqual(options.phase_iterations(), (5, 2))

        options = BoxSsoOptions(
            exploration_samples=(10, 15),
            consolidation_samples=20,
            maximum_function_evaluations=100,
        )
        self.assertEqual(options.phase_iterations(), (3, 2))

    def test_total_iterations_allocate_missing_phase_limits(self) -> None:
        """A total alone splits evenly; one explicit phase limit leaves the rest to the other."""

        cases = (
            ({}, (20, 20)),
            ({"maximum_iterations": 9}, (4, 5)),
            ({"maximum_iterations": 12, "maximum_exploration_iterations": 8}, (8, 4)),
            ({"maximum_iterations": 12, "maximum_consolidation_iterations": 8}, (4, 8)),
            ({"maximum_exploration_iterations": 8, "maximum_consolidation_iterations": 4}, (8, 4)),
            (
                {
                    "maximum_iterations": 12,
                    "maximum_exploration_iterations": 8,
                    "maximum_consolidation_iterations": 4,
                },
                (8, 4),
            ),
            ({"maximum_exploration_iterations": 50}, (50, 0)),
        )
        for options, expected in cases:
            with self.subTest(options=options):
                self.assertEqual(BoxSsoOptions(**options).phase_iterations(), expected)  # type: ignore[arg-type]

    def test_total_iterations_that_conflict_with_other_limits_raise(self) -> None:
        """A total cannot disagree with explicit phase limits or share the budget allocation."""

        conflicts = (
            {
                "maximum_iterations": 2,
                "maximum_exploration_iterations": 8,
                "maximum_consolidation_iterations": 4,
            },
            {"maximum_iterations": 2, "maximum_exploration_iterations": 8},
            {"maximum_iterations": 2, "maximum_consolidation_iterations": 8},
            {"maximum_iterations": 10, "maximum_function_evaluations": 100},
            {
                "maximum_iterations": 10,
                "maximum_function_evaluations": 100,
                "maximum_exploration_iterations": 3,
            },
        )
        for options in conflicts:
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "maximum_iterations"),
            ):
                BoxSsoOptions(**options)  # type: ignore[arg-type]
        consistent = BoxSsoOptions(
            maximum_iterations=4,
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=1,
            maximum_function_evaluations=100,
        )
        self.assertEqual(consistent.phase_iterations(), (3, 1))

    def test_invalid_schedules_and_ranges_are_rejected(self) -> None:
        """Reject booleans, zero sample batches, and inverted adaptation ranges."""

        with self.assertRaisesRegex(ValueError, "number_samples"):
            BoxSsoOptions(number_samples=0)
        with self.assertRaisesRegex(ValueError, "number_samples"):
            BoxSsoOptions(number_samples=True)
        with self.assertRaisesRegex(ValueError, "growth_factor"):
            BoxSsoOptions(minimum_growth_factor=2.0, maximum_growth_factor=1.0)
        with self.assertRaisesRegex(ValueError, "minimum_padding"):
            ComponentSsoOptions(minimum_padding=(1, True))

    def test_option_spellings_normalize_to_behavioral_enums(self) -> None:
        """Public option spellings resolve to the requested leanness and shape policies."""

        compatible = BoxSsoOptions(
            apply_leanness="end-only",  # type: ignore[arg-type]
            trimming_order="low-to-high",  # type: ignore[arg-type]
        )
        self.assertIs(compatible.apply_leanness, LeannessPolicy.END_ONLY)
        self.assertIs(compatible.trimming_order, TrimmingOrderMode.LOW_TO_HIGH)
        component = ComponentSsoOptions(shape_type="simple")  # type: ignore[arg-type]
        self.assertIs(component.shape_type_exploration, ShapeType.SIMPLE)
        self.assertIs(component.shape_type_consolidation, ShapeType.SIMPLE)


class BoxBehaviorTests(unittest.TestCase):
    """Verify budget and final-leanness behavior for box solution space optimization (SSO)."""

    def test_budget_does_not_evaluate_a_partial_final_batch(self) -> None:
        """Stop when the remaining budget cannot fund the scheduled batch."""

        evaluator = CountingThresholdEvaluator()
        options = BoxSsoOptions(
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
            maximum_function_evaluations=10,
            number_samples=6,
            apply_leanness=LeannessPolicy.NEVER,
        )
        result = optimize_box(
            evaluator,
            Box(np.array([0.0]), np.array([1.0])),
            Box(np.array([0.0]), np.array([1.0])),
            options=options,
            rng=np.random.default_rng(1),
        )
        self.assertEqual(evaluator.batch_sizes, [6])
        self.assertEqual([item.number_evaluated_samples for item in result.iterations], [6])

    def test_end_only_leanness_uses_early_final_consolidation_sample(self) -> None:
        """Apply final leanness even when purity ends consolidation early."""

        evaluator = CountingThresholdEvaluator(all_acceptable=True)

        def sampler(
            box: Box,
            number_samples: int,
            rng: np.random.Generator,
        ) -> np.ndarray:
            """Return one useful and one non-useful point."""

            del box, number_samples, rng
            return np.array([[0.2], [0.8]])

        options = BoxSsoOptions(
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=4,
            fixed_consolidation_iterations=False,
            number_samples=2,
            sampler=sampler,
            apply_leanness=LeannessPolicy.END_ONLY,
        )
        result = optimize_box(
            evaluator,
            Box(np.array([0.0]), np.array([1.0])),
            Box(np.array([0.0]), np.array([1.0])),
            options=options,
        )
        self.assertEqual(len(result.iterations), 1)
        self.assertLess(result.candidate_box.upper[0], 1.0)
        np.testing.assert_array_equal(
            result.candidate_box.classify([[0.2], [0.8]])[0], [True, False]
        )

    def test_sampling_order_and_trimming_callbacks_are_used(self) -> None:
        """Route the box iteration through each configured strategy function."""

        def sampler(
            box: Box,
            number_samples: int,
            rng: np.random.Generator,
        ) -> np.ndarray:
            """Return a repeatable mixed-performance sample."""

            del box, number_samples, rng
            return np.array([[0.2], [0.8]])

        def orderer(
            is_exclude: object,
            score: object,
            *,
            mode: object,
            rng: np.random.Generator,
        ) -> np.ndarray:
            """Return the controlled rejected row as the trimming target."""

            del is_exclude, score, mode, rng
            return np.array([[1]])

        def trimmer(
            samples: object,
            is_viable: object,
            order: object,
            candidate_box: Box,
            **kwargs: object,
        ) -> tuple[Box, float]:
            """Return a smaller box from the retained row to expose trimmer forwarding."""

            del candidate_box, kwargs
            points = np.asarray(samples)
            viable = np.asarray(is_viable, dtype=bool)
            np.testing.assert_allclose(points, [[0.2], [0.8]], atol=1e-12)
            np.testing.assert_array_equal(viable, [True, False])
            np.testing.assert_array_equal(order, [[1]])
            upper = 2 * float(points[viable, 0].max())
            return Box([0.0], [upper]), upper

        result = optimize_box(
            CountingThresholdEvaluator(),
            Box(np.array([0.0]), np.array([1.0])),
            Box(np.array([0.0]), np.array([1.0])),
            options=BoxSsoOptions(
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                number_samples=2,
                sampler=sampler,
                trimming_orderer=orderer,  # type: ignore[arg-type]
                trimmer=trimmer,  # type: ignore[arg-type]
                apply_leanness=LeannessPolicy.NEVER,
            ),
        )
        np.testing.assert_allclose(result.candidate_box.as_array(), [[0.0], [0.4]], atol=1e-12)


class ComponentBehaviorTests(unittest.TestCase):
    """Verify component growth, padding, reuse, shape, and leanness semantics."""

    def setUp(self) -> None:
        """Create a two-component unit design problem."""

        self.domain = Box(np.zeros(2), np.ones(2))
        self.layout = ComponentLayout((np.array([0]), np.array([1])), 2)
        self.initial = Box(np.zeros(2), np.ones(2))

    def test_previous_evaluations_are_reused_without_reevaluation(self) -> None:
        """Combine prior labels for trimming while evaluating only new rows."""

        evaluator = CountingThresholdEvaluator()
        trimmer = RecordingComponentTrimmer()
        options = ComponentSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=1,
            number_samples=2,
            candidate_sampler=FixedComponentSampler(),
            trimmer=trimmer,
            reuse_previous_samples=True,
            use_shape_samples_exploration=False,
            use_shape_samples_consolidation=False,
            apply_leanness=LeannessPolicy.NEVER,
        )
        result = optimize_components(
            evaluator,
            self.initial,
            self.domain,
            self.layout,
            options=options,
        )
        self.assertEqual(sum(evaluator.batch_sizes), 4)
        self.assertTrue(trimmer.calls)
        self.assertTrue(any(points.shape[0] == 4 for points, _ in trimmer.calls))
        for points, viable in trimmer.calls:
            self.assertTrue(np.all(self.domain.classify(points)[0]))
            np.testing.assert_array_equal(viable, points[:, 0] <= 0.5)
            self.assertEqual(np.count_nonzero(viable) * 2, len(points))
        self.assertEqual([item.number_evaluated_samples for item in result.iterations], [2, 2])

    def test_region_owned_proposals_and_optimal_pass_selection_are_used(self) -> None:
        """A configured selector distinguishes two valid complete pass geometries."""

        class FixedCutRegion(PlanarRegion):
            """Return one of two known boundaries according to the rejected row."""

            def propose_trimming(
                self, samples: object, remove_index: int, is_keep: object
            ) -> tuple[np.ndarray, tuple[PlanarCut, ...]]:
                """Keep literal anchors and exclude both requested outer rows."""
                del is_keep
                boundary = 0.6 if remove_index == 2 else 0.7
                points = np.asarray(samples)
                cut = PlanarCut([boundary], [-1.0], [1.0])
                return (points[:, 0] > boundary)[:, None], (cut,)

        for retain_large in (False, True):

            def optimal(
                incumbent: ComponentTrimResult | None,
                candidate: ComponentTrimResult,
                *,
                prefer_large: bool = retain_large,
            ) -> bool:
                """Select the requested side of the literal 0.65 witness."""
                contains = bool(candidate.regions[0].classify([[0.65]]).is_inside[0])
                return incumbent is None or contains == prefer_large

            result = trim_components(
                [[0.1], [0.3], [0.8], [0.9]],
                [True, True, False, False],
                [[2, 3], [3, 2]],
                (FixedCutRegion(Box([0], [1])),),
                ComponentLayout(([0],), 1),
                optimal_choice=optimal,
                passes="single",
            )
            np.testing.assert_array_equal(
                result.regions[0]
                .classify([[0.1], [0.3], [0.65], [0.8]], include_bounding_box=False)
                .is_inside,
                [True, True, retain_large, False],
            )

    def test_padding_is_bounded_supplemented_and_passed_to_trimming(self) -> None:
        """Supplement retained padding within the requested hard maximum."""

        trimmer = RecordingComponentTrimmer()
        padding = np.array([[0.1, 0.9], [0.9, 0.1]])
        options = ComponentSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            number_samples=2,
            minimum_padding=3,
            maximum_padding=3,
            candidate_sampler=FixedComponentSampler(padding=padding),
            trimmer=trimmer,
            use_shape_samples_exploration=False,
            apply_leanness=LeannessPolicy.NEVER,
        )
        result = optimize_components(
            CountingThresholdEvaluator(),
            self.initial,
            self.domain,
            self.layout,
            options=options,
            rng=np.random.default_rng(2),
        )
        self.assertEqual(trimmer.calls[0][0].shape[0], 5)
        self.assertFalse(np.any(trimmer.calls[0][1][-3:]))
        self.assertEqual(result.iterations[0].number_padding_samples_generated, 3)
        self.assertEqual(result.iterations[0].number_padding_samples_used, 3)
        metrics = postprocess_components(result)
        np.testing.assert_array_equal(metrics.generated_padding, [3])
        np.testing.assert_array_equal(metrics.used_padding, [3])
        np.testing.assert_allclose(metrics.padding_ratio, [0.6])

    def test_component_adaptive_growth_uses_the_supplied_factor(self) -> None:
        """The supplied half-factor reduces the next exploration growth rate from 0.1 to 0.05."""

        adaptation_calls: list[float] = []

        def halve_growth(
            purity: float,
            target: float,
            dimension: int,
            acceptable_fraction: float,
        ) -> float:
            """Return a repeatable growth factor and record the purity."""

            del target, dimension, acceptable_fraction
            adaptation_calls.append(purity)
            return 0.5

        options = ComponentSsoOptions(
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=0,
            number_samples=2,
            growth_rate=0.1,
            growth_adaptation=halve_growth,
            candidate_sampler=FixedComponentSampler(),
            trimmer=RecordingComponentTrimmer(),
            use_shape_samples_exploration=False,
            apply_leanness=LeannessPolicy.NEVER,
        )
        result = optimize_components(
            CountingThresholdEvaluator(),
            self.initial,
            self.domain,
            self.layout,
            options=options,
        )
        self.assertTrue(adaptation_calls)
        self.assertTrue(all(0 <= value <= 1 for value in adaptation_calls))
        self.assertAlmostEqual(result.iterations[1].growth_rate, 0.05)

    def test_component_exploration_converges_at_configured_tolerance(self) -> None:
        """Controlled geometry and purity terminate exploration before its iteration cap."""

        early = ComponentSsoOptions(
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
            fixed_exploration_iterations=False,
            exploration_geometry_tolerance=1e9,
            exploration_purity=0.5,
            number_samples=2,
            candidate_sampler=FixedComponentSampler(),
            trimmer=RecordingComponentTrimmer(),
            use_shape_samples_exploration=False,
            apply_leanness=LeannessPolicy.NEVER,
        )
        early_result = optimize_components(
            CountingThresholdEvaluator(),
            self.initial,
            self.domain,
            self.layout,
            options=early,
        )
        self.assertEqual(len(early_result.iterations), 1)

    def test_component_exploration_convergence_is_origin_independent(self) -> None:
        """Equivalent local bound movement has the same convergence ratio after translation."""

        prior = Box(np.array([0.0, 0.0]), np.array([8.0, 16.0]))
        current = Box(np.array([1.0, 2.0]), np.array([7.0, 14.0]))
        translation = np.array([1e15, -1e15])
        translated_prior = Box(prior.lower + translation, prior.upper + translation)
        translated_current = Box(current.lower + translation, current.upper + translation)

        local_change = geometry_change(
            BoundingBoxRegion(prior, prior), BoundingBoxRegion(prior, current)
        )
        translated_change = geometry_change(
            BoundingBoxRegion(translated_prior, translated_prior),
            BoundingBoxRegion(translated_prior, translated_current),
        )
        self.assertAlmostEqual(local_change, 0.125, places=10)
        self.assertAlmostEqual(translated_change, 0.125, places=10)

    def test_shape_flags_and_final_component_leanness_are_effective(self) -> None:
        """Include shape points in construction without protecting them in final leanness."""

        trimmer = RecordingComponentTrimmer()

        def shape_sampler(
            regions: Sequence[object],
            layout: ComponentLayout,
            sampling_box: Box,
            shape_type: ShapeType,
            rng: np.random.Generator,
            *,
            controls: ShapeSamplingControls,
        ) -> SamplingResult:
            """Return one repeatable shape-defining design without sampling work."""

            del regions, layout, sampling_box, shape_type, rng, controls
            return SamplingResult(np.array([[0.4, 0.4]]), np.empty((0, 2)), 0, 0)

        options = ComponentSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=1,
            fixed_consolidation_iterations=False,
            number_samples=2,
            candidate_sampler=FixedComponentSampler(),
            shape_sampler=shape_sampler,
            shape_samples_useful_exploration=True,
            use_shape_samples_consolidation=False,
            trimmer=trimmer,
            apply_leanness=LeannessPolicy.END_ONLY,
        )
        result = optimize_components(
            CountingThresholdEvaluator(all_acceptable=True),
            self.initial,
            self.domain,
            self.layout,
            options=options,
        )
        self.assertEqual(result.iterations[0].number_shape_samples_used, 1)
        self.assertTrue(any(call[0].shape[0] == 3 for call in trimmer.calls))
        for points, viable in trimmer.calls:
            self.assertTrue(np.all(self.domain.classify(points)[0]))
            np.testing.assert_array_equal(viable, points[:, 0] <= 0.5)
        # Final leanness always runs component_trimming_leanness rather than the
        # configured trimming operation to apply leanness.  The
        # evaluated useful sample is protected, while shape samples only
        # participate in intermediate construction.
        points = np.array([[0.2, 0.2], [0.8, 0.8]])
        inside = np.ones(points.shape[0], dtype=bool)
        for region, indices in zip(result.candidate_regions, self.layout.indices, strict=True):
            inside &= region.classify(points[:, indices]).is_inside  # type: ignore[attr-defined]
        np.testing.assert_array_equal(inside, np.array([True, False]))

    def test_individual_sampler_returns_finite_padding_in_layout_order(self) -> None:
        """Assemble full padding designs for noncontiguous component indices."""

        layout = ComponentLayout((np.array([2, 0]), np.array([1])), 3)
        regions = (
            BoundingBoxRegion(
                Box(np.zeros(2), np.ones(2)),
                Box(np.zeros(2), np.array([0.2, 0.3])),
                sampling_box_slack=1.0,
            ),
            BoundingBoxRegion(
                Box(np.zeros(1), np.ones(1)),
                Box(np.array([0.4]), np.array([0.6])),
                sampling_box_slack=1.0,
            ),
        )
        sampled = sample_individual_feasible(
            regions,
            layout,
            12,
            np.random.default_rng(8),
            controls=SamplingControls(maximum_padding=None),
        )
        self.assertTrue(np.all(sampled.samples[:, 2] <= 0.2))
        self.assertTrue(np.all(sampled.samples[:, 0] <= 0.3))
        self.assertTrue(np.all((sampled.samples[:, 1] >= 0.4) & (sampled.samples[:, 1] <= 0.6)))
        self.assertGreater(sampled.padding_samples.shape[0], 0)
        self.assertTrue(np.all(np.isfinite(sampled.padding_samples)))

    def test_individual_sampler_can_preserve_an_explicit_partial_partition(self) -> None:
        """The opt-out retains unassigned columns as unavailable not-a-number (NaN) values."""

        layout = ComponentLayout((np.array([0]),), 2, require_complete=False)
        region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
        with self.assertRaisesRegex(ValueError, "complete zero-based partition"):
            sample_individual_feasible(
                (region,),
                layout,
                3,
                np.random.default_rng(1),
            )
        sampled = sample_individual_feasible(
            (region,),
            layout,
            3,
            np.random.default_rng(1),
            require_complete_component_partition=False,
        )
        self.assertTrue(np.all(np.isfinite(sampled.samples[:, 0])))
        self.assertTrue(np.all(np.isnan(sampled.samples[:, 1])))

    def test_feasible_sampler_families_use_the_supplied_base_sampler(self) -> None:
        """Both feasible sampler families retain the controlled three-quarter point.

        Repeated interior points make sampler forwarding visible without random-draw assumptions.
        """
        region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
        layout = ComponentLayout((np.array([0]),), 1)
        base_calls: list[int] = []

        def base_sampler(
            box: Box,
            count: int,
            rng: np.random.Generator,
        ) -> np.ndarray:
            """Repeat the three-quarter point so the forwarded sampler is observable."""

            base_calls.append(count)
            del rng
            return np.broadcast_to(box.lower + 0.75 * box.lengths, (count, box.dimension)).copy()

        all_result = sample_all_feasible(
            (region,),
            layout,
            4,
            np.random.default_rng(1),
            controls=SamplingControls(maximum_evaluations=4, maximum_padding=0),
            sample_design_space=True,
            sampler=base_sampler,
        )
        individual_result = sample_individual_feasible(
            (region,),
            layout,
            4,
            np.random.default_rng(2),
            controls=SamplingControls(maximum_evaluations=4, maximum_padding=0),
            sample_design_space=True,
            sampler=base_sampler,
        )
        self.assertEqual(all_result.samples.shape, (4, 1))
        self.assertEqual(individual_result.samples.shape, (4, 1))
        np.testing.assert_allclose(all_result.samples, 0.75, rtol=0, atol=1e-12)
        np.testing.assert_allclose(individual_result.samples, 0.75, rtol=0, atol=1e-12)
        self.assertTrue(base_calls)

    def test_hit_and_run_uses_supplied_direction_boundary_and_selection(self) -> None:
        """Selected hit-and-run points remain feasible under the supplied chord and selection rules.

        The containing interval gives an analytic chord. Callback observations identify the supplied
        refinement depth and candidate pool size without requiring internal invocation counts.
        """
        region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
        layout = ComponentLayout((np.array([0]),), 1)
        base_calls: list[int] = []

        def base_sampler(
            box: Box,
            count: int,
            rng: np.random.Generator,
        ) -> np.ndarray:
            """Repeat the three-quarter point so the forwarded sampler is observable."""

            base_calls.append(count)
            del rng
            return np.broadcast_to(box.lower + 0.75 * box.lengths, (count, box.dimension)).copy()

        selection_calls: list[int] = []
        boundary_calls: list[int] = []

        def boundary(
            candidate: object,
            current: np.ndarray,
            direction: np.ndarray,
            box: Box,
            steps: int,
        ) -> tuple[float, float]:
            """Return the containing box chord and record refinement options."""

            del candidate
            boundary_calls.append(steps)
            with np.errstate(divide="ignore"):
                first = np.where(
                    direction > 0,
                    (box.lower - current) / direction,
                    (box.upper - current) / direction,
                )
                second = np.where(
                    direction > 0,
                    (box.upper - current) / direction,
                    (box.lower - current) / direction,
                )
            return float(np.max(first)), float(np.min(second))

        def selection(
            reference: np.ndarray,
            candidates: np.ndarray,
            count: int,
            rng: np.random.Generator,
        ) -> np.ndarray:
            """Select the leading candidate rows and record their pool size."""

            del reference, rng
            selection_calls.append(candidates.shape[0])
            return np.arange(count)

        hit_result = sample_set_hit_and_run(
            (region,),
            layout,
            4,
            np.random.default_rng(3),
            number_candidate_samples=8,
            boundary_refinement_steps=5,
            boundary_locator=boundary,  # type: ignore[arg-type]
            sampler=base_sampler,
            selection_strategy=selection,
            sample_design_space=True,
        )
        self.assertEqual(hit_result.samples.shape, (4, 1))
        self.assertTrue(region.classify(hit_result.samples).is_inside.all())
        self.assertTrue(selection_calls)
        self.assertEqual(set(selection_calls), {8})
        self.assertTrue(boundary_calls)
        self.assertTrue(all(value == 5 for value in boundary_calls))
        self.assertTrue(base_calls)

    def test_hit_and_run_accepts_scoped_line_search_and_distance_options(self) -> None:
        """Scoped refinement and distance choices return the requested feasible sample rows."""
        region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
        layout = ComponentLayout((np.array([0]),), 1)
        base_calls: list[int] = []

        def base_sampler(
            box: Box,
            count: int,
            rng: np.random.Generator,
        ) -> np.ndarray:
            """Repeat the three-quarter point so the forwarded sampler is observable."""

            base_calls.append(count)
            del rng
            return np.broadcast_to(box.lower + 0.75 * box.lengths, (count, box.dimension)).copy()

        configured_hit_result = sample_set_hit_and_run(
            (region,),
            layout,
            3,
            np.random.default_rng(4),
            number_candidate_samples=6,
            boundary_refinement_steps=4,
            selection_distance_options={
                "NormalizeDimensions": False,
                "Distance": "cityblock",
            },
            sampler=base_sampler,
        )
        self.assertEqual(configured_hit_result.samples.shape, (3, 1))
        self.assertTrue(region.classify(configured_hit_result.samples).is_inside.all())
        self.assertTrue(base_calls)

    def test_minimum_purity_rolls_back_and_factory_is_injected(self) -> None:
        """Discard low-purity growth and retain the factory's configured seed geometry."""

        class EnvelopeRegion(PlanarRegion):
            """Initialize a starting region with explicit bounds for the rollback test."""

            def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
                """Use a fixed feasible seed envelope around the input point."""

                del initial_box
                return super().initialize_from_box(Box([0.4], [0.6]))

        def low_purity_sampler(
            regions: Sequence[object],
            layout: ComponentLayout,
            number_samples: int,
            rng: np.random.Generator,
            *,
            controls: SamplingControls,
        ) -> SamplingResult:
            """Return one acceptable design and nine rejected designs."""

            del regions, layout, number_samples, rng, controls
            samples = np.full((10, 2), 0.55)
            samples[0] = 0.45
            return SamplingResult(samples, np.empty((0, 2)), 10, 1)

        trimmer = RecordingComponentTrimmer()
        result = optimize_components(
            CountingThresholdEvaluator(),
            np.full(2, 0.5),
            self.domain,
            self.layout,
            options=ComponentSsoOptions(
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                number_samples=10,
                minimum_purity_reset=0.2,
                candidate_factories=EnvelopeRegion,
                candidate_sampler=low_purity_sampler,
                trimmer=trimmer,
                use_shape_samples_exploration=False,
                apply_leanness=LeannessPolicy.NEVER,
            ),
        )
        self.assertAlmostEqual(result.iterations[0].purity, 0.1)
        for region in result.candidate_regions:
            np.testing.assert_allclose(region.sampling_box.as_array(), [[0.4], [0.6]], atol=1e-12)


class CandidatePlotBehaviorTests(unittest.TestCase):
    """Verify explicit 1D, 2D, and 3D candidate-space plotting entry points."""

    def setUp(self) -> None:
        """Remember figures owned by the caller before this plotting test."""
        self.existing_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close only figures created by this plotting test.

        Cleanup performed after a test is teardown. Preserve earlier caller figures so this test
        does not alter unrelated state.
        """

        for number in set(plt.get_fignums()) - self.existing_figures:
            plt.close(number)

    def test_candidate_plots_support_step_size_and_fixed_variables(self) -> None:
        """Render slices of a three-dimensional region with supplied plot options."""

        region = PlanarRegion(
            Box(np.zeros(3), np.ones(3)), cuts=(PlanarCut([0.1, 0, 0], [1, 0, -1], [1, 1, 1]),)
        )
        _, axes_1d = plt.subplots()
        one = plot_candidate_space_1d(
            axes_1d,
            region,
            step_size=0.25,
            fixed_variables=np.array([np.nan, 0.5, 0.5]),
        )
        _, axes_2d = plt.subplots()
        two = plot_candidate_space_2d(
            axes_2d,
            region,
            step_size=0.25,
            fixed_variables=np.array([np.nan, np.nan, 0.5]),
        )
        figure = plt.figure()
        axes_3d = figure.add_subplot(projection="3d")
        three = plot_candidate_space_3d(axes_3d, region, step_size=0.5)
        self.assertTrue(one)
        displayed = np.concatenate([artist.get_xdata() for artist in one])
        self.assertTrue(np.all((displayed >= 0.5) & (displayed <= 1.0)))
        self.assertLessEqual(abs(displayed.min() - 0.5), 0.25 + 1e-12)
        np.testing.assert_allclose(displayed.max(), 1.0, atol=1e-12)
        finer = plot_candidate_space_1d(
            axes_1d, region, step_size=0.1, fixed_variables=[np.nan, 0.5, 0.5]
        )
        finer_displayed = np.concatenate([artist.get_xdata() for artist in finer])
        self.assertLessEqual(abs(finer_displayed.min() - 0.5), 0.1 + 1e-12)
        self.assertLessEqual(abs(finer_displayed.min() - 0.5), abs(displayed.min() - 0.5))
        np.testing.assert_allclose(finer_displayed.max(), 1.0, atol=1e-12)
        self.assertIsNotNone(two)
        paths = two.get_paths()
        self.assertTrue(paths)
        contour = np.concatenate([path.vertices for path in paths])
        # Grid interpolation may displace a binary-classification boundary by up to one step.
        self.assertTrue(np.all(np.abs(contour[:, 0] - 0.5) <= 0.25 + 1e-12))
        np.testing.assert_allclose([contour[:, 1].min(), contour[:, 1].max()], [0, 1], atol=1e-12)
        self.assertGreater(len(three), 0)
        figure.canvas.draw()
        projected = np.concatenate(
            [path.vertices for artist in three for path in artist.get_paths()]
        )
        from mpl_toolkits.mplot3d import proj3d

        corners = np.array([[x, y, z] for x in (0.5, 1.0) for y in (0.0, 1.0) for z in (0.0, 0.5)])
        x, y, _ = proj3d.proj_transform(*corners.T, axes_3d.get_proj())
        expected = np.column_stack((x, y))
        np.testing.assert_allclose(projected.min(axis=0), expected.min(axis=0), atol=1e-10)
        np.testing.assert_allclose(projected.max(axis=0), expected.max(axis=0), atol=1e-10)
        for point in expected:
            self.assertTrue(np.any(np.all(np.isclose(projected, point, atol=1e-10), axis=1)))


class LowLevelTrimmingOptionTests(unittest.TestCase):
    """Verify the standalone trimming methods and selection-criteria surfaces."""

    def test_planar_reference_choices_apply_keep_only_slack(self) -> None:
        """Each reference policy changes target removal when slack uses only retained rows.

        All-row evidence limits the boundary displacement. With zero tolerance, it can retain the
        rejected boundary row; keep-only evidence permits a cut that removes that row.
        """
        points = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        keep = np.array([False, False, True, True, True])
        for reference in ("all", "keep", "boundary", "boundary-center", "center"):
            removal, cuts = planar_trimming_candidates(
                points,
                0,
                keep,
                reference_designs=reference,
                trimming_slack=0.25,
                consider_only_keep_in_slack=False,
                normalize_variables=False,
                tolerance=0.0,
            )
            self.assertEqual(removal.shape, (5, len(cuts)))
            self.assertGreater(len(cuts), 0)
            # With zero tolerance, all-row slack keeps the rejected boundary row.
            np.testing.assert_array_equal(removal[0], False)
            keep_only, _ = planar_trimming_candidates(
                points,
                0,
                keep,
                reference_designs=reference,
                trimming_slack=0.25,
                consider_only_keep_in_slack=True,
                normalize_variables=False,
                tolerance=0.0,
            )
            self.assertTrue(np.any(keep_only[0]))

    def test_corner_modes_and_keep_only_slack_control_target_removal(self) -> None:
        """All orthants and the away-only choice expose their different removal geometry.

        A two-dimensional box has four orthant directions. Restricting slack evidence to kept rows
        lets the away-only proposal remove the controlled rejected point.
        """
        points = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        keep = np.array([False, False, True, True, True])
        all_removal, all_cuts = corner_removal_candidates(
            points,
            1,
            keep,
            corners_to_test="all",
            use_vectorized_operations=False,
        )
        away_removal, away_cuts = corner_removal_candidates(
            points,
            1,
            keep,
            corners_to_test="away",
            normalize_variables=False,
            consider_only_keep_in_slack=False,
            use_vectorized_operations=True,
        )
        self.assertEqual(all_removal.shape, (5, 4))
        self.assertEqual(len(all_cuts), 4)
        self.assertEqual(away_removal.shape, (5, 1))
        self.assertEqual(len(away_cuts), 1)
        self.assertTrue(np.any(all_removal[1]))
        self.assertFalse(away_removal[1, 0])
        keep_only_corner, _ = corner_removal_candidates(
            points, 1, keep, corners_to_test="away", consider_only_keep_in_slack=True
        )
        self.assertTrue(keep_only_corner[1, 0])

    def test_vectorized_corner_masks_match_scalar_membership(self) -> None:
        """Vectorized and scalar corner calculations describe the same removed row sets."""
        points = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        keep = np.array([False, False, True, True, True])
        all_removal, _ = corner_removal_candidates(
            points,
            1,
            keep,
            corners_to_test="all",
            use_vectorized_operations=False,
        )
        vectorized, _ = corner_removal_candidates(
            points, 1, keep, corners_to_test="all", use_vectorized_operations=True
        )
        self.assertEqual(
            {tuple(column) for column in all_removal.T}, {tuple(column) for column in vectorized.T}
        )

    def test_one_dimensional_planar_slack_changes_the_retained_interval(self) -> None:
        """Zero slack retains only the kept endpoint.

        Half slack also retains the three-quarter probe.

        Slack interpolates the separator between the rejected zero and retained one.
        """
        for slack, expected in ((0.0, [False, False]), (0.5, [False, True])):
            _, candidates = planar_trimming_candidates(
                [[0.0], [1.0]],
                0,
                [False, True],
                reference_designs="keep",
                trimming_slack=slack,
                normalize_variables=False,
                tolerance=0.0,
            )
            probe = PlanarRegion(Box([0], [1]), cuts=candidates)
            np.testing.assert_array_equal(
                probe.classify([[0.0], [0.75]], include_bounding_box=False).is_inside, expected
            )

    def test_cost_criterion_breaks_ties_between_trimming_proposals(self) -> None:
        """The cost selector returns the zero-based index of the preferred trimming proposal."""

        points = np.array([[0.0], [1.0], [2.0], [3.0]])
        viable = np.array([True, True, False, False])
        excluded = ~viable
        inside = np.ones(4, dtype=bool)
        removal = np.array([[False, False], [False, True], [True, True], [False, True]])
        self.assertEqual(
            component_trimming_cost(
                points,
                viable,
                excluded,
                inside,
                inside,
                removal,
            ),
            0,
        )
        self.assertEqual(
            component_trimming_cost(
                points,
                viable,
                excluded,
                inside,
                inside,
                removal,
                selection_criteria=("NumberExclude",),
            ),
            1,
        )

    def test_component_choice_prefers_preserved_viable_rows(self) -> None:
        """Component selection favors retaining viable rows before exclusion count."""

        points = np.array([[0.0], [1.0], [2.0], [3.0]])
        viable = np.array([True, True, False, False])
        excluded = ~viable
        removal = np.array([[False, False], [False, True], [True, True], [False, True]])
        inside_components = np.ones((4, 2), dtype=bool)
        self.assertEqual(
            component_trimming_component_choice(
                points,
                (np.array([0]), np.array([0])),
                viable,
                excluded,
                inside_components,
                removal,
            ),
            0,
        )

    def test_complete_pass_choice_prefers_preserved_viable_rows(self) -> None:
        """Complete pass selection ranks retained viable evidence."""

        points = np.array([[0.0], [1.0], [2.0], [3.0]])
        viable = np.array([True, True, False, False])
        excluded = ~viable
        inside = np.ones(4, dtype=bool)
        complete_passes = (
            np.column_stack((inside, np.array([True, True, False, True]))),
            np.column_stack((inside, np.array([True, False, False, False]))),
        )
        self.assertEqual(
            component_trimming_optimal_choice(
                points,
                (np.array([0]), np.array([0])),
                viable,
                excluded,
                complete_passes,
            ),
            0,
        )

    def test_candidate_region_constructor_options_are_behavioral(self) -> None:
        """Candidate-space numerical, growth, scoring, and pruning options are retained."""

        bounds = Box(np.zeros(2), np.ones(2))
        square = np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]])
        hull = ConvexHullRegion.fit(
            bounds,
            square,
            np.ones(4, dtype=bool),
            sampling_box_slack=0.5,
            normalize_variables=True,
            normalize_growth_direction=True,
        )
        np.testing.assert_allclose(hull.sampling_box.lower, [0.2, 0.2])
        np.testing.assert_allclose(hull.sampling_box.upper, [0.8, 0.8])
        self.assertGreaterEqual(hull.expanded(0.05).measure, hull.measure)

        definition = RegionDefinition(square, np.ones(4, dtype=bool))
        planar = PlanarRegion(
            bounds,
            (PlanarCut(np.array([0.2, 0.2]), np.ones(2), np.ones(2)),),
            definition,
            measure_samples=64,
            normalize_growth_direction=False,
            check_redundant_trimming_growth=True,
            check_redundant_trimming_update=False,
            check_duplicate_points_growth=True,
            check_duplicate_points_update=False,
            check_redundancy_cadence=2,
            perform_detailed_redundancy_check=False,
            measure_estimation_factor=2,
            redundancy_digit_rounding_tolerance=8,
            growth_direction_type="away-from-center",
            compute_variant_score=True,
        )
        outside_domain = planar.classify(
            np.array([[1.2, 1.2]]),
            include_bounding_box=False,
            distance_to_plane_tolerance=0.0,
        )
        self.assertFalse(outside_domain.is_inside[0])
        grown_planar = planar.expanded(0.05)
        self.assertEqual(grown_planar.growth_direction_type, "away-from-center")
        probe = [[0.18, 0.2], [0.1, 0.1], [0.8, 0.8]]
        np.testing.assert_array_equal(planar.classify(probe).is_inside, [False, False, True])
        np.testing.assert_array_equal(grown_planar.classify(probe).is_inside, [True, False, True])

        for growth_type in (
            "proportional",
            "isotropic",
            "corner-direction",
            "diagonal",
        ):
            corner = CornerRemovalRegion(
                bounds,
                (CornerCut(np.array([0.8, 0.8]), np.array([True, True])),),
                definition,
                measure_samples=64,
                sampling_bounds=Box(np.full(2, 0.1), np.full(2, 0.9)),
                detach_tolerance=1e-12,
                include_anchors_in_shape_definition=True,
                normalize_growth_direction=True,
                growth_direction_type=growth_type,
                check_redundant_trimming_growth=True,
                check_redundant_trimming_update=False,
                check_duplicate_points_growth=True,
                check_duplicate_points_update=False,
                check_redundancy_cadence=2,
                redundancy_batch_size=8,
                perform_detailed_redundancy_check=False,
                measure_estimation_factor=2,
                use_3d_operations=True,
                compute_variant_score=True,
            )
            self.assertEqual(corner.active_design.shape[0], 4)
            grown_corner = corner.expanded(0.01)
            self.assertEqual(grown_corner.growth_direction_type, growth_type)
            probe = [[0.801, 0.801], [0.9, 0.9], [0.2, 0.2]]
            np.testing.assert_array_equal(corner.classify(probe).is_inside, [False, False, True])
            expected = [False, False, True] if growth_type == "isotropic" else [True, False, True]
            np.testing.assert_array_equal(grown_corner.classify(probe).is_inside, expected)


if __name__ == "__main__":
    unittest.main()
