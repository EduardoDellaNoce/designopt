"""Test batch tables and complete solution space optimization (SSO) runs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import re
import tempfile
import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from designopt.sso import (
    BatchCase,
    BatchSsoResult,
    Box,
    BoxRunMetrics,
    BoxSsoOptions,
    ComponentLayout,
    ComponentRunMetrics,
    ComponentSsoOptions,
    CutDiagnostics,
    DesignEvaluation,
    OptimizationPhase,
    PlanarCut,
    PlanarRegion,
    growth_rate_adaptation_linear,
    growth_rate_adaptation_volume,
    growth_rate_adaptation_volume_conservative,
    optimize_box,
    optimize_components,
    plot_batch_box_metrics,
    plot_batch_component_metrics,
    plot_component_evolution,
    plot_selective_projection,
    plot_sso_comparison_box_component_metrics,
    read_batch_cases,
    sample_set_hit_and_run,
)
from designopt.sso.batch import batch_sso_stochastic_analysis, sso_stochastic_options


class BatchEvaluator:
    """Evaluate a unit-circle performance deficit."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return performance deficits and no physical requirements."""

        return DesignEvaluation(
            np.sum(samples**2, axis=1, keepdims=True) - 1.0,
            np.empty((samples.shape[0], 0)),
        )


class BatchCompatibilityTests(unittest.TestCase):
    """Check rich table parsing and named solution space optimization (SSO) entry points."""

    def setUp(self) -> None:
        """Register cleanup of figures created by this test."""
        existing = set(plt.get_fignums())
        self.addCleanup(lambda: [plt.close(number) for number in set(plt.get_fignums()) - existing])

    def test_csv_parser_uses_safe_spreadsheet_literals(self) -> None:
        """Arrays, cells, booleans, and text are parsed without evaluation."""

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.csv"
            marker = Path(directory) / "executed.txt"
            expression = f"__import__('pathlib').Path({str(marker)!r}).write_text('executed')"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["ID", "ReferenceID", "Vector", "Choice", "Enabled", "Expression"])
                writer.writerow(["case", "base", "[1 2;3 4]", "alpha", "true", expression])
            (case,) = read_batch_cases(path)
            self.assertFalse(marker.exists())
            self.assertEqual(case.options["Expression"], expression)
        self.assertEqual(case.id, "case")
        self.assertEqual(case.reference_id, "base")
        np.testing.assert_array_equal(case.options["Vector"], [[1, 2], [3, 4]])
        self.assertEqual(case.options["Choice"], "alpha")
        self.assertIs(case.options["Enabled"], True)

    def test_batch_sso_returns_best_design_and_run_results(self) -> None:
        """One call retains solution spaces, metrics, traces, and processed cases."""

        cases = (
            BatchCase(
                "small",
                "",
                {
                    "NumberSamplesPerIteration": 10,
                    "MaxIterExploration": 1,
                    "MaxIterConsolidation": 1,
                },
            ),
        )
        result = batch_sso_stochastic_analysis(
            cases,
            BatchEvaluator(),
            np.array([0.0, 0.0]),
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
            seed=7,
        )
        self.assertIsInstance(result, BatchSsoResult)
        self.assertEqual(result.cases, cases)
        self.assertEqual(len(result.solution_spaces), 1)
        self.assertEqual(len(result.metrics), 1)
        self.assertEqual(len(result.optimization_results), 1)
        optimized = result.optimization_results[0]
        np.testing.assert_allclose(
            result.solution_spaces[0].as_array(), optimized.candidate_box.as_array(), atol=1e-12
        )
        np.testing.assert_array_equal(result.metrics[0].cumulative_evaluations, [10, 20])
        self.assertEqual(
            tuple(record.phase for record in optimized.iterations),
            (OptimizationPhase.EXPLORATION, OptimizationPhase.CONSOLIDATION),
        )
        self.assertTrue(np.all(result.solution_spaces[0].lower >= -1))
        self.assertTrue(np.all(result.solution_spaces[0].upper <= 1))
        self.assertAlmostEqual(result.metrics[0].measure_after_trim[-1], optimized.final_measure)

    def test_unknown_sso_options_fail_instead_of_becoming_noops(self) -> None:
        """A misspelled or unsupported option raises a focused error."""

        cases = (BatchCase("bad", "", {"NonexistentOption": 4}),)
        with self.assertRaisesRegex(ValueError, "unsupported batch SSO options"):
            batch_sso_stochastic_analysis(
                cases,
                BatchEvaluator(),
                np.array([0.0]),
                np.array([-1.0]),
                np.array([1.0]),
                seed=1,
            )

    def test_option_facade_binds_callback_payloads_and_independent_save_flags(self) -> None:
        """Named option values control each independent trace-retention flag."""

        def measure(box: Box, fraction: float, *, scale: float) -> float:
            return float(scale * fraction * np.prod(box.lengths))

        options = sso_stochastic_options(
            "box",
            {
                "MeasureFunction": measure,
                "MeasureOptions": {"scale": 3.0},
                "SaveIterationDesignScoreData": True,
                "SaveIterationIsUsefulData": False,
                "SaveIterationCandidateBoxBeforeTrimData": True,
                "RandomStream": 17,
                "LoggingLevel": "debug",
            },
        )
        self.assertIsInstance(options, BoxSsoOptions)
        assert isinstance(options, BoxSsoOptions)
        assert options.measure is not None
        self.assertAlmostEqual(options.measure(Box(np.zeros(2), np.ones(2)), 0.5), 1.5, delta=1e-12)
        self.assertTrue(options.save_design_score)
        self.assertFalse(options.save_is_useful)
        self.assertTrue(options.save_candidate_box_before_trim)
        self.assertFalse(options.save_candidate_box_after_trim)
        self.assertFalse(options.save_labels)
        self.assertFalse(options.save_spaces)
        self.assertEqual(options.random_state, 17)
        self.assertEqual(options.logging_level, "debug")

    def test_trimming_order_options_translate_order_preference_key(self) -> None:
        """A name/value option list selects the requested trimming-order preference."""

        options = sso_stochastic_options(
            "box",
            {"TrimmingOrderOptions": ("OrderPreference", "score-low-to-high")},
        )
        assert isinstance(options, BoxSsoOptions)
        assert options.trimming_orderer is not None
        order = options.trimming_orderer(np.array([True, True]), np.array([1.0, 2.0]))
        np.testing.assert_array_equal(order, np.array([[0], [1]]))

        both_options = sso_stochastic_options(
            "box",
            {"TrimmingOrderOptions": ("OrderPreference", "score")},
        )
        assert isinstance(both_options, BoxSsoOptions)
        assert both_options.trimming_orderer is not None
        both_order = both_options.trimming_orderer(np.array([True, True]), np.array([1.0, 2.0]))
        np.testing.assert_array_equal(both_order, np.array([[0, 1], [1, 0]]))

    def test_box_iteration_retains_only_requested_trace_fields(self) -> None:
        """One save flag does not retain neighbouring labels or geometry."""

        class MetadataEvaluator:
            def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
                return DesignEvaluation(
                    np.sum(samples**2, axis=1, keepdims=True) - 1.0,
                    np.empty((samples.shape[0], 0)),
                    {"marker": 7},
                )

        options = sso_stochastic_options(
            "box",
            {
                "NumberSamplesPerIteration": 4,
                "MaxIterExploration": 1,
                "MaxIterConsolidation": 0,
                "UseAdaptiveGrowthRate": False,
                "SaveIterationEvaluationOutputData": True,
                "SaveIterationDesignScoreData": True,
                "SaveIterationIsPhysicallyFeasibleData": True,
                "SaveIterationCandidateBoxBeforeTrimData": True,
            },
        )
        assert isinstance(options, BoxSsoOptions)
        result = optimize_box(
            MetadataEvaluator(),
            Box(np.array([-0.1]), np.array([0.1])),
            Box(np.array([-1.0]), np.array([1.0])),
            options=options,
            rng=np.random.default_rng(2),
        )
        record = result.iterations[0]
        self.assertEqual(record.evaluation_output, {"marker": 7})
        self.assertIsNotNone(record.design_score)
        self.assertIsNotNone(record.is_physically_feasible)
        self.assertIsNotNone(record.box_before_trim)
        self.assertIsNone(record.evaluated_samples)
        self.assertIsNone(record.evaluation)
        self.assertIsNone(record.labels)
        self.assertIsNone(record.is_good_performance)
        self.assertIsNone(record.is_acceptable)
        self.assertIsNone(record.is_useful)
        self.assertIsNone(record.box_after_trim)

    def test_component_iteration_retains_each_geometry_field_independently(self) -> None:
        """Component before/after boxes, regions, and padding use separate flags."""

        options = sso_stochastic_options(
            "component",
            {
                "NumberSamplesPerIteration": 8,
                "MaxIterExploration": 1,
                "MaxIterConsolidation": 0,
                "UseAdaptiveGrowthRate": False,
                "UsePaddingSamplesInTrimming": False,
                "SaveIterationPaddingSamplesUsedData": True,
                "SaveIterationSamplingBoxBeforeTrimData": True,
                "SaveIterationCandidateSpacesAfterTrimData": True,
            },
        )
        assert isinstance(options, ComponentSsoOptions)
        result = optimize_components(
            BatchEvaluator(),
            np.zeros(2),
            Box(-np.ones(2), np.ones(2)),
            ComponentLayout((np.array([0]), np.array([1])), 2),
            options=options,
            rng=np.random.default_rng(3),
        )
        record = result.iterations[0]
        self.assertIsNotNone(record.padding_samples)
        assert record.padding_samples is not None
        self.assertEqual(record.padding_samples.shape, (0, 2))
        self.assertIsNotNone(record.sampling_box_before_trim)
        self.assertIsNone(record.sampling_box_after_trim)
        self.assertIsNone(record.candidate_regions_before_trim)
        self.assertIsNotNone(record.candidate_regions_after_trim)

    def test_debug_logging_reports_label_evaluation_counts(self) -> None:
        """Debug logging includes the observed per-label sample counts."""

        options = BoxSsoOptions(
            number_samples=4,
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            adaptive_growth=False,
            logging_level="debug",
        )
        with self.assertLogs("designopt.sso.box", level="DEBUG") as captured:
            optimize_box(
                BatchEvaluator(),
                Box(np.array([-0.1]), np.array([0.1])),
                Box(np.array([-1.0]), np.array([1.0])),
                options=options,
                rng=np.random.default_rng(8),
            )
        messages = "\n".join(captured.output)
        counts = dict(
            re.findall(r"\b(samples|physically_feasible|acceptable)\s*=\s*(\d+)", messages)
        )
        self.assertEqual(counts, {"samples": "4", "physically_feasible": "4", "acceptable": "4"})

    def test_option_facade_applies_payloads_to_default_callbacks(self) -> None:
        """Options without an explicit function configure the built-in configured function."""

        box_options = sso_stochastic_options(
            "box",
            {
                "MeasureOptions": {"Weight": [2.0, 1.0]},
                "TrimmingOperationOptions": {
                    "Slack": 0.0,
                    "PassesCriterion": "single",
                },
            },
        )
        assert isinstance(box_options, BoxSsoOptions)
        assert box_options.measure is not None
        self.assertAlmostEqual(
            box_options.measure(Box(np.zeros(2), np.array([2.0, 3.0])), 0.5),
            6.0,
        )
        self.assertIsNotNone(box_options.trimmer)
        assert box_options.trimmer is not None
        trimmed, _ = box_options.trimmer(
            np.array([[0.0], [1.0]]),
            np.array([True, False]),
            np.array([1]),
            Box(np.zeros(1), np.ones(1)),
            measure=lambda box, fraction: float(fraction * np.prod(box.lengths)),
            slack=1.0,
            passes=box_options.trimming_passes,
        )
        np.testing.assert_allclose(trimmed.upper, [0.0])

        component_options = sso_stochastic_options(
            "component",
            {
                "TrimmingCostOptions": {
                    "SelectionCriteria": ["NumberExclude", "NumberInsideViable"]
                },
                "CandidateSpaceFactories": partial(
                    PlanarRegion,
                    measure_samples=32,
                    normalize_growth_direction=False,
                ),
            },
        )
        assert isinstance(component_options, ComponentSsoOptions)
        assert component_options.cut_cost is not None
        ranking = component_options.cut_cost(
            CutDiagnostics(
                0,
                PlanarCut(np.zeros(1), np.ones(1), np.ones(1)),
                viable_inside=2,
                excluded_inside=1,
                excluded_removed=3,
                nonexcluded_inside=2,
                component_measure=0.5,
                total_measure=0.5,
                component_excluded_removed=3,
                component_viable_inside=2,
            )
        )
        self.assertEqual(ranking, (3.0, 2.0))
        assert callable(component_options.candidate_factories)
        region = component_options.candidate_factories(
            Box(np.zeros(1), np.ones(1))
        ).initialize_from_box(Box(np.array([0.25]), np.array([0.75])))
        np.testing.assert_array_equal(
            region.classify([[0.1], [0.5], [0.9]]).is_inside, [False, True, False]
        )

    def test_component_factory_sequence_initializes_each_local_region(self) -> None:
        """Named factories produce independently configured component geometry."""

        class LowerSeedRegion(PlanarRegion):
            """Choose a controlled lower-half seed during object initialization."""

            def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
                """Initialize the retained domain with the fixed local seed."""

                del initial_box
                return super().initialize_from_box(Box([0.1], [0.3]))

        class UpperSeedRegion(PlanarRegion):
            """Choose a controlled upper-half seed during object initialization."""

            def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
                """Initialize the retained domain with the fixed local seed."""

                del initial_box
                return super().initialize_from_box(Box([0.7], [0.9]))

        options = sso_stochastic_options(
            "component",
            {
                "CandidateSpaceFactories": (LowerSeedRegion, UpperSeedRegion),
                "MaxIterExploration": 0,
                "MaxIterConsolidation": 0,
            },
        )
        assert isinstance(options, ComponentSsoOptions)
        result = optimize_components(
            lambda samples: DesignEvaluation(
                -np.ones((len(samples), 1)), np.empty((len(samples), 0))
            ),
            [0.2, 0.8],
            Box([0, 0], [1, 1]),
            ComponentLayout(([0], [1]), 2),
            options=options,
        )
        query = [[0.25], [0.5], [0.75]]
        np.testing.assert_array_equal(
            result.candidate_regions[0].classify(query).is_inside, [True, False, False]
        )
        np.testing.assert_array_equal(
            result.candidate_regions[1].classify(query).is_inside, [False, False, True]
        )

    def test_component_facade_rejects_removed_global_geometry_options(self) -> None:
        """Geometric configuration must be provided by candidate objects."""

        for option in (
            "CandidateSpaceConstructor",
            "CandidateSpaceOptions",
            "TrimmingMethodFunction",
            "TrimmingMethodOptions",
            "TrimmingSlack",
        ):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, option):
                sso_stochastic_options("component", {option: 0.5})

    @staticmethod
    def _metric_fixture() -> tuple[tuple[BatchCase, ...], BoxRunMetrics, ComponentRunMetrics]:
        """Provide unequal controlled batch histories for coordinate assertions."""

        phase = (OptimizationPhase.EXPLORATION, OptimizationPhase.CONSOLIDATION)
        integer = np.array([4, 5], dtype=int)
        floating = np.array([0.5, 0.8])
        box = BoxRunMetrics(
            phase=phase,
            evaluations=integer,
            cumulative_evaluations=np.array([4, 9]),
            purity=floating,
            measure_before_trim=np.array([1.0, 1.5]),
            measure_after_trim=np.array([0.9, 1.4]),
            normalized_measure=np.array([0.45, 0.7]),
            growth_rate=np.array([0.1, 0.05]),
            cumulative_time=np.array([0.1, 0.2]),
        )
        component = ComponentRunMetrics(
            phase=phase,
            evaluations=integer,
            cumulative_evaluations=np.array([4, 9]),
            purity=floating,
            measure_before_trim=np.array([1.2, 1.7]),
            measure_after_trim=np.array([1.0, 1.6]),
            normalized_measure=np.array([0.5, 0.8]),
            growth_rate=np.array([0.1, 0.05]),
            cumulative_time=np.array([0.1, 0.2]),
            generated_padding=np.array([2, 2]),
            used_padding=np.array([1, 2]),
            padding_ratio=np.array([0.2, 2 / 7]),
            shape_samples=np.array([1, 0]),
            component_measure_before_trim=np.array([[0.6, 0.6], [0.8, 0.9]]),
            component_measure_after_trim=np.array([[0.5, 0.5], [0.75, 0.85]]),
        )
        cases = (
            BatchCase("base", "base", {"growth": 0.1}),
            BatchCase("variant", "base", {"growth": 0.2}),
        )

        return cases, box, component

    def _assert_plot_series(self, figures: object, x: object, y: object) -> None:
        """Require a public line containing the independently expected coordinates."""
        expected_x, expected_y = np.asarray(x), np.asarray(y)
        self.assertTrue(
            any(
                np.asarray(line.get_xdata()).shape == expected_x.shape
                and np.asarray(line.get_ydata()).shape == expected_y.shape
                and np.allclose(line.get_xdata(), expected_x, atol=1e-12)
                and np.allclose(line.get_ydata(), expected_y, atol=1e-12)
                for figure in figures
                for axes in figure.axes
                for line in axes.lines
            )
        )

    def test_batch_metric_plots_cover_comparisons_and_sensitivities(self) -> None:
        """Box comparison and growth sensitivity plots consume unequal metric values."""
        cases, box, _ = self._metric_fixture()
        variant = replace(box, measure_before_trim=np.array([2.0, 3.0]))
        figures = plot_batch_box_metrics(cases, (box, variant))
        self._assert_plot_series(figures, [4, 9], [1.0, 1.5])
        self._assert_plot_series(figures, [4, 9], [2.0, 3.0])
        self._assert_plot_series(figures, [0.1, 0.2], [1.5, 3.0])
        self._assert_plot_series(figures, [0.5, 0.8], [1.0, 1.5])
        self._assert_plot_series(figures, [0.5, 0.8], [2.0, 3.0])

    def test_component_batch_comparison_and_sensitivity_values(self) -> None:
        """Component plots normalize both unequal runs against the sampled box."""
        cases, box, component = self._metric_fixture()
        variant = replace(component, measure_before_trim=np.array([2.4, 3.4]))
        figures = plot_batch_component_metrics(cases, (component, variant), box_result=box)
        self._assert_plot_series(figures, [4, 9], [0.8, 17 / 15])
        self._assert_plot_series(figures, [0.1, 0.2], [17 / 15, 34 / 15])
        self._assert_plot_series(figures, [0.5, 0.8], [0.8, 17 / 15])
        self._assert_plot_series(figures, [0.5, 0.8], [1.6, 34 / 15])

    def test_box_component_comparison_retains_each_history(self) -> None:
        """Cross-family comparison retains raw and box-normalized measures."""
        _, box, component = self._metric_fixture()
        figures = plot_sso_comparison_box_component_metrics((box,), (component,))
        self._assert_plot_series(figures, [1, 2], [1.0, 1.5])
        self._assert_plot_series(figures, [1, 2], [1.2, 1.7])
        self._assert_plot_series(figures, [1, 2], [0.45, 0.7])
        self._assert_plot_series(figures, [1, 2], [0.5, 0.8])
        self._assert_plot_series(figures, [0.5, 0.8], [0.45, 0.7])
        self._assert_plot_series(figures, [0.5, 0.8], [0.5, 0.8])

    def test_growth_adapters_return_linear_and_volume_factors(self) -> None:
        """Return the linear fraction and two-dimensional volume growth factors.

        Linear adaptation uses the purity-to-target ratio. Volume adaptation takes its square root
        in two dimensions; the conservative rule omits the purity-to-target factor.
        """

        self.assertAlmostEqual(growth_rate_adaptation_linear(0.4, 0.8), 0.5)
        self.assertAlmostEqual(
            growth_rate_adaptation_volume(0.6, 0.8, 2, 0.0),
            np.sqrt((0.2 * 0.6) / (0.4 * 0.8)),
        )
        self.assertAlmostEqual(
            growth_rate_adaptation_volume_conservative(0.6, 0.8, 2, 0.0),
            np.sqrt(0.2 / 0.4),
        )

    def test_component_evolution_preserves_evaluated_points(self) -> None:
        """Retained component samples appear at their evaluated coordinates."""

        result = optimize_components(
            BatchEvaluator(),
            np.zeros(2),
            Box(-np.ones(2), np.ones(2)),
            ComponentLayout((np.array([0]), np.array([1])), 2),
            options=ComponentSsoOptions(
                number_samples=8,
                maximum_iterations=1,
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                adaptive_growth=False,
                save_samples=True,
                save_labels=True,
                save_spaces=True,
            ),
            rng=np.random.default_rng(5),
        )
        figures = plot_component_evolution(
            result,
            component_indices=(0,),
            iteration_indices=(0,),
        )
        self.assertTrue(figures)
        expected = result.iterations[0].evaluated_samples[:, 0]
        observed = np.concatenate(
            [
                np.asarray(artist.get_offsets())[:, 0]
                for figure in figures
                for axes in figure.axes
                for artist in axes.collections
                if hasattr(artist, "get_offsets") and artist.get_offsets().size
            ]
        )
        for coordinate in expected:
            self.assertTrue(np.any(np.isclose(observed, coordinate, rtol=0, atol=1e-12)))
        for figure in figures:
            plt.close(figure)

    def test_selective_projection_preserves_controlled_points(self) -> None:
        """Selective projections render independently controlled two-dimensional points."""

        projection_figure, projections = plot_selective_projection(
            BatchEvaluator(),
            Box(-np.full(2, 0.25), np.full(2, 0.25)),
            Box(-np.ones(2), np.ones(2)),
            desired_pairs=((0, 1),),
            number_samples=2,
            sampling_method=lambda box, count, rng, **options: np.array([[-0.2, -0.2], [0.2, 0.2]]),
            rng=np.random.default_rng(6),
        )
        self.assertEqual(len(projections), 1)
        np.testing.assert_allclose(projections[0].samples, [[-0.2, -0.2], [0.2, 0.2]], atol=1e-12)
        offsets = np.concatenate(
            [
                np.asarray(artist.get_offsets())
                for axes in projection_figure.axes
                for artist in axes.collections
                if hasattr(artist, "get_offsets") and artist.get_offsets().size
            ]
        )
        expected = np.array([[-0.2, -0.2], [0.2, 0.2]])
        matches = np.all(
            np.isclose(offsets[:, None, :], expected[None, :, :], rtol=0, atol=1e-12), axis=2
        )
        self.assertTrue(np.all(matches.any(axis=0)))
        self.assertTrue(np.all(matches.any(axis=1)))
        plt.close(projection_figure)

    def test_component_save_all_and_common_sampler_are_consumed(self) -> None:
        """Component interface routes the common sampler through padding and candidates."""

        def sampler(
            box: Box,
            count: int,
            rng: np.random.Generator,
            *,
            offset: float,
        ) -> np.ndarray:
            del rng
            return np.broadcast_to(box.lower + offset * box.lengths, (count, box.dimension))

        options = sso_stochastic_options(
            "component",
            {
                "SamplingMethodFunction": sampler,
                "SamplingMethodOptions": {"offset": 0.25},
                "SaveIterationAllData": True,
                "SaveIterationIsUsefulData": False,
                "SaveIterationCandidateSpacesAfterTrimData": False,
            },
        )
        self.assertIsInstance(options, ComponentSsoOptions)
        assert isinstance(options, ComponentSsoOptions)
        assert options.padding_sampler is not None
        np.testing.assert_allclose(
            options.padding_sampler(
                Box(np.zeros(1), np.ones(1)),
                2,
                np.random.default_rng(1),
            ),
            [[0.25], [0.25]],
        )
        self.assertIsNotNone(options.candidate_sampler)
        self.assertTrue(options.save_padding_samples)
        self.assertTrue(options.save_evaluated_samples)
        self.assertTrue(options.save_evaluation_output)
        self.assertTrue(options.save_design_score)
        self.assertTrue(options.save_is_good_performance)
        self.assertTrue(options.save_is_physically_feasible)
        self.assertTrue(options.save_is_acceptable)
        self.assertTrue(options.save_is_useful)
        self.assertTrue(options.save_sampling_box_before_trim)
        self.assertTrue(options.save_sampling_box_after_trim)
        self.assertTrue(options.save_candidate_regions_before_trim)
        self.assertTrue(options.save_candidate_regions_after_trim)

        reversed_options = sso_stochastic_options(
            "component",
            {
                "CandidateSpaceSamplingOptions": {},
                "SamplingMethodOptions": {"offset": 0.4},
                "SamplingMethodFunction": sampler,
            },
        )
        assert isinstance(reversed_options, ComponentSsoOptions)
        assert reversed_options.candidate_sampler is not None
        sampled = reversed_options.candidate_sampler(
            (PlanarRegion(Box(np.zeros(1), np.ones(1))),),
            ComponentLayout((np.array([0]),), 1),
            2,
            np.random.default_rng(2),
        )
        np.testing.assert_allclose(sampled.samples, [[0.4], [0.4]])

    def test_hit_and_run_options_reach_the_sampler_parameters(self) -> None:
        """A one-element RegionLimitLineSearchOptions sequence sets boundary_refinement_steps.

        A zero refinement count is invalid, so the walk-limit error shows that the value arrived.
        """

        regions = (PlanarRegion(Box(np.zeros(1), np.ones(1))).generated([[0.2], [0.8]]),)
        layout = ComponentLayout((np.array([0]),), 1)

        def configured(steps: list[int]) -> ComponentSsoOptions:
            options = sso_stochastic_options(
                "component",
                {
                    "CandidateSpaceSamplingFunction": sample_set_hit_and_run,
                    "CandidateSpaceSamplingOptions": {
                        "NumberGeneratedCandidateSamples": 4,
                        "LineWalkSteps": 2,
                        "RegionLimitLineSearchOptions": steps,
                    },
                },
            )
            assert isinstance(options, ComponentSsoOptions)
            return options

        sampler = configured([4]).candidate_sampler
        assert sampler is not None
        sampled = sampler(regions, layout, 2, np.random.default_rng(5))
        self.assertTrue(regions[0].classify(sampled.samples).is_inside.all())
        invalid = configured([0]).candidate_sampler
        assert invalid is not None
        with self.assertRaisesRegex(ValueError, "walk limits"):
            invalid(regions, layout, 2, np.random.default_rng(5))


if __name__ == "__main__":
    unittest.main()
