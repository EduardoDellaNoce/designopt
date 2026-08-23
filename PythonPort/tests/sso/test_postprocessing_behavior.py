"""Tests for the postprocessed box and component metric series.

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
    LeannessPolicy,
    OptimizationPhase,
    box_measure_minimum_length,
    make_box_lean,
    optimize_box,
    optimize_components,
    postprocess_box,
    postprocess_components,
    trimming_order,
)


def _box_evaluator(samples: object) -> tuple[np.ndarray, np.ndarray]:
    """Return deficits accepting a centered cube of half-width 0.3."""
    points = np.asarray(samples, dtype=float)
    performance = (np.max(np.abs(points - 0.5), axis=1) - 0.3).reshape(-1, 1)
    return performance, np.full((points.shape[0], 1), -1.0)


def _useless_evaluator(samples: object) -> tuple[np.ndarray, np.ndarray]:
    """Return deficits where high first coordinates are physically infeasible."""
    points = np.asarray(samples, dtype=float)
    performance = (np.max(np.abs(points - 0.5), axis=1) - 0.3).reshape(-1, 1)
    physical = (points[:, :1] - 0.6).reshape(-1, 1)
    return performance, physical


def _small_box_run(**overrides: object) -> object:
    """Run a short box optimization used by the postprocessing assertions."""
    options = BoxSsoOptions(
        maximum_exploration_iterations=3,
        maximum_consolidation_iterations=2,
        number_samples=40,
        random_state=7,
        **overrides,
    )
    return optimize_box(
        _box_evaluator,
        Box(np.full(2, 0.45), np.full(2, 0.55)),
        Box(np.zeros(2), np.ones(2)),
        options=options,
    )


class BoxPostprocessingSeriesTest(unittest.TestCase):
    """The box metrics hold the postprocessing series of a box run."""

    def test_phase_bookkeeping_and_label_counts(self) -> None:
        """Phase indices, phase ordinals, and label counts are populated."""

        result = _small_box_run()
        metrics = postprocess_box(result)
        iterations = len(result.iterations)
        exploration = [
            index
            for index, phase in enumerate(metrics.phase)
            if phase is OptimizationPhase.EXPLORATION
        ]
        consolidation = [
            index
            for index, phase in enumerate(metrics.phase)
            if phase is OptimizationPhase.CONSOLIDATION
        ]
        self.assertEqual(metrics.index_exploration_start, exploration[0])
        self.assertEqual(metrics.index_exploration_end, exploration[-1])
        self.assertEqual(metrics.index_consolidation_start, consolidation[0])
        self.assertEqual(metrics.index_consolidation_end, consolidation[-1])
        self.assertEqual(metrics.index_consolidation_end, iterations - 1)
        expected_ordinal = np.concatenate(
            (
                np.arange(1, len(exploration) + 1),
                np.arange(1, len(consolidation) + 1),
            )
        )
        np.testing.assert_array_equal(metrics.phase_iteration_number, expected_ordinal)
        np.testing.assert_array_equal(
            metrics.number_good_designs,
            [item.number_good_designs for item in result.iterations],
        )
        np.testing.assert_array_equal(
            metrics.number_physically_feasible_designs,
            [item.number_physically_feasible_designs for item in result.iterations],
        )
        np.testing.assert_array_equal(
            metrics.number_acceptable_designs,
            [item.number_acceptable_designs for item in result.iterations],
        )
        np.testing.assert_array_equal(
            metrics.number_useful_designs,
            [item.number_useful_designs for item in result.iterations],
        )
        np.testing.assert_array_equal(
            metrics.number_acceptable_and_useful_designs,
            [item.number_acceptable_and_useful_designs for item in result.iterations],
        )
        self.assertFalse(metrics.is_using_requirement_spaces)

    def test_requirement_space_flag_detects_useless_designs(self) -> None:
        """Any useless design marks the run as using requirement spaces."""

        result = optimize_box(
            _useless_evaluator,
            Box(np.full(2, 0.45), np.full(2, 0.55)),
            Box(np.zeros(2), np.ones(2)),
            options=BoxSsoOptions(
                maximum_exploration_iterations=2,
                maximum_consolidation_iterations=1,
                number_samples=40,
                random_state=3,
            ),
        )
        metrics = postprocess_box(result)
        self.assertTrue(metrics.is_using_requirement_spaces)

    def test_normalization_uses_the_configured_measure(self) -> None:
        """Both normalized measures divide by the configured design-space measure."""

        result = _small_box_run(measure=box_measure_minimum_length)
        metrics = postprocess_box(result)
        full = box_measure_minimum_length(result.design_space, 1.0)
        self.assertAlmostEqual(full, 1.0)
        np.testing.assert_allclose(
            metrics.normalized_measure_before_trim, metrics.measure_before_trim / full
        )
        np.testing.assert_allclose(metrics.normalized_measure, metrics.measure_after_trim / full)
        np.testing.assert_allclose(
            metrics.normalized_measure_after_trim, metrics.normalized_measure
        )
        volume_metrics = postprocess_box(_small_box_run())
        self.assertFalse(np.allclose(volume_metrics.normalized_measure, metrics.normalized_measure))

    def test_interval_sizes_and_change_ratios(self) -> None:
        """Per-variable interval sizes and their change ratios are exposed."""

        result = _small_box_run(save_spaces=True)
        metrics = postprocess_box(result)
        iterations = len(result.iterations)
        self.assertEqual(metrics.interval_size_before_trim.shape, (iterations, 2))
        self.assertEqual(metrics.interval_size_after_trim.shape, (iterations, 2))
        for index, record in enumerate(result.iterations):
            np.testing.assert_allclose(
                metrics.interval_size_before_trim[index], record.box_before_trim.lengths
            )
            np.testing.assert_allclose(
                metrics.interval_size_after_trim[index], record.box_after_trim.lengths
            )
        lengths = result.design_space.lengths
        np.testing.assert_allclose(
            metrics.normalized_interval_size_before_trim,
            metrics.interval_size_before_trim / lengths,
        )
        np.testing.assert_allclose(
            metrics.normalized_interval_size_after_trim,
            metrics.interval_size_after_trim / lengths,
        )
        self.assertTrue(np.isinf(metrics.ratio_measure_change_before_trim[0]))
        self.assertTrue(np.isinf(metrics.ratio_measure_change_after_trim[0]))
        np.testing.assert_allclose(
            metrics.ratio_measure_change_after_trim[1:],
            metrics.measure_after_trim[1:] / metrics.measure_after_trim[:-1],
        )
        self.assertTrue(np.all(np.isinf(metrics.ratio_interval_size_change_before_trim[0])))
        np.testing.assert_allclose(
            metrics.ratio_interval_size_change_after_trim[1:],
            metrics.interval_size_after_trim[1:] / metrics.interval_size_after_trim[:-1],
        )

    def test_per_stage_timings_include_count_and_measure(self) -> None:
        """Every stage timing series is present and consistent with the total."""

        result = _small_box_run()
        metrics = postprocess_box(result)
        iterations = len(result.iterations)
        stages = (
            metrics.time_elapsed_adapt_growth_rate,
            metrics.time_elapsed_grow,
            metrics.time_elapsed_generate,
            metrics.time_elapsed_evaluate,
            metrics.time_elapsed_label,
            metrics.time_elapsed_count,
            metrics.time_elapsed_measure,
            metrics.time_elapsed_trim,
            metrics.time_elapsed_convergence,
            metrics.time_elapsed_iteration,
        )
        for series in stages:
            self.assertEqual(series.shape, (iterations,))
            self.assertTrue(np.all(series >= 0.0))
        self.assertTrue(np.all(metrics.time_elapsed_count > 0.0))
        self.assertTrue(np.all(metrics.time_elapsed_measure > 0.0))
        self.assertTrue(np.all(metrics.time_elapsed_convergence > 0.0))
        partial = (
            metrics.time_elapsed_adapt_growth_rate
            + metrics.time_elapsed_grow
            + metrics.time_elapsed_generate
            + metrics.time_elapsed_evaluate
            + metrics.time_elapsed_label
            + metrics.time_elapsed_count
            + metrics.time_elapsed_measure
            + metrics.time_elapsed_trim
            + metrics.time_elapsed_convergence
        )
        self.assertTrue(np.all(partial <= metrics.time_elapsed_iteration + 1e-9))
        np.testing.assert_allclose(
            metrics.cumulative_time, np.cumsum(metrics.time_elapsed_iteration)
        )


class ComponentPostprocessingSeriesTest(unittest.TestCase):
    """The component metrics hold the postprocessing series of a component run."""

    def _run(self) -> object:
        """Run a short component optimization used by the assertions."""
        return optimize_components(
            _box_evaluator,
            Box(np.full(2, 0.45), np.full(2, 0.55)),
            Box(np.zeros(2), np.ones(2)),
            ComponentLayout((np.array([0]), np.array([1])), 2),
            options=ComponentSsoOptions(
                maximum_exploration_iterations=3,
                maximum_consolidation_iterations=1,
                number_samples=40,
                random_state=5,
                apply_leanness=LeannessPolicy.ALWAYS,
            ),
        )

    def test_normalized_component_measures_and_ratios(self) -> None:
        """Component measures are normalized per component and ratioed in time."""

        result = self._run()
        metrics = postprocess_components(result)
        lengths = result.design_space.lengths
        component_full = np.asarray(
            [
                float(np.prod(lengths[np.asarray(index, dtype=int)]))
                for index in result.component_indices
            ]
        )
        np.testing.assert_allclose(
            metrics.normalized_component_measure_before_trim,
            metrics.component_measure_before_trim / component_full,
        )
        np.testing.assert_allclose(
            metrics.normalized_component_measure_after_trim,
            metrics.component_measure_after_trim / component_full,
        )
        self.assertTrue(np.all(np.isinf(metrics.ratio_component_measure_change_after_trim[0])))
        np.testing.assert_allclose(
            metrics.ratio_component_measure_change_after_trim[1:],
            metrics.component_measure_after_trim[1:] / metrics.component_measure_after_trim[:-1],
        )
        full = float(np.prod(lengths))
        np.testing.assert_allclose(
            metrics.normalized_measure_before_trim, metrics.measure_before_trim / full
        )
        np.testing.assert_allclose(
            metrics.ratio_measure_change_before_trim[1:],
            metrics.measure_before_trim[1:] / metrics.measure_before_trim[:-1],
        )

    def test_phase_indices_counts_and_stage_timings(self) -> None:
        """Phase bookkeeping, label counts, and every stage series are present."""

        result = self._run()
        metrics = postprocess_components(result)
        iterations = len(result.iterations)
        self.assertEqual(metrics.index_exploration_start, 0)
        self.assertEqual(metrics.index_consolidation_end, iterations - 1)
        self.assertEqual(metrics.index_exploration_end + 1, metrics.index_consolidation_start)
        self.assertEqual(metrics.phase_iteration_number[0], 1)
        np.testing.assert_array_equal(
            metrics.number_acceptable_and_useful_designs,
            [item.number_acceptable_and_useful_designs for item in result.iterations],
        )
        np.testing.assert_array_equal(
            metrics.number_good_designs,
            [item.number_good_designs for item in result.iterations],
        )
        self.assertFalse(metrics.is_using_requirement_spaces)
        stages = (
            metrics.time_elapsed_count,
            metrics.time_elapsed_shape,
            metrics.time_elapsed_prepare,
            metrics.time_elapsed_trimming_order,
            metrics.time_elapsed_leanness,
            metrics.time_elapsed_measure,
            metrics.time_elapsed_convergence,
            metrics.time_elapsed_iteration,
        )
        for series in stages:
            self.assertEqual(series.shape, (iterations,))
            self.assertTrue(np.all(series >= 0.0))
        self.assertTrue(np.all(metrics.time_elapsed_count > 0.0))
        self.assertTrue(np.all(metrics.time_elapsed_measure > 0.0))
        self.assertTrue(metrics.time_elapsed_prepare[0] > 0.0)
        self.assertTrue(metrics.time_elapsed_trimming_order[0] > 0.0)
        self.assertTrue(metrics.time_elapsed_leanness[0] > 0.0)
        # Regression: the convergence stage must be timed into the record it
        # belongs to, not left at the default 0.0 because the check ran
        # after the ComponentIterationRecord was already appended.
        self.assertTrue(np.all(metrics.time_elapsed_convergence > 0.0))


class LeanBoxDefaultCandidateTest(unittest.TestCase):
    """``make_box_lean`` defaults its candidate box to the relaxed kept-sample bounding box."""

    def test_default_candidate_box_matches_explicit_bounding_box(self) -> None:
        """Omitting the candidate box uses the relaxed kept-sample bounding box."""

        from designopt.core.geometry import bounding_boxes

        samples = np.array([[0.0, 0.0], [1.0, 1.0], [0.2, 0.2], [0.8, 0.8], [0.5, 0.05]])
        is_keep = np.array([False, False, True, True, False])
        order = trimming_order(~is_keep, np.zeros(samples.shape[0]))
        expected_box = bounding_boxes(samples, is_keep)[1]
        expected = make_box_lean(samples, is_keep, order, expected_box)
        actual = make_box_lean(samples, is_keep, order)
        np.testing.assert_allclose(actual.lower, expected.lower)
        np.testing.assert_allclose(actual.upper, expected.upper)
        self.assertTrue(np.all(actual.lower <= samples[is_keep].min(axis=0)))
        self.assertTrue(np.all(actual.upper >= samples[is_keep].max(axis=0)))


if __name__ == "__main__":
    unittest.main()
