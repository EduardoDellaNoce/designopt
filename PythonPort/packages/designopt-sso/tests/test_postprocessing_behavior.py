"""Literal trace fixtures for box and component postprocessing behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np
import pytest

from designopt.sso import (
    Box,
    BoxSsoOptions,
    ComponentSsoOptions,
    OptimizationPhase,
    box_measure_minimum_length,
    make_box_lean,
    optimize_box,
    postprocess_box,
    postprocess_components,
    trimming_order,
)
from designopt.sso.models import (
    BoxIterationRecord,
    BoxOptimizationResult,
    ComponentIterationRecord,
    ComponentOptimizationResult,
    IterationTimings,
)


def _records(record_type: type[BoxIterationRecord] | type[ComponentIterationRecord]) -> tuple:
    """Build three measured iterations with unequal counts and phase lengths."""
    return tuple(
        record_type(
            phase=phase,
            growth_rate=rate,
            number_evaluated_samples=count,
            number_good_designs=good,
            number_physically_feasible_designs=physical,
            number_acceptable_and_useful_designs=joint,
            number_acceptable_designs=good,
            number_useful_designs=physical,
            measure_before_trim=before,
            measure_after_trim=after,
            purity=purity,
            timings=IterationTimings(grow=grow, total=total),
        )
        for phase, rate, count, good, physical, joint, before, after, purity, grow, total in (
            (OptimizationPhase.EXPLORATION, 0.1, 4, 2, 4, 2, 1.5, 0.5, 0.5, 0.1, 1.0),
            (OptimizationPhase.EXPLORATION, 0.2, 6, 3, 5, 2, 3.0, 1.0, 0.5, 0.2, 2.0),
            (OptimizationPhase.CONSOLIDATION, 0.0, 8, 6, 6, 5, 6.0, 2.0, 0.75, 0.3, 3.0),
        )
    )


def _box_trace(*, custom_measure: bool = False) -> BoxOptimizationResult:
    """Build a trace in a 2-by-3 domain, including retained interval sizes."""
    records = tuple(
        replace(record, interval_size_before_trim=before, interval_size_after_trim=after)
        for record, before, after in zip(
            _records(BoxIterationRecord),
            ([1.0, 1.5], [1.5, 2.0], [2.0, 3.0]),
            ([0.5, 1.0], [1.0, 1.0], [1.0, 2.0]),
            strict=True,
        )
    )
    return BoxOptimizationResult(
        initial_design=Box([0.0, 0.0], [0.5, 1.0]),
        design_space=Box([0.0, 0.0], [2.0, 3.0]),
        options=BoxSsoOptions(measure=box_measure_minimum_length if custom_measure else None),
        initial_rng_state={},
        iterations=records,
        candidate_box=Box([0.0, 0.0], [1.0, 2.0]),
    )


def _component_trace() -> ComponentOptimizationResult:
    """Build two unequal-volume components with explicit padding diagnostics."""
    records = tuple(
        replace(
            record,
            component_measure_before_trim=before,
            component_measure_after_trim=after,
            number_padding_samples_generated=generated,
            number_padding_samples_used=used,
            number_shape_samples_used=shape,
        )
        for record, before, after, generated, used, shape in zip(
            _records(ComponentIterationRecord),
            ([1.0, 1.5], [1.5, 2.0], [2.0, 3.0]),
            ([0.5, 1.0], [1.0, 1.0], [1.0, 2.0]),
            (3, 4, 0),
            (1, 2, 0),
            (2, 0, 1),
            strict=True,
        )
    )
    return ComponentOptimizationResult(
        initial_design=Box([0.0, 0.0], [0.5, 1.0]),
        design_space=Box([0.0, 0.0], [2.0, 3.0]),
        options=ComponentSsoOptions(),
        initial_rng_state={},
        iterations=records,
        candidate_regions=(),
        component_indices=(np.array([0]), np.array([1])),
    )


@pytest.mark.parametrize("component", [False, True])
def test_trace_phase_counts_and_timings(component: bool) -> None:
    """Metrics align cumulative values and reset ordinals at consolidation."""
    metrics = (
        postprocess_components(_component_trace()) if component else postprocess_box(_box_trace())
    )
    assert (
        metrics.index_exploration_start,
        metrics.index_exploration_end,
        metrics.index_consolidation_start,
        metrics.index_consolidation_end,
    ) == (0, 1, 2, 2)
    np.testing.assert_array_equal(metrics.phase_iteration_number, [1, 2, 1])
    np.testing.assert_array_equal(metrics.cumulative_evaluations, [4, 10, 18])
    np.testing.assert_array_equal(metrics.number_good_designs, [2, 3, 6])
    np.testing.assert_array_equal(metrics.number_physically_feasible_designs, [4, 5, 6])
    np.testing.assert_array_equal(metrics.number_acceptable_designs, [2, 3, 6])
    np.testing.assert_array_equal(metrics.number_useful_designs, [4, 5, 6])
    np.testing.assert_array_equal(metrics.number_acceptable_and_useful_designs, [2, 2, 5])
    assert metrics.is_using_requirement_spaces
    np.testing.assert_allclose(metrics.cumulative_time, [1.0, 3.0, 6.0], atol=1e-12)
    np.testing.assert_allclose(metrics.time_elapsed_grow, [0.1, 0.2, 0.3], atol=1e-12)
    np.testing.assert_allclose(metrics.purity, [0.5, 0.5, 0.75], atol=1e-12)


@pytest.mark.parametrize("component", [False, True])
def test_total_measures_use_nonunit_domain_volume(component: bool) -> None:
    """A volume-six domain normalizes trace measures by six."""
    metrics = (
        postprocess_components(_component_trace()) if component else postprocess_box(_box_trace())
    )
    np.testing.assert_allclose(metrics.normalized_measure_before_trim, [0.25, 0.5, 1.0], atol=1e-12)
    np.testing.assert_allclose(metrics.normalized_measure, [1 / 12, 1 / 6, 1 / 3], atol=1e-12)
    np.testing.assert_allclose(
        metrics.ratio_measure_change_before_trim, [np.inf, 2.0, 2.0], atol=1e-12
    )
    np.testing.assert_allclose(
        metrics.ratio_measure_change_after_trim, [np.inf, 2.0, 2.0], atol=1e-12
    )


def test_box_normalization_uses_the_configured_measure() -> None:
    """A minimum-length domain measure of two differs from its volume of six."""
    metrics = postprocess_box(_box_trace(custom_measure=True))
    np.testing.assert_allclose(metrics.normalized_measure_before_trim, [0.75, 1.5, 3.0], atol=1e-12)
    np.testing.assert_allclose(metrics.normalized_measure, [0.25, 0.5, 1.0], atol=1e-12)


def test_box_interval_normalization_and_ratios() -> None:
    """Each interval uses its own domain length and previous iteration."""
    metrics = postprocess_box(_box_trace())
    np.testing.assert_allclose(
        metrics.normalized_interval_size_before_trim,
        [[0.5, 0.5], [0.75, 2 / 3], [1.0, 1.0]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        metrics.normalized_interval_size_after_trim,
        [[0.25, 1 / 3], [0.5, 1 / 3], [0.5, 2 / 3]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        metrics.ratio_interval_size_change_after_trim,
        [[np.inf, np.inf], [2.0, 1.0], [1.0, 2.0]],
        atol=1e-12,
    )


def test_component_normalization_and_padding() -> None:
    """Component volumes two and three normalize independently of total volume."""
    metrics = postprocess_components(_component_trace())
    np.testing.assert_allclose(
        metrics.normalized_component_measure_before_trim,
        [[0.5, 0.5], [0.75, 2 / 3], [1.0, 1.0]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        metrics.normalized_component_measure_after_trim,
        [[0.25, 1 / 3], [0.5, 1 / 3], [0.5, 2 / 3]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        metrics.ratio_component_measure_change_after_trim,
        [[np.inf, np.inf], [2.0, 1.0], [1.0, 2.0]],
        atol=1e-12,
    )
    np.testing.assert_array_equal(metrics.generated_padding, [3, 4, 0])
    np.testing.assert_array_equal(metrics.used_padding, [1, 2, 0])
    np.testing.assert_array_equal(metrics.shape_samples, [2, 0, 1])
    np.testing.assert_allclose(metrics.padding_ratio, [0.2, 0.25, 0.0], atol=1e-12)


@pytest.mark.parametrize("component", [False, True])
def test_empty_trace_preserves_absent_phases_and_matrix_width(component: bool) -> None:
    """Empty traces retain zero rows, geometry width, and unavailable indices."""
    if component:
        metrics = postprocess_components(replace(_component_trace(), iterations=()))
        assert metrics.component_measure_after_trim.shape == (0, 2)
    else:
        metrics = postprocess_box(replace(_box_trace(), iterations=()))
        assert metrics.interval_size_after_trim.shape == (0, 2)
    assert metrics.normalized_measure.size == 0
    assert metrics.index_exploration_start is None
    assert metrics.index_consolidation_end is None
    assert not metrics.is_using_requirement_spaces


@pytest.mark.parametrize("component", [False, True])
def test_zero_measure_preserves_undefined_normalization_and_ratio(component: bool) -> None:
    """Zero domain measures and initial 0/0 remain unavailable as NaN."""
    trace = _component_trace() if component else _box_trace()
    record = replace(
        trace.iterations[0],
        phase=OptimizationPhase.CONSOLIDATION,
        measure_before_trim=0.0,
        measure_after_trim=0.0,
    )
    trace = replace(trace, iterations=(record,), design_space=Box([0.0, 0.0], [0.0, 3.0]))
    metrics = postprocess_components(trace) if component else postprocess_box(trace)
    assert np.isnan(metrics.normalized_measure).all()
    assert np.isnan(metrics.normalized_measure_before_trim).all()
    assert np.isnan(metrics.ratio_measure_change_after_trim[0])
    assert metrics.index_exploration_start is None
    assert metrics.index_consolidation_start == 0


def test_optimizer_trace_can_be_postprocessed() -> None:
    """One real run keeps the optimizer-to-metrics integration covered."""

    def evaluator(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Accept every supplied sample in the test domain."""
        return -np.ones((len(samples), 1)), np.empty((len(samples), 0))

    result = optimize_box(
        evaluator,
        Box([0.4], [0.6]),
        Box([0.0], [1.0]),
        options=BoxSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=1,
            number_samples=4,
            random_state=7,
        ),
    )
    metrics = postprocess_box(result)
    np.testing.assert_array_equal(metrics.cumulative_evaluations, [4, 8])
    assert not metrics.is_using_requirement_spaces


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
        # Removing the low-y row also excludes (0,0), so x retains its lower zero.
        np.testing.assert_allclose(actual.as_array(), [[0.0, 0.125], [0.9, 0.9]], atol=1e-12)
        self.assertTrue(np.all(actual.lower <= samples[is_keep].min(axis=0)))
        self.assertTrue(np.all(actual.upper >= samples[is_keep].max(axis=0)))


if __name__ == "__main__":
    unittest.main()
