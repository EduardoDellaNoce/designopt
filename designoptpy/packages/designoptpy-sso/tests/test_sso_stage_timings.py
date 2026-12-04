# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test that solution space optimization timings tell a skipped stage from a measured one.

A stage that did not run has the time ``None``, and its postprocessed metric is NaN.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    BoxSsoOptions,
    ComponentLayout,
    ComponentSsoOptions,
    IterationTimings,
    LeannessPolicy,
    OptimizationPhase,
    optimize_box,
    optimize_components,
    postprocess_box,
)

_UNIT_SPACE = Box([0.0, 0.0], [1.0, 1.0])
_CENTER_BOX = Box([0.4, 0.4], [0.6, 0.6])
_TWO_COMPONENTS = ComponentLayout((np.array([0]), np.array([1])), 2)
_ALWAYS_RUN = ("generate", "evaluate", "label", "count")


def _all_good(samples: FloatArray) -> DesignEvaluation:
    """Return the satisfied performance deficit ``-1`` for every row and no physical deficits."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _all_bad(samples: FloatArray) -> DesignEvaluation:
    """Return the violated performance deficit ``+1`` for every row and no physical deficits."""
    return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _assert_stages(
    timings: IterationTimings, ran: tuple[str, ...], skipped: tuple[str, ...]
) -> None:
    """Require a measured time for each stage in ``ran`` and ``None`` for each in ``skipped``."""
    for stage in ran:
        value = getattr(timings, stage)
        assert isinstance(value, float) and value >= 0.0, stage
    for stage in skipped:
        assert getattr(timings, stage) is None, stage


def test_skipped_stages_are_unavailable_not_zero() -> None:
    """Box records of rolled-back and invalid batches leave skipped stages unset, not zero."""
    # Every row is bad: both exploration batches roll back, and the consolidation batch is invalid.
    result = optimize_box(
        _all_bad,
        _CENTER_BOX,
        _UNIT_SPACE,
        options=BoxSsoOptions(
            number_samples=5, maximum_exploration_iterations=2, maximum_consolidation_iterations=1
        ),
        rng=0,
    )
    assert [record.phase for record in result.iterations] == [
        OptimizationPhase.EXPLORATION,
        OptimizationPhase.EXPLORATION,
        OptimizationPhase.CONSOLIDATION,
    ]
    # A rolled-back batch grows, samples, and measures, but does not trim or test convergence.
    # Box runs have no shape or prepare stage.
    for record in result.iterations[:2]:
        _assert_stages(
            record.timings,
            ("grow", "adapt_growth_rate", *_ALWAYS_RUN, "measure"),
            ("trimming_order", "trim", "leanness", "convergence", "shape", "prepare"),
        )
    # The invalid batch neither grows nor trims nor tests convergence, but it measures its box.
    _assert_stages(
        result.iterations[2].timings,
        (*_ALWAYS_RUN, "measure"),
        ("grow", "adapt_growth_rate", "trim", "convergence", "shape", "prepare"),
    )
    metrics = postprocess_box(result)
    assert np.all(np.isnan(metrics.time_elapsed_trim))
    assert np.all(np.isfinite(metrics.time_elapsed_grow[:2]))
    assert np.isnan(metrics.time_elapsed_grow[2])


def test_pure_consolidation_records_leanness_without_trimming() -> None:
    """A pure consolidation batch records leanness and convergence times but no trimming times."""
    # Every row is good, so the batch meets ``consolidation_purity=1`` and skips trimming.
    # ``LeannessPolicy.ALWAYS`` still runs iteration leanness.
    result = optimize_box(
        _all_good,
        _CENTER_BOX,
        _UNIT_SPACE,
        options=BoxSsoOptions(
            number_samples=10,
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=1,
            consolidation_purity=1.0,
            apply_leanness=LeannessPolicy.ALWAYS,
        ),
        rng=0,
    )
    consolidation = result.iterations[-1]
    assert consolidation.phase is OptimizationPhase.CONSOLIDATION
    _assert_stages(consolidation.timings, ("leanness", "convergence"), ("trimming_order", "trim"))


def test_recorded_zero_duration_stays_zero_in_metrics() -> None:
    """Postprocessing keeps a recorded zero time and writes NaN only for an unset stage."""
    result = optimize_box(
        _all_good,
        _CENTER_BOX,
        _UNIT_SPACE,
        options=BoxSsoOptions(
            number_samples=10, maximum_exploration_iterations=1, maximum_consolidation_iterations=1
        ),
        rng=0,
    )
    first = result.iterations[0]
    # A clock can measure a short stage as exactly zero; that is a measurement, not a skip.
    changed = replace(first, timings=replace(first.timings, grow=0.0, trim=None))
    metrics = postprocess_box(replace(result, iterations=(changed, *result.iterations[1:])))
    assert metrics.time_elapsed_grow[0] == 0.0
    assert np.isnan(metrics.time_elapsed_trim[0])


def test_component_skipped_stages_are_unavailable_not_zero() -> None:
    """Component records of rolled-back and invalid batches leave skipped stages unset."""
    result = optimize_components(
        _all_bad,
        _CENTER_BOX,
        _UNIT_SPACE,
        _TWO_COMPONENTS,
        options=ComponentSsoOptions(
            number_samples=5, maximum_exploration_iterations=2, maximum_consolidation_iterations=1
        ),
        rng=0,
    )
    assert len(result.iterations) == 3
    # A rolled-back batch keeps the accepted regions; growth already measured the grown regions.
    for record in result.iterations[:2]:
        _assert_stages(
            record.timings,
            ("grow", "adapt_growth_rate", *_ALWAYS_RUN),
            ("measure", "trimming_order", "trim", "leanness", "convergence", "shape", "prepare"),
        )
    # The invalid batch measures its regions before it trims, but builds no shape or trim rows.
    _assert_stages(
        result.iterations[2].timings,
        (*_ALWAYS_RUN, "measure"),
        (
            "grow",
            "adapt_growth_rate",
            "shape",
            "prepare",
            "trimming_order",
            "trim",
            "leanness",
            "convergence",
        ),
    )
