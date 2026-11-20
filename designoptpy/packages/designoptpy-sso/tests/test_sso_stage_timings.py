# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test that iteration timings tell a stage that did not run from a measured duration.

Each iteration record of solution space optimization (SSO) times its stages. A stage that an
iteration did not run has the time ``None``, and the postprocessed metric series hold NaN in
that row. Small fixtures with all-good or all-bad evaluators fix which stages run.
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
    """Return the satisfied performance deficit ``-1`` for every row, without physical deficits.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite designs, one per row.

    Returns
    -------
    DesignEvaluation
        One performance deficit of ``-1`` per row and an empty physical matrix.
    """
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _all_bad(samples: FloatArray) -> DesignEvaluation:
    """Return the violated performance deficit ``+1`` for every row, without physical deficits.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite designs, one per row.

    Returns
    -------
    DesignEvaluation
        One performance deficit of ``+1`` per row and an empty physical matrix.
    """
    return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _assert_stages(
    timings: IterationTimings, ran: tuple[str, ...], skipped: tuple[str, ...]
) -> None:
    """Require measured times for the stages that ran and ``None`` for the others.

    Parameters
    ----------
    timings : IterationTimings
        Timings of one iteration record.
    ran : tuple of str
        Stage names that must hold a nonnegative float.
    skipped : tuple of str
        Stage names that must be ``None``.

    Returns
    -------
    None
        No return value.
    """
    for stage in ran:
        value = getattr(timings, stage)
        assert isinstance(value, float) and value >= 0.0, stage
    for stage in skipped:
        assert getattr(timings, stage) is None, stage


def test_skipped_stages_are_unavailable_not_zero() -> None:
    """Box records of rolled-back and invalid batches leave the stages that did not run unset.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every row is bad, so both exploration batches roll back: they grow, adapt the rate,
    sample, evaluate, label, count, and measure the grown box, but they do not trim, make the
    box lean, or test convergence. The consolidation batch is invalid: it neither grows nor
    trims nor tests convergence, but it measures its box. Box runs have no shape or prepare
    stage. Postprocessing writes NaN for each unset stage, so the grow series is finite in the
    two exploration rows and NaN in the consolidation row.

    Regression: a skipped stage reads as a measured zero.
    """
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
    for record in result.iterations[:2]:
        _assert_stages(
            record.timings,
            ("grow", "adapt_growth_rate", *_ALWAYS_RUN, "measure"),
            ("trimming_order", "trim", "leanness", "convergence", "shape", "prepare"),
        )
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
    """A consolidation batch that meets its purity runs leanness and convergence, not trimming.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every row is good, so the consolidation batch has purity one and meets
    ``consolidation_purity=1``. Purity skips ordinary trimming, so the order and trim stages do
    not run. ``LeannessPolicy.ALWAYS`` still runs iteration leanness, and the valid batch runs
    the purity test.

    Regression: a pure batch reports a trimming time, or loses its leanness time.
    """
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
    """Postprocessing keeps a recorded zero and writes NaN only for an unset stage.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A clock can measure a short stage as exactly zero seconds. That value is a measurement,
    so it stays ``0.0``. A stage with ``None`` did not run, so its row is NaN.

    Regression: postprocessing turns a measured zero into an unavailable value, or the reverse.
    """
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
    changed = replace(first, timings=replace(first.timings, grow=0.0, trim=None))
    metrics = postprocess_box(replace(result, iterations=(changed, *result.iterations[1:])))
    assert metrics.time_elapsed_grow[0] == 0.0
    assert np.isnan(metrics.time_elapsed_trim[0])


def test_component_skipped_stages_are_unavailable_not_zero() -> None:
    """Component records of rolled-back and invalid batches leave the stages that did not run unset.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fixture is that of the box case, with two one-variable components. A rolled-back
    exploration batch keeps the accepted regions and their measures: component growth already
    measured the grown regions, so its ``measure`` stage does not run. The invalid
    consolidation batch measures its regions before it trims, so ``measure`` runs, and it
    builds no shape or trimming rows, so ``shape`` and ``prepare`` do not run either.

    Regression: a skipped component stage reads as a measured zero.
    """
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
    for record in result.iterations[:2]:
        _assert_stages(
            record.timings,
            ("grow", "adapt_growth_rate", *_ALWAYS_RUN),
            ("measure", "trimming_order", "trim", "leanness", "convergence", "shape", "prepare"),
        )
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
