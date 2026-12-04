# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test validation and iteration and evaluation budget planning of box and component
solution space optimization (SSO) options.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from designoptpy.sso import (
    BoxSsoOptions,
    ComponentSsoOptions,
    LeannessPolicy,
    OptimizationPhase,
    ShapeType,
    TrimmingOrderMode,
)


@pytest.mark.parametrize(
    "minimum,maximum", [(3, 1), ((0, 3), 1), (1, (2, 0)), ((0, 2), (3, 1)), ((0, 0, 4), (3, 3))]
)
def test_padding_rejects_scalar_and_repeat_last_crossings(
    minimum: int | tuple[int, ...], maximum: int | tuple[int, ...]
) -> None:
    """Reject padding minima above the maxima, also after a schedule repeats its last entry."""
    with pytest.raises(ValueError, match="minimum_padding"):
        ComponentSsoOptions(minimum_padding=minimum, maximum_padding=maximum)


def test_unlimited_padding_and_resolved_hard_bound_are_consistent() -> None:
    """Keep unlimited padding without a maximum and repeat the last bound at later iterations."""
    unlimited = ComponentSsoOptions(minimum_padding=(1, 4))
    assert unlimited.padding_limits(7) == (4, None)
    bounded = ComponentSsoOptions(minimum_padding=(0, 2), maximum_padding=(3, 2, 4))
    assert bounded.padding_limits(8) == (2, 4)


def test_evaluation_caps_never_change_the_phase_iteration_limits() -> None:
    """Evaluation budgets do not reduce the configured phase iteration limits."""
    options = BoxSsoOptions(number_samples=(2**64, 1), maximum_function_evaluations=2)
    assert options.phase_iterations() == (20, 20)
    options = BoxSsoOptions(
        exploration_samples=100,
        consolidation_samples=100,
        maximum_function_evaluations=10_000,
        maximum_exploration_evaluations=5_000,
    )
    assert options.phase_iterations() == (20, 20)


def test_options_schedule_repeats_last() -> None:
    """Reuse the final sample count after the sample schedule ends."""

    options = BoxSsoOptions(number_samples=(2, 4))
    assert options.sample_count(OptimizationPhase.EXPLORATION, 5) == 4
    assert options.phase_iterations() == (20, 20)


def test_mutable_sample_schedule_is_snapshotted() -> None:
    """Caller edits to a sample schedule list do not change validated options."""
    schedule = [2]
    options = BoxSsoOptions(number_samples=schedule)
    schedule[0] = 0
    assert options.sample_count(OptimizationPhase.EXPLORATION, 0) == 2


def test_total_iterations_and_an_evaluation_cap_can_be_given_together() -> None:
    """Accept an iteration total with an evaluation cap without changing the phase allocation."""
    # The total splits evenly unless an explicit phase limit takes its count first.
    options = BoxSsoOptions(maximum_iterations=10, maximum_function_evaluations=100)
    assert options.phase_iterations() == (5, 5)
    options = BoxSsoOptions(
        maximum_iterations=10,
        maximum_function_evaluations=100,
        maximum_exploration_iterations=3,
    )
    assert options.phase_iterations() == (3, 7)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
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
    ],
)
def test_total_iterations_allocate_missing_phase_limits(
    options: dict[str, int], expected: tuple[int, int]
) -> None:
    """A total alone splits evenly; one explicit phase limit leaves the remainder to the other."""
    assert BoxSsoOptions(**options).phase_iterations() == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            {
                "maximum_iterations": 2,
                "maximum_exploration_iterations": 8,
                "maximum_consolidation_iterations": 4,
            },
            (8, 4),
        ),
        ({"maximum_iterations": 2, "maximum_exploration_iterations": 8}, (8, 0)),
        ({"maximum_iterations": 2, "maximum_consolidation_iterations": 8}, (0, 8)),
    ],
)
def test_explicit_phase_limits_take_precedence_over_a_disagreeing_total(
    options: dict[str, int], expected: tuple[int, int]
) -> None:
    """Explicit phase limits override a total that disagrees with their sum."""
    assert BoxSsoOptions(**options).phase_iterations() == expected  # type: ignore[arg-type]


def test_consistent_total_and_phase_limits_keep_the_phase_limits() -> None:
    """Keep explicit phase limits whose sum equals the total, with an evaluation budget."""
    consistent = BoxSsoOptions(
        maximum_iterations=4,
        maximum_exploration_iterations=3,
        maximum_consolidation_iterations=1,
        maximum_function_evaluations=100,
    )
    assert consistent.phase_iterations() == (3, 1)


def test_options_reject_negative_total_and_zero_adaptive_target() -> None:
    """Reject a negative iteration total and a zero target accepted fraction."""
    with pytest.raises(ValueError, match="maximum_iterations"):
        BoxSsoOptions(maximum_iterations=-1)
    with pytest.raises(ValueError, match="target_accepted_fraction"):
        BoxSsoOptions(target_accepted_fraction=0)


def test_box_geometry_change_must_be_callable() -> None:
    """Reject a box geometry_change convergence metric that is not callable."""
    with pytest.raises(TypeError, match="geometry_change"):
        BoxSsoOptions(geometry_change=0.01)  # type: ignore[arg-type]


def test_save_geometry_change_must_be_bool() -> None:
    """Reject a nonboolean save_geometry_change flag in box and component options."""
    with pytest.raises(TypeError, match="save_geometry_change"):
        BoxSsoOptions(save_geometry_change=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="save_geometry_change"):
        ComponentSsoOptions(save_geometry_change="yes")  # type: ignore[arg-type]


def test_invalid_schedules_and_ranges_are_rejected() -> None:
    """Reject Boolean counts and rates, zero sample counts, and inverted growth-factor bounds."""

    with pytest.raises(ValueError, match="number_samples"):
        BoxSsoOptions(number_samples=0)
    with pytest.raises(ValueError, match="number_samples"):
        # Python reads True as 1, so a Boolean must not pass as a count.
        BoxSsoOptions(number_samples=True)
    with pytest.raises(TypeError, match="growth_rate"):
        BoxSsoOptions(growth_rate=True)
    with pytest.raises(TypeError, match="trimming_slack"):
        BoxSsoOptions(trimming_slack=False)
    with pytest.raises(TypeError, match="exploration_purity"):
        ComponentSsoOptions(exploration_purity=np.bool_(True))
    with pytest.raises(ValueError, match="growth_factor"):
        BoxSsoOptions(minimum_growth_factor=2.0, maximum_growth_factor=1.0)
    with pytest.raises(ValueError, match="minimum_padding"):
        ComponentSsoOptions(minimum_padding=(1, True))


@pytest.mark.parametrize("value", [0, -1, False])
def test_invalid_maximum_sampler_evaluations_is_rejected_by_options(value: int | bool) -> None:
    """Reject a zero, negative, or Boolean sampler proposal cap."""
    with pytest.raises(ValueError, match="maximum_sampler_evaluations"):
        ComponentSsoOptions(maximum_sampler_evaluations=value)


@pytest.mark.parametrize("value", [-1, False, 2.0])
def test_invalid_maximum_reused_samples_is_rejected_by_options(value: float | bool) -> None:
    """Reject a negative, Boolean, or float reused-row cap."""
    with pytest.raises(ValueError, match="maximum_reused_samples"):
        ComponentSsoOptions(maximum_reused_samples=value)  # type: ignore[arg-type]


def test_option_spellings_normalize_to_behavioral_enums() -> None:
    """Public option spellings resolve to the leanness, trimming-order, and shape enums."""

    compatible = BoxSsoOptions(
        apply_leanness="end-only",  # type: ignore[arg-type]
        trimming_order="score-ascending",  # type: ignore[arg-type]
    )
    assert compatible.apply_leanness is LeannessPolicy.END_ONLY
    assert compatible.trimming_order is TrimmingOrderMode.SCORE_ASCENDING
    component = ComponentSsoOptions(shape_type="simple")  # type: ignore[arg-type]
    assert component.shape_type_exploration is ShapeType.SIMPLE
    assert component.shape_type_consolidation is ShapeType.SIMPLE


def test_option_defaults_select_both_score_directions() -> None:
    """Default to both score directions, normalize order names, and reject removed names."""

    assert BoxSsoOptions().trimming_order is TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING
    assert ComponentSsoOptions().trimming_order is TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING
    assert (
        BoxSsoOptions(trimming_order="score-ascending-then-descending").trimming_order  # type: ignore[arg-type]
        is TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING
    )
    assert (
        # The choice-name rule maps "Score_Ascending" to "score-ascending".
        BoxSsoOptions(trimming_order="Score_Ascending").trimming_order  # type: ignore[arg-type]
        is TrimmingOrderMode.SCORE_ASCENDING
    )
    for removed in ("both", "low-to-high", "high_to_low", "score"):
        with pytest.raises(ValueError, match="trimming_order must be one of 'score-ascending'"):
            BoxSsoOptions(trimming_order=removed)  # type: ignore[arg-type]


@pytest.mark.parametrize("options_type", [BoxSsoOptions, ComponentSsoOptions])
def test_leanness_order_accepts_one_order_only(
    options_type: type[BoxSsoOptions] | type[ComponentSsoOptions],
) -> None:
    """The leanness order accepts one order and rejects the two-order trimming mode."""
    assert options_type().leanness_order is TrimmingOrderMode.SCORE_ASCENDING
    descending = options_type(leanness_order="score-descending")  # type: ignore[arg-type]
    assert descending.leanness_order is TrimmingOrderMode.SCORE_DESCENDING
    # A leanness pass runs one removal order, so a two-order mode has no meaning there.
    message = "leanness_order must give one order: score-ascending, score-descending, or random"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        options_type(leanness_order=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING)
