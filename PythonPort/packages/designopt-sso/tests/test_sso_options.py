"""Test validation and budget planning of box and component SSO options.

Solution space optimization (SSO) options define sample schedules, iteration limits, and
evaluation budgets. Each test checks a derived plan or a rejected input.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pytest

from designopt.sso import (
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
def test_padding_rejects_scalar_and_repeat_last_crossings(minimum: object, maximum: object) -> None:
    """Contradictory schedules are rejected before any workflow is started."""
    with pytest.raises(ValueError, match="minimum_padding"):
        ComponentSsoOptions(minimum_padding=minimum, maximum_padding=maximum)


def test_unlimited_padding_and_resolved_hard_bound_are_consistent() -> None:
    """An absent maximum permits supplementation while bounded schedules stay ordered."""
    unlimited = ComponentSsoOptions(minimum_padding=(1, 4))
    assert unlimited.padding_limits(7) == (4, None)
    bounded = ComponentSsoOptions(minimum_padding=(0, 2), maximum_padding=(3, 2, 4))
    assert bounded.padding_limits(8) == (2, 4)


def test_evaluation_caps_never_change_the_phase_iteration_limits() -> None:
    """Iteration limits come only from the iteration options; evaluation caps only cap."""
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
    """Reuse the final sample count after the supplied schedule ends.

    A finite schedule controls early iterations and extends its last value to later iterations.
    """

    options = BoxSsoOptions(number_samples=(2, 4))
    assert options.sample_count(OptimizationPhase.EXPLORATION, 5) == 4
    assert options.phase_iterations() == (20, 20)


def test_mutable_sample_schedule_is_snapshotted() -> None:
    """Changing a caller-owned schedule cannot alter validated run options."""
    schedule = [2]
    options = BoxSsoOptions(number_samples=schedule)
    schedule[0] = 0
    assert options.sample_count(OptimizationPhase.EXPLORATION, 0) == 2


def test_total_iterations_and_an_evaluation_cap_can_be_given_together() -> None:
    """At most ten iterations and at most 100 evaluated rows is a valid request."""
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
    """A total alone splits evenly; one explicit phase limit leaves the rest to the other."""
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
    """A total that disagrees with explicit phase limits gives way to them."""
    assert BoxSsoOptions(**options).phase_iterations() == expected  # type: ignore[arg-type]


def test_consistent_total_and_phase_limits_keep_the_phase_limits() -> None:
    """A total that equals the explicit phase sum is accepted with an evaluation budget."""
    consistent = BoxSsoOptions(
        maximum_iterations=4,
        maximum_exploration_iterations=3,
        maximum_consolidation_iterations=1,
        maximum_function_evaluations=100,
    )
    assert consistent.phase_iterations() == (3, 1)


def test_options_reject_negative_total_and_zero_adaptive_target() -> None:
    """Invalid scalar options fail before an optimizer starts."""
    with pytest.raises(ValueError, match="maximum_iterations"):
        BoxSsoOptions(maximum_iterations=-1)
    with pytest.raises(ValueError, match="target_accepted_fraction"):
        BoxSsoOptions(target_accepted_fraction=0)


def test_box_geometry_change_must_be_callable() -> None:
    """A custom box convergence metric is a function of two boxes or None."""
    with pytest.raises(TypeError, match="geometry_change"):
        BoxSsoOptions(geometry_change=0.01)  # type: ignore[arg-type]


def test_save_geometry_change_must_be_bool() -> None:
    """The geometry-change diagnostic flag is a bool in both box and component options."""
    with pytest.raises(TypeError, match="save_geometry_change"):
        BoxSsoOptions(save_geometry_change=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="save_geometry_change"):
        ComponentSsoOptions(save_geometry_change="yes")  # type: ignore[arg-type]


def test_invalid_schedules_and_ranges_are_rejected() -> None:
    """Reject booleans, zero sample batches, and inverted adaptation ranges."""

    with pytest.raises(ValueError, match="number_samples"):
        BoxSsoOptions(number_samples=0)
    with pytest.raises(ValueError, match="number_samples"):
        BoxSsoOptions(number_samples=True)
    with pytest.raises(ValueError, match="growth_factor"):
        BoxSsoOptions(minimum_growth_factor=2.0, maximum_growth_factor=1.0)
    with pytest.raises(ValueError, match="minimum_padding"):
        ComponentSsoOptions(minimum_padding=(1, True))


@pytest.mark.parametrize("value", [0, -1, False])
def test_invalid_maximum_sampler_evaluations_is_rejected_by_options(value: int | bool) -> None:
    """A proposal cap must be a positive integer or None."""
    with pytest.raises(ValueError, match="maximum_sampler_evaluations"):
        ComponentSsoOptions(maximum_sampler_evaluations=value)


def test_option_spellings_normalize_to_behavioral_enums() -> None:
    """Public option spellings resolve to the requested leanness and shape policies."""

    compatible = BoxSsoOptions(
        apply_leanness="end-only",  # type: ignore[arg-type]
        trimming_order="low-to-high",  # type: ignore[arg-type]
    )
    assert compatible.apply_leanness is LeannessPolicy.END_ONLY
    assert compatible.trimming_order is TrimmingOrderMode.LOW_TO_HIGH
    component = ComponentSsoOptions(shape_type="simple")  # type: ignore[arg-type]
    assert component.shape_type_exploration is ShapeType.SIMPLE
    assert component.shape_type_consolidation is ShapeType.SIMPLE


def test_option_defaults_and_both_spelling_select_both_directions() -> None:
    """Default options and the spelling "both" request both score directions."""

    assert BoxSsoOptions().trimming_order is TrimmingOrderMode.BOTH
    assert ComponentSsoOptions().trimming_order is TrimmingOrderMode.BOTH
    assert BoxSsoOptions(trimming_order="both").trimming_order is TrimmingOrderMode.BOTH
