# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test validation and budget planning of box and component SSO options.

Solution space optimization (SSO) options define sample schedules, iteration limits, and
evaluation budgets. Each test checks a derived plan or a rejected input.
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
    """Contradictory schedules are rejected before any workflow is started.

    Parameters
    ----------
    minimum : int | tuple[int, ...]
        Minimum padding count or repeat-last count schedule.
    maximum : int | tuple[int, ...]
        Maximum padding count or repeat-last count schedule.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Finite schedules repeat their last entry, so ordering must hold after either schedule ends.

    Regression: Reject padding schedules whose minimum exceeds their resolved maximum.
    """
    with pytest.raises(ValueError, match="minimum_padding"):
        ComponentSsoOptions(minimum_padding=minimum, maximum_padding=maximum)


def test_unlimited_padding_and_resolved_hard_bound_are_consistent() -> None:
    """An absent maximum permits supplementation while bounded schedules stay ordered.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    None means no maximum; a finite schedule extends its last bound.

    Regression: Preserve unlimited padding and repeat-last bounds at later iterations.
    """
    unlimited = ComponentSsoOptions(minimum_padding=(1, 4))
    assert unlimited.padding_limits(7) == (4, None)
    bounded = ComponentSsoOptions(minimum_padding=(0, 2), maximum_padding=(3, 2, 4))
    assert bounded.padding_limits(8) == (2, 4)


def test_evaluation_caps_never_change_the_phase_iteration_limits() -> None:
    """Iteration limits come only from the iteration options; evaluation caps only cap.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Row budgets stop model work independently of the number of permitted iterations.

    Regression: Prevent evaluation budgets from silently reducing configured iteration limits.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A finite schedule controls early iterations and extends its last value to later iterations.

    Regression: Prevent sample schedules from ending or resetting after their final entry.
    """

    options = BoxSsoOptions(number_samples=(2, 4))
    assert options.sample_count(OptimizationPhase.EXPLORATION, 5) == 4
    assert options.phase_iterations() == (20, 20)


def test_mutable_sample_schedule_is_snapshotted() -> None:
    """Changing a caller-owned schedule cannot alter validated run options.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Owning a copy separates validated options from mutable caller storage.

    Regression: Prevent caller edits from changing a validated sample schedule.
    """
    schedule = [2]
    options = BoxSsoOptions(number_samples=schedule)
    schedule[0] = 0
    assert options.sample_count(OptimizationPhase.EXPLORATION, 0) == 2


def test_total_iterations_and_an_evaluation_cap_can_be_given_together() -> None:
    """At most ten iterations and at most 100 evaluated rows is a valid request.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The total splits between phases unless an explicit phase limit assigns the remainder.

    Regression: Allow simultaneous iteration and model-row limits without changing phase allocation.
    """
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
    """A total alone splits evenly; one explicit phase limit leaves the rest to the other.

    Parameters
    ----------
    options : dict
        Integer total/phase iteration options with selected phase limits omitted.
    expected : tuple[int, int]
        Independently specified result for the selected case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A total alone splits evenly; one explicit phase receives its count before the remainder is
    allocated.

    Regression: Preserve phase allocation when one or both phase limits are omitted.
    """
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
    """A total that disagrees with explicit phase limits gives way to them.

    Parameters
    ----------
    options : dict
        Integer total/phase limits whose explicit phases disagree with the total.
    expected : tuple[int, int]
        Independently specified result for the selected case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Explicit phase limits define the requested work even when their sum differs from the total.

    Regression: Prevent a conflicting total from overriding explicit phase limits.
    """
    assert BoxSsoOptions(**options).phase_iterations() == expected  # type: ignore[arg-type]


def test_consistent_total_and_phase_limits_keep_the_phase_limits() -> None:
    """A total that equals the explicit phase sum is accepted with an evaluation budget.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The evaluation budget limits rows independently of the consistent phase allocation.

    Regression: Preserve explicit phase counts when their sum equals the total.
    """
    consistent = BoxSsoOptions(
        maximum_iterations=4,
        maximum_exploration_iterations=3,
        maximum_consolidation_iterations=1,
        maximum_function_evaluations=100,
    )
    assert consistent.phase_iterations() == (3, 1)


def test_options_reject_negative_total_and_zero_adaptive_target() -> None:
    """Invalid scalar options fail before an optimizer starts.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Counts cannot be negative, and adaptation ratios need a positive denominator.

    Regression: Reject negative iteration counts and a zero adaptation target before optimization.
    """
    with pytest.raises(ValueError, match="maximum_iterations"):
        BoxSsoOptions(maximum_iterations=-1)
    with pytest.raises(ValueError, match="target_accepted_fraction"):
        BoxSsoOptions(target_accepted_fraction=0)


def test_box_geometry_change_must_be_callable() -> None:
    """A custom box convergence metric is a function of two boxes or None.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The optimizer must call this option with two boxes to measure geometry change.

    Regression: Reject a scalar supplied as a box convergence callback.
    """
    with pytest.raises(TypeError, match="geometry_change"):
        BoxSsoOptions(geometry_change=0.01)  # type: ignore[arg-type]


def test_save_geometry_change_must_be_bool() -> None:
    """The geometry-change diagnostic flag is a bool in both box and component options.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A diagnostic switch must express an explicit enabled or disabled state.

    Regression: Reject nonboolean geometry-diagnostic flags in both optimizer families.
    """
    with pytest.raises(TypeError, match="save_geometry_change"):
        BoxSsoOptions(save_geometry_change=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="save_geometry_change"):
        ComponentSsoOptions(save_geometry_change="yes")  # type: ignore[arg-type]


def test_invalid_schedules_and_ranges_are_rejected() -> None:
    """Reject booleans, zero sample batches, and inverted adaptation ranges.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Boolean values are not count settings or real settings; lower adaptation bounds cannot
    exceed upper bounds.

    Regression: Reject boolean counts, boolean rates (Python reads ``True`` as 1), empty sample
    work, and reversed growth-factor bounds.
    """

    with pytest.raises(ValueError, match="number_samples"):
        BoxSsoOptions(number_samples=0)
    with pytest.raises(ValueError, match="number_samples"):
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
    """A proposal cap must be a positive integer or None.

    Parameters
    ----------
    value : int | bool
        Invalid proposal cap: zero, negative one, or False.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A hard proposal cap must be a positive integer, or None for unlimited work.

    Regression: Reject zero, negative, and boolean sampler proposal caps.
    """
    with pytest.raises(ValueError, match="maximum_sampler_evaluations"):
        ComponentSsoOptions(maximum_sampler_evaluations=value)


@pytest.mark.parametrize("value", [-1, False, 2.0])
def test_invalid_maximum_reused_samples_is_rejected_by_options(value: float | bool) -> None:
    """A reused-row cap must be a nonnegative integer or None.

    Parameters
    ----------
    value : float | bool
        Invalid cap: negative one, False, or the float 2.0.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Zero is a valid cap that keeps no reused row. A Boolean is not a count.

    Regression: Accept a negative, Boolean, or fractional-type reused-row cap.
    """
    with pytest.raises(ValueError, match="maximum_reused_samples"):
        ComponentSsoOptions(maximum_reused_samples=value)  # type: ignore[arg-type]


def test_option_spellings_normalize_to_behavioral_enums() -> None:
    """Public option spellings resolve to the requested leanness and shape policies.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Normalized enum values let both workflows apply the same policy decisions.

    Regression: Preserve conversion of public option spellings into the requested policies.
    """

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
    """Default options, and the one name of that order, request both score directions.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both directions provide distinct candidate removal orders for the trimming search. A
    trimming order name follows the choice-name rule, so ``"Score_Ascending"`` names
    ``"score-ascending"``, while old names such as ``"both"`` name no order.

    Regression: Prevent default trimming from dropping either score direction.
    """

    assert BoxSsoOptions().trimming_order is TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING
    assert ComponentSsoOptions().trimming_order is TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING
    assert (
        BoxSsoOptions(trimming_order="score-ascending-then-descending").trimming_order  # type: ignore[arg-type]
        is TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING
    )
    assert (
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
    """The leanness order names one order and accepts its exact value text.

    Parameters
    ----------
    options_type : type
        Box or component options class.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A leanness pass runs one removal order. The two-order trimming mode has no meaning there,
    so it is rejected. The default keeps the earlier ascending order.

    Regression: a two-order leanness mode is accepted and silently runs one of its orders.
    """
    assert options_type().leanness_order is TrimmingOrderMode.SCORE_ASCENDING
    descending = options_type(leanness_order="score-descending")  # type: ignore[arg-type]
    assert descending.leanness_order is TrimmingOrderMode.SCORE_DESCENDING
    message = "leanness_order must give one order: score-ascending, score-descending, or random"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        options_type(leanness_order=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING)
