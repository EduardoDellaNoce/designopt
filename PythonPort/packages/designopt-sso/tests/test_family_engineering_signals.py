"""Test engineering rejection signals and commonality-mask boundaries in family search.

Infinite engineering signals remain raw qualification evidence. Numerical collaborators receive
finite placeholders, while independent checks reject invalid proposals and retain valid witnesses.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from designopt.core.arrays import FloatArray
from designopt.sso.family import (
    AssignmentScheme,
    CommonDesignOptions,
    OptimizationResult,
    assignment_schemes_from_commonality,
    component_product_family_constraints,
    find_common_design,
    optimize_box_product_family_exhaustive,
    optimize_component_product_family_exhaustive,
    validate_component_commonality,
)
from designopt.sso.family.search_adapters import (
    _finite_solver_constraint,
    _finite_solver_objective,
)
from designopt.sso.models import Box
from designopt.sso.regions import AnalyticalRegion


@dataclass(frozen=True)
class PhysicalInterval:
    """Reject x above .8 independently of the satisfying performance ranking score."""

    @property
    def lower_bounds(self) -> FloatArray:
        """Return the one-dimensional domain lower bound."""
        return np.array([0.0])

    @property
    def upper_bounds(self) -> FloatArray:
        """Return the one-dimensional domain upper bound."""
        return np.array([1.0])

    def contains(self, designs: FloatArray) -> np.ndarray:
        """Return physical membership independently of the performance score."""
        return designs[:, 0] <= 0.8

    def classify(self, designs: FloatArray) -> tuple[np.ndarray, FloatArray]:
        """Return authoritative physical membership and a satisfying performance score."""
        return self.contains(designs), np.full(len(designs), -1.0)


def _propose_invalid(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    **options: object,
) -> OptimizationResult:
    """Return x=.9 after checking that numerical collaborators receive finite values.

    The deliberately fabricated solver cost cannot qualify the proposal. The family workflow
    must check the raw objective, requirements, and region membership independently.
    """
    proposal = np.full_like(initial, 0.9)
    assert np.isfinite(objective(proposal))
    if constraint is not None:
        assert np.all(np.isfinite(constraint(proposal)))
    return OptimizationResult(proposal, -100.0)


def test_common_design_rejects_infinite_score_and_retains_known_witness() -> None:
    """A finite solver placeholder cannot replace the valid x=.5 witness with rejected x=.9."""
    result = find_common_design(
        [AnalyticalRegion(Box([0], [1]))],
        known_designs=[[0.5]],
        score_function=lambda x: np.where(x[:, 0] > 0.8, np.inf, -x[:, 0]),
        score_optimizer=_propose_invalid,
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.5], atol=1e-12)
    assert result.score == pytest.approx(-0.5)


def test_common_design_preserves_inactive_and_rejected_constraint_signals() -> None:
    """An inactive requirement stays satisfied while a positive-infinity requirement rejects .9."""
    result = find_common_design(
        [AnalyticalRegion(Box([0], [1]))],
        known_designs=[[0.5]],
        score_function=lambda x: -x[:, 0],
        constraint_function=lambda x: np.array([-np.inf, np.inf if x[0] > 0.8 else -1.0]),
        score_optimizer=_propose_invalid,
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.5], atol=1e-12)


def test_custom_common_score_cannot_hide_physical_membership_rejection() -> None:
    """A custom negative score cannot certify x=.9 outside the physically valid interval."""
    result = find_common_design(
        [PhysicalInterval()],
        known_designs=[[0.5]],
        score_function=lambda x: -x[:, 0],
        score_optimizer=_propose_invalid,
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.5], atol=1e-12)


@pytest.mark.parametrize("default_optimizer", [False, True])
def test_common_design_without_valid_witness_reports_rejected_score(
    default_optimizer: bool,
) -> None:
    """An all-rejected score batch remains an unresolved search miss with raw infinite evidence."""
    result = find_common_design(
        [AnalyticalRegion(Box([0], [1]))],
        score_function=lambda x: np.full(len(x), np.inf),
        score_optimizer=None if default_optimizer else _propose_invalid,
        maximum_iterations=1,
        rng=np.random.default_rng(14),
    )
    assert not result.feasible
    assert result.search_miss
    assert np.isposinf(result.score)


def test_commonality_cache_accepts_raw_inactive_scores_for_valid_membership() -> None:
    """A verified witness with an inactive score remains usable in commonality qualification."""
    result = validate_component_commonality(
        [AnalyticalRegion(Box([0], [1]))],
        common_design_options=CommonDesignOptions(
            known_designs=[[0.5]],
            score_function=lambda x: np.full(len(x), -np.inf),
            check_score_optimization=False,
        ),
    )
    np.testing.assert_array_equal(result.patterns, [[True]])
    np.testing.assert_allclose(result.designs, [[0.5]], atol=1e-12)


def test_solver_constraint_adapter_preserves_satisfaction_and_explicit_rejection() -> None:
    """Finite solver data keep inactive channels satisfied and explicit rejection violated."""
    adapted = _finite_solver_constraint(lambda x: np.array([-np.inf, np.inf, -3.0]))
    assert adapted is not None
    residuals = adapted(np.array([0.5]))
    assert np.all(np.isfinite(residuals))
    assert residuals[0] <= 0
    assert residuals[1] > 0
    assert residuals[-1] > 0


def test_solver_objective_adapter_keeps_finite_cost_and_rejects_nan() -> None:
    """A finite cost retains its units, while NaN cannot become an engineering placeholder."""
    adapted = _finite_solver_objective(lambda x: float(x[0] ** 2))
    assert adapted(np.array([0.5])) == pytest.approx(0.25)
    with pytest.raises(ValueError, match="NaN"):
        _finite_solver_objective(lambda x: np.nan)(np.array([0.5]))


@pytest.mark.parametrize("kind", ["box", "component"])
@pytest.mark.parametrize("rejection", ["objective", "constraint"])
def test_family_rejects_raw_infinite_proposal_and_keeps_feasible_initial(
    kind: str, rejection: str
) -> None:
    """Both family workflows retain x=.5 when a solver proposes an explicitly rejected x=.9."""

    def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
        """Favor larger x except when the physical objective explicitly rejects it."""
        return np.inf if rejection == "objective" and design[0] > 0.8 else -float(design[0])

    def constraint(design: FloatArray) -> FloatArray:
        """Expose an inactive channel and an optional explicit physical rejection."""
        return np.array(
            [-np.inf, np.inf if rejection == "constraint" and design[0] > 0.8 else -1.0]
        )

    settings = {"optimizer": _propose_invalid, "constraint_function": constraint}
    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            cost, np.array([[[0]], [[1]]]), **settings
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            cost,
            [AnalyticalRegion(Box([0], [1]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0], [1])],
            **settings,
        )
    np.testing.assert_allclose(result.best.optimization.design, [0.5], atol=1e-12)
    assert result.best.optimization.cost == pytest.approx(-0.5)


def test_component_membership_cannot_be_overridden_by_negative_performance_score() -> None:
    """Physical rejection prevents accepting .9 although its performance score is negative."""
    result = optimize_component_product_family_exhaustive(
        lambda x, assignment: -float(x[0]),
        [PhysicalInterval()],
        assignment_schemes=[AssignmentScheme((0,))],
        assignment_bounds=[([0], [1])],
        optimizer=_propose_invalid,
    )
    np.testing.assert_allclose(result.best.optimization.design, [0.5], atol=1e-12)
    residuals = component_product_family_constraints(
        [[0.5], [0.9]], [PhysicalInterval()], AssignmentScheme((0,))
    )
    assert np.all(residuals[0] <= 0)
    assert np.any(np.isposinf(residuals[1]))


@pytest.mark.parametrize("channel", ["score", "constraint"])
def test_common_design_nan_remains_a_callback_error(channel: str) -> None:
    """NaN is diagnostic and never becomes an inactive or rejected engineering placeholder."""
    options = (
        {"score_function": lambda x: np.full(len(x), np.nan)}
        if channel == "score"
        else {"constraint_function": lambda x: np.array([np.nan])}
    )
    with pytest.raises(ValueError, match="NaN"):
        find_common_design(
            [AnalyticalRegion(Box([0], [1]))],
            known_designs=[[0.5]],
            check_score_optimization=False,
            **options,
        )


@pytest.mark.parametrize(
    ("validity", "expected"),
    [
        (np.array([], dtype=bool), {(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)}),
        (np.array([True, True]), {(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)}),
        (np.array([False, False]), {(0, 1, 0), (0, 1, 2)}),
        (np.array([True, False]), {(0, 0, 1), (0, 1, 0), (0, 1, 2)}),
    ],
)
@pytest.mark.parametrize("explicit_candidates", [False, True])
def test_commonality_validity_mask_boundaries_preserve_sharing_restrictions(
    validity: np.ndarray, expected: set[tuple[int, ...]], explicit_candidates: bool
) -> None:
    """Empty defaults, full masks, and partial masks select the manually listed valid partitions."""
    candidates = [
        AssignmentScheme(labels)
        for labels in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2))
    ]
    result = assignment_schemes_from_commonality(
        [[True, True, False], [False, True, True]],
        is_valid=validity,
        assignment_schemes=candidates if explicit_candidates else None,
        unspecified_are_invalid=False,
    )
    assert {assignment.groups for assignment in result} == expected
