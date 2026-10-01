"""Behavioral family witness, streaming and proposal-budget regressions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable, Sequence

import numpy as np
import pytest

from designopt.core.arrays import FloatArray, IntArray
from designopt.sso.family import (
    AssignmentMetaheuristicResult,
    AssignmentScheme,
    CommonDesignOptions,
    CommonDesignResult,
    OptimizationResult,
    SearchCache,
    clique_compatible_groups,
    exhaustive_score_compatible_groups,
    find_common_design,
    optimize_box_product_family_exhaustive,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
    validate_component_commonality,
    worst_incompatible_score_groups,
)
from designopt.sso.models import Box
from designopt.sso.regions import (
    AnalyticalRegion,
    BoundingBoxRegion,
    CandidateRegion,
    ComponentLayout,
    SamplingResult,
    sample_all_feasible,
    sample_individual_feasible,
)


def _return_initial(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable | None,
    **options: object,
) -> OptimizationResult:
    """Return a deterministic initial witness with its evaluated cost."""
    return OptimizationResult(initial, objective(initial))


def _return_constraint_point(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable | None,
    **options: object,
) -> OptimizationResult:
    """Return .95 if .5 violates the active constraint."""
    point = np.array([0.5])
    if constraint is not None and np.any(constraint(point) > 0):
        point = np.array([0.95])
    return OptimizationResult(point, objective(point))


@pytest.mark.parametrize(
    "workflow",
    [
        clique_compatible_groups,
        exhaustive_score_compatible_groups,
        worst_incompatible_score_groups,
        validate_component_commonality,
    ],
)
def test_public_cache_obeys_changed_constraint_policy(workflow: Callable) -> None:
    """Changing constraints on unchanged regions invalidates cached witnesses."""
    regions = [AnalyticalRegion(Box([0], [1])), AnalyticalRegion(Box([0], [1]))]
    cache = SearchCache()
    first = CommonDesignOptions(score_optimizer=_return_constraint_point)
    workflow(regions, common_design_options=first, cache=cache)
    second = CommonDesignOptions(
        score_optimizer=_return_constraint_point,
        constraint_function=lambda x: np.array([0.9 - x[0]]),
    )
    result = workflow(regions, common_design_options=second, cache=cache)
    designs = np.asarray(result.designs)
    assert np.all(designs >= 0.9)


@pytest.mark.parametrize("value", [[0.9], [np.inf], [np.nan], [True], [1 + 1j], [2**63]])
def test_typed_assignment_rejects_values_before_conversion(value: object) -> None:
    """Malformed discrete proposals never silently become a different assignment."""
    with pytest.raises(ValueError, match="assignment_values"):
        AssignmentMetaheuristicResult(np.asarray(value))


def test_typed_assignment_snapshot_survives_caller_mutation() -> None:
    """Assignment values are an independent immutable snapshot."""
    original = np.array([0], dtype=np.int64)
    result = AssignmentMetaheuristicResult(original)
    original[0] = 1
    np.testing.assert_array_equal(result.assignment_values, [0])
    with pytest.raises(ValueError):
        result.assignment_values[0] = 1


def test_fractional_typed_outer_solver_proposal_is_rejected() -> None:
    """The public nested optimizer rejects typed fractional outer proposals."""

    def malformed(
        objective: Callable[[IntArray], float], lower: IntArray, upper: IntArray
    ) -> AssignmentMetaheuristicResult:
        """Construct the malformed typed proposal at the extension boundary."""
        return AssignmentMetaheuristicResult(np.array([0.9]))

    regions = [AnalyticalRegion(Box([0], [1])), AnalyticalRegion(Box([0], [1]))]
    with pytest.raises(ValueError, match="assignment_values"):
        optimize_component_product_family_metaheuristic(
            lambda x, assignment: float(x @ x),
            regions,
            metaheuristic=malformed,
            optimizer=_return_initial,
            common_design_options=CommonDesignOptions(score_optimizer=_return_initial),
        )


@pytest.mark.parametrize("proposal", [[2.0], [0.9]])
def test_failed_refinement_preserves_feasible_incumbent(proposal: list[float]) -> None:
    """An outside or constraint-violating refinement preserves .5."""
    region = AnalyticalRegion(Box([0], [1]))

    def optimizer(
        objective: Callable,
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable | None,
    ) -> OptimizationResult:
        """Return the controlled unsuccessful refinement."""
        return OptimizationResult(np.array(proposal), -100)

    result = find_common_design(
        [region],
        known_designs=np.array([[0.5]]),
        constraint_function=lambda x: np.array([abs(x[0] - 0.5) - 0.1]),
        score_optimizer=optimizer,
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.5], atol=1e-12)


def test_inconclusive_commonality_miss_remains_retryable() -> None:
    """A bounded miss remains retryable when the same finder later succeeds."""
    regions = [AnalyticalRegion(Box([0], [1]))]
    cache = SearchCache()
    state = {"found": False}

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Report bounded misses until a feasible witness becomes available."""
        return CommonDesignResult(
            state["found"], np.array([0.5]) if state["found"] else None, -1, 0
        )

    first = validate_component_commonality(regions, common_design_finder=finder, cache=cache)
    assert first.patterns.shape[0] == 0
    state["found"] = True
    second = validate_component_commonality(regions, common_design_finder=finder, cache=cache)
    np.testing.assert_array_equal(second.patterns, [[True]])


@pytest.mark.parametrize("kind", ["box", "component"])
def test_exhaustive_partial_prefix_is_distinct_and_honest(kind: str) -> None:
    """A bounded prefix returns useful feasible assignments and incomplete status."""

    def cost(x: FloatArray, assignment: AssignmentScheme) -> float:
        """Return analytic squared design cost."""
        return float(x @ x)

    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            cost, np.array([[[0, 0, 0]], [[1, 1, 1]]]), optimizer=_return_initial, result_budget=2
        ).components[0]
    else:
        regions = [AnalyticalRegion(Box([0], [1])) for _ in range(3)]
        result = optimize_component_product_family_exhaustive(
            cost,
            regions,
            optimizer=_return_initial,
            common_design_options=CommonDesignOptions(score_optimizer=_return_initial),
            result_budget=2,
        )
    assert not result.complete
    assert result.stop_reason == "budget-exhausted"
    assert {candidate.assignment.groups for candidate in result.candidates} == {
        (0, 0, 0),
        (0, 0, 1),
    }
    for candidate in result.candidates:
        assert np.all(candidate.optimization.design >= 0)
        assert np.all(candidate.optimization.design <= 1)


@pytest.mark.parametrize("sampler_function", [sample_all_feasible, sample_individual_feasible])
def test_refill_uses_only_needed_rows_within_remaining_allowance(
    sampler_function: Callable[..., SamplingResult],
) -> None:
    """Three then one feasible points fill four rows using only five proposals."""
    region = AnalyticalRegion(Box([0], [1]), score_function=lambda x: 0.1 - x[:, 0])
    layout = ComponentLayout((np.array([0]),), 1)

    def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Put one rejected point in the initial four-point proposal."""
        return np.array([[0], [0.5], [0.5], [0.5]]) if count == 4 else np.full((count, 1), 0.5)

    result = sampler_function(
        [region], layout, 4, np.random.default_rng(4), maximum_evaluations=5, sampler=sampler
    )
    assert result.attempted_count == 5
    np.testing.assert_allclose(result.samples, np.full((4, 1), 0.5), atol=1e-12)


def test_individual_sampler_obeys_global_total_and_optional_component_caps() -> None:
    """Two independent components cannot double a four-proposal operation cap."""
    regions = [BoundingBoxRegion(Box([0], [1])) for _ in range(2)]
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    with pytest.raises(RuntimeError, match="sampling limit"):
        sample_individual_feasible(
            regions, layout, 4, np.random.default_rng(1), maximum_evaluations=4
        )
    result = sample_individual_feasible(
        regions,
        layout,
        4,
        np.random.default_rng(1),
        maximum_evaluations=8,
        maximum_evaluations_per_component=4,
    )
    assert result.attempted_count == 8
    assert np.all(result.samples >= 0) and np.all(result.samples <= 1)


@pytest.mark.parametrize("kind", ["box", "component"])
def test_nonfinite_true_cost_preserves_finite_incumbent(kind: str) -> None:
    """A proposal with a fabricated finite cost cannot replace the feasible midpoint."""

    def cost(x: FloatArray, assignment: AssignmentScheme) -> float:
        """The midpoint costs .25; the proposed .9 has no finite objective."""
        return float(x @ x) if np.all(x <= 0.8) else np.nan

    def fabricated(
        objective: Callable,
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable | None,
    ) -> OptimizationResult:
        """Return a finite advertised cost with an invalid true cost."""
        return OptimizationResult(np.full_like(initial, 0.9), -100)

    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            cost, np.array([[[0]], [[1]]]), optimizer=fabricated
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            cost,
            [AnalyticalRegion(Box([0], [1]))],
            optimizer=fabricated,
            common_design_options=CommonDesignOptions(score_optimizer=_return_initial),
        )
    np.testing.assert_allclose(result.best.optimization.design, [0.5], atol=1e-12)
    assert result.best.optimization.cost == pytest.approx(0.25)
