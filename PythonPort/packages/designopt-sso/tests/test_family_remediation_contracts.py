"""Test family shared-design witnesses, result streams, and proposal limits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable, Sequence

import numpy as np
import pytest

from designopt.core.arrays import FloatArray
from designopt.sso.family import (
    AssignmentMetaheuristicResult,
    AssignmentScheme,
    CliqueSearchOptions,
    CommonDesignOptions,
    CommonDesignResult,
    OptimizationResult,
    SearchCache,
    clique_compatible_groups,
    common_bounds,
    exhaustive_score_compatible_groups,
    find_common_design,
    optimize_box_product_family_exhaustive,
    optimize_component_product_family_exhaustive,
    validate_component_commonality,
    worst_incompatible_score_groups,
)
from designopt.sso.models import Box
from designopt.sso.regions import (
    AnalyticalRegion,
    BoundingBoxRegion,
    CandidateRegion,
    ComponentLayout,
    RegionDefinition,
    SamplingResult,
    sample_all_feasible,
    sample_individual_feasible,
)


def test_disjoint_sampling_proposals_do_not_certify_empty_common_region() -> None:
    """Proposal boxes can be disjoint while both memberships admit the midpoint."""
    regions = [
        AnalyticalRegion(
            Box([0], [1]),
            score_function=lambda points: -np.ones(points.shape[0]),
            sampling_bounds=Box([0], [0.4]),
            consider_sampling_box=False,
        ),
        AnalyticalRegion(
            Box([0], [1]),
            score_function=lambda points: -np.ones(points.shape[0]),
            sampling_bounds=Box([0.6], [1]),
            consider_sampling_box=False,
        ),
    ]
    bounds = common_bounds(regions)
    assert bounds is not None
    np.testing.assert_allclose(bounds, [[0], [1]], atol=1e-12)
    result = find_common_design(regions, known_designs=[[0.5]], check_score_optimization=False)
    assert result.feasible
    assert not result.certified_infeasible
    np.testing.assert_allclose(result.design, [0.5], atol=1e-12)


@pytest.mark.parametrize("method", ["pure-backtracking", "depth-level", "repeat-search"])
def test_witnessed_pairs_guide_a_two_group_cover(method: str) -> None:
    """Four literal sites admit a two-group cover despite unresolved pair searches."""
    sites = np.array([0.125, 0.375, 0.625, 0.875])
    regions = []
    for mask in [7, 6, 3, 12, 1, 9]:
        admitted = sites[[bool(mask & (1 << index)) for index in range(4)]]
        regions.append(
            AnalyticalRegion(
                Box([0], [1]),
                score_function=lambda points, allowed=admitted: (
                    np.min(np.abs(points[:, :1] - allowed), axis=1) - 1e-8
                ),
                definition=RegionDefinition(admitted[:, None], np.ones(admitted.size, dtype=bool)),
            )
        )
    result = clique_compatible_groups(
        regions,
        options=CliqueSearchOptions(method=method),
        common_design_options=CommonDesignOptions(
            check_score_optimization=False, stop_when_existing_feasible=True
        ),
    )
    assert result.assignment.number_of_groups == 2
    assert result.complete
    for index, region in enumerate(regions):
        design = result.designs[result.assignment.groups[index]]
        assert region.classify(design[None, :]).is_inside[0]


@pytest.mark.parametrize("method", ["pure-backtracking", "depth-level", "repeat-search"])
def test_unresolved_pairs_remain_eligible_for_a_joint_witness(method: str) -> None:
    """A pair search miss cannot exclude a verified three-product common design."""
    regions = [AnalyticalRegion(Box([0], [1])) for _ in range(3)]

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Miss pair searches and verify the literal midpoint for other group sizes."""
        if len(selected) == 2:
            return CommonDesignResult(False, None, np.inf, 0)
        return find_common_design(selected, known_designs=[[0.5]], check_score_optimization=False)

    result = clique_compatible_groups(
        regions, common_design_finder=finder, options=CliqueSearchOptions(method=method)
    )
    assert result.assignment.number_of_groups == 1
    assert result.complete
    np.testing.assert_allclose(result.designs[0], [0.5], atol=1e-12)


def _return_initial(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable | None,
    **options: object,
) -> OptimizationResult:
    """Return a repeatable initial witness with its evaluated cost."""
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
    assert designs.size > 0
    assert np.all(designs >= 0.9)


@pytest.mark.parametrize("value", [[0.9], [np.inf], [np.nan], [True], [1 + 1j], [2**63]])
def test_typed_assignment_rejects_values_before_conversion(value: object) -> None:
    """Malformed discrete proposals never silently become a different assignment."""
    with pytest.raises(ValueError, match="assignment_values"):
        AssignmentMetaheuristicResult(np.asarray(value))


def test_typed_assignment_snapshot_survives_caller_mutation() -> None:
    """Assignment values are an independent read-only snapshot."""
    original = np.array([0], dtype=np.int64)
    result = AssignmentMetaheuristicResult(original)
    original[0] = 1
    np.testing.assert_array_equal(result.assignment_values, [0])
    with pytest.raises(ValueError):
        result.assignment_values[0] = 1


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
