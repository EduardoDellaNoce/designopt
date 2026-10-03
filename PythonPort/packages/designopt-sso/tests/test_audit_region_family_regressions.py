"""Test analytic geometry and family searches from the September audit.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable, Sequence

import numpy as np
import pytest

from designopt.sso.family import (
    AssignmentScheme,
    CommonDesignResult,
    OptimizationResult,
    SearchCache,
    assignment_schemes_from_commonality,
    clique_compatible_groups,
    exhaustive_score_compatible_groups,
    find_common_design,
    group_intervals,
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
    ConvexHullRegion,
    CornerRemovalRegion,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    SamplingResult,
    sample_all_feasible,
    sample_individual_feasible,
    sample_set_hit_and_run,
)
from designopt.sso.regions.planar import prune_planar_cuts


def test_existing_designs_obey_score_and_constraints_without_optimization() -> None:
    """An invalid best result so far cannot hide a satisfying known design."""
    region = AnalyticalRegion(Box([0.0], [1.0]))
    result = find_common_design(
        [region],
        known_designs=np.array([[0.25], [0.75]]),
        score_function=lambda x: x[:, 0] - 0.9,
        constraint_function=lambda x: np.array([0.5 - x[0]]),
        check_score_optimization=False,
        stop_when_existing_feasible=True,
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.75], atol=1e-12)
    rejected = find_common_design(
        [region],
        known_designs=np.array([[0.25]]),
        score_function=lambda x: np.ones(len(x)),
        check_score_optimization=False,
    )
    assert not rejected.feasible


def test_interval_group_bounds_remain_with_their_variants() -> None:
    """Every assigned common interval restricts its original interval."""
    intervals = np.array([[0.0, 2.0], [1.0, 3.0]])
    grouped = group_intervals(intervals)
    assert len(grouped.assignment.groups) == 2
    assert grouped.assignment.groups[0] != grouped.assignment.groups[1]
    np.testing.assert_allclose(grouped.bounds, [[0.0, 2.0], [1.0, 3.0]], atol=1e-12)
    for variant, group in enumerate(grouped.assignment.groups):
        assert grouped.bounds[0, group] >= intervals[0, variant]
        assert grouped.bounds[1, group] <= intervals[1, variant]


def test_redundancy_pruning_preserves_lower_dimensional_geometry() -> None:
    """Mutually redundant lower bounds cannot both disappear."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    cuts = (
        PlanarCut(np.zeros(2), np.array([1.0, -1.0]), np.ones(2)),
        PlanarCut(np.zeros(2), np.array([-1.0, 1.0]), np.ones(2)),
        PlanarCut(np.array([0.5, 0.0]), np.array([1.0, 0.0]), np.ones(2)),
        PlanarCut(np.array([0.0, 0.5]), np.array([0.0, 1.0]), np.ones(2)),
    )
    reduced = prune_planar_cuts(cuts, bounds)
    points = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75], [0.75, 0.5]])
    labels = np.all(
        np.column_stack([points @ cut.direction >= cut.threshold - 1e-12 for cut in reduced]),
        axis=1,
    )
    np.testing.assert_array_equal(labels, [False, True, True, False])


def test_zero_planar_growth_retains_boundary_diagonal() -> None:
    """A cut anchored at an outer corner still excludes interior points."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    cut = PlanarCut(np.zeros(2), np.array([1.0, -1.0]), np.ones(2))
    region = PlanarRegion(bounds).generated(np.array([[0, 0], [1, 1], [1, 0]]), [cut])
    assert not region.expanded(0).classify([[0.2, 0.8]]).is_inside[0]


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_no_cut_region_can_ignore_its_definition_box(
    region_type: type[PlanarRegion] | type[CornerRemovalRegion],
) -> None:
    """Disabling evidence bounds retains the declared outer geometry."""
    region = region_type(Box([0.0, 0.0], [1.0, 1.0])).generated([[0.2, 0.2], [0.8, 0.8]])
    assert region.classify([[0.1, 0.1]], include_bounding_box=False).is_inside[0]
    assert not region.classify([[0.1, 0.1]]).is_inside[0]


def test_planar_hull_matches_effective_definition_box() -> None:
    """Exported vertices and volume describe the classified region."""
    region = PlanarRegion(Box([0.0, 0.0], [1.0, 1.0])).generated([[0.2, 0.2], [0.8, 0.8]])
    vertices, _, volume = region.convex_hull()
    assert np.all(region.classify(vertices).is_inside)
    assert volume == pytest.approx(0.36, abs=1e-12)


def test_normalized_anisotropic_hull_is_immutable_and_has_analytic_measure() -> None:
    """Normalization supports a rectangle with widely different units."""
    points = np.array([[0, 0], [1, 0], [1, 1e-15], [0, 1e-15]])
    region = ConvexHullRegion.fit(
        Box([0, 0], [1, 1e-15]), points, np.ones(4, dtype=bool), normalize_variables=True
    )
    assert region.measure == pytest.approx(1e-15, rel=1e-12, abs=0)
    assert region.classify([[0.5, 0.5e-15]]).is_inside[0]
    with pytest.raises(ValueError):
        region.vertices[:] = 0
    with pytest.raises(ValueError):
        region.equations[:] = 0


@pytest.mark.parametrize("sample", [sample_all_feasible, sample_individual_feasible])
def test_sampler_rejects_outside_proposals_for_uninitialized_regions(
    sample: Callable[..., SamplingResult],
) -> None:
    """Initialization semantics cannot bypass the declared proposal box."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="proposal box"):
        sample(
            [BoundingBoxRegion(bounds)],
            ComponentLayout((np.array([0, 1]),), 2),
            2,
            np.random.default_rng(1),
            sampler=lambda box, n, rng: np.full((n, 2), 2.0),
        )


def test_hit_and_run_accepts_coordinate_directions() -> None:
    """A zero direction component leaves that coordinate unchanged."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    region = BoundingBoxRegion(
        bounds,
        Box([0.2, 0.2], [0.8, 0.8]),
        RegionDefinition([[0.2, 0.5], [0.8, 0.5]], [True, True]),
    )
    result = sample_set_hit_and_run(
        [region],
        ComponentLayout((np.array([0, 1]),), 2),
        2,
        np.random.default_rng(1),
        direction_sampler=lambda box, n, rng: np.tile([1.0, 0.0], (n, 1)),
        number_candidate_samples=2,
    )
    assert result.samples.shape == (2, 2)
    np.testing.assert_allclose(result.samples[:, 1], [0.5, 0.5], rtol=0, atol=1e-12)
    assert np.all(region.classify(result.samples).is_inside)


@pytest.mark.parametrize(
    "group",
    [clique_compatible_groups, exhaustive_score_compatible_groups, worst_incompatible_score_groups],
)
def test_empty_regions_do_not_receive_fabricated_feasible_covers(
    group: Callable[..., object],
) -> None:
    """A failed search in an empty analytical region reports unresolved input."""
    region = AnalyticalRegion(Box([0.0], [1.0]), lambda x: np.ones(len(x)))
    with pytest.raises(ValueError, match="common_design"):
        group(
            [region],
            common_design_finder=lambda regions: CommonDesignResult(False, None, np.inf, 0),
        )


def test_unknown_singletons_do_not_prune_feasible_common_pairs() -> None:
    """Search misses are retryable uncertainty rather than subset proofs."""
    region = AnalyticalRegion(Box([0.0], [1.0]))

    def finder(regions: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Return a feasible pair while leaving singleton search unresolved."""
        return CommonDesignResult(
            len(regions) > 1, np.array([0.5]) if len(regions) > 1 else None, 0, 0
        )

    result = validate_component_commonality([region, region], common_design_finder=finder)
    assert any(np.all(pattern) for pattern in result.patterns)


def test_forbidden_singleton_invalidates_every_containing_group() -> None:
    """Adding variants cannot repair a certified infeasible singleton."""
    assert not assignment_schemes_from_commonality(
        np.array([[True, False]]), is_valid=np.array([False]), unspecified_are_invalid=False
    )


def test_cache_rebinding_recomputes_changed_objective() -> None:
    """A cache cannot reuse an optimum from a different objective."""
    region = AnalyticalRegion(Box([0.0], [1.0]))

    def optimizer(
        objective: Callable[[np.ndarray], float],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        constraint: object,
    ) -> OptimizationResult:
        """Evaluate a feasible bounded best result so far."""
        return OptimizationResult(initial, objective(initial))

    kwargs = dict(
        assignment_schemes=[AssignmentScheme((0,))],
        assignment_bounds=[(np.array([0.0]), np.array([1.0]))],
        optimizer=optimizer,
        cache=SearchCache(),
    )
    first = optimize_component_product_family_exhaustive(lambda x, a: 1.0, [region], **kwargs)
    second = optimize_component_product_family_exhaustive(lambda x, a: 99.0, [region], **kwargs)
    assert first.best.optimization.cost == pytest.approx(1)
    assert second.best.optimization.cost == pytest.approx(99)


def test_definition_rejects_nonfinite_evidence_and_nonbinary_labels() -> None:
    """Public evidence records reject corrupt data at construction."""
    with pytest.raises(ValueError, match="finite"):
        RegionDefinition([[np.nan]], [True])
    with pytest.raises(ValueError, match="is_inside"):
        RegionDefinition([[0.0]], [2])
