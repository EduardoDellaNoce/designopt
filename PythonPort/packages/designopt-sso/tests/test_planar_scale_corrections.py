"""Check planar geometry across physical scales and bounded reconstruction work.

Manual half-spaces give analytic membership, slice lengths, and box volumes.
Unavailable boundary work must preserve candidates and cannot certify convergence.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso import (
    BoundingBoxRegion,
    Box,
    BoxSsoOptions,
    ComponentLayout,
    ComponentSsoOptions,
    ComponentTrimmingControls,
    DesignEvaluation,
    LeannessPolicy,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    SamplingResult,
    optimize_components,
    trim_components,
)
from designopt.sso._component_convergence import _component_converged
from designopt.sso._geometry_policy import GeometryUnavailableError, GeometryWorkPolicy
from designopt.sso.box import _box_geometry_key, _box_iteration_converged
from designopt.sso.models import OptimizationPhase, SsoTerminationReason
from designopt.sso.regions._planar_geometry import (
    _weighted_terms,
    cut_restricts_box,
    displacement_directions,
    normalized_halfspaces,
    planar_deficits,
    unit_directions,
)
from designopt.sso.regions.geometry import (
    geometry_change,
    geometry_change_evidence,
    geometry_is_subset,
    geometry_key,
)
from designopt.sso.regions.planar import prune_planar_cuts


def _defined(box: Box, cuts: tuple[PlanarCut, ...] = ()) -> PlanarRegion:
    """Construct full proposal bounds with controlled definition evidence."""
    return PlanarRegion(
        box,
        cuts=cuts,
        sampling_bounds=box,
        definition=RegionDefinition(box.as_array(), np.ones(2, dtype=bool)),
    )


@pytest.mark.parametrize("width", [1e-16, 1e-9, 1.0, 1e9])
def test_halfspace_membership_scales_with_its_coordinates(width: float) -> None:
    """The plane at half the interval excludes its lower endpoint in every unit."""
    region = _defined(Box([0], [width]), (PlanarCut([width / 2], [1], [width]),))
    classification = region.classify([[0], [width / 2], [width]], include_bounding_box=False)
    np.testing.assert_array_equal(classification.is_inside, [False, True, True])
    assert classification.score[0] == pytest.approx(0.5, abs=1e-13)
    # The upper box boundary has zero residual and controls the combined score.
    assert classification.score[2] == pytest.approx(0.0, abs=1e-13)


def test_translated_membership_and_query_rows_keep_local_tolerances() -> None:
    """Translation and an unrelated distant row do not relax a plane test."""
    region = PlanarRegion(
        Box([1000, 0], [1001, 1e300]),
        cuts=(PlanarCut([1000.5, 0], [1, 0], [1, 1]),),
    )
    alone = region.classify([[1000.49, 0.5]], include_bounding_box=False)
    together = region.classify([[1000.49, 0.5], [1001, 1e300]], include_bounding_box=False)
    assert not alone.is_inside[0]
    np.testing.assert_array_equal(together.is_inside, [False, True])
    assert together.score[0] == pytest.approx(alone.score[0], abs=1e-13)


def test_weighted_projection_handles_extreme_cancellation() -> None:
    """Representable projection survives products whose original ordering overflowed."""
    cut = PlanarCut([0, 0], [1e-308, -1e-308], [1e-100, 1e-100])
    points = np.array([[1e308, 1e308]])
    deficit = planar_deficits((cut,), points, 0.0)
    np.testing.assert_allclose(deficit, [[0]], atol=1e-12)
    assert (
        PlanarRegion(Box([0, 0], [1e308, 1e308]), cuts=(cut,))
        .classify(points, include_bounding_box=False)
        .is_inside[0]
    )


def test_scaled_difference_preserves_extreme_finite_endpoint_projection() -> None:
    """A difference wider than float64 still has a finite weighted projection."""
    terms, exponent = _weighted_terms(np.array([[1e308]]), np.array([[-1e308]]), np.array([1e-308]))
    restored = np.ldexp(terms.sum(axis=1), exponent)
    np.testing.assert_allclose(restored, [2], atol=1e-13)


@pytest.mark.parametrize("width", [1e-16, 1e-9, 1.0])
def test_redundant_cut_preserves_analytic_interval(width: float) -> None:
    """A plane behind the lower bound cannot inflate or empty the interval."""
    cut = PlanarCut([-width / 2], [1], [width])
    region = _defined(Box([0], [width]), (cut,))
    vertices, _, length = region.convex_hull()
    np.testing.assert_allclose(vertices, [[0], [width]], rtol=1e-12, atol=width * 1e-12)
    assert length == pytest.approx(width, rel=1e-12)
    assert not cut_restricts_box(cut, region.bounds)
    assert prune_planar_cuts((cut,), region.bounds) == ()


def test_opposite_sign_extreme_domain_retains_both_endpoints() -> None:
    """Overflowing physical width does not produce empty or collapsed geometry."""
    box = Box([-1e308], [1e308])
    region = _defined(box, (PlanarCut([-1e308], [1], [1e308]),))
    vertices, _, length = region.convex_hull()
    np.testing.assert_allclose(vertices / 1e308, [[-1], [1]], atol=1e-12)
    assert np.isinf(length)
    np.testing.assert_array_equal(region.classify(box.as_array()).is_inside, [True, True])
    assert geometry_change(region, _defined(box)) == pytest.approx(0, abs=1e-12)


def test_mixed_overflow_and_finite_cut_rows_reconstruct_same_interval() -> None:
    """Only the row with an overflowing coordinate difference needs scaling."""
    box = Box([-1e308], [1e308])
    region = _defined(
        box,
        (PlanarCut([-1e308], [1], [1e308]), PlanarCut([0], [1], [1e308])),
    )
    vertices, _, _ = region.convex_hull()
    np.testing.assert_allclose(vertices / 1e308, [[0], [1]], atol=1e-12)
    np.testing.assert_array_equal(region.classify(box.as_array()).is_inside, [False, True])


def test_fixed_slice_keeps_small_free_interval_and_plane_tolerance() -> None:
    """A fixed coordinate near its plane uses plane tolerance, with physical bounds retained."""
    box = Box([0, 0], [1, 1e-9])
    region = _defined(box, (PlanarCut([0.5, 0], [1, 0], [1, 1]),))
    vertices, _, length = region.convex_hull(tolerance=1e-9, fixed_variables=[0.5 - 1e-12, np.nan])
    np.testing.assert_allclose(vertices, [[0], [1e-9]], rtol=1e-12, atol=1e-21)
    assert length == pytest.approx(1e-9, rel=1e-12)
    empty, _, zero = region.convex_hull(fixed_variables=[0.4, np.nan])
    assert empty.size == 0
    assert zero == pytest.approx(0, abs=1e-21)


def test_box_redundancy_is_removed_before_intersection_budget() -> None:
    """Twenty-four redundant cuts leave the six-dimensional unit box volume one."""
    box = Box(np.zeros(6), np.ones(6))
    cuts = tuple(PlanarCut(-np.ones(6), np.arange(1, 7) + index, np.ones(6)) for index in range(24))
    result = _defined(box, cuts).convex_hull_evidence(maximum_candidates=1000)
    assert result.complete and result.status == "complete"
    assert result.measure == pytest.approx(1, abs=1e-11)
    np.testing.assert_allclose(result.vertices.min(axis=0), np.zeros(6), atol=1e-12)
    np.testing.assert_allclose(result.vertices.max(axis=0), np.ones(6), atol=1e-12)


def test_normalized_halfspace_has_literal_unit_box_coefficients() -> None:
    """The small-domain midpoint plane becomes the dimensionless inequality u >= .5."""
    box = Box([0], [1e-16])
    matrix, threshold, empty = normalized_halfspaces(
        (PlanarCut([5e-17], [1], [1e-16]),), box, box.lower, np.array([0]), 1e-9, box
    )
    assert not empty
    np.testing.assert_allclose(matrix, [[1]], atol=1e-12)
    np.testing.assert_allclose(threshold, [0.5], atol=1e-12)


def test_unavailable_hull_does_not_mean_empty_or_converged() -> None:
    """A hard work cap gives None geometry while membership remains usable."""
    region = _defined(Box([0, 0], [1, 1]))
    result = region.convex_hull_evidence(maximum_candidates=1)
    assert not result.complete and result.status == "work-limit"
    assert result.vertices is None and result.simplices is None and result.measure is None
    assert region.classify([[0.5, 0.5]]).is_inside[0]
    policy = GeometryWorkPolicy(maximum_cells=1)
    evidence = geometry_change_evidence(region, region, policy=policy)
    assert evidence.change is None and not evidence.complete and evidence.status == "work-limit"
    assert not _component_converged(
        phase=OptimizationPhase.EXPLORATION,
        performed_trim=True,
        prior_regions=(region,),
        current_regions=(region,),
        purity=1,
        purity_satisfied=True,
        options=ComponentSsoOptions(geometry_work=policy, fixed_exploration_iterations=False),
    )
    with pytest.raises(GeometryUnavailableError, match="maximum_candidates"):
        region.convex_hull(maximum_candidates=1)
    with pytest.raises(GeometryUnavailableError) as unavailable:
        geometry_is_subset(region, region, policy=policy)
    assert unavailable.value.status == "work-limit"


def test_trimming_tie_keeps_usable_candidate_and_records_work_limit() -> None:
    """An unavailable canonical key does not discard equally ranked valid cuts."""
    points = np.array([[0.25, 0.25], [0.75, 0.75]])
    result = trim_components(
        points,
        [True, False],
        [1],
        (_defined(Box([0, 0], [1, 1])),),
        ComponentLayout(([0, 1],), 2),
        cut_cost=lambda diagnostic: (float(diagnostic.viable_inside),),
        controls=ComponentTrimmingControls(
            geometry_work=GeometryWorkPolicy(1), retain_diagnostics=False
        ),
    )
    assert result.regions[0].classify(points[:1]).is_inside[0]
    assert result.residual_exclusions == 0
    assert result.search_complete
    assert any(
        item.status == "work-limit" and not item.complete for item in result.geometry_tie_evidence
    )


def test_empty_completed_hull_keeps_zero_measure() -> None:
    """An infeasible half-space is completed empty geometry rather than unavailable work."""
    region = _defined(Box([0], [1]), (PlanarCut([2], [1], [1]),))
    result = region.convex_hull_evidence()
    assert result.complete and result.status == "complete"
    assert result.vertices.size == 0
    assert result.measure == pytest.approx(0, abs=1e-12)


def test_unrepresentable_projection_is_explicitly_unavailable() -> None:
    """Extreme cancellation cannot silently certify empty or complete geometry."""
    region = _defined(
        Box([1, 0], [2, 1]),
        (PlanarCut([1e308, 1e308], [1, -1], [1, 1]),),
    )
    result = region.convex_hull_evidence()
    assert not result.complete and result.status == "arithmetic-unavailable"
    assert result.vertices is None and result.measure is None
    evidence = geometry_change_evidence(region, region)
    assert not evidence.complete and evidence.status == "arithmetic-unavailable"
    assert evidence.change is None
    with pytest.raises(GeometryUnavailableError) as unavailable:
        planar_deficits(region.cuts, np.array([[1.0, 0.0]]), None)
    assert unavailable.value.status == "arithmetic-unavailable"


@pytest.mark.parametrize("width", [1e-16, 1.0, 1e300])
def test_growth_uses_the_same_fraction_in_every_physical_unit(width: float) -> None:
    """Ten-percent growth moves [.4, .6] to [.3, .7] even at extreme scales."""
    box = Box([0], [width])
    region = PlanarRegion(box).generated([[0.4 * width], [0.6 * width]])
    expanded = region.expanded(0.1)
    np.testing.assert_allclose(expanded.sampling_box.as_array() / width, [[0.3], [0.7]], atol=1e-12)
    np.testing.assert_array_equal(
        expanded.classify(np.array([[0.31], [0.69], [0.8]]) * width).is_inside,
        [True, True, False],
    )


def test_direction_helpers_keep_small_and_extreme_vectors() -> None:
    """Nonzero vectors retain their direction without an absolute epsilon cutoff."""
    np.testing.assert_allclose(
        unit_directions(np.array([[1e-300, 0], [1e308, 1e308], [0, 0]])),
        [[1, 0], [2**-0.5, 2**-0.5], [0, 0]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        displacement_directions(np.array([[1e308]]), np.array([-1e308])), [[1]], atol=1e-12
    )


def test_box_comparison_remains_analytic_at_extreme_widths() -> None:
    """Moving one endpoint by half a domain gives change .5 without vertex enumeration."""
    domain = Box([-1e308], [1e308])
    full = BoundingBoxRegion(domain, domain)
    half = BoundingBoxRegion(domain, Box([0], [1e308]))
    assert geometry_change(full, half, policy=GeometryWorkPolicy(1)) == pytest.approx(
        0.5, abs=1e-12
    )


def test_box_optimizer_does_not_converge_after_large_extreme_domain_change() -> None:
    """Finite endpoint movement cannot vanish after division by an overflowing width."""
    domain = Box([-1e308], [1e308])
    half = Box([0], [1e308])
    options = BoxSsoOptions(fixed_exploration_iterations=False)
    assert not _box_iteration_converged(
        OptimizationPhase.EXPLORATION, domain, half, domain, True, 1.0, options
    )
    assert _box_iteration_converged(
        OptimizationPhase.EXPLORATION, domain, domain, domain, True, 1.0, options
    )
    np.testing.assert_allclose(_box_geometry_key(domain, domain), [0, 1], atol=1e-12)
    np.testing.assert_allclose(_box_geometry_key(half, domain), [0.5, 1], atol=1e-12)


def test_canonical_key_ignores_reordered_redundant_cuts() -> None:
    """Equivalent clipped half-spaces have the same canonical geometric key."""
    box = Box([0, 0], [1e-9, 1e-9])
    active = PlanarCut([5e-10, 0], [1, 0], [1e-9, 1e-9])
    redundant = PlanarCut([-1e-9, -1e-9], [1, 1], [1e-9, 1e-9])
    np.testing.assert_allclose(
        geometry_key(_defined(box, (active, redundant))),
        geometry_key(_defined(box, (redundant, active, active))),
        atol=1e-12,
    )


def test_optimizer_retains_region_and_reports_unavailable_boundary_work() -> None:
    """An exploration work cap preserves useful designs and returns explicit incomplete evidence."""
    points = np.array([[0.25, 0.25], [0.25, 0.75], [0.75, 0.5]])

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Retain the two rows left of x=.5 and reject the third row."""
        return DesignEvaluation(samples[:, :1] - 0.5, -np.ones((samples.shape[0], 1)))

    result = optimize_components(
        evaluator,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        ComponentLayout(([0, 1],), 2),
        options=ComponentSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            number_samples=3,
            growth_rate=0,
            adaptive_growth=False,
            exploration_purity=0.6,
            fixed_exploration_iterations=False,
            geometry_work=GeometryWorkPolicy(1),
            apply_leanness=LeannessPolicy.NEVER,
            use_padding=False,
            use_shape_samples_exploration=False,
            candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                points, np.empty((0, 2)), count, 1
            ),
        ),
    )
    assert result.termination_reason is SsoTerminationReason.ITERATION_LIMIT
    assert result.candidate_regions[0].classify(points[:2]).is_inside.all()
    assert result.final_measure is not None and result.final_measure > 0
    assert any(not item.complete and item.change is None for item in result.final_geometry_evidence)
    assert any(
        not item.complete for record in result.iterations for item in record.geometry_evidence
    )
