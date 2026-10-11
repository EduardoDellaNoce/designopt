"""Verify region arithmetic, truthful geometry proof, and scoped work limits.

Small analytic domains isolate volume, positive growth, containment, and
sampling behavior. Extreme coordinates test the same mathematics after scaling.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pytest

from designopt.sso import (
    BoundingBoxRegion,
    Box,
    ComponentLayout,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    SamplingResult,
    SsoResourcePolicy,
    TrimmingPasses,
    component_trimming_leanness,
    sample_all_feasible,
    sample_individual_feasible,
    sample_set_hit_and_run,
    trim_components,
)
from designopt.sso._component_trimming import _component_leanness_pass, _TrimWork
from designopt.sso.regions.base import TrimmingGeometryUnavailableError
from designopt.sso.regions.geometry import (
    GeometryUnavailableError,
    GeometryWorkPolicy,
    geometry_change,
    geometry_change_evidence,
    geometry_is_subset,
    geometry_key,
)
from designopt.sso.regions.sampling import _wide_chord_endpoints
from designopt.sso.regions.trimming import (
    _trimming_frame,
    corner_cut_candidates,
    corner_removal_candidates,
    planar_cut_candidates,
    planar_trimming_candidates,
)


def test_box_region_balanced_widths_have_unit_measure() -> None:
    """Large and small widths cancel to the manual four-dimensional volume one."""
    box = Box(np.zeros(4), [1e200, 1e200, 1e-200, 1e-200])
    assert BoundingBoxRegion(box, box).measure == pytest.approx(1.0, rel=1e-12)


def test_fixed_box_region_has_zero_measure_despite_wide_free_coordinate() -> None:
    """A fixed coordinate makes the candidate volume zero before width multiplication."""
    domain = Box([-1e308, 0.0], [1e308, 1.0])
    candidate = Box([-1e308, 0.5], [1e308, 0.5])
    assert BoundingBoxRegion(domain, candidate).measure == pytest.approx(0.0, abs=1e-12)


def test_balanced_simplex_has_analytic_normalized_measure() -> None:
    """A four-dimensional unit simplex has fraction 1/24 in a unit-volume box."""
    widths = np.array([1e200, 1e200, 1e-200, 1e-200])
    points = np.vstack((np.zeros(4), np.diag(widths)))
    hull = ConvexHullRegion.fit(
        Box(np.zeros(4), widths), points, [True] * 5, normalize_variables=True
    )
    assert hull.measure == pytest.approx(1.0 / 24.0, rel=1e-12)
    assert hull.classify((widths / 8.0)[None, :]).is_inside[0]


def test_normalized_hull_fit_preserves_a_finite_wide_interval() -> None:
    """The middle half of a width-2e308 domain has finite length 1e308."""
    domain = Box([-1e308], [1e308])
    region = ConvexHullRegion.fit(
        domain, [[-5e307], [5e307]], [True, True], normalize_variables=True
    )
    assert region.measure / 1e308 == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_array_equal(
        region.classify([[-6e307], [0.0], [6e307]]).is_inside, [False, True, False]
    )
    np.testing.assert_allclose(
        domain.unit_coordinates(region.expanded(0.1).sampling_box.as_array()),
        [[0.15], [0.85]],
        atol=1e-12,
    )


def test_normalized_balanced_wide_hull_has_finite_analytic_area() -> None:
    """A width-1e308 rectangle with height-6e-309 has area .6."""
    domain = Box([-1e308, 0.0], [1e308, 1e-308])
    points = [[-5e307, 2e-309], [5e307, 2e-309], [-5e307, 8e-309], [5e307, 8e-309]]
    region = ConvexHullRegion.fit(domain, points, [True] * 4, normalize_variables=True)
    assert region.measure == pytest.approx(0.6, rel=1e-12)
    np.testing.assert_array_equal(
        region.classify([[0.0, 5e-309], [0.0, 1e-309]]).is_inside, [True, False]
    )


def test_subnormal_normalized_hull_reports_unrepresentable_physical_facets() -> None:
    """The finite length cannot justify infinite inverse-width facet coefficients."""
    with pytest.raises(GeometryUnavailableError, match="physical hull facet") as caught:
        ConvexHullRegion.fit(
            Box([0.0], [1e-320]), [[2e-321], [8e-321]], [True, True], normalize_variables=True
        )
    assert caught.value.status == "arithmetic-unavailable"


@pytest.mark.parametrize("width", [1.0, 1e-20])
@pytest.mark.parametrize("normalize_direction", [False, True])
def test_square_hull_growth_preserves_direction_after_unit_change(
    width: float, normalize_direction: bool
) -> None:
    """Positive growth expands a symmetric square by a Euclidean unit direction."""
    domain = Box([0.0, 0.0], [width, width])
    points = width * np.array([[0.4, 0.4], [0.6, 0.4], [0.4, 0.6], [0.6, 0.6]])
    region = ConvexHullRegion.fit(
        domain,
        points,
        [True] * 4,
        normalize_variables=True,
        normalize_growth_direction=normalize_direction,
    )
    grown = region.expanded(0.1)
    np.testing.assert_allclose(
        domain.unit_coordinates(grown.sampling_box.as_array()),
        [[0.32928932188134525, 0.32928932188134525], [0.6707106781186548, 0.6707106781186548]],
        atol=1e-12,
    )
    assert grown.classify(points).is_inside.all()


@pytest.mark.parametrize("normalize_direction", [False, True])
def test_large_interval_hull_grows_without_norm_overflow(normalize_direction: bool) -> None:
    """An interval with finite representable length grows to unit bounds [.3,.7]."""
    domain = Box([0.0], [1e200])
    region = ConvexHullRegion.fit(
        domain,
        [[4e199], [6e199]],
        [True, True],
        normalize_variables=True,
        normalize_growth_direction=normalize_direction,
    )
    np.testing.assert_allclose(
        domain.unit_coordinates(region.expanded(0.1).sampling_box.as_array()),
        [[0.3], [0.7]],
        atol=1e-12,
    )


@pytest.mark.parametrize("kind", ["hull", "planar"])
def test_configured_membership_tolerance_cannot_certify_nominal_geometry(kind: str) -> None:
    """Explicit positive tolerance returns unavailable proof while membership remains usable."""
    if kind == "hull":
        domain = Box([0.0], [1.0])
        strict = ConvexHullRegion.fit(
            domain, [[0.4], [0.6]], [True, True], classification_tolerance=0.0
        )
        proposed = replace(strict, classification_tolerance=1e-6)
        query = [[0.4 - 5e-7]]
    else:
        domain = Box([0.0, 0.0], [1.0, 1.0])
        cut = PlanarCut([0.5, 0.5], [1.0, 1.0], [1.0, 1.0])
        strict = PlanarRegion(domain, tolerance=0.0).generated(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], (cut,)
        )
        proposed = replace(strict, tolerance=1e-6)
        query = [[0.5 - 2e-7, 0.5 - 2e-7]]
    assert proposed.classify(query).is_inside[0]
    assert not strict.classify(query).is_inside[0]
    evidence = geometry_change_evidence(strict, proposed)
    assert not evidence.complete
    assert evidence.change is None
    assert evidence.status == "membership-tolerance"
    with pytest.raises(GeometryUnavailableError, match="configured membership tolerance"):
        geometry_is_subset(proposed, strict)
    with pytest.raises(GeometryUnavailableError, match="configured membership tolerance"):
        geometry_key(proposed)
    assert geometry_is_subset(strict, replace(strict))
    assert geometry_change(strict, replace(strict)) == pytest.approx(0.0, abs=1e-12)


def test_empty_convex_subset_differs_from_symmetric_empty_change() -> None:
    """Empty sets are contained in matching domains, but differ from a nonempty set."""
    domain = Box([0.0], [1.0])
    empty = PlanarRegion(domain).generated(domain.as_array(), (PlanarCut([2.0], [1.0], [1.0]),))
    full = BoundingBoxRegion(domain, domain)
    assert not empty.classify([[0.0], [0.5], [1.0]]).is_inside.any()
    assert geometry_is_subset(empty, full)
    assert geometry_is_subset(empty, empty)
    assert not geometry_is_subset(full, empty)
    assert geometry_change(empty, full) > 0.5
    assert geometry_change(empty, empty) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("normalization", [-1.0, 0.0, 1.0])
def test_planar_growth_uses_the_accepted_signed_direction(normalization: float) -> None:
    """Signed and zero-convention scales retain previously accepted points after growth."""
    domain = Box([0.0], [1.0])
    cut = PlanarCut([0.5], [1.0], [normalization])
    region = PlanarRegion(domain).generated([[0.0], [0.5], [1.0]], (cut,))
    query = [[0.45]] if normalization < 0.0 else [[0.55]]
    assert region.classify(query).is_inside[0]
    grown = region.expanded(0.1)
    assert grown.classify(query).is_inside[0]
    expected = 0.6 if normalization < 0.0 else 0.4
    np.testing.assert_allclose(grown.cuts[0].anchor, [expected], atol=1e-12)


@pytest.mark.parametrize(
    "sampler", [sample_all_feasible, sample_individual_feasible, sample_set_hit_and_run]
)
def test_default_sampling_returns_finite_rows_from_a_wide_interval(
    sampler: Callable[..., SamplingResult],
) -> None:
    """Finite endpoints permit finite samples even when their difference overflows."""
    domain = Box([-1e308], [1e308])
    region = BoundingBoxRegion(domain)
    result = sampler((region,), ComponentLayout(([0],), 1), 4, np.random.default_rng(31))
    assert np.isfinite(result.samples).all()
    assert region.classify(result.samples).is_inside.all()
    assert np.unique(result.samples).size > 1


def test_wide_chord_endpoints_cover_the_analytic_box_segment() -> None:
    """A line through zero spans the finite endpoints of the one-dimensional box."""
    domain = Box([-1e308], [1e308])
    left, right = _wide_chord_endpoints(
        BoundingBoxRegion(domain), np.array([0.0]), np.array([1.0]), domain, 8
    )
    np.testing.assert_allclose(left, [-1e308], rtol=1e-15)
    np.testing.assert_allclose(right, [1e308], rtol=1e-15)


def test_wide_anisotropic_chord_preserves_small_physical_movement() -> None:
    """The line x=y-5e-309 crosses the narrow coordinate's full interval."""
    domain = Box([-1e308, 0.0], [1e308, 1e-308])
    left, right = _wide_chord_endpoints(
        BoundingBoxRegion(domain), np.array([0.0, 5e-309]), np.ones(2) / np.sqrt(2.0), domain, 8
    )
    np.testing.assert_allclose(left / 1e-308, [-0.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(right / 1e-308, [0.5, 1.0], atol=1e-12)


def test_public_wide_hit_and_run_preserves_the_injected_physical_direction() -> None:
    """Chord samples move on x=y-5e-309 even beside an enormous free coordinate."""
    domain = Box([-1e308, 0.0], [1e308, 1e-308])
    region = BoundingBoxRegion(domain, domain, RegionDefinition([[0.0, 5e-309]], [True], [True]))
    result = sample_set_hit_and_run(
        (region,),
        ComponentLayout(([0, 1],), 2),
        4,
        np.random.default_rng(114),
        steps_per_sample=1,
        selection="random",
        sample_design_space=True,
        direction_sampler=lambda box, count, rng: np.tile([1.0, 1.0], (count, 1)),
    )
    assert region.classify(result.samples).is_inside.all()
    assert np.ptp(result.samples[:, 1]) > 0.0
    np.testing.assert_allclose(
        (result.samples[:, 0] - result.samples[:, 1]) / 1e-308, -0.5, atol=1e-12
    )


def test_measure_estimation_samples_wide_box_with_finite_analytic_measure() -> None:
    """The box has width product two although its first width overflows."""
    domain = Box([-1e308, 0.0], [1e308, 1e-308])
    region = PlanarRegion(domain).generated(domain.as_array())
    estimate = region.estimate_measure(16)
    assert estimate.value == pytest.approx(2.0, rel=1e-12)
    assert estimate.standard_error == pytest.approx(0.0, abs=1e-12)


def test_exact_corner_pruning_keeps_a_necessary_wide_boundary_cut() -> None:
    """The lower endpoint stays included; the open removed interval stays excluded."""
    domain = Box([-1e308], [1e308])
    region = CornerRemovalRegion(domain, check_redundancy_cadence=1).generated(domain.as_array())
    with np.errstate(over="ignore"):
        updated = region.updated((CornerCut([-1e308], [True]),))
        np.testing.assert_array_equal(
            updated.classify([[-1e308], [0.0], [1e308]]).is_inside, [True, False, False]
        )


@pytest.mark.parametrize("normalize", [False, True])
def test_wide_planar_proposals_find_a_finite_separating_plane(normalize: bool) -> None:
    """A plane near zero separates the analytic two-point extreme fixture."""
    mask, cuts = planar_trimming_candidates(
        [[-1e308], [1e308]], 1, [True, False], normalize_variables=normalize
    )
    assert np.any(~mask[0] & mask[1])
    assert all(np.isfinite(cut.anchor).all() for cut in cuts)
    assert all(abs(float(cut.anchor[0] / 1e308)) < 1e-12 for cut in cuts)
    domain = Box([-1e308], [1e308])
    for cut in cuts:
        region = PlanarRegion(domain).generated(domain.as_array(), (cut,))
        np.testing.assert_array_equal(region.classify(domain.as_array()).is_inside, [True, False])


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("vectorized", [False, True])
def test_wide_corner_proposals_include_a_finite_kept_row_separator(
    normalize: bool, vectorized: bool
) -> None:
    """All-corner search includes an open positive orthant anchored near zero."""
    mask, cuts = corner_removal_candidates(
        [[-1e308], [1e308]],
        1,
        [True, False],
        normalize_variables=normalize,
        use_vectorized_operations=vectorized,
    )
    eligible = ~mask[0] & mask[1]
    assert eligible.any()
    for selected in np.flatnonzero(eligible):
        assert np.isfinite(cuts[selected].anchor).all()
        assert abs(float(cuts[selected].anchor[0] / 1e308)) < 1e-12
        domain = Box([-1e308], [1e308])
        region = CornerRemovalRegion(domain).generated(domain.as_array(), (cuts[selected],))
        np.testing.assert_array_equal(region.classify(domain.as_array()).is_inside, [True, False])


@pytest.mark.parametrize("width", [1.0, 1e308])
def test_simple_trimming_helpers_place_separators_at_the_analytic_midpoint(width: float) -> None:
    """A kept negative endpoint and rejected positive endpoint have midpoint zero."""
    domain = Box([-width], [width])
    plane_cuts = planar_cut_candidates([width], [[-width]])
    corner_cuts = corner_cut_candidates([width], [[-width]])
    assert plane_cuts, "distinct endpoints require a separating plane proposal"
    assert corner_cuts, "distinct endpoints require a separating corner proposal"
    for cut in plane_cuts:
        np.testing.assert_allclose(cut.anchor / width, [0.0], atol=1e-12)
        region = PlanarRegion(domain).generated(domain.as_array(), (cut,))
        np.testing.assert_array_equal(region.classify(domain.as_array()).is_inside, [True, False])
    for corner in corner_cuts:
        np.testing.assert_allclose(corner.anchor / width, [0.0], atol=1e-12)
        corner_region = CornerRemovalRegion(domain).generated(domain.as_array(), (corner,))
        np.testing.assert_array_equal(
            corner_region.classify(domain.as_array()).is_inside, [True, False]
        )


def test_binary_trimming_frame_preserves_extreme_coordinate_ratios() -> None:
    """Common rescaling keeps finite spans and restores the original physical coordinates."""
    points = np.array([[-1e308, 2e307], [1e308, -4e307]])
    work, exponent = _trimming_frame(points)
    assert np.isfinite(np.ptp(work, axis=0)).all()
    np.testing.assert_allclose(work[0, 1] / work[1, 1], -0.5, atol=1e-12)
    np.testing.assert_allclose(np.ldexp(work, exponent), points, rtol=1e-15)


def test_unrepresentable_common_trimming_frame_reports_unavailable_geometry() -> None:
    """A scale transform that loses a nonzero coordinate cannot return ordinary proposals."""
    points = [[-1e308, 1e-308], [1e308, -1e-308]]
    with pytest.raises(TrimmingGeometryUnavailableError, match="trimming coordinates"):
        planar_trimming_candidates(points, 1, [True, False])
    with pytest.raises(TrimmingGeometryUnavailableError, match="trimming coordinates"):
        corner_removal_candidates(points, 1, [True, False])


@pytest.mark.parametrize("kind", [PlanarRegion, CornerRemovalRegion, BoundingBoxRegion])
def test_component_proposal_unavailable_keeps_geometry_and_processes_available_peer(
    kind: type[PlanarRegion] | type[CornerRemovalRegion] | type[BoundingBoxRegion],
) -> None:
    """Failed arithmetic in one component cannot hide a useful cut from its peer."""
    points = np.array([[-1e308, 1e-308, 0.2], [1e308, -1e-308, 0.8]])
    with np.errstate(over="ignore"):
        affected = kind(Box([-1e308, -1e-308], [1e308, 1e-308])).generated(points[:, :2])
        result = trim_components(
            points,
            [True, False],
            [1],
            (affected, BoundingBoxRegion(Box([0.0], [1.0]))),
            ComponentLayout(([0, 1], [2]), 3),
            passes=TrimmingPasses.SINGLE,
        )
    np.testing.assert_array_equal(result.regions[0].classify(points[:, :2]).is_inside, [True, True])
    np.testing.assert_array_equal(
        result.regions[1].classify(points[:, 2:]).is_inside, [True, False]
    )
    assert result.residual_exclusions == 0
    assert result.search_complete is False
    assert any(
        not item.complete and item.change is None and item.status == "arithmetic-unavailable"
        for item in result.trimming_geometry_evidence
    )


def test_leanness_proposal_unavailable_retains_geometry_and_explicit_evidence() -> None:
    """The internal evidence route keeps safe peer work; the tuple-only route raises."""
    points = np.array([[-1e308, 1e-308, 0.2], [1e308, -1e-308, 0.8]])
    layout = ComponentLayout(([0, 1], [2]), 3)
    regions = (
        PlanarRegion(Box([-1e308, -1e-308], [1e308, 1e-308])),
        BoundingBoxRegion(Box([0.0], [1.0])),
    )
    work = _TrimWork(SsoResourcePolicy(), GeometryWorkPolicy(), False)
    with np.errstate(over="ignore"):
        result, _ = _component_leanness_pass(
            points, [True, False], [1], layout, regions, collect_diagnostics=False, work=work
        )
        with pytest.raises(TrimmingGeometryUnavailableError, match="leanness proposal"):
            component_trimming_leanness(points, [True, False], [1], layout, regions)
    np.testing.assert_array_equal(result[0].classify(points[:, :2]).is_inside, [True, True])
    np.testing.assert_array_equal(result[1].classify(points[:, 2:]).is_inside, [True, False])
    assert any(
        not item.complete and item.change is None and item.status == "arithmetic-unavailable"
        for item in work.trimming_unavailable
    )


class _UnavailableTrialRegion(PlanarRegion):
    """Controlled region with available proposal masks and unavailable individual trials."""

    def apply_trimming(
        self, samples: object, is_inside: object, information: Sequence[object]
    ) -> PlanarRegion:
        """Refresh evidence normally, but reject a requested trial's geometry."""
        if information:
            raise TrimmingGeometryUnavailableError("controlled individual trial geometry")
        return super().apply_trimming(samples, is_inside, information)


def test_unavailable_individual_trials_do_not_certify_complete_trim_or_leanness() -> None:
    """Available peer cuts survive, but omitted trial geometry remains explicit."""
    points = np.array([[0.2, 0.2], [0.8, 0.8]])
    regions = (_UnavailableTrialRegion(Box([0.0], [1.0])), BoundingBoxRegion(Box([0.0], [1.0])))
    layout = ComponentLayout(([0], [1]), 2)
    trimmed = trim_components(
        points, [True, False], [1], regions, layout, passes=TrimmingPasses.SINGLE
    )
    assert trimmed.search_complete is False
    assert trimmed.residual_exclusions == 0
    assert any(
        not item.complete and item.change is None for item in trimmed.trimming_geometry_evidence
    )
    work = _TrimWork(SsoResourcePolicy(), GeometryWorkPolicy(), False)
    lean, _ = _component_leanness_pass(
        points, [True, False], [1], layout, regions, collect_diagnostics=False, work=work
    )
    np.testing.assert_array_equal(lean[0].classify(points[:, :1]).is_inside, [True, True])
    np.testing.assert_array_equal(lean[1].classify(points[:, 1:]).is_inside, [True, False])
    assert any(not item.complete and item.change is None for item in work.trimming_unavailable)


@dataclass(frozen=True, slots=True, eq=False)
class _UnavailableStatusRegion(PlanarRegion):
    """Controlled proposal or trial failure with an explicit unavailable reason."""

    unavailable_status: str = "work-limit"
    unavailable_stage: str = "proposal"

    def propose_trimming(
        self, samples: object, remove_index: int, is_keep: object
    ) -> tuple[np.ndarray, tuple[object, ...]]:
        """Report the selected cause at the proposal stage, or produce normal cuts."""
        if self.unavailable_stage == "proposal":
            raise GeometryUnavailableError("controlled proposal", status=self.unavailable_status)
        return PlanarRegion.propose_trimming(self, samples, remove_index, is_keep)

    def apply_trimming(
        self, samples: object, is_inside: object, information: Sequence[object]
    ) -> PlanarRegion:
        """Refresh normally, and report the selected cause for an individual trial."""
        if information and self.unavailable_stage == "trial":
            raise GeometryUnavailableError("controlled trial", status=self.unavailable_status)
        return PlanarRegion.apply_trimming(self, samples, is_inside, information)


@pytest.mark.parametrize("stage", ["proposal", "trial"])
@pytest.mark.parametrize("resource_first", [False, True])
def test_distinct_unavailable_causes_survive_trim_and_leanness_collection(
    stage: str, resource_first: bool
) -> None:
    """Both resource and arithmetic causes survive either order; repeated causes appear once."""
    statuses = ("work-limit", "arithmetic-unavailable")
    if not resource_first:
        statuses = statuses[::-1]
    points = np.array([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]])
    regions = tuple(
        _UnavailableStatusRegion(
            Box([0.0], [1.0]), unavailable_status=status, unavailable_stage=stage
        )
        for status in (*statuses, statuses[0])
    )
    layout = ComponentLayout(([0], [1], [2]), 3)
    trimmed = trim_components(
        points, [True, False], [1], regions, layout, passes=TrimmingPasses.SINGLE
    )
    assert trimmed.search_complete is False
    assert trimmed.residual_exclusions == 1
    for status in ("work-limit", "arithmetic-unavailable"):
        assert sum(item.status == status for item in trimmed.trimming_geometry_evidence) == 1
    assert all(
        item.change is None and not item.complete for item in trimmed.trimming_geometry_evidence
    )
    work = _TrimWork(SsoResourcePolicy(), GeometryWorkPolicy(), False)
    lean, _ = _component_leanness_pass(
        points, [True, False], [1], layout, regions, collect_diagnostics=False, work=work
    )
    for status in ("work-limit", "arithmetic-unavailable"):
        assert sum(item.status == status for item in work.trimming_unavailable) == 1
    for region, indices in zip(lean, layout.indices, strict=True):
        np.testing.assert_array_equal(region.classify(points[:, indices]).is_inside, [True, True])


@pytest.mark.parametrize("only_anchors", [False, True])
@pytest.mark.parametrize("batch_size", [1, 64])
def test_inactive_planar_evidence_controls_preserve_exact_half_space_proof(
    only_anchors: bool, batch_size: int
) -> None:
    """Retained compatibility controls cannot select finite-evidence pruning."""
    domain = Box([0.0], [1.0])
    region = PlanarRegion(
        domain,
        use_only_other_anchors_in_redundancy_check=only_anchors,
        redundancy_batch_size=batch_size,
    ).generated(domain.as_array())
    updated = region.updated((PlanarCut([0.4], [1.0], [1.0]), PlanarCut([0.2], [1.0], [1.0])))
    np.testing.assert_array_equal(
        updated.classify([[0.0], [0.3], [0.5], [1.0]]).is_inside, [False, False, True, True]
    )


@pytest.mark.parametrize("only_anchors", [False, True])
@pytest.mark.parametrize("batch_size", [1, 64])
def test_corner_proof_controls_preserve_necessary_open_boundary_cut(
    only_anchors: bool, batch_size: int
) -> None:
    """Exact partition batching retains a boundary that finite anchor evidence could miss."""
    domain = Box([0.0], [1.0])
    region = CornerRemovalRegion(
        domain,
        check_redundancy_cadence=1,
        use_only_other_anchors_in_redundancy_check=only_anchors,
        redundancy_batch_size=batch_size,
    ).generated(domain.as_array())
    updated = region.updated((CornerCut([0.0], [True]),))
    np.testing.assert_array_equal(
        updated.classify([[0.0], [0.5], [1.0]]).is_inside, [True, False, False]
    )


def test_fitted_hull_comparison_enforces_optional_solve_and_array_limits() -> None:
    """Explicit limits return unavailable evidence without substituting a cheaper proof."""
    domain = Box([0.0], [1.0])
    inner = ConvexHullRegion.fit(domain, [[0.4], [0.6]], [True, True])
    outer = ConvexHullRegion.fit(domain, [[0.3], [0.7]], [True, True])
    assert geometry_is_subset(inner, outer, policy=GeometryWorkPolicy(maximum_linear_programs=2))
    for policy in (
        GeometryWorkPolicy(maximum_linear_programs=3),
        GeometryWorkPolicy(maximum_work_bytes=1),
    ):
        evidence = geometry_change_evidence(inner, outer, policy=policy)
        assert not evidence.complete
        assert evidence.change is None
        assert evidence.status == "work-limit"
    assert geometry_change(inner, outer) == pytest.approx(0.1, abs=1e-9)
    with pytest.raises(GeometryUnavailableError, match="maximum_linear_programs"):
        geometry_is_subset(
            inner, outer, policy=GeometryWorkPolicy(maximum_linear_programs=1), maximum_cells=8
        )


@pytest.mark.parametrize("name", ["maximum_linear_programs", "maximum_work_bytes"])
@pytest.mark.parametrize("value", [0, -1, True])
def test_geometry_work_limits_require_positive_nonboolean_values(name: str, value: object) -> None:
    """Malformed optional limits fail at policy construction with their parameter name."""
    with pytest.raises(ValueError, match=name):
        GeometryWorkPolicy(**{name: value})
