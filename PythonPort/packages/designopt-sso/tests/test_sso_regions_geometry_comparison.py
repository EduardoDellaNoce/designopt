"""Test geometric keys, changes, and containment of candidate regions.

A geometry key is a canonical description of the set that a region represents. Geometry change
measures how far two regions differ in normalized coordinates. Containment checks whether one set
lies inside another. A work policy limits the proof work for these comparisons.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from designopt.sso import (
    BoundingBoxRegion,
    Box,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
)
from designopt.sso.regions import (
    AnalyticalRegion,
    GeometryWorkPolicy,
    geometry_change,
    geometry_is_subset,
    geometry_key,
)
from designopt.sso.regions.geometry import (
    GeometryUnavailableError,
    geometry_change_evidence,
    validate_geometry_comparable,
)


def _defined(box: Box, cuts: tuple[PlanarCut, ...] = ()) -> PlanarRegion:
    """Construct full proposal bounds with controlled definition evidence."""
    return PlanarRegion(
        box,
        cuts=cuts,
        sampling_bounds=box,
        definition=RegionDefinition(box.as_array(), np.ones(2, dtype=bool)),
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("maximum_cells", 0),
        ("maximum_linear_programs", 0),
        ("maximum_linear_programs", -1),
        ("maximum_linear_programs", True),
    ],
)
def test_geometry_policy_rejects_invalid_work_limits(name: str, value: object) -> None:
    """Work limits are positive non-Boolean integers; the error names the parameter."""
    with pytest.raises(ValueError, match=name):
        GeometryWorkPolicy(**{name: value})


def test_geometry_change_detects_equal_volume_movement_and_cut_change() -> None:
    """Set-change checks see translations and moving cuts with unchanged bounds."""
    domain = Box([0, 0], [1, 1])
    first = BoundingBoxRegion(domain, Box([0.1, 0.1], [0.3, 0.3]))
    second = BoundingBoxRegion(domain, Box([0.2, 0.1], [0.4, 0.3]))
    assert geometry_change(first, second) == pytest.approx(0.1, abs=1e-10)
    first = PlanarRegion(domain).generated([[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -1], [1, 1])])
    second = PlanarRegion(domain).generated([[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -2], [1, 1])])
    assert geometry_change(first, second) > 0.1


def test_box_geometry_change_uses_region_bounds_instead_of_relaxed_proposals() -> None:
    """A slack proposal envelope cannot conceal changed accepted box geometry."""
    first = BoundingBoxRegion.fit(
        Box([0], [1]),
        [[0.2], [0.4], [0.6], [0.8]],
        [False, True, True, False],
        sampling_box_slack=1,
    )
    second = first.expanded(0.1)
    assert geometry_change(first, second) == pytest.approx(0.1, abs=1e-12)


def test_component_exploration_convergence_is_origin_independent() -> None:
    """Equivalent local bound movement has the same convergence ratio after translation."""

    prior = Box(np.array([0.0, 0.0]), np.array([8.0, 16.0]))
    current = Box(np.array([1.0, 2.0]), np.array([7.0, 14.0]))
    translation = np.array([1e15, -1e15])
    translated_prior = Box(prior.lower + translation, prior.upper + translation)
    translated_current = Box(current.lower + translation, current.upper + translation)

    local_change = geometry_change(
        BoundingBoxRegion(prior, prior), BoundingBoxRegion(prior, current)
    )
    translated_change = geometry_change(
        BoundingBoxRegion(translated_prior, translated_prior),
        BoundingBoxRegion(translated_prior, translated_current),
    )
    assert local_change == pytest.approx(0.125, abs=1e-10)
    assert translated_change == pytest.approx(0.125, abs=1e-10)


def test_geometry_ties_ignore_redundant_descriptions() -> None:
    """Equivalent cut sets have the same canonical key and zero change."""
    domain = Box([0, 0], [1, 1])
    cut = PlanarCut([0.2, 0], [1, 0], [1, 1])
    first = PlanarRegion(domain).generated([[0, 0], [1, 1]], [cut])
    second = first.generated([[0, 0], [1, 1]], [cut, PlanarCut([0.1, 0], [2, 0], [1, 1])])
    assert geometry_key(first) == geometry_key(second)
    assert geometry_change(first, second) == pytest.approx(0.0, abs=1e-10)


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


def test_undefined_hull_geometry_uses_its_explicit_seed_envelope() -> None:
    """Uninitialized hull and bounded-box seeds represent the same set."""
    domain, seed = Box([0, 0], [1, 1]), Box([0.2, 0.3], [0.4, 0.6])
    hull, bounded = ConvexHullRegion(domain, sampling_bounds=seed), BoundingBoxRegion(domain, seed)
    assert geometry_key(hull) == geometry_key(bounded)
    assert geometry_change(hull, bounded) == pytest.approx(0.0, abs=1e-12)


def test_corner_canonical_faces_ignore_redundant_grid_partition() -> None:
    """Dominated corner cuts do not change the exposed region boundary key."""
    domain = Box([0, 0], [1, 1])
    first = CornerRemovalRegion(domain).generated(
        [[0, 0], [1, 1]], [CornerCut([0.4, 0.4], np.array([True, True]))]
    )
    second = CornerRemovalRegion(domain).generated(
        [[0, 0], [1, 1]],
        [
            CornerCut([0.4, 0.4], np.array([True, True])),
            CornerCut([0.7, 0.7], np.array([True, True])),
        ],
    )
    assert geometry_key(first) == geometry_key(second)
    assert geometry_change(first, second) == pytest.approx(0.0, abs=1e-12)


def test_corner_key_merges_l_shaped_faces_in_coordinate_order() -> None:
    """A cube without one octant has twelve merged faces, three of them L-shaped pairs."""
    region = CornerRemovalRegion(
        Box(np.zeros(3), np.full(3, 2.0)),
        cuts=(CornerCut([1.0, 1.0, 1.0], np.array([True, True, True])),),
    )
    # Face rows: axis, plane, lower and upper limits of the other two axes (unit coordinates).
    # Each L-shaped outer face first merges along its first in-plane coordinate.
    faces = [
        [axis, plane, *limits]
        for axis in (0.0, 1.0, 2.0)
        for plane, limits in (
            (0.0, [0.0, 0.0, 1.0, 1.0]),
            (0.5, [0.5, 0.5, 1.0, 1.0]),
            (1.0, [0.0, 0.0, 1.0, 0.5]),
            (1.0, [0.0, 0.5, 0.5, 1.0]),
        )
    ]
    expected = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0, *np.ravel(faces))
    assert geometry_key(region) == pytest.approx(expected, abs=1e-12)


def test_corner_key_ignores_redundant_partition_in_three_dimensions() -> None:
    """A dominated cut refines the face partition, but the merged key is unchanged."""
    domain = Box(np.zeros(3), np.full(3, 2.0))
    corner = CornerCut([1.0, 1.0, 1.0], np.array([True, True, True]))
    dominated = CornerCut([1.5, 1.5, 1.5], np.array([True, True, True]))
    coarse = CornerRemovalRegion(domain, cuts=(corner,))
    refined = CornerRemovalRegion(domain, cuts=(dominated, corner))
    assert geometry_key(refined) == geometry_key(coarse)


def test_empty_corner_geometry_has_a_deterministic_key() -> None:
    """An empty region can participate in a geometry comparison."""
    empty = CornerRemovalRegion(
        Box([0, 0], [1, 1]), cuts=(CornerCut([-1, -1], np.array([True, True])),)
    )
    assert geometry_key(empty) == geometry_key(empty.generated([[0, 0], [1, 1]], empty.cuts))
    assert geometry_change(empty, empty) == pytest.approx(0.0, abs=1e-12)


def test_corner_geometry_distinguishes_boundary_sets_from_empty_sets() -> None:
    """Canonical comparisons account for geometry without occupied cell interiors."""
    bounds = Box([0], [1])
    point = CornerRemovalRegion(bounds, (CornerCut([0.5], [False]), CornerCut([0.5], [True])))
    empty = CornerRemovalRegion(bounds, (CornerCut([0.6], [False]), CornerCut([0.4], [True])))
    assert geometry_key(point) != geometry_key(empty)
    assert geometry_change(point, empty) > 0
    assert not geometry_is_subset(point, empty)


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


def test_geometry_subset_guard_checks_convex_and_corner_sets() -> None:
    """The containment helper distinguishes literal inner/outer sets and corner cuts."""
    domain = Box([0, 0], [1, 1])
    whole = BoundingBoxRegion(domain)
    inner = BoundingBoxRegion(domain, Box([0.2, 0.2], [0.8, 0.8]))
    assert geometry_is_subset(inner, whole)
    assert not geometry_is_subset(whole, inner)
    corner = CornerRemovalRegion(domain, cuts=(CornerCut([0.5, 0.5], [True, True]),))
    smaller = CornerRemovalRegion(domain, cuts=(CornerCut([0.3, 0.3], [True, True]),))
    assert geometry_is_subset(smaller, corner)
    assert not geometry_is_subset(corner, smaller)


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


def test_geometry_work_cap_preflights_boundary_construction() -> None:
    """Small explicit limits reject corner grids and box vertices before construction."""
    domain = Box([0, 0], [1, 1])
    region = CornerRemovalRegion(domain, cuts=(CornerCut([0.5, 0.5], [True, True]),))
    with pytest.raises(ValueError, match="maximum_cells"):
        geometry_key(region, maximum_cells=3)
    with pytest.raises(ValueError, match="maximum_cells"):
        geometry_key(BoundingBoxRegion(domain), maximum_cells=3)


def test_shared_geometry_policy_controls_key_distance_and_containment() -> None:
    """Every built-in comparison uses the caller's scoped proof capacity."""
    region = CornerRemovalRegion(Box([0, 0], [1, 1]), (CornerCut([0.5, 0.5], [True, True]),))
    for operation in (
        lambda: geometry_key(region, policy=GeometryWorkPolicy(1)),
        lambda: geometry_change(region, region, policy=GeometryWorkPolicy(1)),
        lambda: geometry_is_subset(region, region, policy=GeometryWorkPolicy(1)),
    ):
        with pytest.raises(ValueError, match="maximum_cells"):
            operation()
    policy = GeometryWorkPolicy(100)
    assert geometry_change(region, region, policy=policy) == pytest.approx(0, abs=1e-12)
    assert geometry_is_subset(region, region, policy=policy)


def test_fitted_hull_comparison_enforces_optional_solve_limit() -> None:
    """An explicit solve limit returns unavailable evidence without substituting a cheaper proof."""
    domain = Box([0.0], [1.0])
    inner = ConvexHullRegion.fit(domain, [[0.4], [0.6]], [True, True])
    outer = ConvexHullRegion.fit(domain, [[0.3], [0.7]], [True, True])
    assert geometry_is_subset(inner, outer, policy=GeometryWorkPolicy(maximum_linear_programs=2))
    # The symmetric comparison of two two-vertex hulls needs four solves.
    evidence = geometry_change_evidence(
        inner, outer, policy=GeometryWorkPolicy(maximum_linear_programs=3)
    )
    assert not evidence.complete
    assert evidence.change is None
    assert evidence.status == "work-limit"
    assert geometry_change(inner, outer) == pytest.approx(0.1, abs=1e-9)
    with pytest.raises(GeometryUnavailableError, match="maximum_linear_programs"):
        geometry_is_subset(
            inner, outer, policy=GeometryWorkPolicy(maximum_linear_programs=1), maximum_cells=8
        )


def test_qhull_failure_on_flat_hull_vertices_reports_unavailable_arithmetic() -> None:
    """The sliver triangle passes the NumPy rank check, but Qhull rejects it.

    The apex lies 2e-15 above the diagonal from (0, 0) to (1, 1). The smallest singular value
    of the centered vertices is about three times the NumPy rank tolerance. Qhull's roundoff
    estimate is larger, so it reports a flat initial simplex. The edge equations and the area
    ``delta / 2`` follow from the three vertices.
    """
    delta = 2e-15
    region = ConvexHullRegion(
        Box([0.0, 0.0], [1.0, 1.0]),
        vertices=[[0.5, 0.5 + delta], [0.0, 0.0], [1.0, 1.0]],
        equations=[
            [1.0, -1.0, 0.0],
            [-(0.5 + delta), 0.5, 0.0],
            [-(0.5 - delta), 0.5, -delta],
        ],
        volume=delta / 2.0,
    )
    with pytest.raises(GeometryUnavailableError) as caught:
        geometry_key(region)
    assert caught.value.status == "arithmetic-unavailable"
    evidence = geometry_change_evidence(region, region)
    assert evidence.change is None
    assert not evidence.complete
    assert evidence.status == "arithmetic-unavailable"


def test_custom_geometry_capability_receives_the_effective_override() -> None:
    """Typed custom proofs honor a direct cap override through the shared policy."""

    class Geometry:
        """Minimal custom bounded-comparison controlled test example with a three-cell proof."""

        bounds = Box([0], [1])

        def geometry_key(self, *, policy: GeometryWorkPolicy) -> tuple[float, ...]:
            """Return canonical endpoints only if the proof fits the scoped cap."""
            if policy.maximum_cells < 3:
                raise ValueError("maximum_cells")
            return (0.0, 1.0)

        def geometry_change(self, other: object, *, policy: GeometryWorkPolicy) -> float:
            """Use the same bounded proof to establish unchanged geometry."""
            self.geometry_key(policy=policy)
            return 0.0

        def is_geometry_subset_of(self, other: object, *, policy: GeometryWorkPolicy) -> bool:
            """Use the same bounded proof to establish containment."""
            self.geometry_key(policy=policy)
            return True

    region = Geometry()
    validate_geometry_comparable(region)
    for operation in (
        lambda: geometry_key(region, maximum_cells=2),
        lambda: geometry_change(region, region, maximum_cells=2),
        lambda: geometry_is_subset(region, region, maximum_cells=2),
    ):
        with pytest.raises(ValueError, match="maximum_cells"):
            operation()
    assert geometry_is_subset(region, region, maximum_cells=3)
    with pytest.raises(TypeError, match="GeometryComparable"):
        validate_geometry_comparable(AnalyticalRegion(Box([0], [1])))
