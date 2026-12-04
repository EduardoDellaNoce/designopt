# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test geometry change and containment of candidate regions under a work policy."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    BoundingBoxRegion,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
)
from designoptpy.sso.regions import (
    AnalyticalRegion,
    GeometryWorkPolicy,
    describe_geometry,
    geometry_change,
    geometry_is_subset,
)
from designoptpy.sso.regions.geometry import (
    GeometryEvidence,
    GeometryUnavailableError,
    _corner_faces,
    geometry_change_evidence,
    validate_geometry_comparable,
)


def _defined(box: Box, cuts: tuple[PlanarCut, ...] = ()) -> PlanarRegion:
    """Return a planar region on ``box`` with ``cuts`` and full definition evidence."""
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
        ("maximum_combinations", 0),
        ("precision_digits", 16),
        ("precision_digits", -1),
        ("precision_digits", True),
    ],
)
def test_geometry_policy_rejects_invalid_work_limits(name: str, value: int | bool) -> None:
    """Invalid work limits and precision settings fail with an error that names the parameter."""
    with pytest.raises(ValueError, match=name):
        GeometryWorkPolicy(**{name: value})


def test_box_geometry_change_uses_the_comparison_precision() -> None:
    """Box geometry change rounds at the selected comparison precision."""
    domain = Box([0.0], [1.0])
    first = BoundingBoxRegion(domain, Box([0.2], [0.6]))
    second = BoundingBoxRegion(domain, Box([0.2], [0.6 + 1e-13]))
    # A face move of 1e-13 of the domain width rounds to zero at the default twelve digits.
    assert geometry_change(first, second) == 0.0
    # Fifteen digits resolve it, as for convex vertices and corner faces.
    fine = GeometryWorkPolicy(precision_digits=15)
    assert geometry_change(first, second, policy=fine) == pytest.approx(1e-13, abs=1e-15)


def test_geometry_change_detects_equal_volume_movement_and_cut_change() -> None:
    """Geometry change detects equal-volume translations and moved cuts."""
    domain = Box([0, 0], [1, 1])
    first = BoundingBoxRegion(domain, Box([0.1, 0.1], [0.3, 0.3]))
    second = BoundingBoxRegion(domain, Box([0.2, 0.1], [0.4, 0.3]))
    assert geometry_change(first, second) == pytest.approx(0.1, abs=1e-10)
    first = PlanarRegion(domain).generated([[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -1], [1, 1])])
    second = PlanarRegion(domain).generated([[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -2], [1, 1])])
    assert geometry_change(first, second) > 0.1


def test_box_geometry_change_uses_region_bounds_instead_of_relaxed_proposals() -> None:
    """Box geometry change uses region bounds, not a slack proposal envelope."""
    first = BoundingBoxRegion.fit(
        Box([0], [1]),
        [[0.2], [0.4], [0.6], [0.8]],
        [False, True, True, False],
        sampling_box_slack=1,
    )
    second = first.expanded(0.1)
    assert geometry_change(first, second) == pytest.approx(0.1, abs=1e-12)


def test_component_exploration_convergence_is_origin_independent() -> None:
    """Normalized convergence evidence does not depend on the coordinate origin."""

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


def test_geometry_change_ignores_redundant_descriptions() -> None:
    """Redundant cut descriptions of the same set have zero geometry change."""
    domain = Box([0, 0], [1, 1])
    cut = PlanarCut([0.2, 0], [1, 0], [1, 1])
    first = PlanarRegion(domain).generated([[0, 0], [1, 1]], [cut])
    second = first.generated([[0, 0], [1, 1]], [cut, PlanarCut([0.1, 0], [2, 0], [1, 1])])
    assert geometry_change(first, second) == pytest.approx(0.0, abs=1e-10)


def test_geometry_change_ignores_reordered_redundant_cuts() -> None:
    """Reordered and duplicate cuts in a tiny domain have zero geometry change."""
    box = Box([0, 0], [1e-9, 1e-9])
    active = PlanarCut([5e-10, 0], [1, 0], [1e-9, 1e-9])
    redundant = PlanarCut([-1e-9, -1e-9], [1, 1], [1e-9, 1e-9])
    change = geometry_change(
        _defined(box, (active, redundant)), _defined(box, (redundant, active, active))
    )
    assert change == pytest.approx(0.0, abs=1e-12)


def test_undefined_hull_geometry_uses_its_explicit_seed_envelope() -> None:
    """A pending hull compares as its explicit seed box."""
    domain, seed = Box([0, 0], [1, 1]), Box([0.2, 0.3], [0.4, 0.6])
    hull, bounded = ConvexHullRegion(domain, sampling_bounds=seed), BoundingBoxRegion(domain, seed)
    assert geometry_change(hull, bounded) == pytest.approx(0.0, abs=1e-12)
    # A pending planar region is the same box. Box regions compare and prove containment by
    # their endpoints, so a one-cell work cap completes.
    planar = PlanarRegion(domain).initialize_from_box(seed)
    tight = GeometryWorkPolicy(maximum_cells=1, maximum_combinations=1)
    assert geometry_change(hull, planar, policy=tight) == 0.0
    assert geometry_is_subset(planar, bounded, policy=tight)


def test_corner_change_ignores_redundant_grid_partition() -> None:
    """Dominated corner cuts do not change the exposed boundary."""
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
    assert geometry_change(first, second) == pytest.approx(0.0, abs=1e-12)


def test_corner_change_ignores_redundant_partition_in_three_dimensions() -> None:
    """A redundant three-dimensional corner partition keeps the merged canonical faces."""
    domain = Box(np.zeros(3), np.full(3, 2.0))
    corner = CornerCut([1.0, 1.0, 1.0], np.array([True, True, True]))
    dominated = CornerCut([1.5, 1.5, 1.5], np.array([True, True, True]))
    coarse = CornerRemovalRegion(domain, cuts=(corner,))
    refined = CornerRemovalRegion(domain, cuts=(dominated, corner))
    assert geometry_change(refined, coarse) == pytest.approx(0.0, abs=1e-12)


def test_corner_faces_merge_along_the_in_plane_coordinates_in_order() -> None:
    """Corner faces merge along the in-plane coordinates in order, x before y."""
    domain = Box(np.zeros(3), np.full(3, 2.0))
    region = (
        CornerRemovalRegion(domain)
        .initialize_from_box(domain)
        .updated((CornerCut([1.0, 1.0, 0.0], np.array([True, True, True])),))
    )
    faces = _corner_faces(region, GeometryWorkPolicy())
    top = faces[(faces[:, 0] == 2) & (faces[:, 1] == 1)]
    # The L-shaped top face z = 2 merges x before y, so it gives two normalized rows:
    # x in [0, 1] with y in [0, 0.5], and x in [0, 0.5] with y in [0.5, 1].
    # The first column of each row holds the zero-based axis 2.
    np.testing.assert_array_equal(top, [[2, 1, 0, 0, 1, 0.5], [2, 1, 0, 0.5, 0.5, 1]])


def test_empty_corner_geometry_has_zero_change() -> None:
    """Equivalent empty corner regions have zero geometry change."""
    empty = CornerRemovalRegion(
        Box([0, 0], [1, 1]), cuts=(CornerCut([-1, -1], np.array([True, True])),)
    )
    # Every row is removed, so the empty region needs its envelope explicitly.
    generated = empty.generated([[0, 0], [1, 1]], empty.cuts, envelope=Box([0, 0], [1, 1]))
    assert geometry_change(empty, generated) == pytest.approx(0.0, abs=1e-12)
    assert geometry_change(empty, empty) == pytest.approx(0.0, abs=1e-12)


def test_corner_geometry_distinguishes_boundary_sets_from_empty_sets() -> None:
    """Corner geometry distinguishes singleton boundary sets from empty sets."""
    bounds = Box([0], [1])
    point = CornerRemovalRegion(bounds, (CornerCut([0.5], [False]), CornerCut([0.5], [True])))
    empty = CornerRemovalRegion(bounds, (CornerCut([0.6], [False]), CornerCut([0.4], [True])))
    assert geometry_change(point, empty) > 0
    assert not geometry_is_subset(point, empty)


def test_empty_convex_subset_differs_from_symmetric_empty_change() -> None:
    """Empty convex sets are contained in matching domains but differ from nonempty sets."""
    domain = Box([0.0], [1.0])
    empty = PlanarRegion(domain).generated(
        domain.as_array(), (PlanarCut([2.0], [1.0], [1.0]),), envelope=domain
    )
    full = BoundingBoxRegion(domain, domain)
    assert not empty.classify([[0.0], [0.5], [1.0]]).is_inside.any()
    assert geometry_is_subset(empty, full)
    assert geometry_is_subset(empty, empty)
    assert not geometry_is_subset(full, empty)
    assert geometry_change(empty, full) > 0.5
    assert geometry_change(empty, empty) == pytest.approx(0.0, abs=1e-12)


def test_geometry_subset_guard_checks_convex_and_corner_sets() -> None:
    """Containment distinguishes inner from outer sets for nested boxes and corner cuts."""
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
    """A positive membership tolerance makes nominal geometry proofs unavailable."""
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
    assert geometry_is_subset(strict, replace(strict))
    assert geometry_change(strict, replace(strict)) == pytest.approx(0.0, abs=1e-12)


def test_geometry_work_cap_preflights_boundary_construction() -> None:
    """A small work cap rejects a corner grid before boundary construction."""
    domain = Box([0, 0], [1, 1])
    region = CornerRemovalRegion(domain, cuts=(CornerCut([0.5, 0.5], [True, True]),))
    with pytest.raises(ValueError, match="maximum_cells"):
        geometry_change(region, region, maximum_cells=3)


def test_shared_geometry_policy_controls_distance_and_containment() -> None:
    """Distance and containment proofs use the caller's scoped work policy."""
    region = CornerRemovalRegion(Box([0, 0], [1, 1]), (CornerCut([0.5, 0.5], [True, True]),))
    # The containment proof compares an equal copy, because the same object needs no proof.
    copy = replace(region)
    for operation in (
        lambda: geometry_change(region, region, policy=GeometryWorkPolicy(1)),
        lambda: geometry_is_subset(region, copy, policy=GeometryWorkPolicy(1)),
    ):
        with pytest.raises(ValueError, match="maximum_cells"):
            operation()
    policy = GeometryWorkPolicy(100)
    assert geometry_change(region, region, policy=policy) == pytest.approx(0, abs=1e-12)
    assert geometry_is_subset(region, copy, policy=policy)
    assert geometry_is_subset(region, region, policy=GeometryWorkPolicy(1))


def test_fitted_hull_comparison_enforces_optional_solve_limit() -> None:
    """A hull solve limit returns unavailable evidence, not a cheaper proof."""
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


def test_equal_hull_descriptions_compare_as_exact_zero_within_the_solve_limit() -> None:
    """Equal hull descriptions give exact zero change and keep the solve-limit status."""
    domain = Box([0.0, 0.0], [1.0, 1.0])
    vertices = [[0.2, 0.2], [0.8, 0.2], [0.5, 0.9]]
    first = ConvexHullRegion.fit(domain, vertices, [True, True, True])
    second = ConvexHullRegion.fit(domain, vertices, [True, True, True])
    assert geometry_change(first, second) == 0.0
    assert geometry_change(first, first) == 0.0
    # The equal-set shortcut must still respect the work limit. The symmetric comparison of
    # two separate triangles plans one program per vertex of each side, six in total.
    limited = geometry_change_evidence(
        first, second, policy=GeometryWorkPolicy(maximum_linear_programs=5)
    )
    assert limited.status == "work-limit"
    assert limited.change is None
    allowed = geometry_change_evidence(
        first, second, policy=GeometryWorkPolicy(maximum_linear_programs=6)
    )
    assert allowed == GeometryEvidence(0.0, True, "complete")


def test_shared_hull_vertices_need_no_distance_program(monkeypatch: pytest.MonkeyPatch) -> None:
    """A solver failure at a shared hull vertex does not make the comparison unavailable."""
    from scipy import optimize

    solve = optimize.linprog

    def fail_at_shared_vertex(
        *args: object, b_ub: FloatArray, **kwargs: object
    ) -> optimize.OptimizeResult:
        """Fail the program of the source vertex ``(0.2, 0.2)``; solve every other program."""
        if np.array_equal(b_ub[: b_ub.size // 2], [0.2, 0.2]):
            return optimize.OptimizeResult(success=False, fun=np.nan)
        return solve(*args, b_ub=b_ub, **kwargs)

    monkeypatch.setattr(optimize, "linprog", fail_at_shared_vertex)
    domain = Box([0.0, 0.0], [1.0, 1.0])
    # ``high`` and ``low`` share (0.2, 0.2) and (0.8, 0.2). The lower apex lies inside ``high``,
    # and the higher apex has the L-infinity distance 0.2 from ``low``. ``other`` does not hold
    # (0.2, 0.2), so its comparison needs the failing program.
    high = ConvexHullRegion.fit(domain, [[0.2, 0.2], [0.8, 0.2], [0.5, 0.9]], [True] * 3)
    low = ConvexHullRegion.fit(domain, [[0.2, 0.2], [0.8, 0.2], [0.5, 0.7]], [True] * 3)
    other = ConvexHullRegion.fit(domain, [[0.1, 0.1], [0.8, 0.2], [0.5, 0.7]], [True] * 3)

    evidence = geometry_change_evidence(high, low)
    assert evidence.status == "complete"
    assert evidence.change == pytest.approx(0.2, abs=1e-9)
    assert geometry_is_subset(low, high)
    assert geometry_change_evidence(high, other).status == "arithmetic-unavailable"

    # The skip does not relax the work limit: the symmetric comparison plans six programs and
    # the containment test plans three, also for the skipped vertices.
    limited = geometry_change_evidence(
        high, low, policy=GeometryWorkPolicy(maximum_linear_programs=5)
    )
    assert limited.status == "work-limit"
    with pytest.raises(GeometryUnavailableError, match="maximum_linear_programs"):
        geometry_is_subset(low, high, policy=GeometryWorkPolicy(maximum_linear_programs=2))
    assert geometry_is_subset(low, high, policy=GeometryWorkPolicy(maximum_linear_programs=3))


def test_qhull_failure_on_flat_hull_vertices_reports_unavailable_arithmetic() -> None:
    """A Qhull failure on a flat hull reports unavailable arithmetic, not unchanged geometry."""
    # The apex lies 2e-15 above the diagonal. The smallest singular value of the centered
    # vertices is about three times the NumPy rank tolerance, so the sliver passes the rank
    # check. Qhull's roundoff estimate is larger, so Qhull reports a flat initial simplex.
    # The edge equations and the area ``delta / 2`` follow from the three vertices.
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
    evidence = geometry_change_evidence(region, region)
    assert evidence.change is None
    assert not evidence.complete
    assert evidence.status == "arithmetic-unavailable"


def test_custom_geometry_capability_receives_the_effective_override() -> None:
    """Custom geometry proofs receive the effective work-cap override."""

    class Geometry:
        """Custom bounded-comparison geometry with a three-cell proof."""

        bounds = Box([0], [1])

        def _prove(self, policy: GeometryWorkPolicy) -> None:
            """Complete the three-cell proof only if it fits the scoped cap."""
            if policy.maximum_cells < 3:
                raise ValueError("maximum_cells")

        def geometry_change(self, other: Geometry, *, policy: GeometryWorkPolicy) -> float:
            """Return zero change after the bounded proof."""
            self._prove(policy)
            return 0.0

        def is_geometry_subset_of(self, other: Geometry, *, policy: GeometryWorkPolicy) -> bool:
            """Return containment after the bounded proof."""
            self._prove(policy)
            return True

    region = Geometry()
    other = Geometry()
    validate_geometry_comparable(region)
    for operation in (
        lambda: geometry_change(region, region, maximum_cells=2),
        lambda: geometry_is_subset(region, other, maximum_cells=2),
    ):
        with pytest.raises(ValueError, match="maximum_cells"):
            operation()
    assert geometry_is_subset(region, other, maximum_cells=3)
    with pytest.raises(TypeError, match="GeometryComparable"):
        validate_geometry_comparable(AnalyticalRegion(Box([0], [1])))


_UNIT_SQUARE = Box([0.0, 0.0], [1.0, 1.0])
_TRIANGLE = PlanarRegion(
    _UNIT_SQUARE,
    cuts=(PlanarCut([0.5, 0.5], [-1.0, -1.0], [1.0, 1.0]),),
    sampling_bounds=_UNIT_SQUARE,
)
_CENTER_BOX = PlanarRegion(_UNIT_SQUARE, sampling_bounds=Box([0.25, 0.25], [0.75, 0.75]))


@pytest.mark.parametrize(
    ("region", "policy", "kind", "status", "boundary", "bounds"),
    [
        (
            BoundingBoxRegion(Box([0.0, 0.0], [10.0, 10.0]), Box([2.0, 1.0], [6.0, 5.0])),
            GeometryWorkPolicy(),
            "box",
            "complete",
            [[0.2, 0.1], [0.6, 0.5]],
            [[0.2, 0.1], [0.6, 0.5]],
        ),
        (
            _CENTER_BOX,
            GeometryWorkPolicy(),
            "box",
            "complete",
            [[0.25, 0.25], [0.75, 0.75]],
            [[0.25, 0.25], [0.75, 0.75]],
        ),
        (
            # The cut x + y <= 1 leaves the triangle (0, 0), (0, 1), (1, 0).
            _TRIANGLE,
            GeometryWorkPolicy(),
            "convex",
            "complete",
            [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
            [[0.0, 0.0], [1.0, 1.0]],
        ),
        (
            # Removing x > 1, y > 1 from [0, 2]^2 leaves an L shape with six exposed faces.
            CornerRemovalRegion(
                Box([0.0, 0.0], [2.0, 2.0]),
                cuts=(CornerCut([1.0, 1.0], [True, True]),),
                sampling_bounds=Box([0.0, 0.0], [2.0, 2.0]),
            ),
            GeometryWorkPolicy(),
            "corner",
            "complete",
            [
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.5, 0.5, 1.0],
                [0.0, 1.0, 0.0, 0.5],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.5, 0.5, 1.0],
                [1.0, 1.0, 0.0, 0.5],
            ],
            [[0.0, 0.0], [1.0, 1.0]],
        ),
        (
            # A positive classification tolerance leaves no nominal description.
            ConvexHullRegion.fit(
                _UNIT_SQUARE,
                [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]],
                [True, True, True],
                classification_tolerance=1e-3,
            ),
            GeometryWorkPolicy(),
            "convex",
            "membership-tolerance",
            None,
            None,
        ),
        # The triangle has ``5 choose 2 = 10`` plane choices, more than a cap of one.
        (_TRIANGLE, GeometryWorkPolicy(maximum_combinations=1), "convex", "work-limit", None, None),
        (
            # The cut x + y >= 3 excludes the whole envelope: no vertex and no bounds.
            PlanarRegion(
                _UNIT_SQUARE,
                cuts=(PlanarCut([1.5, 1.5], [1.0, 1.0], [1.0, 1.0]),),
                sampling_bounds=_UNIT_SQUARE,
            ),
            GeometryWorkPolicy(),
            "convex",
            "complete",
            np.empty((0, 2)),
            None,
        ),
    ],
    ids=["box", "uncut-planar", "planar", "corner", "hull-tolerance", "work-limit", "empty"],
)
def test_describe_geometry_returns_the_normalized_comparison_description(
    region: BoundingBoxRegion | PlanarRegion | CornerRemovalRegion | ConvexHullRegion,
    policy: GeometryWorkPolicy,
    kind: str,
    status: str,
    boundary: list[list[float]] | FloatArray | None,
    bounds: list[list[float]] | None,
) -> None:
    """``describe_geometry`` returns the comparison description or an incomplete record."""
    description = describe_geometry(region, policy=policy)
    assert description.kind == kind
    assert description.status == status
    assert description.complete == (status == "complete")
    for actual, expected in ((description.boundary, boundary), (description.bounds, bounds)):
        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            assert not actual.flags.writeable
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_geometry_change_between_a_box_and_a_triangle_is_their_largest_vertex_distance() -> None:
    """The geometry change of a box and a triangle is their largest vertex distance."""
    # The box corner (0.75, 0.75) and each triangle vertex lie at infinity-norm distance 0.25
    # from the other set, so the change is 0.25.
    assert geometry_change(_CENTER_BOX, _TRIANGLE) == pytest.approx(0.25, abs=1e-9)


def test_describe_geometry_rejects_an_analytical_region() -> None:
    """An analytical region has no geometry description."""
    with pytest.raises(ValueError, match="unsupported candidate geometry description"):
        describe_geometry(AnalyticalRegion(Box([0.0], [1.0])))


def test_linear_program_tolerance_sets_the_containment_allowance() -> None:
    """The linear-program tolerance sets the containment allowance and keeps its default."""
    container = PlanarRegion(
        _UNIT_SQUARE,
        cuts=(PlanarCut([0.5, 0.5], [-1.0, -1.0], [1.0, 1.0]),),
        sampling_bounds=_UNIT_SQUARE,
    )
    # The corner (0.5 + 5e-7, 0.5) lies at infinity-norm distance 2.5e-7 from the triangle
    # x + y <= 1, so the default 1e-9 refuses the containment and 1e-6 accepts it.
    proposed = BoundingBoxRegion(_UNIT_SQUARE, Box([0.0, 0.0], [0.5 + 5e-7, 0.5]))
    assert GeometryWorkPolicy().linear_program_tolerance == 1e-9
    assert not geometry_is_subset(proposed, container)
    assert geometry_is_subset(
        proposed, container, policy=GeometryWorkPolicy(linear_program_tolerance=1e-6)
    )
    for value in (1e-11, 0.01, float("nan"), True):
        with pytest.raises(
            ValueError, match=r"linear_program_tolerance must lie in \[1e-10, 1e-3\]"
        ):
            GeometryWorkPolicy(linear_program_tolerance=value)
