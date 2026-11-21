# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test geometric changes and containment of candidate regions.

Geometry change measures how far two regions differ in normalized coordinates. Containment checks
whether one set lies inside another. A work policy limits the proof work for these comparisons.
"""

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
    """Construct full proposal bounds with controlled definition evidence.

    Parameters
    ----------
    box : Box
        Finite box defining the coordinate bounds of the controlled geometry.
    cuts : tuple, optional, default=()
        Tuple of planar half-space cuts; the default empty tuple leaves the box uncut.

    Returns
    -------
    PlanarRegion
        Planar region with the stated box, cuts, and definition evidence.
    """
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
    """Work limits are positive non-Boolean integers; the error names the parameter.

    Parameters
    ----------
    name : str
        Geometry-policy field whose invalid value must be named by the validation error.
    value : int | bool
        Invalid integer or Boolean work limit or precision setting supplied by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents invalid work limits and precision settings from entering proofs.
    """
    with pytest.raises(ValueError, match=name):
        GeometryWorkPolicy(**{name: value})


def test_box_geometry_change_uses_the_comparison_precision() -> None:
    """A face move of 1e-13 of the domain width rounds to zero at the default twelve digits.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents box comparisons from ignoring the selected rounding precision.

    Fifteen digits resolve it, as for convex vertices and corner faces.
    """
    domain = Box([0.0], [1.0])
    first = BoundingBoxRegion(domain, Box([0.2], [0.6]))
    second = BoundingBoxRegion(domain, Box([0.2], [0.6 + 1e-13]))
    assert geometry_change(first, second) == 0.0
    fine = GeometryWorkPolicy(precision_digits=15)
    assert geometry_change(first, second, policy=fine) == pytest.approx(1e-13, abs=1e-15)


def test_geometry_change_detects_equal_volume_movement_and_cut_change() -> None:
    """Set-change checks see translations and moving cuts with unchanged bounds.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents volume equality from concealing translated sets or changed cuts.
    """
    domain = Box([0, 0], [1, 1])
    first = BoundingBoxRegion(domain, Box([0.1, 0.1], [0.3, 0.3]))
    second = BoundingBoxRegion(domain, Box([0.2, 0.1], [0.4, 0.3]))
    assert geometry_change(first, second) == pytest.approx(0.1, abs=1e-10)
    first = PlanarRegion(domain).generated([[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -1], [1, 1])])
    second = PlanarRegion(domain).generated([[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -2], [1, 1])])
    assert geometry_change(first, second) > 0.1


def test_box_geometry_change_uses_region_bounds_instead_of_relaxed_proposals() -> None:
    """A slack proposal envelope cannot conceal changed accepted box geometry.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents relaxed proposal envelopes from concealing changed box membership.
    """
    first = BoundingBoxRegion.fit(
        Box([0], [1]),
        [[0.2], [0.4], [0.6], [0.8]],
        [False, True, True, False],
        sampling_box_slack=1,
    )
    second = first.expanded(0.1)
    assert geometry_change(first, second) == pytest.approx(0.1, abs=1e-12)


def test_component_exploration_convergence_is_origin_independent() -> None:
    """Equivalent local bound movement has the same convergence ratio after translation.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents large coordinate offsets from changing normalized convergence evidence.
    """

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
    """Equivalent cut sets have zero change.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents redundant half-spaces from appearing as geometric movement.
    """
    domain = Box([0, 0], [1, 1])
    cut = PlanarCut([0.2, 0], [1, 0], [1, 1])
    first = PlanarRegion(domain).generated([[0, 0], [1, 1]], [cut])
    second = first.generated([[0, 0], [1, 1]], [cut, PlanarCut([0.1, 0], [2, 0], [1, 1])])
    assert geometry_change(first, second) == pytest.approx(0.0, abs=1e-10)


def test_geometry_change_ignores_reordered_redundant_cuts() -> None:
    """Equivalent clipped half-spaces have zero change in a tiny domain.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents cut order and duplicates from changing tiny-domain comparisons.
    """
    box = Box([0, 0], [1e-9, 1e-9])
    active = PlanarCut([5e-10, 0], [1, 0], [1e-9, 1e-9])
    redundant = PlanarCut([-1e-9, -1e-9], [1, 1], [1e-9, 1e-9])
    change = geometry_change(
        _defined(box, (active, redundant)), _defined(box, (redundant, active, active))
    )
    assert change == pytest.approx(0.0, abs=1e-12)


def test_undefined_hull_geometry_uses_its_explicit_seed_envelope() -> None:
    """A pending hull and a bounded-box seed represent the same set, the seed box.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents pending hulls from losing their explicit seed-box geometry.

    A pending planar region is the same box. Box regions compare and prove containment by
    their endpoints, so a one-cell work cap completes.
    """
    domain, seed = Box([0, 0], [1, 1]), Box([0.2, 0.3], [0.4, 0.6])
    hull, bounded = ConvexHullRegion(domain, sampling_bounds=seed), BoundingBoxRegion(domain, seed)
    assert geometry_change(hull, bounded) == pytest.approx(0.0, abs=1e-12)
    planar = PlanarRegion(domain).initialize_from_box(seed)
    tight = GeometryWorkPolicy(maximum_cells=1, maximum_combinations=1)
    assert geometry_change(hull, planar, policy=tight) == 0.0
    assert geometry_is_subset(planar, bounded, policy=tight)


def test_corner_change_ignores_redundant_grid_partition() -> None:
    """Dominated corner cuts do not change the exposed region boundary.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents dominated corner cuts from producing false boundary changes.
    """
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
    """A dominated cut refines the face partition, but the merged faces are unchanged.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents redundant three-dimensional partitions from changing canonical faces.
    """
    domain = Box(np.zeros(3), np.full(3, 2.0))
    corner = CornerCut([1.0, 1.0, 1.0], np.array([True, True, True]))
    dominated = CornerCut([1.5, 1.5, 1.5], np.array([True, True, True]))
    coarse = CornerRemovalRegion(domain, cuts=(corner,))
    refined = CornerRemovalRegion(domain, cuts=(dominated, corner))
    assert geometry_change(refined, coarse) == pytest.approx(0.0, abs=1e-12)


def test_corner_faces_merge_along_the_in_plane_coordinates_in_order() -> None:
    """The L-shaped top face of [0, 2]^3 without x > 1, y > 1, z > 0 has two canonical rows.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents face merging order from changing the canonical boundary representation.

    The merge joins the first in-plane coordinate, x, before y. The top face z = 2 therefore
    gives two rows in normalized coordinates. One has x in [0, 1] with y in [0, 0.5]. The
    other has x in [0, 0.5] with y in [0.5, 1]. The first column of each row holds the
    zero-based axis 2.
    """
    domain = Box(np.zeros(3), np.full(3, 2.0))
    region = (
        CornerRemovalRegion(domain)
        .initialize_from_box(domain)
        .updated((CornerCut([1.0, 1.0, 0.0], np.array([True, True, True])),))
    )
    faces = _corner_faces(region, GeometryWorkPolicy())
    top = faces[(faces[:, 0] == 2) & (faces[:, 1] == 1)]
    np.testing.assert_array_equal(top, [[2, 1, 0, 0, 1, 0.5], [2, 1, 0, 0.5, 0.5, 1]])


def test_empty_corner_geometry_has_zero_change() -> None:
    """An empty region can participate in a geometry comparison.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents equivalent empty corner regions from reporting geometric change.
    """
    empty = CornerRemovalRegion(
        Box([0, 0], [1, 1]), cuts=(CornerCut([-1, -1], np.array([True, True])),)
    )
    # Every row is removed, so the empty region needs its envelope explicitly.
    generated = empty.generated([[0, 0], [1, 1]], empty.cuts, envelope=Box([0, 0], [1, 1]))
    assert geometry_change(empty, generated) == pytest.approx(0.0, abs=1e-12)
    assert geometry_change(empty, empty) == pytest.approx(0.0, abs=1e-12)


def test_corner_geometry_distinguishes_boundary_sets_from_empty_sets() -> None:
    """Canonical comparisons account for geometry without occupied cell interiors.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents singleton boundary sets from being mistaken for empty sets.
    """
    bounds = Box([0], [1])
    point = CornerRemovalRegion(bounds, (CornerCut([0.5], [False]), CornerCut([0.5], [True])))
    empty = CornerRemovalRegion(bounds, (CornerCut([0.6], [False]), CornerCut([0.4], [True])))
    assert geometry_change(point, empty) > 0
    assert not geometry_is_subset(point, empty)


def test_empty_convex_subset_differs_from_symmetric_empty_change() -> None:
    """Empty sets are contained in matching domains, but differ from a nonempty set.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents empty-set containment from being confused with symmetric change.
    """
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
    """The containment helper distinguishes literal inner/outer sets and corner cuts.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents reversed containment results for nested boxes and corner regions.
    """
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
    """Explicit positive tolerance returns unavailable proof while membership remains usable.

    Parameters
    ----------
    kind : str
        Workflow or geometry kind selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents nominal geometry proofs from certifying tolerance-relaxed membership.
    """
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
    """A small explicit limit rejects a corner grid before construction.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents corner boundary construction from exceeding its cell budget.
    """
    domain = Box([0, 0], [1, 1])
    region = CornerRemovalRegion(domain, cuts=(CornerCut([0.5, 0.5], [True, True]),))
    with pytest.raises(ValueError, match="maximum_cells"):
        geometry_change(region, region, maximum_cells=3)


def test_shared_geometry_policy_controls_distance_and_containment() -> None:
    """Every built-in comparison uses the caller's scoped proof capacity.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents distance and containment proofs from ignoring their scoped work policy.

    The containment proof compares an equal copy, because the same object needs no proof.
    """
    region = CornerRemovalRegion(Box([0, 0], [1, 1]), (CornerCut([0.5, 0.5], [True, True]),))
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
    """An explicit solve limit returns unavailable evidence without substituting a cheaper
    proof.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents incomplete hull proofs from claiming a completed comparison.
    """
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
    """Two equal hull descriptions give exactly zero change and keep the solve-limit status.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the equal-set shortcut from hiding a work limit or returning a
    solver-noise value instead of the exact zero distance.

    The two triangles are separate objects with the same vertices. The symmetric comparison
    plans one program per vertex of each side, six in total, so a budget of five binds.
    """
    domain = Box([0.0, 0.0], [1.0, 1.0])
    vertices = [[0.2, 0.2], [0.8, 0.2], [0.5, 0.9]]
    first = ConvexHullRegion.fit(domain, vertices, [True, True, True])
    second = ConvexHullRegion.fit(domain, vertices, [True, True, True])
    assert geometry_change(first, second) == 0.0
    assert geometry_change(first, first) == 0.0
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
    """A solver failure at a shared vertex cannot make a partly shared comparison unavailable.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture that replaces SciPy's ``linprog`` for this test and restores it afterwards.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the distance proof from solving a program for a source vertex that
    equals a target vertex, so that its solver failure reports ``arithmetic-unavailable``, and
    prevents the skip from relaxing the planned-vertex work limit.

    The two triangles share the vertices ``(0.2, 0.2)`` and ``(0.8, 0.2)``. Their apexes are
    ``(0.5, 0.9)`` and ``(0.5, 0.7)``. The lower apex lies inside the higher triangle, and the
    higher apex has the L-infinity distance 0.2 from the lower triangle, so the change is 0.2.
    The injected solver fails every program of the source vertex ``(0.2, 0.2)``. The third
    triangle, ``other``, does not hold that vertex, so its comparison needs the failing program
    and reports ``arithmetic-unavailable``. The symmetric comparison plans six programs and the
    containment test plans three, also for the skipped vertices, so the budgets five and two
    bind.
    """
    from scipy import optimize

    solve = optimize.linprog

    def fail_at_shared_vertex(
        *args: object, b_ub: FloatArray, **kwargs: object
    ) -> optimize.OptimizeResult:
        """Fail the program of the source vertex ``(0.2, 0.2)``; solve every other program.

        Parameters
        ----------
        *args : object
            Positional arguments of ``linprog``.
        b_ub : FloatArray
            Inequality right-hand side, the source vertex followed by its negation.
        **kwargs : object
            Other keyword arguments of ``linprog``.

        Returns
        -------
        scipy.optimize.OptimizeResult
            A failed result for the shared vertex, else the result of ``linprog``.
        """
        if np.array_equal(b_ub[: b_ub.size // 2], [0.2, 0.2]):
            return optimize.OptimizeResult(success=False, fun=np.nan)
        return solve(*args, b_ub=b_ub, **kwargs)

    monkeypatch.setattr(optimize, "linprog", fail_at_shared_vertex)
    domain = Box([0.0, 0.0], [1.0, 1.0])
    high = ConvexHullRegion.fit(domain, [[0.2, 0.2], [0.8, 0.2], [0.5, 0.9]], [True] * 3)
    low = ConvexHullRegion.fit(domain, [[0.2, 0.2], [0.8, 0.2], [0.5, 0.7]], [True] * 3)
    other = ConvexHullRegion.fit(domain, [[0.1, 0.1], [0.8, 0.2], [0.5, 0.7]], [True] * 3)

    evidence = geometry_change_evidence(high, low)
    assert evidence.status == "complete"
    assert evidence.change == pytest.approx(0.2, abs=1e-9)
    assert geometry_is_subset(low, high)
    assert geometry_change_evidence(high, other).status == "arithmetic-unavailable"

    limited = geometry_change_evidence(
        high, low, policy=GeometryWorkPolicy(maximum_linear_programs=5)
    )
    assert limited.status == "work-limit"
    with pytest.raises(GeometryUnavailableError, match="maximum_linear_programs"):
        geometry_is_subset(low, high, policy=GeometryWorkPolicy(maximum_linear_programs=2))
    assert geometry_is_subset(low, high, policy=GeometryWorkPolicy(maximum_linear_programs=3))


def test_qhull_failure_on_flat_hull_vertices_reports_unavailable_arithmetic() -> None:
    """The sliver triangle passes the NumPy rank check, but Qhull rejects it.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents Qhull arithmetic failure from appearing as unchanged geometry.

    The apex lies 2e-15 above the diagonal from (0, 0) to (1, 1). The smallest singular
    value of the centered vertices is about three times the NumPy rank tolerance. Qhull's
    roundoff estimate is larger, so it reports a flat initial simplex. The edge equations
    and the area ``delta / 2`` follow from the three vertices.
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
    evidence = geometry_change_evidence(region, region)
    assert evidence.change is None
    assert not evidence.complete
    assert evidence.status == "arithmetic-unavailable"


def test_custom_geometry_capability_receives_the_effective_override() -> None:
    """Typed custom proofs honor a direct cap override through the shared policy.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents custom geometry proofs from ignoring direct work-cap overrides.
    """

    class Geometry:
        """Minimal custom bounded-comparison controlled test example with a three-cell proof."""

        bounds = Box([0], [1])

        def _prove(self, policy: GeometryWorkPolicy) -> None:
            """Complete the three-cell proof only if it fits the scoped cap.

            Parameters
            ----------
            policy : GeometryWorkPolicy
                Scoped geometry work limits and comparison precision for the controlled proof.

            Returns
            -------
            None
                No return value.
            """
            if policy.maximum_cells < 3:
                raise ValueError("maximum_cells")

        def geometry_change(self, other: Geometry, *, policy: GeometryWorkPolicy) -> float:
            """Use the bounded proof to establish unchanged geometry.

            Parameters
            ----------
            other : Geometry
                Other instance of the same controlled geometry used for comparison. Unused by this
                callback.
            policy : GeometryWorkPolicy
                Scoped geometry work limits and comparison precision for the controlled proof.

            Returns
            -------
            float
                Zero change after the controlled three-cell proof fits the supplied policy;
                otherwise the helper raises.
            """
            self._prove(policy)
            return 0.0

        def is_geometry_subset_of(self, other: Geometry, *, policy: GeometryWorkPolicy) -> bool:
            """Use the bounded proof to establish containment.

            Parameters
            ----------
            other : Geometry
                Other instance of the same controlled geometry used for comparison. Unused by this
                callback.
            policy : GeometryWorkPolicy
                Scoped geometry work limits and comparison precision for the controlled proof.

            Returns
            -------
            bool
                True after the controlled three-cell containment proof fits its policy; otherwise
                the helper raises.
            """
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
            _TRIANGLE,
            GeometryWorkPolicy(),
            "convex",
            "complete",
            [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
            [[0.0, 0.0], [1.0, 1.0]],
        ),
        (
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
        (_TRIANGLE, GeometryWorkPolicy(maximum_combinations=1), "convex", "work-limit", None, None),
        (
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
    """Return the description that the comparisons use, or an incomplete record with a status.

    Parameters
    ----------
    region : BoundingBoxRegion, PlanarRegion, CornerRemovalRegion, or ConvexHullRegion
        Region selected by pytest.
    policy : GeometryWorkPolicy
        Work limits and rounding of the description.
    kind : str
        Expected description kind.
    status : str
        Expected status; ``"complete"`` marks a complete record.
    boundary : array_like or None
        Expected normalized boundary rows, or ``None`` for an incomplete record.
    bounds : array_like or None
        Expected normalized limits, or ``None``.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The fitted box ``[2, 6] x [1, 5]`` in ``[0, 10]^2`` and the uncut envelope
    ``[0.25, 0.75]^2`` are boxes. The cut ``x + y <= 1`` of the unit square leaves the triangle
    with the vertices ``(0, 0)``, ``(0, 1)``, and ``(1, 0)``; its ``5 choose 2 = 10`` plane
    choices exceed a cap of one. The corner cut removes ``x > 1, y > 1`` from ``[0, 2]^2``, so
    the L shape has six exposed faces. A hull with a positive classification tolerance has no
    nominal description, and the cut ``x + y >= 3`` excludes the whole envelope, so its convex
    description has no vertex and no bounds. The box enters the comparison with the triangle
    as its four corners: the corner ``(0.75, 0.75)`` lies at infinity-norm distance 0.25 from
    the triangle, and each triangle vertex lies at distance 0.25 from the box, so the change is
    0.25. An analytical region has no description.

    Regression: Prevents a public description that differs from the comparison description.
    """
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
    assert geometry_change(_CENTER_BOX, _TRIANGLE) == pytest.approx(0.25, abs=1e-9)
    with pytest.raises(ValueError, match="unsupported candidate geometry description"):
        describe_geometry(AnalyticalRegion(Box([0.0], [1.0])))


def test_linear_program_tolerance_sets_the_containment_allowance() -> None:
    """Contain a vertex just outside the container only within the configured tolerance.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The container is the triangle ``x + y <= 1`` of the unit square. The proposed box
    ``[0, 0.5 + 5e-7] x [0, 0.5]`` has the corner ``(0.5000005, 0.5)``, whose infinity-norm
    distance to the triangle is ``5e-7 / 2 = 2.5e-7``. The default tolerance ``1e-9`` therefore
    refuses the containment, and ``1e-6`` accepts it. The tolerance must lie in
    ``[1e-10, 1e-3]`` and must not be a Boolean.

    Regression: Prevents a containment allowance that ignores the configured tolerance, and a
    default that moves.
    """
    container = PlanarRegion(
        _UNIT_SQUARE,
        cuts=(PlanarCut([0.5, 0.5], [-1.0, -1.0], [1.0, 1.0]),),
        sampling_bounds=_UNIT_SQUARE,
    )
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
