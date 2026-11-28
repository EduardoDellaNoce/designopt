# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect planar shape policies, coordinate bounds, exact removal labels, and redundancy rules.

The tests use finite double-precision geometry and compare public membership with proposed
removal labels. They also compare reused coordinate bounds with independently rebuilt regions,
and the cuts and solver work of the redundancy proofs with a reference proof. Hand-computed
fixtures fix the kept cuts and witnesses of the opt-in witness rule and its witness sources.
"""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import OptimizeResult, linprog

from designoptpy.core.geometry import Box
from designoptpy.sso import (
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    planar_trimming_candidates,
    prune_planar_cuts,
    prune_planar_cuts_by_witness,
)
from designoptpy.sso.geometry_policy import GeometryUnavailableError
from designoptpy.sso.regions._planar_geometry import planar_deficits, planar_rounding_factor
from designoptpy.sso.regions.base import TrimmingGeometryUnavailableError


@pytest.mark.parametrize("mode", ["none", "extremes", "extremes-and-anchors"])
def test_shape_policy_selects_evidence_without_changing_membership(mode: str) -> None:
    """Keep the geometry identical while each policy selects its documented shape rows.

    Parameters
    ----------
    mode : str
        Shape policy exercised by pytest. The regression protects the new no-shape default
        and retains an explicit route to the earlier anchors-and-extremes policy.

    Returns
    -------
    None
        Assertions report a policy or membership regression.
    """
    bounds = Box([0, 0], [1, 1])
    points = np.array([[0, 0], [1, 1], [0.2, 0.9], [0.9, 0.2], [0.5, 0.5], [0.6, 0.6]])
    cut = PlanarCut([0.5, 0.5], [1, 1], [1, 1])
    region = PlanarRegion(bounds, shape_definition=mode.upper()).generated(
        points, (cut,), envelope=bounds
    )
    assert region.definition is not None
    assert region.definition.is_shape is not None
    np.testing.assert_array_equal(
        region.definition.is_inside, [False, True, True, True, True, True]
    )
    expected = (
        [False] * 6
        if mode == "none"
        else [True, True, True, True, mode == "extremes-and-anchors", False]
    )
    np.testing.assert_array_equal(region.definition.is_shape, expected)
    assert PlanarRegion(bounds).shape_definition == "none"
    with pytest.raises(ValueError, match="shape_definition"):
        replace(region, shape_definition="unknown")


def test_evidence_refresh_and_growth_leave_detailed_check_cadence_unchanged() -> None:
    """Count only cut-adding updates toward a detailed redundancy check.

    No parameters.

    Returns
    -------
    None
        Assertions report a regression where evidence refresh or growth consumes a proof slot.
    """
    bounds = Box([0, 0], [1, 1])
    region = PlanarRegion(bounds, check_redundancy_cadence=2).generated(
        [[0, 0], [1, 1]], envelope=bounds
    )
    first = PlanarCut([0.1, 0.1], [1, 1], [1, 1])
    second = PlanarCut([0.9, 0.9], [-1, -1], [1, 1])
    region = region.updated((first, second))
    assert region.redundancy_check_count == 1
    refreshed = region.updated((), RegionDefinition([[0.5, 0.5]], [True]))
    assert refreshed.redundancy_check_count == 1
    grown = replace(refreshed, check_redundant_trimming_growth=True).expanded(0.01)
    assert grown.redundancy_check_count == 1
    checked = grown.updated((PlanarCut([0.05, 0], [1, 0], [1, 1]),))
    assert checked.redundancy_check_count == 0

    # A parallel cut that replaces the earlier cut still counts one update.
    parallel = PlanarRegion(bounds, check_redundancy_cadence=5).generated(
        [[0, 0], [1, 1]], envelope=bounds
    )
    parallel = parallel.updated((PlanarCut([0.1, 0], [1, 0], [1, 1]),))
    assert parallel.redundancy_check_count == 0
    parallel = parallel.updated((PlanarCut([0.2, 0], [1, 0], [1, 1]),))
    assert len(parallel.cuts) == 1
    assert parallel.redundancy_check_count == 1


@pytest.mark.parametrize("margin", [-1.0, float("nan")])
def test_update_checks_the_margin_only_when_the_detailed_proof_runs(margin: float) -> None:
    """Reject an invalid redundancy margin only when two cuts reach the detailed proof.

    Parameters
    ----------
    margin : float
        Negative or unavailable margin selected by pytest.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The cadence of one makes every cut-adding update a detailed opportunity. A duplicate of the
    only cut leaves one cut after the equal-normal rule, so no proof runs and the update keeps
    that cut. A second cut with another normal reaches the proof, which reads the margin.

    Regression: Prevents an update from raising the margin error when the equal-normal rule
    leaves a single cut and no proof runs.
    """
    bounds = Box([0, 0], [1, 1])
    cut = PlanarCut([0.4, 0], [1, 0], [1, 1])
    region = PlanarRegion(bounds, cuts=(cut,), sampling_bounds=bounds, check_redundancy_cadence=1)
    assert region.updated((cut,), redundancy_margin=margin).cuts == (cut,)
    with pytest.raises(ValueError, match="redundancy_margin must be finite and nonnegative"):
        region.updated((PlanarCut([0, 0.4], [0, 1], [1, 1]),), redundancy_margin=margin)


@pytest.mark.parametrize("tolerance", [None, 0.0, 0.02])
def test_updated_and_grown_bounds_match_independent_reconstruction(
    tolerance: float | None,
) -> None:
    """Retain valid coordinate bounds through cut updates and plane-direction growth.

    Parameters
    ----------
    tolerance : float or None
        Persistent membership tolerance. The regression protects both reused optima and
        invalidation after tolerance-expanded redundant cuts are removed.

    Returns
    -------
    None
        Assertions compare bounds and membership with independently rebuilt regions.
    """
    bounds = Box([0, 0], [1, 1])
    cuts = (
        PlanarCut([0.2, 0.2], [1, 1], [1, 1]),
        PlanarCut([0.8, 0.8], [-1, -1], [1, 1]),
    )
    region = PlanarRegion(bounds, tolerance=tolerance).generated(
        [[0, 0], [1, 1], [0.5, 0.5]], cuts, envelope=bounds
    )
    _ = region.sampling_box
    updated = region.updated((PlanarCut([0.5, 0.1], [1, 0.5], [1, 1]),))
    grown = updated.expanded(0.03)
    for actual in (updated, grown):
        independent = replace(actual)
        np.testing.assert_allclose(
            actual.sampling_box.as_array(), independent.sampling_box.as_array(), atol=1e-12
        )
        samples = np.random.default_rng(8).uniform(0, 1, (50, 2))
        np.testing.assert_array_equal(
            actual.classify(samples).is_inside, independent.classify(samples).is_inside
        )


def test_stored_optimum_stays_when_it_satisfies_the_cuts_added_since_its_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new cut that excludes no stored optimum needs no linear program.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces the solver with a function that fails, and restores it after the test.

    Returns
    -------
    None
        Assertions compare the bounds of the updated region with the stored bounds.

    Notes
    -----
    A stored optimum usually lies on an earlier plane, where a test against all cuts can fail by
    rounding. Only a new cut can exclude it, so the test reads only the new cuts.

    Regression: Prevents repeated programs and rounding changes of unchanged sampling bounds.
    """
    domain = Box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    normals = (
        [0.1257302210933933, -0.1321048632913019, 0.6404226504432821],
        [0.10490011715303971, -0.535669373161111, 0.36159505490948474],
        [1.3040000451301372, 0.9470809631292422, -0.7037352358069926],
    )
    anchors = (
        [0.6740289695151073, 0.6263414216486128, 0.30109540006805924],
        [0.6429617106350277, 0.31343423012218574, 0.5918621785719775],
        [0.3702622482410236, 0.6452715689399546, 0.5165844880996366],
    )
    cuts = tuple(
        PlanarCut(anchor, normal, np.ones(3))
        for anchor, normal in zip(anchors, normals, strict=True)
    )
    region = PlanarRegion(domain, cuts=cuts, sampling_bounds=domain)
    solved = region.sampling_box.as_array()

    def no_solve(*args: object, **kwargs: object) -> None:
        """Fail if the update solves a linear program.

        Parameters
        ----------
        *args, **kwargs : object
            Solver inputs; unused.

        Returns
        -------
        None
            This function always raises.
        """
        raise AssertionError("a stored optimum that satisfies the new cut needs no solve")

    monkeypatch.setattr("scipy.optimize.linprog", no_solve)
    updated = region.updated((PlanarCut([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], np.ones(3)),))
    np.testing.assert_array_equal(updated.sampling_box.as_array(), solved)


def test_grown_stored_optimum_on_an_envelope_face_keeps_the_sampling_box() -> None:
    """A stored optimum that growth moves to an envelope face stays usable after an update.

    Returns
    -------
    None
        Assertions compare the sampling box after the update with the grown sampling box.

    Notes
    -----
    Plane-direction growth moves each stored coordinate optimum by the growth step, and it
    computes the grown envelope separately. In this region, moved optima lie one rounding step
    outside the grown envelope. A later update that keeps the optima reads their unit
    coordinates, which are then slightly outside ``[0, 1]``. The added cut keeps the whole
    domain, so the update keeps the grown sampling box exactly.

    Regression: Prevents ``ValueError: unit_samples must have box width and lie in [0, 1]``
    from the sampling box, which stopped component SSO with planar regions.
    """
    domain = Box([-1.0, -1.0], [1.0, 1.0])
    cuts = (
        PlanarCut([-0.08, 0.1], [0.485, -0.235], np.ones(2)),
        PlanarCut([0.29, 0.55], [0.965, -0.195], np.ones(2)),
    )
    region = PlanarRegion(domain, cuts=cuts, sampling_bounds=Box([-0.3, -0.69], [0.42, 0.43]))
    # Reading the sampling box solves its programs and stores one optimum per coordinate bound.
    _ = region.sampling_box
    grown = region.expanded(0.1)
    updated = grown.updated((PlanarCut([-1.0, -1.0], [1.0, 1.0], np.ones(2)),))
    np.testing.assert_array_equal(updated.sampling_box.as_array(), grown.sampling_box.as_array())


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
@pytest.mark.parametrize("membership_tolerance", [None, 0.0, 1e-8])
def test_shifted_proposal_masks_equal_installed_plane_membership(
    scale: float, membership_tolerance: float | None
) -> None:
    """Keep exact removal labels for shifted anchors, boundary rows, and rescaled domains.

    Parameters
    ----------
    scale : float
        Finite coordinate scale, including domains where squared lengths underflow or overflow.
    membership_tolerance : float or None
        Persistent plane tolerance. The regression protects rounding-band recomputation and
        the double-precision normalization of single-precision input rows.

    Returns
    -------
    None
        Assertions compare each proposal mask with the corresponding installed half-space.
    """
    unit = np.random.default_rng(19).uniform(0.0, 1.0, (35, 3)).astype(np.float32)
    unit[1] = unit[0]
    points = unit.astype(float) * scale
    keep = np.arange(points.shape[0]) > 0
    bounds = Box(np.zeros(3), np.full(3, scale))
    for slack in (0.0, 0.3, 1.0):
        masks, cuts = planar_trimming_candidates(
            points,
            0,
            keep,
            trimming_slack=slack,
            membership_tolerance=membership_tolerance,
        )
        for column, cut in enumerate(cuts):
            region = PlanarRegion(
                bounds, cuts=(cut,), tolerance=membership_tolerance, sampling_bounds=bounds
            )
            np.testing.assert_array_equal(masks[:, column], ~region.classify(points).is_inside)


def test_nearly_parallel_intersections_do_not_abort_bounded_hull() -> None:
    """Skip unstable exterior intersections while retaining the bounded region's vertices.

    No parameters.

    Returns
    -------
    None
        Assertions protect reconstruction when nearly parallel cuts intersect beyond float64
        range. Those cut pairs have no reliable unique intersection and supply no vertex.
    """
    bounds = Box([0, 0], [1, 1])
    cuts = (
        PlanarCut([0.2, 0], [1, 0], [1, 1]),
        PlanarCut([0.4, 0], [1, 1e-310], [1, 1]),
    )
    region = PlanarRegion(bounds).generated(bounds.as_array(), cuts, envelope=bounds)
    vertices, _, area = region.convex_hull()
    np.testing.assert_allclose(np.unique(vertices, axis=0), [[0.4, 0], [0.4, 1], [1, 0], [1, 1]])
    assert area == pytest.approx(0.6)


def test_shifted_masks_preserve_unavailable_tolerance_arithmetic() -> None:
    """Report an unrepresentable adjusted deficit even when a shortcut could infer its sign.

    No parameters.

    Returns
    -------
    None
        The expected error protects the numeric-domain contract of installed plane membership.
    """
    with pytest.raises(TrimmingGeometryUnavailableError, match="floating-point range"):
        planar_trimming_candidates(
            [[0], [8e307]],
            0,
            [False, True],
            normalize_variables=False,
            trimming_slack=1.0,
            membership_tolerance=1.5e308,
        )


def _octagon_cuts(radius: float) -> tuple[PlanarCut, ...]:
    """Return eight cuts tangent to a circle around the center of the unit square.

    Parameters
    ----------
    radius : float
        Distance of each plane from the point ``(0.5, 0.5)``, in ``(0, 0.5)``.

    Returns
    -------
    tuple of PlanarCut
        Cuts with outward directions at the angles ``k * pi / 4``; each keeps the center.
    """
    angles = np.arange(8) * np.pi / 4
    outward = np.column_stack((np.cos(angles), np.sin(angles)))
    return tuple(PlanarCut(0.5 + radius * row, -row, np.ones(2)) for row in outward)


def test_moved_witnesses_keep_the_cuts_of_the_check_after_growth_with_less_solver_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Witnesses moved with growth keep the same cuts and shrink the next detailed check.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Wraps the solver to count its constraint rows, and restores it after the test.

    Returns
    -------
    None
        Assertions compare the retained cuts and the solver rows of both settings of
        ``move_witnesses_on_growth``.

    Notes
    -----
    The octagon needs every cut. Plane-direction growth moves each plane outward by the same
    step, so a witness moved with its anchor keeps its own projection and gains slack to the
    other planes. The added cut lies beyond every octagon vertex and every moved witness, so it
    is redundant and excludes no witness. With moved witnesses only the added cut enters a
    linear program: one program with the eight other cuts as rows. Without them, every cut
    enters the joint programs, each with the other cuts as rows.

    Regression: Prevents growth from discarding the witnesses under the default option, and
    prevents the moved witnesses from changing the cuts that the check keeps.
    """
    domain = Box([0.0, 0.0], [1.0, 1.0])
    angle = np.pi / 8
    outward = np.array([np.cos(angle), np.sin(angle)])
    added = PlanarCut(0.5 + 0.42 * outward, -outward, np.ones(2))
    rows: list[int] = []
    solver = linprog

    def counted(*args: object, **kwargs: object) -> object:
        """Record the constraint rows of one solver call and solve it.

        Parameters
        ----------
        *args, **kwargs : object
            Solver inputs, passed on unchanged.

        Returns
        -------
        object
            The result of :func:`scipy.optimize.linprog`.
        """
        constraints = kwargs.get("A_ub")
        rows.append(0 if constraints is None else int(constraints.shape[0]))
        return solver(*args, **kwargs)

    retained: dict[bool, np.ndarray] = {}
    solver_rows: dict[bool, int] = {}
    for move in (False, True):
        region = PlanarRegion(
            domain, check_redundancy_cadence=1, move_witnesses_on_growth=move
        ).generated(domain.as_array(), envelope=domain)
        grown = region.updated(_octagon_cuts(0.3)).expanded(0.02)
        rows.clear()
        with monkeypatch.context() as patch:
            patch.setattr("scipy.optimize.linprog", counted)
            checked = grown.updated((added,))
        retained[move] = np.stack([cut.anchor for cut in checked.cuts])
        solver_rows[move] = sum(rows)
        np.testing.assert_array_equal(retained[move], np.stack([cut.anchor for cut in grown.cuts]))
    np.testing.assert_array_equal(retained[True], retained[False])
    assert solver_rows[True] == 8
    assert solver_rows[False] > solver_rows[True]


def test_screened_proof_removes_implied_candidates_without_one_program_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remove many candidates that other candidates imply with one joint program.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Wraps the solver to count its calls, and restores it after the test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Sixty cuts tangent to a sphere of radius 0.4 around the center of the unit cube need every
    cut. Twenty farther cuts, at distance 0.47, lie beyond the polytope, so the near cuts imply
    them. No cut has a witness. The screen then has no constraint row, so its bounds are the
    closed-form box minima and it calls no solver. One joint program bounds every test. After
    the first removal, the bound of each later far cut, recomputed from its multipliers of the
    remaining cuts, still proves it redundant. So one solver call decides all twenty removals,
    and the per-cut proof keeps the same cuts.

    Regression: Prevents a return to one linear program per implied candidate after the first
    removal of a block, and to a solver call for a screen without witnessed cuts.
    """
    rng = np.random.default_rng(63)
    directions = rng.normal(size=(80, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii = np.r_[np.full(60, 0.4), np.full(20, 0.47)]
    cuts = [
        PlanarCut(0.5 + radius * row, -row, np.ones(3))
        for radius, row in zip(radii, directions, strict=True)
    ]
    cuts = [cuts[index] for index in rng.permutation(len(cuts))]
    bounds = Box(np.zeros(3), np.ones(3))
    per_cut, _ = prune_planar_cuts(cuts, bounds, redundancy_proof="per-cut")
    calls: list[int] = []
    solver = linprog

    def counted(*args: object, **kwargs: object) -> object:
        """Count one solver call and solve it.

        Parameters
        ----------
        *args, **kwargs : object
            Solver inputs, passed on unchanged.

        Returns
        -------
        object
            The result of :func:`scipy.optimize.linprog`.
        """
        calls.append(1)
        return solver(*args, **kwargs)

    monkeypatch.setattr("scipy.optimize.linprog", counted)
    screened, _ = prune_planar_cuts(cuts, bounds, redundancy_proof="screened")
    assert [id(cut) for cut in screened] == [id(cut) for cut in per_cut]
    assert len(screened) == 60
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("failing", "expected"),
    [("every program", [1, 2, 3, 4, 5, 6]), ("one-cut programs", [3, 4, 5, 6])],
)
def test_screened_proof_removes_only_proven_cuts_when_programs_fail(
    monkeypatch: pytest.MonkeyPatch, failing: str, expected: list[int]
) -> None:
    """With failed linear programs, remove exactly the cuts that a proven bound shows redundant.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces the solver with one that fails, and restores it after the test.
    failing : str
        Programs that fail: every program, or each program with one objective cut, which has
        one variable per coordinate.
    expected : list of int
        Input positions of the cuts that stay.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Cut 0 holds on the whole unit square, so its box minimum proves it redundant without a
    solver. Cuts 3 to 6 bound the square ``[0.2, 0.8]**2``, which implies cuts 1 and 2; only a
    linear program shows this. When every program fails, the screen still removes cut 0 with
    its closed-form box minimum, and every other cut stays without proof. When only the one-cut
    programs fail, the joint program succeeds. Its bound removes cut 1, and the bound
    recomputed from the multipliers of the remaining cuts removes cut 2. A working solver also
    keeps cuts 3 to 6.

    Regression: Prevents a solver failure from removing a cut without a proven bound, and
    prevents a failed program from keeping a cut that a proven bound removes.
    """
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    cuts = [
        PlanarCut(anchor, normal, [1.0, 1.0])
        for anchor, normal in (
            ([-1.0, 0.0], [2.0, 1.0]),
            ([0.05, 0.05], [1.0, 1.0]),
            ([0.0, 0.9], [1.0, -1.0]),
            ([0.2, 0.0], [1.0, 0.0]),
            ([0.0, 0.2], [0.0, 1.0]),
            ([0.8, 0.0], [-1.0, 0.0]),
            ([0.0, 0.8], [0.0, -1.0]),
        )
    ]
    solver = linprog

    def failing_solver(objective: np.ndarray, *args: object, **kwargs: object) -> object:
        """Report a failed solve for the selected programs and solve the others.

        Parameters
        ----------
        objective : numpy.ndarray
            Objective vector of the program.
        *args, **kwargs : object
            Other solver inputs, passed on unchanged.

        Returns
        -------
        object
            A result with ``success=False``, or the result of :func:`scipy.optimize.linprog`.
        """
        if failing == "every program" or np.size(objective) == bounds.dimension:
            return OptimizeResult(success=False, status=4, message="injected failure")
        return solver(objective, *args, **kwargs)

    monkeypatch.setattr("scipy.optimize.linprog", failing_solver)
    retained, _ = prune_planar_cuts(cuts, bounds)
    assert [cuts.index(cut) for cut in retained] == expected


def test_repeated_hull_reconstruction_keeps_the_work_limit_and_returns_read_only_arrays() -> None:
    """A repeated reconstruction returns the same geometry and still reports the work limit.

    Returns
    -------
    None
        Assertions compare a repeated reconstruction with the first one and check the limit.

    Notes
    -----
    The octagon in the unit square has 8 cut planes and 4 box faces, so the enumeration
    compares ``comb(12, 2) = 66`` plane choices with the cap. A first call without a cap
    completes. A second call with a cap of 65 must report ``work-limit``, as a new
    enumeration would, although the region kept the first result.

    Regression: Prevents a kept reconstruction from hiding the work-limit signal of a smaller
    cap, and prevents callers from changing the kept arrays.
    """
    domain = Box([0.0, 0.0], [1.0, 1.0])
    region = PlanarRegion(domain, cuts=_octagon_cuts(0.3), sampling_bounds=domain)
    vertices, facets, area = region.convex_hull(maximum_candidates=None)
    assert vertices.shape == (8, 2)
    assert not vertices.flags.writeable
    assert not facets.flags.writeable
    again, again_facets, again_area = region.convex_hull(maximum_candidates=66)
    np.testing.assert_array_equal(again, vertices)
    np.testing.assert_array_equal(again_facets, facets)
    assert again_area == area
    assert region.convex_hull_evidence(maximum_candidates=65).status == "work-limit"
    with pytest.raises(GeometryUnavailableError, match="maximum_candidates"):
        region.convex_hull(maximum_candidates=65)


def test_anchor_witnesses_keep_the_cuts_of_the_check_with_less_solver_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The anchor of a new cut can prove it needed, so the check solves smaller programs.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Wraps the solver to count its constraint rows, and restores it after the test.

    Returns
    -------
    None
        Assertions compare the retained cuts and the solver rows of both settings of
        ``extended_update_proof_reuse``.

    Notes
    -----
    The added cut cuts off one octagon vertex. Its anchor lies on its own plane and inside
    every octagon cut, so the anchor is a witness of the added cut. The cut excludes the
    witnesses of its two neighbor cuts, so those two cuts still enter a program. Without the
    option, the added cut enters the programs too.

    Regression: Prevents the anchor witnesses from changing the retained cuts, and prevents the
    option from losing the anchor candidates.
    """
    domain = Box([0.0, 0.0], [1.0, 1.0])
    angle = np.pi / 8
    outward = np.array([np.cos(angle), np.sin(angle)])
    added = PlanarCut(0.5 + 0.31 * outward, -outward, np.ones(2))
    rows: list[int] = []
    solver = linprog

    def counted(*args: object, **kwargs: object) -> object:
        """Record the constraint rows of one solver call and solve it.

        Parameters
        ----------
        *args, **kwargs : object
            Solver inputs, passed on unchanged.

        Returns
        -------
        object
            The result of :func:`scipy.optimize.linprog`.
        """
        constraints = kwargs.get("A_ub")
        rows.append(0 if constraints is None else int(constraints.shape[0]))
        return solver(*args, **kwargs)

    retained: dict[bool, np.ndarray] = {}
    solver_rows: dict[bool, int] = {}
    for reuse in (False, True):
        region = PlanarRegion(
            domain, check_redundancy_cadence=1, extended_update_proof_reuse=reuse
        ).generated(domain.as_array(), envelope=domain)
        region = region.updated(_octagon_cuts(0.3))
        rows.clear()
        with monkeypatch.context() as patch:
            patch.setattr("scipy.optimize.linprog", counted)
            checked = region.updated((added,))
        retained[reuse] = np.stack([cut.anchor for cut in checked.cuts])
        solver_rows[reuse] = sum(rows)
    np.testing.assert_array_equal(retained[True], retained[False])
    assert retained[True].shape == (9, 2)
    assert solver_rows[True] < solver_rows[False]


def test_coordinate_optima_survive_a_chain_of_unread_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the stored coordinate optima through updates whose sampling box nobody read.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces the solver with a function that fails, and restores it after the test.

    Returns
    -------
    None
        Assertions compare the box after the chain with the box of the reference policy.

    Notes
    -----
    Two updates add cuts that keep the whole domain, so they exclude no stored optimum. With
    ``extended_update_proof_reuse``, the second update keeps the optima of the first box
    although the first update never computed its own box, so the box after the chain needs no
    linear program. The reference policy solves the box again and gets the same bounds.

    Regression: Prevents a chain of unread updates from losing the stored optima under the
    option, and prevents the reused optima from changing the box.
    """
    domain = Box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    cuts = (
        PlanarCut([0.6, 0.6, 0.3], [0.1, -0.1, 0.6], np.ones(3)),
        PlanarCut([0.6, 0.3, 0.6], [0.1, -0.5, 0.4], np.ones(3)),
        PlanarCut([0.4, 0.6, 0.5], [1.3, 0.9, -0.7], np.ones(3)),
    )
    harmless = (
        PlanarCut([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], np.ones(3)),
        PlanarCut([-1.0, -1.0, -1.0], [1.0, 2.0, 1.0], np.ones(3)),
    )
    boxes: dict[bool, np.ndarray] = {}
    for reuse in (False, True):
        region = PlanarRegion(
            domain, cuts=cuts, sampling_bounds=domain, extended_update_proof_reuse=reuse
        )
        _ = region.sampling_box
        chained = region.updated((harmless[0],)).updated((harmless[1],))
        if reuse:

            def no_solve(*args: object, **kwargs: object) -> None:
                """Fail if the box after the chain solves a linear program.

                Parameters
                ----------
                *args, **kwargs : object
                    Solver inputs; unused.

                Returns
                -------
                None
                    This function always raises.
                """
                raise AssertionError("optima that satisfy the chain cuts need no solve")

            monkeypatch.setattr("scipy.optimize.linprog", no_solve)
        boxes[reuse] = chained.sampling_box.as_array()
    np.testing.assert_allclose(boxes[True], boxes[False], rtol=0.0, atol=1e-12)


def test_deficits_equal_the_per_pair_sums_in_coordinate_order_bit_for_bit() -> None:
    """Each deficit equals its own pair formula, evaluated term by term in coordinate order.

    Returns
    -------
    None
        Assertions compare the vectorized deficits with a scalar reference, bit for bit.

    Notes
    -----
    The documented deficit of a row ``x`` and a cut with anchor ``a`` and direction ``w`` is
    ``sum((a - x) * w) - K * eps * sum(|a - x| * |w|)``, with both sums added in coordinate
    order from zero. Python floats use the same double-precision operations, so a scalar loop
    gives the exact bits. The rows include equal coordinates (zero differences), signed zeros,
    products that underflow to subnormal numbers, and large finite products.

    Regression: Prevents a change of the deficit arithmetic, such as a reused work array or a
    matrix product with another summation order, from changing a deficit bit and with it a
    membership label or an exact proposal mask.
    """
    rng = np.random.default_rng(29)
    dimension = 5
    # Anchor scale s and direction scale 1 / s: tiny differences meet tiny directions, so their
    # products are subnormal, and large differences meet large directions.
    cuts = tuple(
        PlanarCut(
            rng.uniform(-1.0, 1.0, dimension) * scale,
            rng.normal(size=dimension),
            np.full(dimension, 1.0 / scale),
        )
        for scale in (1.0, 1e-160, 1e140)
    )
    rows = np.vstack(
        (
            rng.uniform(-1.0, 1.0, (6, dimension)),
            rng.uniform(-1.0, 1.0, (3, dimension)) * 1e-160,
            rng.uniform(-1.0, 1.0, (3, dimension)) * 1e140,
            cuts[0].anchor,
            -0.0 * np.ones(dimension),
        )
    )
    factor = planar_rounding_factor(dimension) * np.finfo(float).eps
    expected = np.empty((rows.shape[0], len(cuts)))
    for row_index, row in enumerate(rows):
        for cut_index, cut in enumerate(cuts):
            projection = 0.0
            magnitude = 0.0
            for anchor, value, direction in zip(cut.anchor, row, cut.direction, strict=True):
                difference = float(anchor) - float(value)
                projection += difference * float(direction)
                magnitude += abs(difference) * abs(float(direction))
            expected[row_index, cut_index] = projection - factor * magnitude
    actual = planar_deficits(cuts, rows, None)
    assert np.any(np.abs(actual) < np.finfo(float).tiny)
    np.testing.assert_array_equal(actual.view(np.int64), expected.view(np.int64))


def test_cut_direction_is_the_checked_quotient_as_one_read_only_array() -> None:
    """Return the scaled direction as one read-only array, also after pickling.

    Returns
    -------
    None
        Assertions check the values, the read-only flag, and the equality rules of the cut.

    Notes
    -----
    The direction of a cut is ``inward_normal / normalization``. Construction checks this
    quotient and keeps it, so every access returns the same array, and no caller can change the
    half-space through it. Equality reads the three constructor fields only.

    Regression: Prevents a direction that differs from the quotient after construction or
    pickling, and a writable direction that a caller could change in place.
    """
    cut = PlanarCut([0.5, 0.5], [1.0, 2.0], [2.0, 8.0])
    np.testing.assert_array_equal(cut.direction, np.array([0.5, 0.25]))
    assert cut.direction is cut.direction
    assert not cut.direction.flags.writeable
    restored = pickle.loads(pickle.dumps(cut))
    assert restored == cut
    np.testing.assert_array_equal(restored.direction, cut.direction)
    assert not restored.direction.flags.writeable
    moved = replace(cut, anchor=np.array([0.1, 0.2]))
    np.testing.assert_array_equal(moved.direction, cut.direction)
    assert moved != cut


def test_witness_rule_drops_an_older_unwitnessed_cut_that_still_bounds_the_region() -> None:
    """Remove an older cut without a projected witness, although it bounds the region.

    No parameters.

    Returns
    -------
    None
        Assertions compare the exact proof, the witness rule, and the region of the kept cut.

    Notes
    -----
    The domain is the unit square. The older cut ``x >= 1/4`` and the current cut
    ``y >= 1/4`` both bound the region, so the exact proof keeps both. The only evidence row
    ``(0.1, 0.1)`` projects onto ``x = 1/4`` at ``(0.25, 0.1)``, which the current cut
    excludes. The witness rule therefore finds no witness for the older cut and removes it
    without proof. The current cut has no other kept cut to test against, so it stays with
    no witness. The region of the kept cut accepts ``(0.1, 0.5)``, which the older cut
    excluded. The region validates and normalizes the rule name, and its default stays exact.

    Regression: Prevents the opt-in rule from changing the exact default, and keeps its
    documented loss of a bounding cut visible.
    """
    domain = Box([0.0, 0.0], [1.0, 1.0])
    older = PlanarCut([0.25, 0.5], [1.0, 0.0], [1.0, 1.0])
    current = PlanarCut([0.5, 0.25], [0.0, 1.0], [1.0, 1.0])
    exact_cuts, _ = prune_planar_cuts((older, current), domain)
    assert exact_cuts == (older, current)
    kept, witnesses = prune_planar_cuts_by_witness(
        (older, current), domain, [[0.1, 0.1]], (False, True)
    )
    assert kept == (current,)
    assert witnesses == (None,)
    region = PlanarRegion(domain, cuts=kept, sampling_bounds=domain)
    assert region.contains([[0.1, 0.5]]).tolist() == [True]
    assert PlanarRegion(domain).redundancy_rule == "exact"
    assert PlanarRegion(domain, redundancy_rule="Witness").redundancy_rule == "witness"
    with pytest.raises(ValueError, match="redundancy_rule must be one of 'exact', 'witness'"):
        PlanarRegion(domain, redundancy_rule="linear-program")
    with pytest.raises(TypeError, match="redundancy_rule must be a string"):
        PlanarRegion(domain, redundancy_rule=1)  # type: ignore[arg-type]


def test_witness_rule_keeps_new_cuts_and_finds_projected_witnesses() -> None:
    """Keep every new cut, and keep an older cut whose projected row is a witness.

    No parameters.

    Returns
    -------
    None
        Assertions compare the kept cuts and their witnesses.

    Notes
    -----
    The fixture is the one of
    ``test_witness_rule_drops_an_older_unwitnessed_cut_that_still_bounds_the_region``. With both
    cuts marked new, no evidence row is a witness, but both cuts stay without a witness. With
    the row ``(0.1, 0.5)``, its projection ``(0.25, 0.5)`` onto ``x = 1/4`` satisfies the
    current cut and lies on the plane, so it is the witness of the older cut.

    Regression: Prevents the witness rule from removing a new cut, and prevents the
    projection from missing on-plane witnesses.
    """
    domain = Box([0.0, 0.0], [1.0, 1.0])
    older = PlanarCut([0.25, 0.5], [1.0, 0.0], [1.0, 1.0])
    current = PlanarCut([0.5, 0.25], [0.0, 1.0], [1.0, 1.0])
    kept, witnesses = prune_planar_cuts_by_witness(
        (older, current), domain, [[0.1, 0.1]], (True, True)
    )
    assert kept == (older, current)
    assert witnesses == (None, None)
    kept, witnesses = prune_planar_cuts_by_witness(
        (older, current), domain, [[0.1, 0.5]], (False, True)
    )
    assert kept == (older, current)
    assert witnesses[1] is None
    assert witnesses[0] is not None
    np.testing.assert_allclose(witnesses[0], [0.25, 0.5], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("redundancy_rule", "witness_source", "kept_anchors", "probe_inside"),
    [
        ("witness", "evidence", [[0.2, 0.5], [0.5, 0.2], [0.45, 0.45]], False),
        ("witness", "anchors", [[0.45, 0.45]], True),
        ("exact", "anchors", [[0.2, 0.5], [0.5, 0.2], [0.45, 0.45]], False),
    ],
)
def test_witness_source_anchors_removes_bounding_cuts_that_evidence_witnesses_keep(
    redundancy_rule: str,
    witness_source: str,
    kept_anchors: list[list[float]],
    probe_inside: bool,
) -> None:
    """Change only the witness rows, so the anchors alone can lose bounding cuts.

    Parameters
    ----------
    redundancy_rule : str
        Detailed-check rule of the region.
    witness_source : str
        Witness rows of the region. The exact rule reads no projected row.
    kept_anchors : list of list of float
        Expected anchors of the cuts after the update, in cut order.
    probe_inside : bool
        Expected membership of ``(0.05, 0.95)`` after the update.

    Returns
    -------
    None
        Assertions compare the kept cuts, the probe, and the function-level witnesses.

    Notes
    -----
    The region on the unit square has the older cuts ``x >= 0.2`` and ``y >= 0.2`` and the
    stored rows ``(0.3, 0.9)`` and ``(0.9, 0.3)``. The update adds ``x + y >= 0.9``. Both older
    cuts bound the region on the faces ``x = 0.2, y >= 0.7`` and ``y = 0.2, x >= 0.7``, so
    the exact rule keeps all three. The stored rows project onto these faces at
    ``(0.2, 0.9)`` and ``(0.9, 0.2)``, so the ``"evidence"`` rows witness both older cuts. The
    anchors ``(0.2, 0.5)``, ``(0.5, 0.2)``, and ``(0.45, 0.45)`` project onto each older plane
    at points that the other older cut or the new cut excludes. The ``"anchors"`` rows
    therefore remove both older cuts, and the region then accepts ``(0.05, 0.95)``, which
    ``x >= 0.2`` excluded. The anchor ``(0.2, 0.5)`` projects onto the new plane at
    ``(0.3, 0.6)``, its witness under the ``"evidence"`` rows.

    Regression: Prevents the source option from changing anything but the witness rows.
    """
    domain = Box([0.0, 0.0], [1.0, 1.0])
    first = PlanarCut([0.2, 0.5], [1.0, 0.0], [1.0, 1.0])
    second = PlanarCut([0.5, 0.2], [0.0, 1.0], [1.0, 1.0])
    new = PlanarCut([0.45, 0.45], [1.0, 1.0], [1.0, 1.0])
    stored = np.array([[0.3, 0.9], [0.9, 0.3]])
    region = PlanarRegion(
        domain,
        check_redundancy_cadence=1,
        redundancy_rule=redundancy_rule,
        witness_source=witness_source,
    ).generated(stored, (first, second), envelope=domain)
    updated = region.updated((new,))
    np.testing.assert_array_equal(np.stack([cut.anchor for cut in updated.cuts]), kept_anchors)
    assert updated.contains([[0.05, 0.95]]).tolist() == [probe_inside]
    if redundancy_rule == "witness":
        anchors = np.stack([first.anchor, second.anchor, new.anchor])
        rows = anchors if witness_source == "anchors" else np.vstack((stored, anchors))
        kept, witnesses = prune_planar_cuts_by_witness(
            (first, second, new), domain, rows, (False, False, True)
        )
        np.testing.assert_array_equal(np.stack([cut.anchor for cut in kept]), kept_anchors)
        expected = [None] if witness_source == "anchors" else [[0.2, 0.9], [0.9, 0.2], [0.3, 0.6]]
        for witness, point in zip(witnesses, expected, strict=True):
            if point is None:
                assert witness is None
            else:
                assert witness is not None
                np.testing.assert_allclose(witness, point, rtol=0.0, atol=1e-12)


def test_witness_rule_removal_discards_stale_sampling_box_optima() -> None:
    """Solve the sampling box again after the witness rule removes a cut without proof.

    No parameters.

    Returns
    -------
    None
        Assertions compare the kept cuts and the sampling boxes of both witness sources.

    Notes
    -----
    The region on the unit square has the older cuts ``x >= 0.2`` and ``y - x >= 0.5`` and the
    stored row ``(0.3, 0.9)``. The second cut is not axis-aligned, so its sampling box
    ``[0.2, 0.5] x [0.7, 1]`` comes from linear programs, whose optima the region stores. The
    update adds ``2 x + y >= 1``, which does not cut the old region, so every stored optimum
    satisfies it. With the ``"anchors"`` rows no projected anchor is a witness of an older
    cut, so both older cuts leave and the region of the new cut alone, with sampling box
    ``[0, 1]^2``, remains. Reusing the stored optima would return the old box. With the
    ``"evidence"`` rows, the stored row projects onto both older planes inside the other cuts,
    so all cuts and the old box stay. The region validates and normalizes the source name.

    Regression: Prevents a witness-rule removal from reusing stale coordinate-bound optima.
    """
    domain = Box([0.0, 0.0], [1.0, 1.0])
    first = PlanarCut([0.2, 0.5], [1.0, 0.0], [1.0, 1.0])
    oblique = PlanarCut([0.1, 0.6], [-1.0, 1.0], [1.0, 1.0])
    new = PlanarCut([0.3, 0.4], [2.0, 1.0], [1.0, 1.0])
    old_box = np.array([[0.2, 0.7], [0.5, 1.0]])
    for witness_source, kept_cuts, box in (
        ("anchors", (new,), domain.as_array()),
        ("evidence", (first, oblique, new), old_box),
    ):
        region = PlanarRegion(
            domain,
            check_redundancy_cadence=1,
            redundancy_rule="witness",
            witness_source=witness_source.upper(),
        ).generated([[0.3, 0.9]], (first, oblique), envelope=domain)
        np.testing.assert_allclose(region.sampling_box.as_array(), old_box, rtol=0.0, atol=1e-12)
        updated = region.updated((new,))
        assert updated.cuts == kept_cuts
        np.testing.assert_allclose(updated.sampling_box.as_array(), box, rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="witness_source must be one of 'evidence', 'anchors'"):
        PlanarRegion(domain, witness_source="rows")
    with pytest.raises(TypeError, match="witness_source must be a string"):
        PlanarRegion(domain, witness_source=None)  # type: ignore[arg-type]
