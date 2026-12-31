# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test planar shape policies, coordinate bounds, removal labels, and cut redundancy rules."""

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
    """Each shape policy selects its shape rows without changing membership; the default is none."""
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
    """Only cut-adding updates count toward the detailed redundancy check cadence."""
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
    """Check the redundancy margin only when two cuts reach the detailed proof."""
    bounds = Box([0, 0], [1, 1])
    cut = PlanarCut([0.4, 0], [1, 0], [1, 1])
    # A cadence of one makes every cut-adding update a detailed opportunity.
    region = PlanarRegion(bounds, cuts=(cut,), sampling_bounds=bounds, check_redundancy_cadence=1)
    # A duplicate of the only cut leaves one cut after the equal-normal rule, so no proof runs.
    assert region.updated((cut,), redundancy_margin=margin).cuts == (cut,)
    with pytest.raises(ValueError, match="redundancy_margin must be finite and nonnegative"):
        region.updated((PlanarCut([0, 0.4], [0, 1], [1, 1]),), redundancy_margin=margin)


@pytest.mark.parametrize("tolerance", [None, 0.0, 0.02])
def test_updated_and_grown_bounds_match_independent_reconstruction(
    tolerance: float | None,
) -> None:
    """Updated and grown regions keep the coordinate bounds of an independent rebuild."""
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
        # replace rebuilds the region without its stored bounds and optima.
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
    """A new cut that excludes no stored optimum keeps the sampling box without a solve."""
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
        """Fail if the update solves a linear program."""
        raise AssertionError("a stored optimum that satisfies the new cut needs no solve")

    # Stored optima lie on earlier planes, where a test against all cuts can fail by
    # rounding. Only a new cut can exclude them, so the update tests only the new cuts.
    monkeypatch.setattr("scipy.optimize.linprog", no_solve)
    updated = region.updated((PlanarCut([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], np.ones(3)),))
    np.testing.assert_array_equal(updated.sampling_box.as_array(), solved)


def test_rounded_solver_point_outside_the_envelope_keeps_the_sampling_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A solver overshoot of one rounding step must not interrupt sampling or a later cut."""
    bounds = Box([0, 0], [1, 1])
    # x + y >= 1.25 has minimum x at (0.25, 1). A solver can round y above its bound.
    cut = PlanarCut([0.25, 1.0], [1, 1], [1, 1])
    region = PlanarRegion(bounds, cuts=(cut,), sampling_bounds=bounds)

    def rounded_solver(objective: np.ndarray, *args: object, **kwargs: object) -> OptimizeResult:
        """Perturb only the non-objective coordinate of the minimum-x solution."""
        result = linprog(objective, *args, **kwargs)
        if objective[0] == 1:
            result.x[1] = np.nextafter(1.0, np.inf)
        return result

    with monkeypatch.context() as patch:
        patch.setattr("scipy.optimize.linprog", rounded_solver)
        np.testing.assert_allclose(region.sampling_box.lower, [0.25, 0.25], rtol=0, atol=1e-14)
    updated = region.updated((PlanarCut([0, 0.75], [0, -1], [1, 1]),))
    np.testing.assert_allclose(
        updated.sampling_box.as_array(), [[0.5, 0.25], [1, 0.75]], rtol=0, atol=1e-14
    )


def test_grown_stored_optimum_on_an_envelope_face_keeps_the_sampling_box() -> None:
    """Keep the grown sampling box when grown optima lie one rounding step outside the envelope."""
    domain = Box([-1.0, -1.0], [1.0, 1.0])
    cuts = (
        PlanarCut([-0.08, 0.1], [0.485, -0.235], np.ones(2)),
        PlanarCut([0.29, 0.55], [0.965, -0.195], np.ones(2)),
    )
    region = PlanarRegion(domain, cuts=cuts, sampling_bounds=Box([-0.3, -0.69], [0.42, 0.43]))
    # Reading the sampling box solves its programs and stores one optimum per coordinate bound.
    _ = region.sampling_box
    # Growth moves each optimum by the step and computes the grown envelope separately.
    # Here the moved optima lie one rounding step outside the grown envelope.
    grown = region.expanded(0.1)
    # The added cut keeps the whole domain, so the update must keep the grown box exactly.
    updated = grown.updated((PlanarCut([-1.0, -1.0], [1.0, 1.0], np.ones(2)),))
    np.testing.assert_array_equal(updated.sampling_box.as_array(), grown.sampling_box.as_array())


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
@pytest.mark.parametrize("membership_tolerance", [None, 0.0, 1e-8])
def test_shifted_proposal_masks_equal_installed_plane_membership(
    scale: float, membership_tolerance: float | None
) -> None:
    """Proposal masks equal installed-plane membership for shifted anchors and rescaled domains."""
    unit = np.random.default_rng(19).uniform(0.0, 1.0, (35, 3)).astype(np.float32)
    unit[1] = unit[0]
    # Scales 1e-200 and 1e200 make squared lengths underflow or overflow.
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
    """Skip nearly parallel cut pairs that meet beyond float64 range and keep the hull vertices."""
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
    """Report an unrepresentable adjusted deficit even when a shortcut could infer its sign."""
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
    """Return eight cuts tangent to a circle of ``radius`` in (0, 0.5) around (0.5, 0.5)."""
    angles = np.arange(8) * np.pi / 4
    outward = np.column_stack((np.cos(angles), np.sin(angles)))
    return tuple(PlanarCut(0.5 + radius * row, -row, np.ones(2)) for row in outward)


def test_moved_witnesses_keep_the_cuts_of_the_check_after_growth_with_less_solver_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Witnesses moved with growth keep the checked cuts and reduce the next solver rows."""
    domain = Box([0.0, 0.0], [1.0, 1.0])
    angle = np.pi / 8
    outward = np.array([np.cos(angle), np.sin(angle)])
    # The added cut lies beyond every octagon vertex and moved witness, so it is redundant.
    added = PlanarCut(0.5 + 0.42 * outward, -outward, np.ones(2))
    rows: list[int] = []
    solver = linprog

    def counted(*args: object, **kwargs: object) -> object:
        """Record the constraint rows of one solver call and solve it."""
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
    # Moved witnesses leave only the added cut for a program, with eight other cuts as rows.
    assert solver_rows[True] == 8
    assert solver_rows[False] > solver_rows[True]


def test_screened_proof_removes_implied_candidates_without_one_program_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The screened proof keeps the per-cut result and removes implied cuts with one solve."""
    rng = np.random.default_rng(63)
    directions = rng.normal(size=(80, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    # All sixty near cuts are needed; the twenty far cuts lie beyond the polytope.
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
        """Count one solver call and solve it."""
        calls.append(1)
        return solver(*args, **kwargs)

    monkeypatch.setattr("scipy.optimize.linprog", counted)
    screened, _ = prune_planar_cuts(cuts, bounds, redundancy_proof="screened")
    assert [id(cut) for cut in screened] == [id(cut) for cut in per_cut]
    assert len(screened) == 60
    # No cut has a witness, so the screen uses closed-form box minima and no solver.
    # One joint program, with bounds recomputed from its multipliers, proves all removals.
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("failing", "expected"),
    [("every program", [1, 2, 3, 4, 5, 6]), ("one-cut programs", [3, 4, 5, 6])],
)
def test_screened_proof_removes_only_proven_cuts_when_programs_fail(
    monkeypatch: pytest.MonkeyPatch, failing: str, expected: list[int]
) -> None:
    """With failed programs, remove only the cuts that a proven bound shows redundant."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    # Cut 0 holds on the whole square, so its box minimum proves it redundant without a solver.
    # Cuts 3 to 6 bound [0.2, 0.8]**2, which implies cuts 1 and 2; only a program shows this.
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
        """Report a failed solve for the selected programs and solve the others."""
        # A one-cut program has one variable per coordinate.
        if failing == "every program" or np.size(objective) == bounds.dimension:
            return OptimizeResult(success=False, status=4, message="injected failure")
        return solver(objective, *args, **kwargs)

    monkeypatch.setattr("scipy.optimize.linprog", failing_solver)
    # If every program fails, only the closed-form box minimum removes cut 0. If only the
    # one-cut programs fail, the joint bound removes cut 1 and its multipliers remove cut 2.
    retained, _ = prune_planar_cuts(cuts, bounds)
    assert [cuts.index(cut) for cut in retained] == expected


def test_repeated_hull_reconstruction_keeps_the_work_limit_and_returns_read_only_arrays() -> None:
    """A kept hull returns read-only arrays and still reports the work limit of a smaller cap."""
    domain = Box([0.0, 0.0], [1.0, 1.0])
    region = PlanarRegion(domain, cuts=_octagon_cuts(0.3), sampling_bounds=domain)
    vertices, facets, area = region.convex_hull(maximum_candidates=None)
    assert vertices.shape == (8, 2)
    assert not vertices.flags.writeable
    assert not facets.flags.writeable
    # 8 cut planes and 4 box faces give comb(12, 2) = 66 plane choices.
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
    """Anchor witnesses keep the checked cuts and reduce the solver rows of the check."""
    domain = Box([0.0, 0.0], [1.0, 1.0])
    angle = np.pi / 8
    outward = np.array([np.cos(angle), np.sin(angle)])
    # The added cut removes one octagon vertex. Its anchor lies inside every octagon cut, so
    # it is a witness. The cut excludes the witnesses of its two neighbors, which stay checked.
    added = PlanarCut(0.5 + 0.31 * outward, -outward, np.ones(2))
    rows: list[int] = []
    solver = linprog

    def counted(*args: object, **kwargs: object) -> object:
        """Record the constraint rows of one solver call and solve it."""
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
    """Stored coordinate optima survive a chain of unread updates and give the reference box."""
    domain = Box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    cuts = (
        PlanarCut([0.6, 0.6, 0.3], [0.1, -0.1, 0.6], np.ones(3)),
        PlanarCut([0.6, 0.3, 0.6], [0.1, -0.5, 0.4], np.ones(3)),
        PlanarCut([0.4, 0.6, 0.5], [1.3, 0.9, -0.7], np.ones(3)),
    )
    # Both added cuts keep the whole domain, so they exclude no stored optimum.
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
                """Fail if the box after the chain solves a linear program."""
                raise AssertionError("optima that satisfy the chain cuts need no solve")

            monkeypatch.setattr("scipy.optimize.linprog", no_solve)
        boxes[reuse] = chained.sampling_box.as_array()
    np.testing.assert_allclose(boxes[True], boxes[False], rtol=0.0, atol=1e-12)


def test_deficits_equal_the_per_pair_sums_in_coordinate_order_bit_for_bit() -> None:
    """Vectorized deficits equal the per-pair formula, summed in coordinate order, bit for bit."""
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
    # Deficit: sum((a - x) * w) - K * eps * sum(|a - x| * |w|), summed in coordinate order.
    # Python floats use the same double-precision operations, so this loop gives exact bits.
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
    """A cut direction is one read-only normal / normalization array, also after pickling."""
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
    """The opt-in witness rule removes an older unwitnessed cut that still bounds the region."""
    domain = Box([0.0, 0.0], [1.0, 1.0])
    older = PlanarCut([0.25, 0.5], [1.0, 0.0], [1.0, 1.0])
    current = PlanarCut([0.5, 0.25], [0.0, 1.0], [1.0, 1.0])
    # Cuts x >= 1/4 and y >= 1/4 both bound the region, so the exact proof keeps both.
    exact_cuts, _ = prune_planar_cuts((older, current), domain)
    assert exact_cuts == (older, current)
    # The row (0.1, 0.1) projects onto x = 1/4 at (0.25, 0.1), which the current cut excludes.
    kept, witnesses = prune_planar_cuts_by_witness(
        (older, current), domain, [[0.1, 0.1]], (False, True)
    )
    assert kept == (current,)
    assert witnesses == (None,)
    region = PlanarRegion(domain, cuts=kept, sampling_bounds=domain)
    # The removed older cut excluded (0.1, 0.5).
    assert region.contains([[0.1, 0.5]]).tolist() == [True]
    assert PlanarRegion(domain).redundancy_rule == "exact"
    assert PlanarRegion(domain, redundancy_rule="Witness").redundancy_rule == "witness"
    with pytest.raises(ValueError, match="redundancy_rule must be one of 'exact', 'witness'"):
        PlanarRegion(domain, redundancy_rule="linear-program")
    with pytest.raises(TypeError, match="redundancy_rule must be a string"):
        PlanarRegion(domain, redundancy_rule=1)  # type: ignore[arg-type]


def test_witness_rule_keeps_new_cuts_and_finds_projected_witnesses() -> None:
    """The witness rule keeps every new cut and finds on-plane projected witnesses."""
    domain = Box([0.0, 0.0], [1.0, 1.0])
    older = PlanarCut([0.25, 0.5], [1.0, 0.0], [1.0, 1.0])
    current = PlanarCut([0.5, 0.25], [0.0, 1.0], [1.0, 1.0])
    kept, witnesses = prune_planar_cuts_by_witness(
        (older, current), domain, [[0.1, 0.1]], (True, True)
    )
    assert kept == (older, current)
    assert witnesses == (None, None)
    # The row (0.1, 0.5) projects onto x = 1/4 at (0.25, 0.5), inside the current cut.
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
    """The witness source changes only the witness rows; anchors alone can drop bounding cuts."""
    domain = Box([0.0, 0.0], [1.0, 1.0])
    first = PlanarCut([0.2, 0.5], [1.0, 0.0], [1.0, 1.0])
    second = PlanarCut([0.5, 0.2], [0.0, 1.0], [1.0, 1.0])
    new = PlanarCut([0.45, 0.45], [1.0, 1.0], [1.0, 1.0])
    # Both older cuts bound the region, so the exact rule keeps all three cuts. The stored
    # rows project onto the older planes at (0.2, 0.9) and (0.9, 0.2), so they witness them.
    # Each anchor projects onto an older plane where another cut excludes it, so the anchors
    # rows remove both older cuts and admit (0.05, 0.95), which x >= 0.2 excluded.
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
        # The anchor (0.2, 0.5) projects onto the new plane at (0.3, 0.6).
        expected = [None] if witness_source == "anchors" else [[0.2, 0.9], [0.9, 0.2], [0.3, 0.6]]
        for witness, point in zip(witnesses, expected, strict=True):
            if point is None:
                assert witness is None
            else:
                assert witness is not None
                np.testing.assert_allclose(witness, point, rtol=0.0, atol=1e-12)


def test_witness_rule_removal_discards_stale_sampling_box_optima() -> None:
    """A witness-rule removal discards stale sampling-box optima and solves the box again."""
    domain = Box([0.0, 0.0], [1.0, 1.0])
    first = PlanarCut([0.2, 0.5], [1.0, 0.0], [1.0, 1.0])
    # The oblique cut y - x >= 0.5 makes the box [0.2, 0.5] x [0.7, 1] come from linear programs.
    oblique = PlanarCut([0.1, 0.6], [-1.0, 1.0], [1.0, 1.0])
    # The new cut 2 x + y >= 1 holds at every stored optimum, so reuse would keep the old box.
    new = PlanarCut([0.3, 0.4], [2.0, 1.0], [1.0, 1.0])
    old_box = np.array([[0.2, 0.7], [0.5, 1.0]])
    for witness_source, kept_cuts, box in (
        # No anchor witnesses an older cut, so only the new cut stays and the box is the domain.
        # The stored row witnesses both older cuts, so all cuts and the old box stay.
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
