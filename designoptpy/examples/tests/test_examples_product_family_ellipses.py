# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the ellipse product-family study: its sampling box, its cost, its back-off, and its run.

The sampling box and the family cost have closed forms, so their tests use hand calculations.
Results that depend on a numerical solver or on random draws are checked by invariants instead:
every reported design lies inside the ellipses of its members, and every cost is recomputed.

Every call of ``run`` opts out of the default outputs explicitly: ``results_folder=None`` or a
temporary folder, and ``show_figures=False``. The autouse fixture of ``conftest.py`` closes kept
figures.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from numpy.testing import assert_allclose

from designoptpy.core.geometry import Box, Ellipsoid, ellipse_2d, ellipsoid_3d
from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from designoptpy.sso.family import AssignmentScheme, FamilyOptimizationCandidate
from examples.research_studies.product_family_ellipses import (
    DESIGN_SPACE,
    EllipseFamilyResult,
    backoff_slsqp_optimizer,
    ellipse_sampling_box,
    family_cost,
    run,
)


def _gids(figure: Figure) -> set[str]:
    """Return the artist identifiers (``gid``) of every axes of a figure and of their artists.

    Parameters
    ----------
    figure : Figure
        Figure to inspect.

    Returns
    -------
    set[str]
        The identifiers of the axes and of their children that have one.
    """
    gids = {gid for axes in figure.axes if (gid := axes.get_gid()) is not None}
    gids.update(
        gid
        for axes in figure.axes
        for artist in axes.get_children()
        if (gid := artist.get_gid()) is not None
    )
    return gids


def _assert_verified(candidate: FamilyOptimizationCandidate, result: EllipseFamilyResult) -> None:
    """Assert that a finite-cost candidate is verified and keeps products 1 and 2 apart.

    Parameters
    ----------
    candidate : FamilyOptimizationCandidate
        Reported assignment and cost solve.
    result : EllipseFamilyResult
        Study result that holds the ellipse rows.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each group block must lie in ``[0, 1]^2`` and inside the ellipse of each member, and the
    cost must equal the recomputed family cost. Products 1 and 2 (labels 0 and 1) form a
    certified-infeasible pair, so they must have different labels.
    """
    design = candidate.optimization.design
    assert design is not None
    blocks = np.reshape(design, (candidate.assignment.number_of_groups, -1))
    assert np.all(blocks >= 0.0)
    assert np.all(blocks <= 1.0)
    for product, group in enumerate(candidate.assignment.groups):
        row = result.ellipses[product]
        ellipse = ellipse_2d(row[:2], row[2:4], float(row[4]))
        assert ellipse.normalized_radius_squared(blocks[group][None, :])[0] <= 1.0
    assert_allclose(
        candidate.optimization.cost, family_cost(design, candidate.assignment), rtol=1e-12
    )
    assert candidate.assignment.groups[0] != candidate.assignment.groups[1]


@pytest.mark.parametrize(
    ("ellipse", "space", "lower", "upper", "check_tightness"),
    [
        pytest.param(
            ellipse_2d((0.5, 0.5), (0.4, 0.2), math.pi / 4),
            DESIGN_SPACE,
            [0.5 - math.sqrt(0.1)] * 2,
            [0.5 + math.sqrt(0.1)] * 2,
            True,
            id="rotated",
        ),
        pytest.param(
            ellipse_2d((0.5, 0.5), (0.4, 0.2), math.pi / 4 + math.pi),
            DESIGN_SPACE,
            [0.5 - math.sqrt(0.1)] * 2,
            [0.5 + math.sqrt(0.1)] * 2,
            False,
            id="half-turn",
        ),
        pytest.param(
            ellipse_2d((0.9, 0.1), (0.3, 0.1), math.pi / 6),
            DESIGN_SPACE,
            [0.9 - math.sqrt(0.07), 0.0],
            [1.0, 0.1 + math.sqrt(0.03)],
            False,
            id="clipped",
        ),
        pytest.param(
            ellipsoid_3d((0.0, 0.0, 0.0), (3.0, 2.0, 1.0), 0.0, 0.0, math.pi / 2),
            Box(-10.0 * np.ones(3), 10.0 * np.ones(3)),
            [-2.0, -3.0, -1.0],
            [2.0, 3.0, 1.0],
            False,
            id="three-dimensional",
        ),
    ],
)
def test_ellipse_sampling_box_is_the_tight_clipped_extent(
    ellipse: Ellipsoid,
    space: Box,
    lower: list[float],
    upper: list[float],
    check_tightness: bool,
) -> None:
    """The sampling box spans the support function of the ellipse and is clipped to the space.

    Parameters
    ----------
    ellipse : Ellipsoid
        Ellipse or ellipsoid of the case.
    space : Box
        Design space of the case.
    lower, upper : list[float]
        Hand-calculated box limits.
    check_tightness : bool
        Whether to check that sampled boundary points lie in the box and reach its faces.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The rotated case has the half-width ``sqrt((0.16 + 0.04) / 2) = sqrt(0.1)`` in both axes, and
    a half turn gives the same box. The clipped case has the half-widths
    ``sqrt(0.0675 + 0.0025)`` and ``sqrt(0.0225 + 0.0075)``; its box leaves ``[0, 1]^2`` at
    ``x_1 = 1`` and ``x_2 = 0``. The three-dimensional case rotates the x axis onto the y axis by
    90 degrees about z, so the semi-axes 3 and 2 swap coordinates. For the rotated case, 2001
    boundary points lie in the box, and their coordinate extrema reach the faces, so the box is
    tight. The cases (rotated, clipped, three-dimensional) are also in the reference vector
    ``G280-ellipse-sampling-box.json``.

    Regression: a swapped sine and cosine, a box that cuts the ellipse, a missing clip, or a
    two-dimensional-only formula.
    """
    box = ellipse_sampling_box(ellipse, space)
    assert_allclose(box.lower, lower, rtol=0.0, atol=1e-12)
    assert_allclose(box.upper, upper, rtol=0.0, atol=1e-12)
    if check_tightness:
        angles = np.linspace(0.0, 2.0 * math.pi, 2001)
        unit = np.column_stack((np.cos(angles), np.sin(angles)))
        points = ellipse.center + (unit * ellipse.semi_axes) @ ellipse.rotation.T
        assert np.all(points >= box.lower - 1e-12)
        assert np.all(points <= box.upper + 1e-12)
        assert_allclose(points.min(axis=0), box.lower, rtol=0.0, atol=1e-5)
        assert_allclose(points.max(axis=0), box.upper, rtol=0.0, atol=1e-5)


def test_ellipse_sampling_box_rejects_an_ellipse_outside_the_domain() -> None:
    """A disjoint ellipse and a design space of another dimension raise ``ValueError``.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The ellipse at ``(2, 2)`` has the clipped lower limits ``[1.7, 1.9]`` above the upper limits
    ``[1, 1]``, so no sampling box exists. A two-dimensional ellipse in a three-dimensional
    space has no meaning.

    Regression: a silent inverted box.
    """
    with pytest.raises(ValueError, match="does not overlap"):
        ellipse_sampling_box(ellipse_2d((2.0, 2.0), (0.3, 0.1)), DESIGN_SPACE)
    with pytest.raises(ValueError, match="dimension"):
        ellipse_sampling_box(ellipse_2d((0.5, 0.5), (0.3, 0.1)), Box(np.zeros(3), np.ones(3)))


@pytest.mark.parametrize(
    ("design", "groups", "expected"),
    [
        pytest.param([0.3, 0.4], (0, 0, 0, 0), 0.1 + math.sqrt(2.0), id="one-group"),
        pytest.param(
            [0.0, 0.0, 1.0, 1.0, 0.6, 0.8, 0.3, 0.4],
            (0, 1, 2, 3),
            1.4 + 1.5 / math.sqrt(2.0),
            id="four-groups",
        ),
        pytest.param(
            [0.5, 0.8, 0.6, 0.5],
            (0, 1, 1, 1),
            0.2 + (math.sqrt(0.89) + 3.0 * math.sqrt(0.61)) / math.sqrt(2.0),
            id="shared-group",
        ),
    ],
)
def test_family_cost_adds_overhead_and_demand_weighted_sizes(
    design: list[float], groups: tuple[int, ...], expected: float
) -> None:
    """The family cost is ``0.1 k`` plus each group size times its product count over ``sqrt(2)``.

    Parameters
    ----------
    design : list[float]
        Packed design, one block of two coordinates per group.
    groups : tuple[int, ...]
        Zero-based group label of each product.
    expected : float
        Hand-calculated cost.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One group of four products at ``(0.3, 0.4)`` costs ``0.1 + 4 * 0.5 / sqrt(2)``. Four
    singleton groups cost ``0.4 + (0 + sqrt(2) + 1 + 0.5) / sqrt(2)``. Groups ``(0, 1, 1, 1)``
    weight the second block by three products. A design of width 3 does not divide into two
    groups. The same cases are in the reference vector ``G299-family-cost.json``.

    Regression: a cost without demand weighting, a wrong overhead, or a wrong block layout.
    """
    assert_allclose(family_cost(np.asarray(design), AssignmentScheme(groups)), expected, rtol=1e-12)
    with pytest.raises(ValueError, match="width divides evenly"):
        family_cost(np.array([0.1, 0.2, 0.3]), AssignmentScheme((0, 1)))


def test_constraint_backoff_moves_a_boundary_optimum_inside() -> None:
    """The back-off keeps the solver design the back-off away from an active constraint.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Minimizing ``x`` on ``[0, 1]`` with ``0.5 - x <= 0`` ends on the boundary ``x = 0.5``. The
    tightened constraint ``0.5 - x + d <= 0`` moves the optimum to ``0.5 + d``, strictly inside
    the original constraint. A negative back-off and a Boolean are refused.

    Regression: the back-off ignored, applied with the wrong sign, or applied to the
    verification.
    """
    designs = {}
    for backoff in (0.0, 1e-4):
        result = backoff_slsqp_optimizer(
            lambda x: float(x[0]),
            np.array([0.9]),
            np.array([0.0]),
            np.array([1.0]),
            lambda x: np.array([0.5 - x[0]]),
            constraint_backoff=backoff,
        )
        assert result.design is not None
        designs[backoff] = float(result.design[0])
    assert abs(designs[0.0] - 0.5) <= 1e-9
    assert abs(designs[1e-4] - 0.5001) <= 1e-9
    assert 0.5 - designs[1e-4] < 0.0
    for value, error in ((-1.0, ValueError), (True, TypeError)):
        with pytest.raises(error, match="constraint_backoff"):
            backoff_slsqp_optimizer(
                lambda x: float(x[0]),
                np.array([0.9]),
                np.array([0.0]),
                np.array([1.0]),
                None,
                constraint_backoff=value,
            )


def test_exhaustive_guard_stops_before_any_work(tmp_path: Path) -> None:
    """An enumeration beyond ``maximum_assignments`` raises before the run folder exists.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary folder that must stay empty.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Four products have ``B(4) = 15`` assignments, more than the limit 14.

    Regression: a guard after the heuristic work or after the run folder.
    """
    with pytest.raises(ValueError, match="15 assignments"):
        run(maximum_assignments=14, results_folder=tmp_path, show_figures=False)
    assert list(tmp_path.iterdir()) == []


def test_ellipse_family_reports_only_verified_designs() -> None:
    """Every reported design lies in its member ellipses, and the certified pair stays apart.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The heuristic candidate, every exhaustive candidate, and every genetic run with a finite
    cost must have a design inside each member ellipse and inside ``[0, 1]^2``, with the
    recomputed family cost. Products 1 and 2 have disjoint sampling boxes in ``x_2``
    (``[0.676, 0.924]`` against ``[0.38, 0.62]``), so their common bounds are empty. This is a
    proof that no solver changes, so no reported assignment gives the two products one group.

    Regression: a reported design outside a member region, a cost that is not the verified one,
    or a certified-infeasible pair shared.
    """
    result = run(number_runs=2, generations=3, results_folder=None, show_figures=False)
    assert result.heuristic_optimization is not None
    assert result.exhaustive is not None
    assert result.commonality is not None
    assert result.exhaustive.complete
    assert any(
        row.tolist() == [True, True, False, False] for row in result.commonality.failed_patterns
    )
    candidates = [
        *result.heuristic_optimization.candidates,
        *result.exhaustive.candidates,
        *(family_run.candidate for family_run in result.metaheuristic_runs),
    ]
    for candidate in candidates:
        if math.isfinite(candidate.optimization.cost):
            _assert_verified(candidate, result)
    assert len(result.failed_runs) == 2
    assert result.failed_runs == tuple(
        not math.isfinite(family_run.candidate.optimization.cost)
        for family_run in result.metaheuristic_runs
    )


def test_ellipse_family_reports_a_singleton_search_miss_and_continues(tmp_path: Path) -> None:
    """A product without a witness makes the heuristic incomplete, and the other methods run.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The one product is a tiny circle around the corner ``(1, 1)`` of the design space. Its
    region accepts the corner, but the default witness search finds no design in it. The clique
    search then stops with an error. That stop is a search miss, which proves nothing, so the
    study must report the product as unresolved, run no heuristic cost solve, and still run the
    exhaustive and genetic searches.

    Regression: a singleton search miss that aborts ``run()`` instead of returning the
    incomplete heuristic result.
    """
    corner = [[1.0000001, 1.0000001, 1.4143549837293326e-7, 1.4143549837293326e-7, 0.0]]
    result = run(
        ellipses=corner,
        number_runs=1,
        generations=1,
        results_folder=tmp_path,
        show_figures=False,
    )
    assert result.regions[0].classify(np.array([[1.0, 1.0]])).is_inside[0]
    assert result.heuristic_grouping is None
    assert result.heuristic_optimization is None
    assert result.heuristic_unresolved == (0,)
    assert result.exhaustive is not None
    assert len(result.metaheuristic_runs) == 1
    (folder,) = (tmp_path / "product_family_ellipses").iterdir()
    results = read_run_results(folder / RUN_RESULTS_FILE)["results"]
    assert isinstance(results, dict)
    assert results["complete"] is True
    heuristic = results["heuristic"]
    assert isinstance(heuristic, dict)
    assert heuristic["unresolved_products"] == [0]
    assert heuristic["cost"] == math.inf


def test_ellipse_family_run_folder_holds_record_and_figures(tmp_path: Path) -> None:
    """A run folder holds the console copy, three figures, and a complete ``Results.json``.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each figure has its PNG file and its editable figure file (``.pickle.gz``). Only the
    exhaustive search runs, so the record has no heuristic or genetic entry, and the
    figures draw no artist of a disabled method. The reader decodes the infinity tag of a
    candidate without a verified design back to ``math.inf``, so the costs compare directly.

    Regression: missing figures, a record that disagrees with the result, or artists drawn for
    disabled methods.
    """
    before = set(plt.get_fignums())
    result = run(
        run_heuristic=False,
        run_metaheuristic=False,
        results_folder=tmp_path,
        show_figures=False,
        keep_figures=True,
    )
    (folder,) = (tmp_path / "product_family_ellipses").iterdir()
    assert {path.name for path in folder.iterdir()} == {
        "Console Output.txt",
        "ellipse_regions.png",
        "ellipse_regions.pickle.gz",
        "family_designs.png",
        "family_designs.pickle.gz",
        "exhaustive_costs.png",
        "exhaustive_costs.pickle.gz",
        RUN_RESULTS_FILE,
    }
    document = read_run_results(folder / RUN_RESULTS_FILE)
    assert document["run_name"] == "product_family_ellipses"
    results = document["results"]
    assert isinstance(results, dict)
    assert results["complete"] is True
    assert results["heuristic"] is None
    assert results["metaheuristic"] is None
    exhaustive = results["exhaustive"]
    assert isinstance(exhaustive, dict)
    records = exhaustive["candidates"]
    assert isinstance(records, list)
    assert result.exhaustive is not None
    assert len(records) == len(result.exhaustive.candidates)
    for record, candidate in zip(records, result.exhaustive.candidates, strict=True):
        assert isinstance(record, dict)
        assert record["assignment"] == list(candidate.assignment.groups)
        assert record["cost"] == candidate.optimization.cost
    figures = [plt.figure(number) for number in sorted(set(plt.get_fignums()) - before)]
    gids = [_gids(figure) for figure in figures]
    best = result.exhaustive.best
    assert len(gids) == 3
    regions, designs, costs = gids
    assert {f"product-region-{index}" for index in range(4)} <= regions
    assert {f"sampling-box-{index}" for index in range(4)} <= regions
    assert {gid for gid in designs if gid.startswith(("panel-", "design-"))} == {
        "panel-exhaustive",
        *(f"design-exhaustive-{group}" for group in range(best.assignment.number_of_groups)),
    }
    assert {"assignment-costs", "minimum-cost-line"} <= costs
    assert "heuristic-cost" not in costs
    assert "metaheuristic-costs" not in costs
