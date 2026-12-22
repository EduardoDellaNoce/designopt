# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check mesh adaptive direct search (MADS) and the progressive barrier."""

import numpy as np
import pytest

from designoptpy.point.benchmarks import hock_schittkowski
from designoptpy.point.methods.pattern_search import (
    PatternSearchIteration,
    PatternSearchOptions,
    pattern_search,
)
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationStatus


@pytest.mark.parametrize("poll", ["ltmads", "orthomads"])
def test_motion_in_one_coordinate_cannot_hide_a_lost_poll_direction(poll: str) -> None:
    """The first coordinate has an improving neighbor one float away, beyond this frame."""
    upper = np.nextafter(1.0, 2.0)
    problem = OptimizationProblem.from_bounds(
        lambda x: -(x[:, 0] - 1.0) / (upper - 1.0) + x[:, 1] ** 2,
        [1.0, 0.0],
        [1.0, -1.0],
        [upper, 1.0],
    )
    result = pattern_search(problem, options=PatternSearchOptions(poll=poll, rng=42))
    assert result.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert not result.success


@pytest.mark.parametrize("poll", ["ltmads", "orthomads"])
def test_refinement_varies_integer_directions_inside_a_shrinking_frame(poll: str) -> None:
    """Unsuccessful polls halve the frame and quarter the mesh in free coordinates."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.sum(x**2, axis=1), [0, 3, 0], [-1, 3, -1], [1, 3, 1]
    )
    options = PatternSearchOptions(poll=poll, initial_mesh_size=0.25, max_iterations=5, rng=42)
    result = pattern_search(problem, options=options)
    replay = pattern_search(problem, options=options)
    assert (result.initial_rng_state is not None) == (poll == "ltmads")
    for level, record in enumerate(result.history):
        assert isinstance(record, PatternSearchIteration)
        repeated = replay.history[level]
        assert isinstance(repeated, PatternSearchIteration)
        np.testing.assert_array_equal(record.poll_points, repeated.poll_points)
        assert record.mesh_size == 0.25 / 4**level
        assert record.frame_size == 0.25 / 2**level
        np.testing.assert_array_equal(record.poll_points[:, 1], 3)
        directions = record.poll_points[:, [0, 2]] / (2 * record.mesh_size)
        np.testing.assert_array_equal(directions, np.rint(directions))
        basis = directions[:2]
        np.testing.assert_array_equal(basis, -directions[2:])
        if poll == "ltmads":
            np.testing.assert_array_equal(np.max(np.abs(basis), axis=1), 2**level)
            assert abs(np.linalg.det(basis)) == pytest.approx(4**level)
        else:
            assert basis[0] @ basis[1] == 0
            if level == 3:
                # Halton row 6 is (3/8, 2/9). Its adjusted direction is (-1, -2).
                np.testing.assert_array_equal(basis, [[3, -4], [-4, -3]])


@pytest.mark.parametrize("poll", ["ltmads", "orthomads"])
def test_adaptive_poll_reaches_the_hock_schittkowski_five_minimum(poll: str) -> None:
    """Both adaptive polls find the published minimum inside the finite box."""
    case = hock_schittkowski(5)
    result = pattern_search(
        case.problem,
        options=PatternSearchOptions(poll=poll, mesh_tolerance=1e-10, rng=42),
    )
    assert result.success
    assert result.objective_value == pytest.approx(case.value, abs=1e-8)
    np.testing.assert_allclose(result.point, case.design, atol=1e-4)


@pytest.mark.parametrize("poll", ["coordinate", "ltmads", "orthomads"])
def test_barrier_polls_both_centers_and_returns_the_feasible_observation(poll: str) -> None:
    """Reducing violation alone holds the frame and preserves a better infeasible objective."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [0],
        [0],
        [1],
        constraints=NonlinearConstraints(inequality=lambda x: 0.5 - x[:, [0]], tolerance=0),
        evaluation_budget=EvaluationBudget(100),
    )
    result = pattern_search(
        problem,
        options=PatternSearchOptions(
            poll=poll,
            constraint_handling="progressive-barrier",
            rng=5,
            max_iterations=5,
            initial_mesh_size=0.125,
            complete_poll=True,
            batch_poll=True,
        ),
    )
    rows = 1
    for record, threshold in zip(result.history, [0.375, 0.25, 0.125, 0.125, 0.125], strict=True):
        assert isinstance(record, PatternSearchIteration)
        assert record.h_max == threshold
        assert record.frame_size == (0.25 if record.iteration == 5 else 0.125)
        assert problem.bounds.contains(record.poll_points).all()
        rows += len(record.poll_points)
    last = result.history[-1]
    assert isinstance(last, PatternSearchIteration)
    assert last.infeasible_point is not None
    np.testing.assert_array_equal(last.infeasible_point, [0.375])
    assert len(last.poll_points) == 4
    assert result.counts.objective == result.counts.constraints == rows
    assert result.objective_value == 0.25
    np.testing.assert_array_equal(result.point, [0.5])
    np.testing.assert_array_equal(result.final_constraints.inequality, [[0]])


def test_tighter_barrier_can_recover_an_earlier_observation() -> None:
    """The lowest objective below a new threshold can come from an earlier poll."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] + 2 * x[:, 1] ** 2,
        [0, 0],
        [0, 0],
        [1, 1],
        constraints=NonlinearConstraints(
            inequality=lambda x: 1 - x[:, [0]] - x[:, [1]] / 2, tolerance=0
        ),
    )
    result = pattern_search(
        problem,
        options=PatternSearchOptions(
            constraint_handling="progressive-barrier",
            complete_poll=True,
            initial_mesh_size=0.25,
            max_iterations=2,
            history_limit=1,
        ),
    )
    # The first poll prefers (0, 1/4) at violation 7/8. At violation 3/4,
    # its other trial (1/4, 0) beats this poll's (0, 1/2).
    np.testing.assert_array_equal(result.point, [0.25, 0])
    np.testing.assert_array_equal(result.final_constraints.inequality, [[0.75]])
    last = result.history[0]
    assert isinstance(last, PatternSearchIteration)
    assert last.h_max == 0.75
    assert not np.any(last.accepted)


def test_overflowed_violation_cannot_certify_mesh_convergence() -> None:
    """Two finite constraint excesses can have an unavailable sum."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(
            inequality=lambda x: np.repeat(np.where(x[:, [0]] == 0, -1.0, 1e308), 2, axis=1)
        ),
    )
    result = pattern_search(
        problem, options=PatternSearchOptions(poll="orthomads", mesh_tolerance=0.1)
    )
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert not result.success


@pytest.mark.parametrize("stop", [False, True])
def test_incomplete_barrier_poll_cannot_certify_mesh_convergence(stop: bool) -> None:
    """The callback can stop an incomplete poll before the evaluation limit takes effect."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [0], [-1], [1])
    result = pattern_search(
        problem,
        options=PatternSearchOptions(
            poll="orthomads",
            constraint_handling="progressive-barrier",
            max_evaluations=2,
            mesh_tolerance=0.1,
            stop_callback=lambda record: stop,
        ),
    )
    assert result.status is (
        OptimizationStatus.STOPPED if stop else OptimizationStatus.MAX_EVALUATIONS
    )
    assert result.counts.objective == 2
    assert not result.success


def test_pattern_search_rejects_unknown_policies_and_incompatible_mesh_factors() -> None:
    """An unsupported poll or barrier cannot silently select another policy."""
    with pytest.raises(ValueError, match="poll"):
        PatternSearchOptions(poll="random")
    with pytest.raises(ValueError, match="constraint_handling"):
        PatternSearchOptions(constraint_handling="ignore")
    with pytest.raises(ValueError, match="mesh_contraction"):
        PatternSearchOptions(poll="ltmads", mesh_contraction=0.2)
