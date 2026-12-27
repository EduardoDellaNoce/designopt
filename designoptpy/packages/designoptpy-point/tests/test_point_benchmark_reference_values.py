# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check benchmark anchor values, registry requirement bands, and physical input domains."""

from __future__ import annotations

import numpy as np
import pytest

from designoptpy.point import benchmarks as reference
from designoptpy.point.benchmarks import (
    electrostatic_parallel_plate_micro_actuator_model,
    get_benchmark,
    hartman4,
    hartman6,
    shekel,
)
from designoptpy.point.problem import OptimizationProblem
from designoptpy.point.program_models import typed_program_to_problem


def test_five_well_shekel_anchors_lie_below_inside_and_above_the_registry_band() -> None:
    """Shekel values at the deepest well, a shallower well, and the origin bracket the band."""
    designs = np.array([[4, 4, 4, 4], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=float)
    values = shekel(designs)
    np.testing.assert_allclose(
        values, [-10.153195850979, -5.055195641291981, -0.27311533579304], rtol=1e-13, atol=2e-13
    )
    benchmark = get_benchmark("Shekel")
    inside = (values >= benchmark.desired_output_lower_limit) & (
        values <= benchmark.desired_output_upper_limit
    )
    np.testing.assert_array_equal(inside, [False, True, False])


def test_hartman_variants_retain_their_declared_normalization() -> None:
    """Hartman variants keep their declared output normalization at the zero design."""
    # The zero design gives separated values, so a changed center or output transform alters them.
    np.testing.assert_allclose(hartman6(np.zeros((1, 6))), [-0.00508911288366444], atol=2e-15)
    np.testing.assert_allclose(
        hartman4(np.zeros((1, 4))), [0.31329145594344693], rtol=1e-13, atol=2e-14
    )


@pytest.mark.parametrize("points", [[0, 1000, 1], [3, -1000, 1], [3, 1000, 0], [3, 1000, 1, -1]])
def test_micro_actuator_rejects_nonpositive_physical_inputs(points: list[float]) -> None:
    """The micro-actuator model rejects a nonpositive gap, area, stiffness, or permittivity."""
    with pytest.raises(ValueError, match="positive physical"):
        electrostatic_parallel_plate_micro_actuator_model(np.asarray(points, dtype=float))


@pytest.mark.parametrize("number", range(1, 36))
def test_reference_residuals_match_the_published_sum_of_squares(number: int) -> None:
    """Residuals reproduce the source minima and the solver applies the half factor once."""
    case = reference.more_garbow_hillstrom(number)
    rows = np.vstack((case.problem.initial_design, case.design))
    residual = case.problem.residual(rows)
    squared = np.sum(residual**2, axis=1)
    np.testing.assert_allclose(case.problem.objective(rows), squared / 2)
    assert squared[1] == pytest.approx(2 * case.value, rel=1e-5, abs=1e-24)
    assert squared[0] > squared[1]
    assert case.problem.residual(rows[:0]).shape == (0, residual.shape[1])


def _check_solution(
    problem: OptimizationProblem, design: tuple[float, ...], value: float, active: tuple[str, ...]
) -> None:
    x = np.array([design])
    objective = problem.objective(x)
    assert isinstance(objective, np.ndarray)
    np.testing.assert_allclose(objective, [value], atol=1e-13)
    assert problem.bounds.contains(x).all()
    constraints = problem.evaluate_constraints(x)
    assert constraints.feasible(1e-12).all()
    actual: set[str] = set()
    for prefix, gaps in (
        ("lower", x[0] - problem.bounds.lower),
        ("upper", problem.bounds.upper - x[0]),
        ("g", -constraints.inequality[0]),
    ):
        actual.update(f"{prefix}{i + 1}" for i in np.flatnonzero(gaps < 1e-12))
    assert actual == set(active)


@pytest.mark.parametrize(
    "number", [1, *range(3, 11), 12, 14, 15, 18, 22, 24, 26, 28, 29, 30, 37, 71, 72, 76, 100, 106]
)
def test_constrained_reference_values_and_active_sets(number: int) -> None:
    """The published solutions satisfy the signed constraints and attain the reported value."""
    case = reference.hock_schittkowski(number)
    _check_solution(case.problem, case.design, case.value, case.active_set)


def test_hs30_start_is_feasible_outside_the_unit_circle() -> None:
    """Reversing the HS30 inequality leaves the optimum unchanged but rejects the start."""
    problem = reference.hock_schittkowski(30).problem
    assert problem.evaluate_constraints(problem.initial_design).feasible().all()


@pytest.mark.parametrize("name", ["HS21", "HS35", "HS51"])
def test_quadratic_references_retain_offsets_and_curvature(name: str) -> None:
    """The quadratic models retain the source offsets and half-Hessian convention."""
    case = reference.maros_meszaros(name)
    _check_solution(
        typed_program_to_problem(case.problem), case.design, case.value, case.active_set
    )


def test_integer_references_attain_the_best_enumerated_value() -> None:
    """Enumeration of the continuous upper endpoints verifies each mixed-integer optimum."""
    integers = np.arange(3)
    for case, upper in (
        (reference.mixed_integer_linear(), np.minimum(4, 4.5 - 1.5 * integers)),
        (reference.mixed_integer_nonlinear(), np.sqrt(4 - integers**2)),
    ):
        _check_solution(case.problem, case.design, case.value, case.active_set)
        np.testing.assert_array_equal(case.problem.integer_variables, [0])
        candidates = np.column_stack((integers, upper))
        assert case.problem.evaluate_constraints(candidates).feasible().all()
        costs = case.problem.objective(candidates)
        assert isinstance(costs, np.ndarray)
        assert np.min(costs) == pytest.approx(case.value)


def test_cone_solutions_attain_geometric_bounds() -> None:
    """The enclosing radius and negative theta attain their independent geometric bounds."""
    for case, value in (
        (reference.minimum_enclosing_ball(), 2.0),
        (reference.lovasz_theta_cycle(), -np.sqrt(5)),
    ):
        assert case.value == pytest.approx(value)
        _check_solution(case.problem, case.design, case.value, case.active_set)


def test_zdt_front_rejects_dominated_positions_and_keeps_bit_counts() -> None:
    """Front points respect the disconnected segments and the binary fitness definition."""
    rows = np.array([[0.05, 0, 0], [0.2, 0, 0], [0.43, 0, 0], [0.63, 0, 0], [0.84, 0, 0]])
    for number in (1, 2, 3, 4, 6):
        actual = reference.zdt(rows, number=number)
        np.testing.assert_allclose(
            actual, reference.pareto_reference_front(f"ZDT{number}", rows[:, :1])
        )
    with pytest.raises(ValueError, match="gap"):
        reference.pareto_reference_front("ZDT3", np.array([[0.1]]))
    bits = np.ones((2, 80))
    bits[0, :30] = 0
    np.testing.assert_allclose(reference.zdt(bits, number=5), np.array([[1, 10], [31, 10 / 31]]))
    bits[1, -1] = 0
    assert reference.zdt(bits, number=5)[1, 1] == pytest.approx(15 / 31)


def test_dtlz_front_geometry_and_distance_variables() -> None:
    """The cost vanishes on the simplex or sphere and excludes gaps on DTLZ7."""
    p = np.array([[0.1, 0.2], [0.7, 0.75]])
    for number in range(1, 8):
        tail = np.full((2, 4), 0.5 if number <= 5 else 0)
        values = reference.dtlz(np.column_stack((p, tail)), number=number)
        np.testing.assert_allclose(values, reference.pareto_reference_front(f"DTLZ{number}", p))
        if number == 1:
            np.testing.assert_allclose(values.sum(axis=1), 0.5)
        elif number < 7:
            np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1)
    with pytest.raises(ValueError, match="gap"):
        reference.pareto_reference_front("DTLZ7", np.array([[0.1, 0.5]]))


def test_wfg_shifts_share_a_scaled_front_but_differ_at_the_box() -> None:
    """Both shifts vanish at the well and give distinct distance costs at the upper bound."""
    upper = 2 * np.arange(1, 7, dtype=float)
    rows = 0.35 * np.tile(upper, (2, 1))
    rows[1, 4:] = upper[4:]
    for number, cost in ((4, 1.0), (5, 0.05)):
        values = reference.wfg(rows, number=number, position_variables=4)
        np.testing.assert_allclose(values[0], [0, 0, 6], atol=1e-12)
        np.testing.assert_allclose(values[1] - values[0], cost)
        np.testing.assert_allclose(
            values[:1],
            reference.pareto_reference_front(f"WFG{number}", np.zeros((1, 2))),
            atol=1e-12,
        )
