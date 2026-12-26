# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Small solver problems with known objective values.

The active set consists of constraints and bounds that hold with equality at the
reference design. An active constraint can have a zero multiplier. Some problems
have multiple solutions, so a solver can reach the same value with another active set.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import pi, sqrt

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.validation import validate_integer
from designoptpy.point.problem import (
    Bounds,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.program_models import QuadraticProgram


@dataclass(frozen=True, slots=True)
class ReferenceMinimum[T]:
    """One reference design and minimum for a solver problem.

    Attributes
    ----------
    problem : T
        Problem in the format of its solver.
    design : tuple of float
        One solution, in variable order. Numerical solutions are approximate.
    value : float
        Reference objective at the solution, in the units of the problem.
    active_set : tuple of str
        Tight bounds and inequalities, numbered from one, for constrained problems.
        "lower1" and "upper1" refer to variable one. "g1" refers to the first
        inequality, with linear inequalities first. All equalities are active by definition.
    """

    problem: T
    design: tuple[float, ...]
    value: float
    active_set: tuple[str, ...] = ()


def hock_schittkowski(number: int) -> ReferenceMinimum[OptimizationProblem]:
    """Return a constrained problem with a published solution and its active set.

    The problems come from Hock and Schittkowski,
    *Test Examples for Nonlinear Programming Codes* (1981), chapter IV,
    doi:10.1007/978-3-642-48320-2_4. The constraint signs follow DesignOptPy.
    The reference designs for problems 71, 72, 76, 100 and 106 solve the active equations
    and stationarity conditions to refine the tabulated values.
    Problem 30 uses the CUTEst HS30.SIF inequality ``x1² + x2² >= 1``.

    Parameters
    ----------
    number : int
        Not yet in DesignOptRs: the DesignOptRs counterpart is incomplete (problems
        71, 72, 76, 100 and 106). This contract can change in DesignOptPy alone.
        Problem 1, 3-10, 12, 14, 15, 18, 22, 24, 26, 28-30, 37, 71, 72, 76, 100 or 106.

    Returns
    -------
    ReferenceMinimum[OptimizationProblem]
        Problem with its original starting point and one reference minimum.

    Raises
    ------
    TypeError
        The number is not an integer.
    ValueError
        The problem is outside the selection.
    """
    number = validate_integer(number, "number")
    unbounded = (-np.inf, np.inf)

    def case(
        objective: Callable[[FloatArray], FloatArray],
        start: tuple[float, ...],
        solution: tuple[float, ...],
        value: float,
        active: tuple[str, ...] = (),
        *,
        box: tuple[tuple[float, float], ...] | None = None,
        linear: LinearConstraints | None = None,
        inequality: Callable[[FloatArray], FloatArray] | None = None,
        equality: Callable[[FloatArray], FloatArray] | None = None,
    ) -> ReferenceMinimum[OptimizationProblem]:
        lower, upper = np.array(box or (unbounded,) * len(start)).T
        constraints = None
        if inequality is not None or equality is not None:
            constraints = NonlinearConstraints(inequality=inequality, equality=equality)
        problem = OptimizationProblem(
            objective,
            np.array(start),
            Bounds(lower, upper),
            constraints,
            linear_constraints=linear,
            name=f"HS{number}",
        )
        return ReferenceMinimum(problem, solution, value, active)

    if number in (1, 15):
        from designoptpy.point.benchmarks import rosenbrock

        if number == 1:
            return case(rosenbrock, (-2, 1), (1, 1), 0, box=(unbounded, (-1.5, np.inf)))
        return case(
            rosenbrock,
            (-2, 1),
            (0.5, 2),
            306.5,
            ("upper1", "g1"),
            box=((-np.inf, 0.5), unbounded),
            inequality=lambda x: np.column_stack((1 - x[:, 0] * x[:, 1], -x[:, 0] - x[:, 1] ** 2)),
        )
    if number == 3:
        return case(
            lambda x: x[:, 1] + 1e-5 * (x[:, 1] - x[:, 0]) ** 2,
            (10, 1),
            (0, 0),
            0,
            ("lower2",),
            box=(unbounded, (0, np.inf)),
        )
    if number == 4:
        return case(
            lambda x: (x[:, 0] + 1) ** 3 / 3 + x[:, 1],
            (1.125, 0.125),
            (1, 0),
            8 / 3,
            ("lower1", "lower2"),
            box=((1, np.inf), (0, np.inf)),
        )
    if number == 5:
        return case(
            lambda x: (
                np.sin(x[:, 0] + x[:, 1])
                + (x[:, 0] - x[:, 1]) ** 2
                - 1.5 * x[:, 0]
                + 2.5 * x[:, 1]
                + 1
            ),
            (0, 0),
            (0.5 - pi / 3, -0.5 - pi / 3),
            -sqrt(3) / 2 - pi / 3,
            box=((-1.5, 4), (-3, 3)),
        )
    if number == 6:
        return case(
            lambda x: (1 - x[:, 0]) ** 2,
            (-1.2, 1),
            (1, 1),
            0,
            equality=lambda x: 10 * (x[:, 1] - x[:, 0] ** 2),
        )
    if number == 7:
        return case(
            lambda x: np.log1p(x[:, 0] ** 2) - x[:, 1],
            (2, 2),
            (0, sqrt(3)),
            -sqrt(3),
            equality=lambda x: (1 + x[:, 0] ** 2) ** 2 + x[:, 1] ** 2 - 4,
        )
    if number == 8:
        return case(
            lambda x: -np.ones(len(x)),
            (2, 1),
            ((sqrt(43) + sqrt(7)) / 2, (sqrt(43) - sqrt(7)) / 2),
            -1,
            equality=lambda x: np.column_stack((np.sum(x**2, axis=1) - 25, x[:, 0] * x[:, 1] - 9)),
        )
    if number == 9:
        return case(
            lambda x: np.sin(pi * x[:, 0] / 12) * np.cos(pi * x[:, 1] / 16),
            (0, 0),
            (-3, -4),
            -0.5,
            linear=LinearConstraints(
                2, equality_matrix=np.array([[4, -3]]), equality_rhs=np.zeros(1)
            ),
        )
    if number == 10:
        return case(
            lambda x: x[:, 0] - x[:, 1],
            (-10, 10),
            (0, 1),
            -1,
            ("g1",),
            inequality=lambda x: 3 * x[:, 0] ** 2 - 2 * x[:, 0] * x[:, 1] + x[:, 1] ** 2 - 1,
        )
    if number == 12:
        return case(
            lambda x: x[:, 0] ** 2 / 2 + x[:, 1] ** 2 - x[:, 0] * x[:, 1] - 7 * (x[:, 0] + x[:, 1]),
            (0, 0),
            (2, 3),
            -30,
            ("g1",),
            inequality=lambda x: 4 * x[:, 0] ** 2 + x[:, 1] ** 2 - 25,
        )
    if number == 14:
        return case(
            lambda x: (x[:, 0] - 2) ** 2 + (x[:, 1] - 1) ** 2,
            (2, 2),
            ((sqrt(7) - 1) / 2, (sqrt(7) + 1) / 4),
            9 - 23 * sqrt(7) / 8,
            ("g1",),
            inequality=lambda x: x[:, 0] ** 2 / 4 + x[:, 1] ** 2 - 1,
            linear=LinearConstraints(
                2, equality_matrix=np.array([[1, -2]]), equality_rhs=np.array([-1])
            ),
        )
    if number == 18:
        return case(
            lambda x: x[:, 0] ** 2 / 100 + x[:, 1] ** 2,
            (2, 2),
            (sqrt(250), sqrt(2.5)),
            5,
            ("g1",),
            box=((2, 50), (0, 50)),
            inequality=lambda x: np.column_stack(
                (25 - x[:, 0] * x[:, 1], 25 - np.sum(x**2, axis=1))
            ),
        )
    if number == 22:
        return case(
            lambda x: (x[:, 0] - 2) ** 2 + (x[:, 1] - 1) ** 2,
            (2, 2),
            (1, 1),
            1,
            ("g1", "g2"),
            linear=LinearConstraints(2, np.ones((1, 2)), np.array([2])),
            inequality=lambda x: x[:, 0] ** 2 - x[:, 1],
        )
    if number == 24:
        return case(
            lambda x: ((x[:, 0] - 3) ** 2 - 9) * x[:, 1] ** 3 / (27 * sqrt(3)),
            (1, 0.5),
            (3, sqrt(3)),
            -1,
            ("g1", "g3"),
            box=((0, np.inf),) * 2,
            linear=LinearConstraints(
                2, np.array([[-1 / sqrt(3), 1], [-1, -sqrt(3)], [1, sqrt(3)]]), np.array([0, 0, 6])
            ),
        )
    if number == 26:
        return case(
            lambda x: (x[:, 0] - x[:, 1]) ** 2 + (x[:, 1] - x[:, 2]) ** 4,
            (-2.6, 2, 2),
            (1, 1, 1),
            0,
            equality=lambda x: (1 + x[:, 1] ** 2) * x[:, 0] + x[:, 2] ** 4 - 3,
        )
    if number == 28:
        return case(
            lambda x: (x[:, 0] + x[:, 1]) ** 2 + (x[:, 1] + x[:, 2]) ** 2,
            (-4, 1, 1),
            (0.5, -0.5, 0.5),
            0,
            linear=LinearConstraints(
                3, equality_matrix=np.array([[1, 2, 3]]), equality_rhs=np.ones(1)
            ),
        )
    if number == 29:
        return case(
            lambda x: -np.prod(x, axis=1),
            (1, 1, 1),
            (4, sqrt(8), 2),
            -16 * sqrt(2),
            ("g1",),
            inequality=lambda x: x[:, 0] ** 2 + 2 * x[:, 1] ** 2 + 4 * x[:, 2] ** 2 - 48,
        )
    if number == 30:
        return case(
            lambda x: np.sum(x**2, axis=1),
            (1, 1, 1),
            (1, 0, 0),
            1,
            ("lower1", "g1"),
            box=((1, 10), (-10, 10), (-10, 10)),
            inequality=lambda x: 1 - x[:, 0] ** 2 - x[:, 1] ** 2,
        )
    if number == 37:
        return case(
            lambda x: -np.prod(x, axis=1),
            (10, 10, 10),
            (24, 12, 12),
            -3456,
            ("g1",),
            box=((0, 42),) * 3,
            linear=LinearConstraints(3, np.array([[1, 2, 2], [-1, -2, -2]]), np.array([72, 0])),
        )
    if number == 71:
        return case(
            lambda x: x[:, 0] * x[:, 3] * np.sum(x[:, :3], axis=1) + x[:, 2],
            (1, 5, 5, 1),
            (1, 4.742999637264417, 3.821149984184874, 1.3794082931726723),
            17.014017289156303,
            ("lower1", "g1"),
            box=((1, 5),) * 4,
            inequality=lambda x: 25 - np.prod(x, axis=1),
            equality=lambda x: np.sum(x**2, axis=1) - 40,
        )
    if number == 72:
        coefficients = np.array([[4, 2.25, 1, 0.25], [0.16, 0.36, 0.64, 0.64]])
        return case(
            lambda x: 1 + np.sum(x, axis=1),
            (1, 1, 1, 1),
            (193.40742727194635, 179.54707603227456, 185.01806335815152, 168.70679112724054),
            727.6793577896129,
            ("g1", "g2"),
            box=tuple((0.001, limit) for limit in (4e5, 3e5, 2e5, 1e5)),
            inequality=lambda x: (1 / x) @ coefficients.T - np.array([0.0401, 0.010085]),
        )
    if number == 76:

        def cost76(x: FloatArray) -> FloatArray:
            a, b, c, d = x.T
            return np.asarray(
                a**2 + 0.5 * b**2 + c**2 + 0.5 * d**2 - a * c + c * d - a - 3 * b + c - d
            )

        return case(
            cost76,
            (0.5,) * 4,
            (3 / 11, 23 / 11, 0, 6 / 11),
            -103 / 22,
            ("lower3", "g1"),
            box=((0, np.inf),) * 4,
            linear=LinearConstraints(
                4, np.array([[1, 2, 1, 1], [3, 1, 2, -1], [0, -1, -4, 0]]), np.array([5, 4, -1.5])
            ),
        )
    if number == 100:

        def cost100(x: FloatArray) -> FloatArray:
            a, b, c, d, e, f, g = x.T
            return np.asarray(
                (a - 10) ** 2
                + 5 * (b - 12) ** 2
                + c**4
                + 3 * (d - 11) ** 2
                + 10 * e**6
                + 7 * f**2
                + g**4
                - 4 * f * g
                - 10 * f
                - 8 * g
            )

        def rows100(x: FloatArray) -> FloatArray:
            a, b, c, d, e, f, g = x.T
            return np.column_stack(
                (
                    2 * a**2 + 3 * b**4 + c + 4 * d**2 + 5 * e - 127,
                    7 * a + 3 * b + 10 * c**2 + d - e - 282,
                    23 * a + b**2 + 6 * f**2 - 8 * g - 196,
                    4 * a**2 + b**2 - 3 * a * b + 2 * c**2 + 5 * f - 11 * g,
                )
            )

        return case(
            cost100,
            (1, 2, 0, 4, 0, 1, 1),
            (
                2.33049937287957,
                1.9513723728968888,
                -0.47754139238887167,
                4.365726233655811,
                -0.6244869705268175,
                1.0381310186079584,
                1.5942267116118685,
            ),
            680.630057374402,
            ("g1", "g4"),
            inequality=rows100,
        )
    if number == 106:

        def heat_balance(x: FloatArray) -> FloatArray:
            a, b, c, d, e, f, g, h = x.T
            return np.column_stack(
                (
                    833.3325 * d - 83333.33 - a * (f - 100),
                    1250 * (e - d) - b * (g - d),
                    1250000 - 2500 * e - c * (h - e),
                )
            )

        return case(
            lambda x: np.sum(x[:, :3], axis=1),
            (5000, 5000, 5000, 200, 350, 150, 225, 425),
            (
                579.3066937011137,
                1359.9706607000041,
                5109.970660700004,
                182.01770080912587,
                295.6011735719998,
                217.98229919087413,
                286.41652723712605,
                395.6011735719998,
            ),
            7049.248015101122,
            ("g1", "g2", "g3", "g4", "g5", "g6"),
            box=((100, 10000), (1000, 10000), (1000, 10000)) + ((10, 1000),) * 5,
            linear=LinearConstraints(
                8,
                np.array(
                    [
                        [0, 0, 0, 0.0025, 0, 0.0025, 0, 0],
                        [0, 0, 0, -0.0025, 0.0025, 0, 0.0025, 0],
                        [0, 0, 0, 0, -0.01, 0, 0, 0.01],
                    ]
                ),
                np.ones(3),
            ),
            inequality=heat_balance,
        )
    raise ValueError(f"number {number} is outside the Hock-Schittkowski selection")


def maros_meszaros(name: str) -> ReferenceMinimum[QuadraticProgram]:
    """Return a small convex quadratic program from the Maros-Mészáros collection.

    The coefficients come from the corresponding HS21, HS35 and HS51 files in
    https://github.com/ralna/maros-meszaros. Each quadratic matrix is half the
    Hessian in the file. The reference values include the constant offsets and
    follow Hock and Schittkowski (1981), problems 21, 35 and 51.

    Parameters
    ----------
    name : str
        "HS21", "HS35" or "HS51".

    Returns
    -------
    ReferenceMinimum[QuadraticProgram]
        Coefficients, constraints and one reference minimum.

    Raises
    ------
    ValueError
        The name is outside the selection.
    """
    if name == "HS21":
        program = QuadraticProgram(
            np.diag([0.01, 1.0]),
            np.zeros(2),
            -100,
            Bounds(np.array([2, -50]), np.array([50, 50])),
            np.array([[-10, 1]]),
            np.array([-10]),
        )
        return ReferenceMinimum(program, (2, 0), -99.96, ("lower1",))
    if name == "HS35":
        program = QuadraticProgram(
            np.array([[2, 1, 1], [1, 2, 0], [1, 0, 1]]),
            np.array([-8, -6, -4]),
            9,
            Bounds(np.zeros(3), np.full(3, np.inf)),
            np.array([[1, 1, 2]]),
            np.array([3]),
        )
        return ReferenceMinimum(program, (4 / 3, 7 / 9, 4 / 9), 1 / 9, ("g1",))
    if name == "HS51":
        program = QuadraticProgram(
            np.array(
                [
                    [1, -1, 0, 0, 0],
                    [-1, 2, 1, 0, 0],
                    [0, 1, 1, 0, 0],
                    [0, 0, 0, 1, 0],
                    [0, 0, 0, 0, 1],
                ]
            ),
            np.array([0, -4, -4, -2, -2]),
            6,
            Bounds(np.full(5, -np.inf), np.full(5, np.inf)),
            equality_matrix=np.array([[1, 3, 0, 0, 0], [0, 0, 1, 1, -2], [0, 1, 0, 0, -1]]),
            equality_rhs=np.array([4, 0, 0]),
        )
        return ReferenceMinimum(program, (1, 1, 1, 1, 1), 0)
    raise ValueError("name must be HS21, HS35 or HS51")


def mixed_integer_linear() -> ReferenceMinimum[OptimizationProblem]:
    """Return a two-variable mixed-integer linear program.

    For integer x in {0, 1, 2}, the largest feasible y is 4, 3 or 1.5.
    The objective -1.25 x - y therefore takes its minimum at (1, 3).

    Returns
    -------
    ReferenceMinimum[OptimizationProblem]
        A linear cost with one capacity constraint and one integer variable.
    """
    problem = OptimizationProblem(
        lambda p: -1.25 * p[:, 0] - p[:, 1],
        np.zeros(2),
        Bounds(np.zeros(2), np.array([2, 4])),
        linear_constraints=LinearConstraints(2, np.array([[3, 2]]), np.array([9])),
        integer_variables=np.array([0]),
        name="Integer capacity",
    )
    return ReferenceMinimum(problem, (1, 3), -4.25, ("g1",))


def mixed_integer_nonlinear() -> ReferenceMinimum[OptimizationProblem]:
    """Return a two-variable mixed-integer nonlinear program.

    For integer x in {0, 1, 2}, the largest feasible y on the quarter disk is
    2, sqrt(3) or 0. The cost -x - y is smallest at (1, sqrt(3)).

    Returns
    -------
    ReferenceMinimum[OptimizationProblem]
        A linear cost with a quadratic constraint and one integer variable.
    """
    problem = OptimizationProblem(
        lambda p: -np.sum(p, axis=1),
        np.zeros(2),
        Bounds(np.zeros(2), np.full(2, 2)),
        constraints=NonlinearConstraints(inequality=lambda p: np.sum(p**2, axis=1) - 4),
        integer_variables=np.array([0]),
        name="Integer quarter disk",
    )
    return ReferenceMinimum(problem, (1, sqrt(3)), -1 - sqrt(3), ("g1",))


def minimum_enclosing_ball() -> ReferenceMinimum[OptimizationProblem]:
    """Return a second-order cone problem in center and radius coordinates.

    The center (x, y) and radius r must satisfy ||(x, y) - p|| <= r for each
    point p. The points (0, 0) and (4, 0) force r >= 2. Their midpoint with
    radius 2 also encloses (2, 1).

    Returns
    -------
    ReferenceMinimum[OptimizationProblem]
        Minimum radius with the three cone inequalities in the stated order.
    """
    points = np.array([[0, 0], [4, 0], [2, 1]])
    problem = OptimizationProblem(
        lambda p: p[:, 2],
        np.array([1, 1, 4]),
        Bounds(np.array([-np.inf, -np.inf, 0]), np.full(3, np.inf)),
        constraints=NonlinearConstraints(
            inequality=lambda p: np.linalg.norm(p[:, None, :2] - points, axis=2) - p[:, 2, None],
        ),
        name="Minimum enclosing ball",
    )
    return ReferenceMinimum(problem, (2, 0, 2), 2, ("g1", "g2"))


def lovasz_theta_cycle() -> ReferenceMinimum[OptimizationProblem]:
    """Return the negative Lovász theta number of the five-cycle as a minimum.

    For a positive semidefinite matrix X with trace one and zeros on edges,
    maximize the sum of its entries. Lovász (1979), *On the Shannon capacity
    of a graph*, gives theta = sqrt(5). A symmetric solution assigns 1/5 on the
    diagonal and (sqrt(5)-1)/10 to each nonedge.

    Returns
    -------
    ReferenceMinimum[OptimizationProblem]
        Negative entry sum with a matrix inequality expressed through its smallest
        eigenvalue. The design holds the upper triangle in row order, including
        the diagonal. The six linear equations fix the trace and the five edges.
    """
    i, j = np.triu_indices(5)
    diagonal = i == j
    edges = ((j - i) == 1) | ((j - i) == 4)
    start = diagonal.astype(float) / 5
    solution = np.where(diagonal | edges, start, (sqrt(5) - 1) / 10)

    def negative_minimum_eigenvalue(p: FloatArray) -> FloatArray:
        matrices = np.empty((len(p), 5, 5))
        matrices[:, i, j] = p
        matrices[:, j, i] = p
        return -np.linalg.eigvalsh(matrices)[:, 0]

    problem = OptimizationProblem(
        lambda p: -(p @ np.where(diagonal, 1.0, 2.0)),
        start,
        Bounds(np.full(15, -np.inf), np.full(15, np.inf)),
        constraints=NonlinearConstraints(inequality=negative_minimum_eigenvalue),
        linear_constraints=LinearConstraints(
            15,
            equality_matrix=np.vstack((diagonal, np.eye(15)[edges])),
            equality_rhs=np.array([1, 0, 0, 0, 0, 0]),
        ),
        name="Negative Lovász theta of the five-cycle",
    )
    return ReferenceMinimum(problem, tuple(solution.tolist()), -sqrt(5), ("g1",))
