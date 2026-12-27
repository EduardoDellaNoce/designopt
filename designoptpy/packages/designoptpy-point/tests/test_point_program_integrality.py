# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check integer restrictions through model conversion and continuous solver entry points."""

from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest

from designoptpy.core.arrays import IntArray
from designoptpy.point.coefficients import ProgramCoefficients
from designoptpy.point.methods.active_set import solve_quadratic_program
from designoptpy.point.methods.linear_program import solve_linear_highs, solve_linear_interior_point
from designoptpy.point.methods.simplex import simplex
from designoptpy.point.problem import Bounds
from designoptpy.point.program_models import (
    LinearProgram,
    QuadraticProgram,
    typed_program_to_problem,
)
from designoptpy.point.results import LinearProgrammingResult


def test_program_conversion_keeps_integer_indices_and_fractional_bounds() -> None:
    """The selected variable stays integral after caller mutation and conversion to callbacks."""
    coefficients = ProgramCoefficients(
        None, np.array([1.0, -1.0]), 0.0, np.empty((0, 2)), np.empty(0), np.eye(2), np.ones(2)
    )
    indices = np.array([1], dtype=np.int64)
    bounds = Bounds(np.array([0.0, 0.2]), np.array([1.0, 1.8]))
    program = LinearProgram.from_coefficients(coefficients, bounds, integer_variables=indices)
    indices[0] = 0
    assert program.has_integer_variables
    assert program.integer_variables is not None
    assert not program.integer_variables.flags.writeable
    problem = typed_program_to_problem(program)
    np.testing.assert_array_equal(problem.domain_contains([[0.5, 1], [0, 0.5]]), [True, False])
    np.testing.assert_array_equal(problem.project([[0.5, 0.2]]), [[0.5, 1]])


@pytest.mark.parametrize(
    ("indices", "error"),
    [
        (np.array([0.0]), TypeError),
        (np.array([[0]]), TypeError),
        (np.array([0, 0]), ValueError),
        (np.array([-1]), ValueError),
        (np.array([2]), ValueError),
        (np.array([1]), ValueError),
    ],
)
def test_integer_indices_require_distinct_columns_with_an_integer_in_bounds(
    indices: np.ndarray, error: type[Exception]
) -> None:
    """Invalid indices and integer restrictions on the interval [0.2, 0.8] fail at construction."""
    bounds = Bounds(np.array([0.0, 0.2]), np.array([1.0, 0.8]))
    with pytest.raises(error, match="integer"):
        LinearProgram(np.ones(2), 0.0, bounds, integer_variables=indices)


@pytest.mark.parametrize("solve", [solve_linear_highs, solve_linear_interior_point])
def test_linear_program_requires_an_explicit_relaxation(
    solve: Callable[[LinearProgram], LinearProgrammingResult],
) -> None:
    """The fractional minimum of -x on [0, 1.5] is available only after removing integrality."""
    bounds = Bounds(np.zeros(1), np.array([1.5]))
    program = LinearProgram(np.array([-1.0]), 0.0, bounds, integer_variables=np.array([0]))
    with pytest.raises(ValueError, match="integer_variables"):
        solve(program)
    relaxation = replace(program, integer_variables=None)
    result = solve(relaxation)
    assert result.success
    assert result.objective_value == pytest.approx(-1.5)
    assert not result.problem.has_integer_variables


def test_simplex_rejects_an_integer_coordinate() -> None:
    """The simplex cannot accept 1.5 as the optimum of an integer variable."""
    with pytest.raises(ValueError, match="integer_variables"):
        simplex([-1.0], 0.0, None, None, None, None, [0], [1.5], integer_variables=[0])


@pytest.mark.parametrize("method", ["active-set", "interior-point", "admm"])
def test_quadratic_solvers_reject_integer_extensions(
    method: Literal["active-set", "interior-point", "admm"],
) -> None:
    """Every quadratic method rejects a model extension that declares an integer variable."""

    class IntegerModel(QuadraticProgram):
        """Restrict the first variable to integers."""

        @property
        def integer_variables(self) -> IntArray:
            """Declare the integer variable on the extended model."""
            return np.array([0], dtype=np.int64)

    program = IntegerModel(np.eye(1), np.array([-1.0]), 0.0, Bounds(np.zeros(1), np.ones(1)))
    with pytest.raises(ValueError, match="integer_variables"):
        solve_quadratic_program(program, [0], method=method)
