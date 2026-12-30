# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How should two identical users split a limited supply?

Both users request one unit. Minimize the sum of squared shortfalls
subject to nonnegative allocations and a cap on their sum. The solver
uses xᵀQx + bᵀx + c. Expanding the shortfalls gives Q = I and b = (-2, -2).

Try raising capacity to 2.5. Does an extra unit still have value?
"""

import numpy as np

from designoptrs import QuadraticProgram, solve_quadratic_program
from designoptrs.contracts import ProgramResult


def run() -> ProgramResult:
    """Solve the allocation problem and return the primal and dual evidence."""
    capacity = 1.0
    program = QuadraticProgram(
        np.eye(2),
        [-2, -2],
        [0, 0],
        [3, 3],
        constant=2,
        constraints={"inequality_matrix": [[1, 1]], "inequality_rhs": [capacity]},
    )
    result = solve_quadratic_program(program, [0, 0])
    if not result["success"] or not result["feasible"] or result["objective_value"] is None:
        raise RuntimeError(result["message"])
    allocation = result["point"]
    print(result["status"], "feasible", result["feasible"], "allocation", allocation)
    print(
        "Squared shortfall",
        result["objective_value"],
        "capacity multiplier",
        result["inequality_multipliers"],
    )
    np.testing.assert_allclose(allocation, min(capacity / 2, 1), atol=1e-8)
    np.testing.assert_allclose(result["objective_value"], np.sum((1 - allocation) ** 2), atol=1e-10)
    return result


if __name__ == "__main__":
    run()
