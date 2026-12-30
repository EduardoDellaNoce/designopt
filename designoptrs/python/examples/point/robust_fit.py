# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How much can one unusual reading move a fitted line?

The data follow y = x + 3 except at x = 4. Huber loss grows linearly
beyond its scale, limiting the influence of a distant reading. The residuals
still include that observation.

Try run(shift=6). Compare the slope and final residual for each fit.
"""

import numpy as np

from designoptrs import optimize_least_squares
from designoptrs.contracts import FloatArray, LeastSquaresIteration, LeastSquaresResult


def run(
    *, shift: float = 12.0
) -> tuple[LeastSquaresResult[LeastSquaresIteration], LeastSquaresResult[LeastSquaresIteration]]:
    """Return ordinary and Huber fits. An outlier shift outside [6, 12] raises ValueError."""
    if not 6 <= shift <= 12:
        raise ValueError("Use a shift in [6, 12] for this outlier experiment.")
    x = np.arange(-4.0, 5.0)
    y = x + 3
    y[-1] += shift

    def residuals(point: FloatArray) -> FloatArray:
        slope, intercept = point
        return np.asarray(slope * x + intercept - y, dtype=np.float64)

    def jacobian(point: FloatArray) -> FloatArray:
        # The derivatives of a straight line are independent of its parameters.
        return np.column_stack((x, np.ones_like(x)))

    ordinary = optimize_least_squares("gauss-newton", residuals, [0, 0], jacobian=jacobian)
    robust = optimize_least_squares(
        "gauss-newton",
        residuals,
        [0, 0],
        jacobian=jacobian,
        options={"common": {"loss": "huber", "loss_scale": 1.0}},
    )
    for name, result in (("Ordinary", ordinary), ("Huber", robust)):
        if not result["success"] or not result["feasible"] or result["final_residuals"] is None:
            raise RuntimeError(result["message"])
        errors = residuals(result["point"])
        np.testing.assert_allclose(result["final_residuals"], errors, atol=1e-12)
        print(
            name,
            result["status"],
            "slope and intercept",
            result["point"],
            "last residual",
            errors[-1],
        )
    # The mean of x is zero, so the intercept cancels in the slope equation.
    np.testing.assert_allclose(ordinary["point"][0], (x @ y) / (x @ x))
    if abs(robust["point"][0] - 1) >= abs(ordinary["point"][0] - 1):
        raise ArithmeticError("The robust fit did not reduce the slope error.")
    return ordinary, robust


if __name__ == "__main__":
    run()
