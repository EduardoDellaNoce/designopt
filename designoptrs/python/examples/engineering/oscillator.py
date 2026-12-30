# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How closely does a numerical oscillator follow a cosine?

The dimensionless displacement x satisfies x'' = -x. Use the state
(x, velocity) to turn this equation into two first-order equations.
The exact state is (cos t, -sin t) for the initial condition (1, 0).

Try doubling the number of steps. Compare the largest error and work.
"""

import numpy as np

from designoptrs import integrate_ode_runge_kutta
from designoptrs.contracts import FloatArray, IntegrationResult


def run() -> IntegrationResult:
    """Integrate one cycle with fourth-order Runge–Kutta and return the state history."""

    def derivative(state: FloatArray, inputs: FloatArray, time: float) -> FloatArray:
        # The autonomous oscillator has no external forcing or explicit time dependence.
        return np.array([state[1], -state[0]])

    steps = 100
    times = np.linspace(0, 2 * np.pi, steps + 1)
    result = integrate_ode_runge_kutta(derivative, times, [1, 0], options={"method": "4thOrder"})
    reference = np.column_stack((np.cos(times), -np.sin(times)))
    error = np.max(abs(result["states"] - reference))
    print("Largest absolute state error", error, "derivative evaluations", result["evaluations"])
    np.testing.assert_allclose(result["states"], reference, atol=1e-6)
    return result


if __name__ == "__main__":
    run()
