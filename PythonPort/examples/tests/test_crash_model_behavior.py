"""Check crash energy balance, acceleration, and deformation order for both design layouts.

Hand-calculated responses verify ordinary engineering inputs.
Overflowing inputs verify the range error.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from application_examples.engineering_applications import car_crash_2d, car_crash_5d
from numpy.testing import assert_allclose


@pytest.mark.parametrize("five_variables", [False, True])
def test_crash_energy_balance_sign_and_force_order_match_hand_calculation(
    five_variables: bool,
) -> None:
    """Kinetic energy is 0.5 * 2000 kg * (15.6 m/s)**2 = 243360 J for every row.

    With 0.3 m strokes, absorption work is 0.3 * (F1 + F2): 240000, 330000, and 300000 J.
    The balances are 3360 J (deficit), -86640 J (margin), and -56640 J (margin).
    Acceleration is F2 / 2000 kg, and the order signal F1 - F2 is positive only in row three.
    """
    forces = np.array([[300e3, 500e3], [500e3, 600e3], [600e3, 400e3]])
    if five_variables:
        designs = np.column_stack((forces, np.tile([2000.0, 0.3, 0.3], (3, 1))))
        response = car_crash_5d(designs, 15.6)
    else:
        response = car_crash_2d(forces, [2000.0, 0.3, 0.3, 15.6])
    # Each balance carries a rounding error near 1e-16 times 243360 J.
    assert_allclose(
        response,
        [[3360.0, 250.0, -200e3], [-86640.0, 300.0, -100e3], [-56640.0, 200.0, 200e3]],
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("five_variables", [False, True])
def test_empty_crash_batch_returns_three_response_columns(five_variables: bool) -> None:
    if five_variables:
        response = car_crash_5d(np.empty((0, 5)), 15.6)
    else:
        response = car_crash_2d(np.empty((0, 2)), [2000.0, 0.3, 0.3, 15.6])
    assert response.shape == (0, 3)


@pytest.mark.parametrize(
    "design,speed,quantity",
    [
        # 0.5 * 2000 kg * (1e160 m/s)**2 = 1e323 J exceeds the largest double, about 1.8e308.
        ([1e5, 1e5, 2000.0, 0.3, 0.3], 1e160, "energy balance"),
        # 1e10 N / 1e-300 kg = 1e310 m/s**2.
        ([1e5, 1e10, 1e-300, 0.3, 0.3], 15.6, "acceleration"),
        # 1e308 N - (-1e308 N) = 2e308 N; zero strokes keep the energy balance finite.
        ([1e308, -1e308, 2000.0, 0.0, 0.0], 15.6, "deformation order"),
    ],
)
def test_crash_response_that_is_not_finite_raises_error_naming_it(
    design: list[float],
    speed: float,
    quantity: str,
) -> None:
    with pytest.raises(ValueError, match=quantity):
        car_crash_5d([design], speed)
