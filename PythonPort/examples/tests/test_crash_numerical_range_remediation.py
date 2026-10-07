"""Check signed crash outputs across ordinary and extreme finite inputs.

Manual energy balances verify both public design layouts and their shared numerical evaluator.
No simulation or graphical state is created.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from application_examples.engineering_applications import (
    _car_crash_outputs,
    car_crash_2d,
    car_crash_5d,
)
from numpy.testing import assert_allclose


@pytest.mark.parametrize("five_variables", [False, True])
def test_crash_kinetic_product_avoids_intermediate_speed_square_overflow(
    five_variables: bool,
) -> None:
    """Verify tiny mass times huge squared speed returns a representable three-channel response."""
    if five_variables:
        response = car_crash_5d([[1.0, 2.0, 1e-200, 1.0, 1.0]], 1e200)
    else:
        response = car_crash_2d([[1.0, 2.0]], [1e-200, 1.0, 1.0, 1e200])
    assert_allclose(response, [[5e199, 2e200, -1.0]], rtol=1e-12, atol=0.0)


def test_crash_helper_preserves_energy_after_unrepresentable_work_cancellation() -> None:
    """Verify opposite work terms of magnitude 1e400 cancel while retaining kinetic energy 0.5."""
    response = _car_crash_outputs(
        np.array([1e200]),
        np.array([-1e200]),
        np.array([1.0]),
        np.array([1e200]),
        np.array([1e200]),
        1.0,
    )
    assert_allclose(response, [[0.5, -1e200, 2e200]], rtol=1e-12, atol=0.0)


def test_crash_preserves_tiny_energy_after_large_exact_cancellation() -> None:
    """Verify exact cancellation of two powers of two retains the small second-stage work.

    With mass two, kinetic energy and first-stage work both equal 2**1000.
    The second-stage work is 2**-1000. The signed balance must retain its negative value.
    """
    response = car_crash_5d(
        [[2.0**500, 2.0**-500, 2.0, 2.0**500, 2.0**-500]],
        2.0**500,
    )
    assert_allclose(response[:, 0], [-9.332636185032189e-302], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("five_variables", [False, True])
def test_crash_signed_margin_and_reversed_force_order_remain_observable(
    five_variables: bool,
) -> None:
    """Verify surplus absorption stays negative and reversed force order stays positive."""
    if five_variables:
        response = car_crash_5d([[5.0, 3.0, 1.0, 1.0, 1.0]], 2.0)
    else:
        response = car_crash_2d([[5.0, 3.0]], [1.0, 1.0, 1.0, 2.0])
    assert_allclose(response, [[-6.0, 3.0, 2.0]], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("five_variables", [False, True])
@pytest.mark.parametrize(
    "forces,parameters,token",
    [
        ([0.0, 0.0], [1.0, 1.0, 1.0, 1e308], "energy"),
        ([1e308, 0.0], [1.0, 1e308, 1.0, 0.0], "energy"),
        ([0.0, 1e308], [1e-308, 0.0, 0.0, 0.0], "acceleration"),
        ([0.0, 1e-308], [1e308, 0.0, 0.0, 0.0], "acceleration"),
        ([1e308, -1e308], [1e308, 0.0, 0.0, 0.0], "deformation_order"),
    ],
)
def test_crash_unrepresentable_available_responses_raise_contextual_errors(
    five_variables: bool,
    forces: list[float],
    parameters: list[float],
    token: str,
) -> None:
    """Verify range failures identify the affected measure for both public crash layouts."""
    mass, first_distance, second_distance, speed = parameters
    with pytest.raises(ValueError, match=token):
        if five_variables:
            car_crash_5d([[*forces, mass, first_distance, second_distance]], speed)
        else:
            car_crash_2d([forces], parameters)


@pytest.mark.parametrize("five_variables", [False, True])
def test_empty_crash_batch_retains_response_width_with_extreme_speed(five_variables: bool) -> None:
    """Verify an empty batch validates inputs but does not form unavailable response values."""
    if five_variables:
        response = car_crash_5d(np.empty((0, 5)), 1e308)
    else:
        response = car_crash_2d(np.empty((0, 2)), [1.0, 1.0, 1.0, 1e308])
    assert response.shape == (0, 3)
