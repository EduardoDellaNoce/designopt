# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check benchmark anchor values, registry requirement bands, and physical input domains.

Separated anchor designs detect altered well centers and output transforms. A registry entry
pairs a function with requirement limits; a design satisfies them when its value lies inside
the band. Physical benchmark inputs such as gap, area, and stiffness must be positive.
"""

from __future__ import annotations

import numpy as np
import pytest

from designoptpy.point.benchmarks import (
    electrostatic_parallel_plate_micro_actuator_model,
    get_benchmark,
    hartman4,
    hartman6,
    shekel,
)


def test_five_well_shekel_anchors_lie_below_inside_and_above_the_registry_band() -> None:
    """The deepest well, a shallower well, and the origin bracket the negative requirement
    band.

    Regression: Shekel well values must retain the registry band's intended inside and outside
    classifications.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The deepest and origin anchors bracket the negative requirement band; the shallower well
    lies inside it.
    """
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
    """Zero designs detect altered Hartman centers and output transforms.

    Regression: Hartman variants must preserve their distinct declared output normalizations.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The zero designs give separated reference values, so changed output transforms alter
    these anchors.
    """
    np.testing.assert_allclose(hartman6(np.zeros((1, 6))), [-0.00508911288366444], atol=2e-15)
    np.testing.assert_allclose(
        hartman4(np.zeros((1, 4))), [0.31329145594344693], rtol=1e-13, atol=2e-14
    )


@pytest.mark.parametrize("points", [[0, 1000, 1], [3, -1000, 1], [3, 1000, 0], [3, 1000, 1, -1]])
def test_micro_actuator_rejects_nonpositive_physical_inputs(points: list[float]) -> None:
    """Gap, area, stiffness, and explicit permittivity have positive physical domains.

    Regression: Micro-actuator evaluation must reject nonpositive physical parameters.

    Parameters
    ----------
    points : list[float]
        Physical parameter list containing one nonpositive gap, area, stiffness, or explicit
        permittivity.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Gap, area, stiffness, and optional permittivity require positive values for the physical
    model.
    """
    with pytest.raises(ValueError, match="positive physical"):
        electrostatic_parallel_plate_micro_actuator_model(np.asarray(points, dtype=float))
