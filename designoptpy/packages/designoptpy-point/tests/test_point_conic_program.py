# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the conic program data contract and symmetric slack coordinates."""

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.point.program_models import (
    ConicProgram,
    NonnegativeCone,
    PositiveSemidefiniteCone,
    SecondOrderCone,
)


def test_mixed_cone_blocks_keep_their_order_and_coefficients() -> None:
    """Keep equality rows separate from a fixed sequence of cone slack rows."""
    blocks = (SecondOrderCone(3), NonnegativeCone(1), PositiveSemidefiniteCone(2))
    coefficients = np.arange(7.0)[:, None]
    model = ConicProgram(np.ones(1), np.eye(1), np.ones(1), coefficients, np.ones(7), blocks)
    coefficients[:] = 0.0
    assert model.cones == blocks
    assert not model.G.flags.writeable
    np.testing.assert_array_equal(model.A @ np.ones(1), model.b)
    np.testing.assert_array_equal(model.h - model.G @ np.ones(1), 1.0 - np.arange(7.0))


def test_symmetric_packing_preserves_trace_products() -> None:
    """Count both copies of each off-diagonal entry in the matrix inner product."""
    cone = PositiveSemidefiniteCone(3)
    first = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]])
    second = np.ones((3, 3))
    packed = cone.pack(first)
    root = np.sqrt(2.0)
    np.testing.assert_allclose(packed, [1.0, 2 * root, 3 * root, 4.0, 5 * root, 6.0])
    np.testing.assert_allclose(cone.unpack(packed), first)
    assert packed @ cone.pack(second) == pytest.approx(np.trace(first @ second))


def test_symmetric_packing_rejects_lost_coefficients() -> None:
    """Reject unequal triangles, overflow during scaling, and missing vector entries."""
    cone = PositiveSemidefiniteCone(2)
    with pytest.raises(ValueError, match="symmetric"):
        cone.pack(np.array([[0.0, 1.0], [2.0, 0.0]]))
    with pytest.raises(ValueError, match="finite"):
        cone.pack(np.full((2, 2), np.finfo(float).max))
    with pytest.raises(ValueError, match="vector"):
        cone.unpack(np.ones(2))


def test_cone_sizes_require_valid_integer_dimensions() -> None:
    """Reject empty blocks and second-order cones without a vector part."""
    with pytest.raises(TypeError, match="dimension"):
        NonnegativeCone(True)
    with pytest.raises(ValueError, match="dimension"):
        NonnegativeCone(0)
    with pytest.raises(ValueError, match="dimension"):
        SecondOrderCone(1)
    with pytest.raises(ValueError, match="order"):
        PositiveSemidefiniteCone(0)


def test_conic_program_rejects_inconsistent_coefficients_and_slack_blocks() -> None:
    """Require finite data and one cone coordinate per slack row."""
    model = ConicProgram(
        np.ones(2), np.empty((0, 2)), np.empty(0), np.eye(2), np.ones(2), (SecondOrderCone(2),)
    )
    with pytest.raises(ValueError, match="c"):
        replace(model, c=np.empty(0))
    with pytest.raises(ValueError, match="A"):
        replace(model, A=np.eye(2))
    with pytest.raises(ValueError, match="G"):
        replace(model, G=np.ones((2, 3)))
    with pytest.raises(ValueError, match="h"):
        replace(model, h=np.array([1.0, np.inf]))
    with pytest.raises(ValueError, match="cones"):
        replace(model, cones=(PositiveSemidefiniteCone(2),))
    with pytest.raises(TypeError, match="cones"):
        replace(model, cones=("zero",))
