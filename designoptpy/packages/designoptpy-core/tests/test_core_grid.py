# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check design-space grid evaluation for scalar, objective, and constraint functions."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.geometry import Box
from designoptpy.core.grid import compute_design_space_grid_value


def test_constraint_grid_keeps_fixed_variables_and_both_outputs() -> None:
    """Constraint grids keep fixed columns and both row-aligned outputs."""
    grid, data = compute_design_space_grid_value(
        lambda samples: (samples[:, 0] + samples[:, 2], samples[:, 0] - samples[:, 2]),
        Box(np.zeros(3), np.ones(3)),
        number_points=(3, 2),
        fixed_variables=[np.nan, 0.25, np.nan],
        role="constraint",
    )
    assert isinstance(grid, tuple)
    assert grid[0].shape == (2, 3, 3)
    assert data.points_evaluated.shape == (6, 3)
    assert_allclose(data.points_evaluated[:, 1], 0.25)
    rows = np.column_stack(
        (data.points_evaluated[:, [0, 2]], data.function_values, data.secondary_function_values)
    )
    # Each row is (x0, x2, x0 + x2, x0 - x2) on the grid x0 in {0, 0.5, 1}, x2 in {0, 1}.
    assert_allclose(
        sorted(map(tuple, rows)),
        [
            (0, 0, 0, 0),
            (0, 1, 1, -1),
            (0.5, 0, 0.5, 0.5),
            (0.5, 1, 1.5, -0.5),
            (1, 0, 1, 1),
            (1, 1, 2, 0),
        ],
        atol=1e-12,
    )
    assert_allclose(np.sort(grid[0][..., -1].ravel()), [0, 0.5, 1, 1, 1.5, 2])
    assert_allclose(np.sort(grid[1][..., -1].ravel()), [-1, -0.5, 0, 0, 0.5, 1])


def test_grid_single_output_constraint_has_empty_equality_output() -> None:
    """A single-output constraint grid has an empty equality output."""
    grid, data = compute_design_space_grid_value(
        lambda samples, *, limit: samples[:, 0] - limit,
        Box(np.array([0.0]), np.array([1.0])),
        number_points=3,
        role="constraint",
        callback_options={"limit": 0.5},
    )
    assert isinstance(grid, tuple)
    assert grid[0].shape == (3, 2)
    assert grid[1].shape == (3, 1)
    assert_allclose(grid[0][:, 1], [-0.5, 0.0, 0.5])
    assert data.secondary_function_values is not None
    # No equality function gives zero equality columns, not absent coordinates.
    assert data.secondary_function_values.shape == (3, 0)


@pytest.mark.parametrize("role", ["scalar", "objective", "constraint"])
def test_grid_roles_preserve_scalar_outputs_and_options(role: str) -> None:
    """Grid roles keep scalar outputs, callback options, and borrowed metadata."""
    marker = object()

    def callback(
        rows: np.ndarray, *, scale: float
    ) -> np.ndarray | tuple[np.ndarray, object] | tuple[np.ndarray, np.ndarray, object]:
        """Return scale * x with the extra outputs of the captured role."""
        primary = scale * rows[:, 0]
        if role == "objective":
            return primary, marker
        if role == "constraint":
            return primary, rows[:, 0] - 1, marker
        return primary

    grid, data = compute_design_space_grid_value(
        callback, Box([0], [2]), number_points=3, role=role, callback_options={"scale": 2}
    )
    assert_allclose(data.function_values[:, 0], [0, 2, 4], atol=1e-12)
    if role == "constraint":
        assert isinstance(grid, tuple)
        assert_allclose(grid[1][:, -1], [-1, 0, 1], atol=1e-12)
    else:
        assert isinstance(grid, np.ndarray)
        assert_allclose(grid[:, -1], [0, 2, 4], atol=1e-12)
    if role != "scalar":
        assert data.function_metadata is marker


@pytest.mark.parametrize("options", [{"role": "unknown"}, {"callback_options": []}])
def test_grid_invalid_role_or_options_fail_before_callback(
    options: dict[str, str | list[str]],
) -> None:
    """An invalid grid role or option container fails before the callback runs."""
    with pytest.raises((TypeError, ValueError), match=r"role|callback_options"):
        compute_design_space_grid_value(
            lambda _: pytest.fail("invalid grid options called callback"),
            Box([0], [1]),
            number_points=1,
            **options,
        )


def test_scalar_grid_rejects_ambiguous_tuple_output() -> None:
    """A scalar grid rejects a tuple output as ambiguous."""
    with pytest.raises(ValueError, match="scalar"):
        compute_design_space_grid_value(
            lambda rows: (rows[:, 0], rows[:, 0]), Box([0], [1]), number_points=2
        )


@pytest.mark.parametrize("counts", [[1.5, 2], [True, False], [1 + 0j, 2 + 0j], [1, np.inf]])
def test_grid_counts_reject_raw_invalid_values(counts: list[float | bool | complex]) -> None:
    """Grid counts reject fractional, Boolean, complex, and infinite values."""
    with pytest.raises(ValueError, match="number_points"):
        compute_design_space_grid_value(
            lambda rows: rows[:, :1], Box([0, 0], [1, 1]), number_points=counts
        )


def test_one_point_grid_uses_midpoint_and_preserves_fixed_coordinates() -> None:
    """A one-point grid uses the box midpoint, keeps fixed values, and checks their bounds."""
    _, data = compute_design_space_grid_value(
        lambda rows: np.sum(rows, axis=1),
        Box([-4, 2], [8, 6]),
        number_points=1,
        fixed_variables=[np.nan, 3],
    )
    # The midpoint of [-4, 8] is 2; with the fixed value 3, the sum is 5.
    assert_allclose(data.points_evaluated, [[2, 3]], atol=1e-14)
    assert_allclose(data.function_values, [[5]], atol=1e-14)
    with pytest.raises(ValueError, match="fixed"):
        compute_design_space_grid_value(
            lambda rows: rows[:, :1], Box([0, 0], [1, 1]), fixed_variables=[np.nan, 2]
        )
