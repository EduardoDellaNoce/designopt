# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check design-space grid evaluation for scalar, objective, and constraint functions.

The grid evaluates evenly spaced points in a box and returns the coordinates with the function
values in the last output. Linear functions give literal grid values.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.geometry import Box
from designoptpy.core.grid import compute_design_space_grid_value


def test_constraint_grid_keeps_fixed_variables_and_both_outputs() -> None:
    """Check constraint grid keeps fixed variables and both outputs.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Grid rows evaluate x0+x2 and x0-x2 with x1 fixed at 0.25. Coordinate and output values must
    describe the same six designs.

    Regression: Constraint grids must retain fixed columns and both row-aligned outputs.
    """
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
    """Check grid single output constraint has empty equality output.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    At x=[0, 0.5, 1], the inequality x-0.5 gives [-0.5, 0, 0.5]. No supplied equality means zero
    equality columns, not absent coordinates.

    Regression: Single-output constraints must retain an empty equality output.
    """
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
    assert data.secondary_function_values.shape == (3, 0)


@pytest.mark.parametrize("role", ["scalar", "objective", "constraint"])
def test_grid_roles_preserve_scalar_outputs_and_options(role: str) -> None:
    """Check grid roles preserve scalar outputs and options.

    Parameters
    ----------
    role : str
        Scalar, objective, or constraint callback role for grid evaluation.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The function 2x at x = 0, 1, 2 gives 0, 2, 4; the constraint x - 1 gives -1, 0, 1.

    Regression: Grid callback roles must preserve scalar outputs, options, and borrowed metadata.
    """
    marker = object()

    def callback(
        rows: np.ndarray, *, scale: float
    ) -> np.ndarray | tuple[np.ndarray, object] | tuple[np.ndarray, np.ndarray, object]:
        """Evaluate a scaled coordinate using the captured grid callback role.

        Parameters
        ----------
        rows : numpy.ndarray
            Finite single-coordinate design matrix.
        scale : float
            Finite scalar multiplier supplied through callback_options.

        Returns
        -------
        numpy.ndarray or tuple
            Primary values; objective and constraint roles also return the captured metadata marker.
            The constraint role additionally returns x-1.

        Notes
        -----
        Role-dependent tuple structure distinguishes scalar values from explicit secondary outputs
        and borrowed callback data.
        """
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
    """Check grid invalid role or options fail before callback.

    Parameters
    ----------
    options : dict[str, str | list[str]]
        Parameterized option mapping or control value for the stated validation case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    An unknown role and a nonmapping option sequence are configuration errors, independent of the
    one-point grid.

    Regression: Invalid grid roles and option containers must fail before callback execution.
    """
    with pytest.raises((TypeError, ValueError), match=r"role|callback_options"):
        compute_design_space_grid_value(
            lambda _: pytest.fail("invalid grid options called callback"),
            Box([0], [1]),
            number_points=1,
            **options,
        )


def test_scalar_grid_rejects_ambiguous_tuple_output() -> None:
    """Check scalar grid rejects ambiguous tuple output.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Two returned arrays do not identify one scalar value per sample under the scalar role.

    Regression: Scalar grids must reject ambiguous tuple outputs.
    """
    with pytest.raises(ValueError, match="scalar"):
        compute_design_space_grid_value(
            lambda rows: (rows[:, 0], rows[:, 0]), Box([0], [1]), number_points=2
        )


@pytest.mark.parametrize("counts", [[1.5, 2], [True, False], [1 + 0j, 2 + 0j], [1, np.inf]])
def test_grid_counts_reject_raw_invalid_values(counts: list[float | bool | complex]) -> None:
    """Check grid counts reject raw invalid values.

    Parameters
    ----------
    counts : list[float | bool | complex]
        Parameterized scalar counts or invalid grid counts described in Notes.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Fractional, Boolean, complex, and infinite entries cannot define positive integer axis counts.

    Regression: Grid counts must reject invalid raw values before integer conversion.
    """
    with pytest.raises(ValueError, match="number_points"):
        compute_design_space_grid_value(
            lambda rows: rows[:, :1], Box([0, 0], [1, 1]), number_points=counts
        )


def test_one_point_grid_uses_midpoint_and_preserves_fixed_coordinates() -> None:
    """Check one point grid uses midpoint and preserves fixed coordinates.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The midpoint of [-4, 8] is 2; with the fixed value 3, the sum is 5.

    Regression: One-point grids must keep midpoints, fixed values, and bound validation.
    """
    _, data = compute_design_space_grid_value(
        lambda rows: np.sum(rows, axis=1),
        Box([-4, 2], [8, 6]),
        number_points=1,
        fixed_variables=[np.nan, 3],
    )
    assert_allclose(data.points_evaluated, [[2, 3]], atol=1e-14)
    assert_allclose(data.function_values, [[5]], atol=1e-14)
    with pytest.raises(ValueError, match="fixed"):
        compute_design_space_grid_value(
            lambda rows: rows[:, :1], Box([0, 0], [1, 1]), fixed_variables=[np.nan, 2]
        )
