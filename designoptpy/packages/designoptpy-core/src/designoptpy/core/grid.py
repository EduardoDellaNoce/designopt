# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate scalar outputs of a user function on a structured design-space grid.

One to three dimensions vary over the box; the other dimensions stay fixed. The user function
is called once with all grid points (vectorized evaluation). The grid keeps each design point
next to its objective or constraint values, so that a plot can show the output over the free
coordinates.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_integer_array,
    as_samples,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry.box import Box


@dataclass(frozen=True, slots=True, eq=False)
class DesignSpaceGridData(ImmutableArrayRecord):
    """Evaluated grid points, scalar outputs, and user-function metadata.

    Each output has one row per evaluated point, in flattened grid order.

    Parameters
    ----------
    points_evaluated : numpy.ndarray
        Full design matrix passed to the function, one row per point.
    function_values : numpy.ndarray
        Primary scalar output, as a one-column matrix.
    secondary_function_values : numpy.ndarray, optional
        Equality-constraint output of the ``"constraint"`` role, with zero or one column. It has
        zero columns when the function returns no equalities. None for the other roles.
    function_metadata : object, optional
        Extra output of the function, kept without interpretation.
    """

    points_evaluated: FloatArray
    function_values: FloatArray
    secondary_function_values: FloatArray | None = None
    function_metadata: object | None = field(
        default=None,
        metadata={"immutable": "opaque"},
    )


def compute_design_space_grid_value(
    function: Callable[..., object],
    design_space: Box,
    *,
    number_points: int | Sequence[int] = 100,
    fixed_variables: ArrayLike | None = None,
    role: Literal["scalar", "objective", "constraint"] = "scalar",
    callback_options: Mapping[str, object] | None = None,
) -> tuple[FloatArray | tuple[FloatArray, FloatArray], DesignSpaceGridData]:
    """Evaluate a user function on a structured grid with one to three free dimensions.

    Parameters
    ----------
    function : callable
        Objective, constraint, or scalar function, called once with all grid points.
    design_space : Box
        Bounds of the full design vector.
    number_points : int or sequence of int, default=100
        Grid count, at least 1, as one value for all free dimensions or one value per free
        dimension. Two or more points span the bounds, including both ends. One point lies at the
        midpoint.
    fixed_variables : array_like, optional
        One value per design dimension. NaN marks a free dimension. A finite entry fixes a
        dimension inside its bounds. One to three dimensions must stay free. None frees all
        dimensions.
    role : {"scalar", "objective", "constraint"}, default="scalar"
        ``"scalar"``: the function returns one scalar output. ``"objective"``: it can also return
        ``(values, metadata)``. ``"constraint"``: it returns inequalities alone or
        ``(inequalities, equalities[, metadata])``, and the result always has an inequality grid
        and an equality grid.
    callback_options : mapping, optional
        Keyword arguments passed to the function for every role.

    Returns
    -------
    grid : numpy.ndarray or tuple of numpy.ndarray
        Array whose final axis holds the free coordinates followed by the scalar output. The
        ``"constraint"`` role returns the inequality grid and the equality grid. An absent or
        zero-column equality output gives coordinates only. With two or three free dimensions, the
        axes follow ``numpy.meshgrid`` ``"xy"`` indexing: the first axis runs along the second free
        dimension, and the second axis runs along the first.
    data : DesignSpaceGridData
        The evaluated points and raw outputs in flattened grid order, and the metadata.

    Raises
    ------
    ValueError
        The fixed variables, grid counts, output rows, or output widths are invalid, an output is
        not finite, a returned tuple does not match the role, or the role is unknown.
    TypeError
        ``function`` is not callable, ``design_space`` is not a Box, ``callback_options`` is not a
        mapping, or ``role`` is not a string.
    """

    if not callable(function):
        raise TypeError("function must be callable")
    if not isinstance(design_space, Box):
        raise TypeError("design_space must be a Box")
    role = parse_choice(role, ("scalar", "objective", "constraint"), name="role")
    if callback_options is not None and not isinstance(callback_options, Mapping):
        raise TypeError("callback_options must be a mapping or None")
    options = dict(callback_options) if callback_options is not None else {}
    fixed = (
        np.full(design_space.dimension, np.nan)
        if fixed_variables is None
        else as_float_array(fixed_variables, name="fixed_variables").reshape(-1)
    )
    if fixed.shape != (design_space.dimension,) or np.any(np.isinf(fixed)):
        raise ValueError("fixed_variables must contain one finite value or NaN per dimension")
    specified = ~np.isnan(fixed)
    if np.any(fixed[specified] < design_space.lower[specified]) or np.any(
        fixed[specified] > design_space.upper[specified]
    ):
        raise ValueError("fixed variables must lie within the design space")
    free = np.flatnonzero(np.isnan(fixed))
    if not 1 <= free.size <= 3:
        raise ValueError("one, two, or three dimensions must remain free")
    raw_counts = as_integer_array(number_points, name="number_points", minimum=1)
    counts = (
        np.full(free.size, int(raw_counts), dtype=np.int64)
        if raw_counts.ndim == 0
        else raw_counts.reshape(-1)
    )
    if counts.shape != (free.size,) or np.any(counts < 1):
        raise ValueError("number_points must be positive and match the free dimensions")
    intervals = [
        Box(design_space.lower[[index]], design_space.upper[[index]]).interpolate(
            (
                np.asarray([0.5])
                if counts[position] == 1
                else np.linspace(0.0, 1.0, counts[position])
            )[:, None]
        )[:, 0]
        for position, index in enumerate(free)
    ]
    grids = np.meshgrid(*intervals, indexing="xy" if free.size > 1 else "ij")
    free_points = np.column_stack([grid.reshape(-1) for grid in grids])
    points = np.tile(fixed, (free_points.shape[0], 1))
    points[:, free] = free_points
    raw = function(points, **options)
    metadata: object | None = None
    secondary: FloatArray | None = None
    if isinstance(raw, tuple):
        if role == "scalar":
            raise ValueError("scalar grid function must return one scalar output")
        if (role == "objective" and len(raw) != 2) or (
            role == "constraint" and len(raw) not in {2, 3}
        ):
            raise ValueError("grid function tuple does not match the selected role")
        primary_raw = raw[0]
        if role == "objective":
            metadata = raw[1]
        else:
            secondary = _grid_values(raw[1], points.shape[0], "secondary values")
            metadata = raw[2] if len(raw) == 3 else None
    else:
        primary_raw = raw
    primary = _grid_values(primary_raw, points.shape[0], "function values")
    if primary.shape[1] != 1 or (secondary is not None and secondary.shape[1] not in {0, 1}):
        raise ValueError("grid visualization requires scalar primary and secondary outputs")

    def full_grid(values: FloatArray) -> FloatArray:
        """Stack the coordinates and the scalar output; zero columns give coordinates only."""
        grid_shape = grids[0].shape
        coordinates = [grid.reshape(grid_shape) for grid in grids]
        if values.shape[1] == 0:
            return np.stack(coordinates, axis=-1)
        return np.stack((*coordinates, values[:, 0].reshape(grid_shape)), axis=-1)

    primary_grid = full_grid(primary)
    result: FloatArray | tuple[FloatArray, FloatArray]
    if secondary is None and role != "constraint":
        result = primary_grid
    else:
        if secondary is None:
            secondary = np.empty((points.shape[0], 0), dtype=np.float64)
        result = primary_grid, full_grid(secondary)
    return result, DesignSpaceGridData(points, primary, secondary, metadata)


def _grid_values(value: ArrayLike, count: int, name: str) -> FloatArray:
    """Return a grid output as a finite matrix with one row per grid point.

    Parameters
    ----------
    value : array_like
        Response vector or matrix with one row per point.
    count : int
        Number of evaluated grid points.
    name : str
        Output name used in error messages.

    Returns
    -------
    numpy.ndarray
        Finite matrix with ``count`` rows. The caller checks the column count.

    Raises
    ------
    ValueError
        The output is not real, not finite, or has another row count.
    """
    values = as_float_array(value, name=name)
    if values.ndim == 1:
        values = values[:, None]
    values = as_samples(values, name=name)
    if values.shape[0] != count:
        raise ValueError(f"{name} must be finite with one row per grid point")
    return values
