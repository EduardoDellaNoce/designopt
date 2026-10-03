"""Evaluate scalar supplied function outputs on a structured design-space grid.

One to three dimensions vary over the box. The remaining dimensions stay fixed. Grid coordinates
retain the relation between each design point and its objective or constraint values.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import prod
from typing import Literal

import numpy as np

from designopt.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_integer_array,
    as_samples,
)
from designopt.core.geometry.box import Box
from designopt.core.resources import ResourceBudgetPolicy


@dataclass(frozen=True, slots=True, eq=False)
class DesignSpaceGridData(ImmutableArrayRecord):
    """Store evaluated grid points, scalar output groups, and supplied function metadata.

    Each output group has one row per evaluated point. Metadata stores additional information
    returned by the function without interpreting it.

    Parameters
    ----------
    points_evaluated : numpy.ndarray
        Full design matrix passed to the supplied function, with one row per sample.
    function_values : numpy.ndarray
        Primary scalar output, kept as a one-column sample matrix.
    secondary_function_values : numpy.ndarray, optional
        Secondary scalar output (normally equality constraints), or an empty matrix when
        that constraint output group is absent.
    evaluation_data : object, optional
        Uninterpreted auxiliary supplied function output.
    """

    points_evaluated: FloatArray
    function_values: FloatArray
    secondary_function_values: FloatArray | None = None
    evaluation_data: object | None = field(
        default=None,
        metadata={"immutable": "opaque"},
    )


def compute_design_space_grid_value(
    function: Callable[..., object],
    design_space: Box,
    *,
    number_points: int | Sequence[int] = 100,
    fixed_variables: object | None = None,
    role: Literal["scalar", "objective", "constraint"] = "scalar",
    callback_options: Mapping[str, object] | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> tuple[FloatArray | tuple[FloatArray, FloatArray], DesignSpaceGridData]:
    """Evaluate a supplied function on a structured grid with one to three free dimensions.

    Single-point dimensions use their midpoint. The role selects how returned values represent
    an objective, inequalities, or equalities. A channel is one separate output group, stored
    with one row per grid point.

    The supplied function is a callback, invoked by this grid evaluator for the caller. Calling
    it once with all grid points is vectorized evaluation. Additional data describing those
    evaluations is metadata; the grid record retains it without interpretation.

    Parameters
    ----------
    function : callable
        Objective, constraint, or scalar function called once with all grid points.
    design_space : Box
        Axis-aligned bounds for the full design vector.
    number_points : int or sequence of int, default=100
        Positive grid count for each free dimension.
    fixed_variables : array_like, optional
        One value per design dimension. NaN marks a free dimension; finite entries fix a
        dimension within its bounds. Exactly one to three dimensions must remain free.
    role : {"scalar", "objective", "constraint"}, default="scalar"
        Scalar supplied functions return one scalar channel. Objectives may return
        ``(values, metadata)``. Constraints may return inequalities alone or
        ``(inequalities, equalities[, metadata])``; constraints always produce an inequality
        grid and an equality grid.
    callback_options : mapping, optional
        Dictionary-like keyword/value pairs passed to the supplied function, regardless of
        its role.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds grid evaluations and estimates for arrays retained in memory at the same time
        before grid allocation or any supplied function. Defaults to the standard policy.

    Returns
    -------
    grid : numpy.ndarray or tuple of numpy.ndarray
        Coordinate grids with the scalar output in the final axis. Constraints return
        separate inequality and equality grids.
    data : DesignSpaceGridData
        Flattened evaluated points, raw outputs with one sample per row, and metadata.

    Raises
    ------
    ValueError
        If fixed variables, grid counts, supplied function rows, or scalar-output
        requirements are invalid, or the role is unknown.
    TypeError
        If the supplied function, bounds, or supplied option containers have invalid types.

    Notes
    -----
    A single-output constraint is interpreted as inequalities with an empty equality channel.
    """

    if not callable(function):
        raise TypeError("function must be callable")
    if not isinstance(design_space, Box):
        raise TypeError("design_space must be a Box")
    if not isinstance(role, str) or role not in {"scalar", "objective", "constraint"}:
        raise ValueError("role must be scalar, objective, or constraint")
    if callback_options is not None and not isinstance(callback_options, Mapping):
        raise TypeError("callback_options must be a mapping or None")
    if resource_policy is not None and not isinstance(resource_policy, ResourceBudgetPolicy):
        raise TypeError("resource_policy must be ResourceBudgetPolicy or None")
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
    policy = resource_policy or ResourceBudgetPolicy()
    total = prod(int(count) for count in counts)
    policy.require_at_most(total, "maximum_evaluations", "design-space grid")
    policy.estimate_allocation(
        total,
        design_space.dimension + 2 * int(free.size) + 2,
        copies=2,
        operation="design-space grid",
    )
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
            raise ValueError("scalar grid function must return one scalar channel")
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
        """Append a scalar output group to the grid coordinates.

        If the output group has no columns, return coordinates alone.

        Parameters
        ----------
        values : numpy.ndarray
            Scalar output matrix with one sample per row with one row per grid point. An
            empty second dimension requests coordinates without an output group.

        Returns
        -------
        numpy.ndarray
            Structured grid whose final axis contains the free coordinates and, when
            present, the scalar output values.
        """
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


def _grid_values(value: object, count: int, name: str) -> FloatArray:
    """Convert a grid output group to a finite matrix with one sample per row.

    Changing supported vectors or matrices to the required floating-point matrix is coercion.
    Checking its row count ensures each row still belongs to the same grid point.

    Parameters
    ----------
    value : array_like
        Finite response vector or matrix with one sample per row.
    count : int
        Expected number of evaluated design points.
    name : str
        Output group name used in validation diagnostics.

    Returns
    -------
    numpy.ndarray
        Finite matrix with one sample per row. Scalar-width checks belong to the caller.

    Raises
    ------
    ValueError
        If an output group is nonreal, NaN, infinite, or has a mismatched row count.
    """
    values = as_float_array(value, name=name)
    if values.ndim == 1:
        values = values[:, None]
    values = as_samples(values, name=name)
    if values.shape[0] != count:
        raise ValueError(f"{name} must be finite with one row per grid point")
    return values
