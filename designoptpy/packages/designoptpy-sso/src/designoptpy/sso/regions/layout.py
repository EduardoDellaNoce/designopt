# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Map local component coordinates to full design vectors.

Each component has ordered zero-based column indices. Layout validation rejects overlapping or
invalid indices.
Complete layouts cover every design variable. Explicit partial layouts leave uncovered columns
unavailable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import ImmutableArrayRecord, IntArray
from designoptpy.core.validation import is_valid_component_index

from .base import _strict_logical


@dataclass(frozen=True, slots=True, eq=False)
class ComponentLayout(ImmutableArrayRecord):
    """Validated disjoint zero-based indices for componentwise sampling.

    Attributes
    ----------
    indices : tuple[IntArray, ...]
        Zero-based component-to-design index arrays.
    dimension : int
        Number of full-design variables.
    require_complete : bool
        If true, require component indices to cover every full-design variable
        exactly once; if false, disjoint uncovered coordinates are allowed.
    """

    indices: tuple[IntArray, ...]
    dimension: int
    require_complete: bool = True

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads ``indices``, ``dimension``, and ``require_complete`` from the layout.
        Dimension is a positive integer scalar; each component has nonempty integer indices.
        The validator checks index range, uniqueness, and complete coverage when requested.
        The method normalizes the indices to integer arrays and the coverage option to a
        Boolean flag. This gives component assembly an unambiguous mapping to complete-design
        columns.

        Returns
        -------
        None
            No return value.
        """
        dimension = np.asarray(self.dimension)
        if (
            dimension.ndim != 0
            or dimension.dtype == np.bool_
            or not np.issubdtype(dimension.dtype, np.number)
            or np.iscomplexobj(dimension)
            or not bool(np.isfinite(dimension))
            or float(dimension) <= 0
            or not float(dimension).is_integer()
        ):
            raise ValueError("dimension must be a positive non-Boolean integer")
        normalized_dimension = int(dimension)
        require_complete = _strict_logical(self.require_complete, "require_complete")
        if not self.indices:
            raise ValueError("at least one component index is required")
        is_valid, message = is_valid_component_index(
            self.indices,
            normalized_dimension,
            require_complete,
        )
        if not is_valid:
            raise ValueError(message)
        converted = tuple(np.asarray(index, dtype=np.int64) for index in self.indices)
        if any(index.size == 0 for index in converted):
            raise ValueError("each component must contain at least one index")
        object.__setattr__(self, "indices", converted)
        object.__setattr__(self, "dimension", normalized_dimension)
        object.__setattr__(self, "require_complete", require_complete)
        ImmutableArrayRecord.__post_init__(self)

