# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Component layouts: the design variables that belong to each component.

A component layout gives each component an ordered tuple of zero-based columns of the full
design vector. Local coordinate ``k`` of component ``c`` is full column ``indices[c][k]``.
Components are disjoint: no column belongs to two components. A complete layout covers every
column. A partial layout leaves the uncovered columns outside every component.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import ImmutableArrayRecord, IntArray
from designoptpy.core.validation import is_valid_component_index

from .base import _strict_logical


@dataclass(frozen=True, slots=True, eq=False)
class ComponentLayout(ImmutableArrayRecord):
    """Validated disjoint component columns of a full design vector.

    Attributes
    ----------
    indices : tuple[IntArray, ...]
        One nonempty array of zero-based full-design columns per component, in local
        coordinate order. Construction stores read-only ``int64`` copies.
    dimension : int
        Number of full-design variables, a positive integer.
    require_complete : bool, default=True
        True requires the components to cover every column exactly once. False allows
        uncovered columns.

    Raises
    ------
    ValueError
        ``dimension`` is not a positive integer, ``indices`` is empty, or a component is empty,
        has an index outside ``range(dimension)``, or repeats a column. With
        ``require_complete``, a column is not covered.
    TypeError
        ``require_complete`` is not a Boolean.
    """

    indices: tuple[IntArray, ...]
    dimension: int
    require_complete: bool = True

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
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
