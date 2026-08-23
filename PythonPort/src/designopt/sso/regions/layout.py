"""Component layout mapping for candidate-region sampling and optimization.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..models import IntArray
from .base import _strict_logical


@dataclass(frozen=True, slots=True)
class ComponentLayout:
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
        """Validate, normalize, and defensively copy constructor fields."""
        converted = tuple(np.asarray(index, dtype=int).reshape(-1).copy() for index in self.indices)
        if not converted or any(index.size == 0 for index in converted):
            raise ValueError("each component must contain at least one index")
        joined = np.concatenate(converted)
        if np.any((joined < 0) | (joined >= self.dimension)):
            raise ValueError("component indices are outside the design dimension")
        if np.unique(joined).size != joined.size:
            raise ValueError("component indices must be disjoint and unique")
        require_complete = _strict_logical(self.require_complete, "require_complete")
        if require_complete and not np.array_equal(
            np.sort(joined),
            np.arange(self.dimension),
        ):
            raise ValueError("components must form a complete zero-based partition")
        object.__setattr__(self, "indices", converted)
        object.__setattr__(self, "require_complete", require_complete)

