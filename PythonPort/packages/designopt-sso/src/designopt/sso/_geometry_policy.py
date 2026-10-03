"""Limit the cells examined during geometric comparison.

Read-only policies carry a positive integer limit for each comparison.
The comparison checks this limit before enumerating geometry cells.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GeometryWorkPolicy:
    """Bound cells examined when comparing candidate-region geometry.
    Geometry cells are coordinate intervals and their multidimensional combinations used to compare
    region membership.

    Parameters
    ----------
    maximum_cells : int, default=100000
        Positive hard cap on a geometry comparison's cell enumeration.

    Raises
    ------
    ValueError
        If the cell limit is not a positive integer.
    """

    maximum_cells: int = 100_000

    def __post_init__(self) -> None:
        """Require a positive non-Boolean integer limit."""
        if (
            isinstance(self.maximum_cells, bool)
            or not isinstance(self.maximum_cells, int)
            or self.maximum_cells < 1
        ):
            raise ValueError("maximum_cells must be a positive integer")
