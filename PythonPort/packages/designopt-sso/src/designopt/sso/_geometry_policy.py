"""Limit the cells examined during geometric comparison.

Read-only policies carry a positive integer limit for each comparison.
The comparison checks this limit before enumerating geometry cells.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from dataclasses import dataclass


class GeometryUnavailableError(ValueError):
    """Report geometry that cannot be certified within the configured resources.

    Parameters
    ----------
    message : str
        Description of the unavailable operation.
    status : str
        ``work-limit`` or ``arithmetic-unavailable``. Invalid user inputs use
        ordinary validation errors instead.
    """

    def __init__(self, message: str, *, status: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class GeometryEvidence:
    """Store a geometric comparison without replacing unavailable work by zero.

    Attributes
    ----------
    change : float | None
        Normalized set change, or ``None`` when comparison was unavailable.
    complete : bool
        Whether the change was calculated and can support convergence.
    status : str
        ``complete``, ``work-limit``, or ``arithmetic-unavailable``.
    """

    change: float | None
    complete: bool
    status: str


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
