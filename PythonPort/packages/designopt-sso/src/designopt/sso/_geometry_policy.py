"""Limit geometry enumeration and optional convex comparison solve work.

Read-only policies carry a positive integer limit for each comparison.
Comparisons check cell limits before enumeration. Optional solve and numeric-array
limits apply before linear-program construction. None leaves those limits disabled.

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
        ``work-limit``, ``arithmetic-unavailable``, or ``membership-tolerance``.
        Invalid user inputs use ordinary validation errors instead.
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
        ``complete``, ``work-limit``, ``arithmetic-unavailable``, or ``membership-tolerance``.
    """

    change: float | None
    complete: bool
    status: str


@dataclass(frozen=True, slots=True)
class GeometryWorkPolicy:
    """Bound geometry cells and optional convex comparison work.
    Geometry cells are coordinate intervals and their multidimensional combinations used to compare
    region membership.

    Parameters
    ----------
    maximum_cells : int, default=100000
        Positive hard cap on a geometry comparison's cell enumeration.
    maximum_linear_programs : int | None, default=None
        Optional cap on the total convex-distance solves for one comparison.
        A symmetric comparison counts both directed solves.
    maximum_work_bytes : int | None, default=None
        Optional cap on estimated owned numeric arrays for convex-distance
        linear programs. Input geometry and SciPy solver workspace are excluded.
        Limits produce unavailable proof; they do not select a cheaper proof.

    Raises
    ------
    ValueError
        A required limit is not positive, or an optional limit is neither
        positive nor None. Boolean values are not accepted as integer limits.
    """

    maximum_cells: int = 100_000
    maximum_linear_programs: int | None = None
    maximum_work_bytes: int | None = None

    def __post_init__(self) -> None:
        """Require positive non-Boolean limits, or None for optional controls."""
        if (
            isinstance(self.maximum_cells, bool)
            or not isinstance(self.maximum_cells, int)
            or self.maximum_cells < 1
        ):
            raise ValueError("maximum_cells must be a positive integer")
        for name in ("maximum_linear_programs", "maximum_work_bytes"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer or None")
