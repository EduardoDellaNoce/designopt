# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Limit geometry enumeration and optional convex comparison solve work.

Read-only policies carry a positive integer limit for each comparison and its rounding precision.
Comparisons check cell and combination limits before enumeration. The optional solve limit
applies before linear-program construction. None leaves that limit disabled.
"""

from dataclasses import dataclass


class GeometryUnavailableError(ValueError):
    """Report geometry that cannot be certified within the configured work budgets.

    Parameters
    ----------
    message : str
        Description of the unavailable operation.
    status : str
        ``work-limit``, ``arithmetic-unavailable``, ``membership-tolerance``, or
        ``hull-consistency``. Invalid user inputs use ordinary validation errors instead.
    """

    def __init__(self, message: str, *, status: str) -> None:
        """Initialize an unavailable-geometry error and its evidence status.

        Parameters
        ----------
        message : str
            Explanation of the unavailable geometry calculation.
        status : str
            Evidence token: work-limit, arithmetic-unavailable, membership-tolerance,
            or hull-consistency. The constructor stores the supplied token unchanged.

        Returns
        -------
        None
            No return value. Initialize the ValueError message and retain status for
            callers that distinguish unavailable proof from invalid user inputs.
        """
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
        ``complete``, ``work-limit``, ``arithmetic-unavailable``, ``membership-tolerance``, or
        ``hull-consistency``.
    """

    change: float | None
    complete: bool
    status: str


@dataclass(frozen=True, slots=True)
class GeometryWorkPolicy:
    """Bound geometry cells and optional convex comparison work, and set the comparison precision.

    Geometry cells are coordinate intervals and their multidimensional combinations used to compare
    region membership.

    Parameters
    ----------
    maximum_cells : int, default=100000
        Positive hard cap on a geometry comparison's cell enumeration. The cells are corner
        partition cells and points, and the corners of a box compared with convex geometry.
    maximum_linear_programs : int | None, default=None
        Optional cap on the total convex-distance solves for one comparison.
        A symmetric comparison counts both directed solves.
        Limits produce unavailable proof; they do not select a cheaper proof.
    precision_digits : int, default=12
        Decimal places, from 0 to 15, to which every comparison description is rounded in
        normalized domain coordinates: box endpoints, convex vertices, and corner faces.
    maximum_combinations : int, default=1000000
        Positive hard cap on the plane-intersection candidates of one planar reconstruction.

    Raises
    ------
    ValueError
        A required limit is not positive, an optional limit is neither positive nor None, or
        ``precision_digits`` is not an integer from 0 to 15. Boolean values are not accepted as
        integer limits.

    Notes
    -----
    Rounding gives every description path one resolution. Rows that differ only by
    floating-point error then become one row, so equal sets compare as zero change. A
    movement smaller than about ``0.5 * 10**-precision_digits`` of a domain width can round to
    zero. Fifteen digits is the largest count that a float64 value in ``[0, 1]`` resolves.
    """

    maximum_cells: int = 100_000
    maximum_linear_programs: int | None = None
    precision_digits: int = 12
    maximum_combinations: int = 1_000_000

    def __post_init__(self) -> None:
        """Require positive non-Boolean limits, or None for optional controls.

        No call-time inputs.

        The method reads ``maximum_cells``, ``maximum_combinations``,
        ``maximum_linear_programs``, and ``precision_digits``. Required caps are positive
        non-Boolean integers. The solve cap may be None. Precision is a non-Boolean integer
        from 0 through 15. These controls limit certification work without turning unavailable
        geometry into zero change.

        Returns
        -------
        None
            No return value.
        """
        for name in ("maximum_cells", "maximum_combinations"):
            limit = getattr(self, name)
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError(f"{name} must be a positive integer")
        value = self.maximum_linear_programs
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError("maximum_linear_programs must be a positive integer or None")
        digits = self.precision_digits
        if isinstance(digits, bool) or not isinstance(digits, int) or not 0 <= digits <= 15:
            raise ValueError("precision_digits must be an integer from 0 to 15")
