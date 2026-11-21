# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Limit geometry enumeration and optional convex comparison solve work.

Read-only policies carry a positive integer limit for each comparison, its rounding precision,
and the solver tolerance of its convex comparisons.
Comparisons check cell and combination limits before enumeration. The optional solve limit
applies before linear-program construction. None leaves that limit disabled.
"""

import math
from dataclasses import dataclass
from numbers import Real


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
    linear_program_tolerance : float, default=1e-9
        Real tolerance in ``[1e-10, 1e-3]``, in normalized domain units. It sets the
        feasibility and optimality (dual feasibility) tolerances of every convex-distance
        linear program of :func:`~designoptpy.sso.regions.geometry_change`,
        :func:`~designoptpy.sso.regions.geometry_change_evidence`, and
        :func:`~designoptpy.sso.regions.geometry_is_subset`. It is also the containment
        allowance of ``geometry_is_subset`` for convex geometry: a proposed vertex is contained
        when its infinity-norm distance to the container is at most this value.

    Raises
    ------
    ValueError
        A required limit is not positive, an optional limit is neither positive nor None,
        ``precision_digits`` is not an integer from 0 to 15, or ``linear_program_tolerance`` is
        not a real number in ``[1e-10, 1e-3]``. Boolean values are not accepted as integer
        limits or as the tolerance.

    Notes
    -----
    Rounding gives every description path one resolution. Rows that differ only by
    floating-point error then become one row, so equal sets compare as zero change. A
    movement smaller than about ``0.5 * 10**-precision_digits`` of a domain width can round to
    zero. Fifteen digits is the largest count that a float64 value in ``[0, 1]`` resolves.

    ``linear_program_tolerance`` does not change the metric, the box-to-box comparisons (rounded
    endpoints without a tolerance), the corner comparisons, or the planar redundancy proofs,
    which use their own ``redundancy_margin``. The default keeps every earlier result. The
    containment allowance follows the solver tolerance, because the allowance exists to absorb
    solver error: a solve at tolerance ``t`` can report a boundary vertex at a distance of order
    ``t``. The lower end of the domain is the smallest feasibility tolerance that the HiGHS
    solver of SciPy accepts. Above ``1e-3`` a containment claim would admit vertices a
    thousandth of a domain width outside the container.
    """

    maximum_cells: int = 100_000
    maximum_linear_programs: int | None = None
    precision_digits: int = 12
    maximum_combinations: int = 1_000_000
    linear_program_tolerance: float = 1e-9

    def __post_init__(self) -> None:
        """Require positive non-Boolean limits, or None for optional controls.

        No call-time inputs.

        The method reads ``maximum_cells``, ``maximum_combinations``,
        ``maximum_linear_programs``, ``precision_digits``, and ``linear_program_tolerance``.
        Required caps are positive non-Boolean integers. The solve cap may be None. Precision
        is a non-Boolean integer from 0 through 15. The tolerance is a non-Boolean real number
        in ``[1e-10, 1e-3]``, stored as a built-in float. These controls limit certification work
        without turning unavailable geometry into zero change.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            A limit, the precision, or the tolerance is outside its domain; see the class
            documentation.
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
        # The annotation admits any value, because a caller can pass a value of another type.
        tolerance: object = self.linear_program_tolerance
        message = "linear_program_tolerance must lie in [1e-10, 1e-3]"
        if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
            raise ValueError(message)
        tolerance = float(tolerance)
        if not math.isfinite(tolerance) or not 1e-10 <= tolerance <= 1e-3:
            raise ValueError(message)
        object.__setattr__(self, "linear_program_tolerance", tolerance)
