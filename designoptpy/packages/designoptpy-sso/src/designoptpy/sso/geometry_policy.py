# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bound the work of geometry comparisons, and report geometry that is unavailable.

Solution space optimization (SSO) compares candidate regions, for example to test convergence
or containment. A comparison describes each region in normalized domain coordinates: a box by its
corners, a convex region by its vertices, a corner-removal region by its exposed faces. It then
compares the descriptions, for convex geometry with linear programs. This work can grow
combinatorially with the dimension.

:class:`GeometryWorkPolicy` sets limits on this work. A comparison checks its limits before it
enumerates or builds the linear programs. A limit never selects a cheaper, weaker proof: a
comparison that would exceed a limit reports the geometry as unavailable
(:class:`GeometryUnavailableError`, :class:`GeometryEvidence`). An unavailable comparison is
never reported as zero change.
"""

import math
from dataclasses import dataclass
from numbers import Real


class GeometryUnavailableError(ValueError):
    """Report geometry that cannot be computed or certified.

    Invalid user inputs raise ordinary validation errors instead, so a caller can tell an
    unavailable proof from a wrong input.

    Parameters
    ----------
    message : str
        Description of the unavailable operation.
    status : str
        Reason, kept unchanged in the ``status`` attribute:

        - ``"work-limit"``: the work would exceed a work limit, such as a limit of
          :class:`GeometryWorkPolicy` or a ``maximum_candidates`` cap.
        - ``"arithmetic-unavailable"``: a value is outside the floating-point range, or a
          Qhull or distance computation of the geometry failed.
        - ``"membership-tolerance"``: a region with a positive membership tolerance cannot be
          certified from its nominal geometry.
        - ``"hull-consistency"``: the fit of a convex hull region failed in Qhull, or the hull
          facets disagree with the inside evidence.
    """

    def __init__(self, message: str, *, status: str) -> None:
        """Store the message and the status (see the class docstring)."""
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class GeometryEvidence:
    """Result of one geometry comparison; an unavailable comparison is not zero change.

    Attributes
    ----------
    change : float | None
        Normalized set change, or ``None`` when the comparison was unavailable.
    complete : bool
        Whether the change was computed and can support convergence.
    status : str
        ``"complete"``, or the status of the :class:`GeometryUnavailableError` that stopped
        the comparison.
    """

    change: float | None
    complete: bool
    status: str


@dataclass(frozen=True, slots=True)
class GeometryWorkPolicy:
    """Work limits, rounding, and solver tolerance of geometry comparisons.

    A geometry cell is a product of coordinate intervals that a comparison enumerates to compare
    region membership. A limit that a comparison would exceed makes the comparison unavailable
    (see the module docstring).

    Parameters
    ----------
    maximum_cells : int, default=100000
        Positive cap on the cells that one comparison enumerates: corner partition cells and
        points, and the corners of a box compared with convex geometry.
    maximum_linear_programs : int | None, default=None
        Positive cap on the convex-distance solves of one comparison. A symmetric comparison
        counts both directed solves. ``None`` sets no cap.
    precision_digits : int, default=12
        Decimal places, from 0 to 15, to which every comparison description is rounded in
        normalized domain coordinates: box endpoints, convex vertices, and corner faces.
    maximum_combinations : int, default=1000000
        Positive cap on the plane-intersection candidates of one planar reconstruction.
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
    which use their own ``redundancy_margin``. The containment allowance follows the solver
    tolerance, because the allowance exists to absorb solver error: a solve at tolerance ``t``
    can report a boundary vertex at a distance of order ``t``. The lower end of the domain is
    the smallest feasibility tolerance that the HiGHS solver of SciPy accepts. Above ``1e-3``,
    a containment claim would admit vertices a thousandth of a domain width outside the
    container.
    """

    maximum_cells: int = 100_000
    maximum_linear_programs: int | None = None
    precision_digits: int = 12
    maximum_combinations: int = 1_000_000
    linear_program_tolerance: float = 1e-9

    def __post_init__(self) -> None:
        """Check the field domains and store the tolerance as a built-in float."""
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
