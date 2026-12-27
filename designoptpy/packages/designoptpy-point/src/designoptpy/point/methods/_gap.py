# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Conservative stopping tests for branch-and-bound and outer approximation.

The absolute and relative tolerances are independent. Compute both gaps from
the exact difference of the supplied floats. A rounded-down difference could
otherwise pass a tolerance just below the true gap.
"""

import math
from fractions import Fraction


def _round_up(value: Fraction) -> float | None:
    """Round toward positive infinity, leaving an overflow unavailable."""
    try:
        rounded = float(value)
    except OverflowError:
        return None
    if rounded < value:
        rounded = math.nextafter(rounded, math.inf)
    return rounded if math.isfinite(rounded) else None


def checked_gaps(upper: float, lower: float | None) -> tuple[float | None, float | None]:
    """Return absolute and relative gaps, or None without ordered finite bounds.

    The relative gap uses the magnitude of the incumbent cost, with a minimum
    scale of one. Each gap is unavailable if it exceeds the float range.
    """
    if lower is None or not math.isfinite(lower) or not math.isfinite(upper) or upper < lower:
        return None, None
    incumbent = Fraction(float(upper))
    gap = incumbent - Fraction(float(lower))
    return _round_up(gap), _round_up(gap / max(Fraction(1), abs(incumbent)))
