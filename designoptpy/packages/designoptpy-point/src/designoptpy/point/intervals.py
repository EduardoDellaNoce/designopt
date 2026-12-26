# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Scalar intervals and Hessian eigenvalue bounds on a box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Interval arithmetic encloses all results for independent choices of the operands.
The same variable in different operands can widen the enclosure. For example,
``x * x`` can include negative values when ``x`` crosses zero. The power ``x**2``
keeps the dependency and gives a nonnegative range.

Basic arithmetic assumes binary64 operations with gradual underflow. Each operation
rounds to the nearest representable value. Moving each extreme one representable
step outward then covers the exact result, even if a product rounded to zero.
This argument does not apply to a library approximation of an elementary function.

For a twice continuously differentiable function, the Hessian is symmetric.
Each row defines an interval centered at its diagonal entry. The radius is the
sum of the absolute values of its off-diagonal entries. By Gershgorin's theorem,
each eigenvalue lies in at least one of these intervals. The caller must enclose
each entry over the entire box. Sampling the Hessian at the center can miss
curvature elsewhere.

Examples
--------
>>> x = Interval(-1, 2)
>>> # The second derivative of x**4 - x**2 is 12*x**2 - 2.
>>> curvature = hessian_eigenvalue_bounds([[12 * x**2 - 2]])
>>> curvature.bound_rigorous and curvature.lower <= -2 and curvature.upper >= 46
True
>>> estimate, = estimate_hessian_bounds(lambda p: p[:, 0]**4 - p[:, 0]**2, [-1], [2])
>>> estimate.lower > 0 and not estimate.bound_rigorous
True
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import inf, isfinite, nextafter

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, as_float_array, as_vector
from designoptpy.core.numdiff import hessian
from designoptpy.core.validation import validate_integer


def _scalar(value: float) -> float:
    """Reject silent rounding of constants before any interval operation."""
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError("An interval requires real scalar operands.")
    try:
        scalar = float(value)
    except OverflowError as error:
        raise ValueError("An interval operand exceeds the binary64 range.") from error
    if isinstance(value, (int, np.integer)):
        value = int(value)
    if scalar != value:
        raise ValueError("An interval operand must be exactly representable in binary64.")
    return scalar


@dataclass(frozen=True, slots=True)
class Interval:
    """A closed scalar interval with an enclosure guarantee.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The operators ``+``, ``-``, ``*`` and ``/`` accept intervals and real scalars.
    Integer powers use repeated squaring. The zeroth power is the constant polynomial
    one. Fractional powers use endpoint estimates on nonnegative bases. A negative
    power requires an interval that excludes zero.

    Attributes
    ----------
    lower, upper : float
        Ordered endpoints. A division by an interval containing zero, a domain error
        or overflow gives the unavailable range ``[-inf, inf]``.
    bound_rigorous : bool, default=True
        Keyword-only. True asserts a finite enclosure. A false input flag propagates
        through all operations. Infinite endpoints, fractional powers and elementary
        function estimates always clear the flag.

    Raises
    ------
    TypeError
        An operand is not a real scalar or interval, or the flag is not Boolean.
    ValueError
        Endpoints are reversed, an operand cannot be represented exactly in binary64,
        or an exponent is nonfinite.
    """

    lower: float
    upper: float
    bound_rigorous: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        """Store Python floats so arithmetic uses binary64 even for integer inputs."""
        lower, upper = _scalar(self.lower), _scalar(self.upper)
        if lower > upper or lower == inf or upper == -inf:
            raise ValueError("Interval endpoints must satisfy lower <= upper and span real values.")
        if not isinstance(self.bound_rigorous, bool):
            raise TypeError("bound_rigorous must be bool.")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        if not (isfinite(lower) and isfinite(upper)):
            object.__setattr__(self, "bound_rigorous", False)

    def __neg__(self) -> Interval:
        return Interval(-self.upper, -self.lower, bound_rigorous=self.bound_rigorous)

    def __add__(self, other: Interval | float) -> Interval:
        right = _interval(other)
        return _outward(
            self.lower + right.lower,
            self.upper + right.upper,
            self.bound_rigorous and right.bound_rigorous,
        )

    __radd__ = __add__

    def __sub__(self, other: Interval | float) -> Interval:
        return self + (-_interval(other))

    def __rsub__(self, other: float) -> Interval:
        return -self + other

    def __mul__(self, other: Interval | float) -> Interval:
        right = _interval(other)
        products = (
            self.lower * right.lower,
            self.lower * right.upper,
            self.upper * right.lower,
            self.upper * right.upper,
        )
        return _outward(min(products), max(products), self.bound_rigorous and right.bound_rigorous)

    __rmul__ = __mul__

    def __truediv__(self, other: Interval | float) -> Interval:
        right = _interval(other)
        if right.lower <= 0 <= right.upper:
            return _UNAVAILABLE
        quotients = (
            self.lower / right.lower,
            self.lower / right.upper,
            self.upper / right.lower,
            self.upper / right.upper,
        )
        return _outward(
            min(quotients), max(quotients), self.bound_rigorous and right.bound_rigorous
        )

    def __rtruediv__(self, other: float) -> Interval:
        return _interval(other) / self

    def __pow__(self, exponent: float) -> Interval:
        power = _scalar(exponent)
        if not isfinite(power):
            raise ValueError("exponent must be finite.")
        if not (isfinite(self.lower) and isfinite(self.upper)):
            return _UNAVAILABLE
        if power < 0:
            return 1 / (self ** (-power))
        if not power.is_integer():
            if self.lower < 0:
                return _UNAVAILABLE
            try:
                return _outward(self.lower**power, self.upper**power, False)
            except OverflowError:
                return _UNAVAILABLE
        if power == 0:
            return Interval(1, 1, bound_rigorous=self.bound_rigorous)
        factor = self
        result: Interval | None = None
        remaining = int(power)
        while remaining:
            if remaining % 2:
                result = factor if result is None else result * factor
            remaining //= 2
            if remaining:
                left, right = factor.lower, factor.upper
                low = 0.0 if left <= 0 <= right else min(left * left, right * right)
                high = max(left * left, right * right)
                if not isfinite(nextafter(high, inf)):
                    return _UNAVAILABLE
                factor = Interval(
                    max(0.0, nextafter(low, -inf)),
                    nextafter(high, inf),
                    bound_rigorous=self.bound_rigorous,
                )
        assert result is not None
        if power % 2 == 0 and isfinite(result.upper):
            return Interval(
                max(0.0, result.lower), result.upper, bound_rigorous=result.bound_rigorous
            )
        return result

    def exp(self) -> Interval:
        """Return an estimated exponential range as an Interval."""
        try:
            return _outward(math.exp(self.lower), math.exp(self.upper), False)
        except OverflowError:
            return _UNAVAILABLE

    def log(self) -> Interval:
        """Return an estimated natural logarithm range for a positive interval."""
        if self.lower <= 0:
            return _UNAVAILABLE
        return _outward(math.log(self.lower), math.log(self.upper), False)

    def sin(self) -> Interval:
        """Return an estimated sine range for angles in radians."""
        return self._wave(math.sin, 1)

    def cos(self) -> Interval:
        """Return an estimated cosine range for angles in radians."""
        return self._wave(math.cos, 0)

    def tan(self) -> Interval:
        """Return an estimated tangent range in radians, unavailable across a possible pole."""
        if self._contains_phase(1, 2):
            return _UNAVAILABLE
        return _outward(math.tan(self.lower), math.tan(self.upper), False)

    def _wave(self, function: Callable[[float], float], peak: int) -> Interval:
        """Include interior extrema even when the endpoint values coincide."""
        if not (isfinite(self.lower) and isfinite(self.upper)):
            return _UNAVAILABLE
        left, right = function(self.lower), function(self.upper)
        low = -1.0 if self._contains_phase(peak + 2, 4) else nextafter(min(left, right), -inf)
        high = 1.0 if self._contains_phase(peak, 4) else nextafter(max(left, right), inf)
        return Interval(max(-1.0, low), min(1.0, high), bound_rigorous=False)

    def _contains_phase(self, offset: int, period: int) -> bool:
        """Test for an integer repeat in quarter turns, allowing for rounding of pi."""
        repeats = (self / _QUARTER_TURN - offset) / period
        if not (isfinite(repeats.lower) and isfinite(repeats.upper)):
            return True
        return math.ceil(repeats.lower) <= math.floor(repeats.upper)


_UNAVAILABLE = Interval(-inf, inf)
_QUARTER_TURN = Interval(nextafter(math.pi / 2, -inf), nextafter(math.pi / 2, inf))


def _interval(value: Interval | float) -> Interval:
    """Regard a scalar as a singleton."""
    return value if isinstance(value, Interval) else Interval(value, value)


def _outward(lower: float, upper: float, rigorous: bool) -> Interval:
    """Widen both ends or discard the range if an endpoint is unavailable."""
    low, high = nextafter(lower, -inf), nextafter(upper, inf)
    if not (isfinite(low) and isfinite(high)) or low > high:
        return _UNAVAILABLE
    return Interval(low, high, bound_rigorous=rigorous)


@dataclass(frozen=True, slots=True)
class HessianBounds:
    """Limits on the eigenvalues of one symmetric Hessian.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    lower, upper : float
        Lower and upper eigenvalue limits. The pair ``(-inf, inf)`` means unavailable.
    bound_rigorous : bool
        True when all input intervals carry a guarantee and the finite limits
        follow by outward rounding. Estimates cannot certify convexity or pruning.
    """

    lower: float
    upper: float
    bound_rigorous: bool


_NO_CURVATURE = HessianBounds(-inf, inf, False)


def hessian_eigenvalue_bounds(
    hessian: Sequence[Sequence[Interval]], *, dimension: int | None = None
) -> HessianBounds:
    """Bound all eigenvalues of a symmetric interval Hessian by Gershgorin's theorem.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    hessian : sequence of sequences of Interval
        Nonempty square matrix. Each entry must cover its second partial derivative
        over the entire box. Symmetric entries must overlap.
    dimension : int | None, default=None
        Expected positive number of rows. None uses the supplied matrix size.

    Returns
    -------
    HessianBounds
        Eigenvalue limits for all Hessians enclosed by the matrix.

    Raises
    ------
    TypeError
        The dimension is not an integer or an entry is not an Interval.
    ValueError
        The dimension, shape or symmetric entries are inconsistent.
    """
    size = (
        len(hessian) if dimension is None else validate_integer(dimension, "dimension", minimum=1)
    )
    if not size or len(hessian) != size or any(len(row) != size for row in hessian):
        raise ValueError(f"hessian must be a nonempty square matrix of dimension {size}.")
    if any(not isinstance(value, Interval) for row in hessian for value in row):
        raise TypeError("Each hessian entry must be an Interval.")
    if any(not (isfinite(x.lower) and isfinite(x.upper)) for row in hessian for x in row):
        return _NO_CURVATURE

    rigorous = True
    lower, upper = inf, -inf
    for i, row in enumerate(hessian):
        diagonal = row[i]
        low, high = diagonal.lower, diagonal.upper
        for j, entry in enumerate(row):
            rigorous = rigorous and entry.bound_rigorous
            if i == j:
                continue
            # Symmetry permits the intersection of the two supplied ranges.
            mirror = hessian[j][i]
            left = max(entry.lower, mirror.lower)
            right = min(entry.upper, mirror.upper)
            if left > right:
                raise ValueError(f"Symmetric hessian entries at ({i}, {j}) must overlap.")
            radius = max(abs(left), abs(right))
            if radius:
                low = nextafter(low - radius, -inf)
                high = nextafter(high + radius, inf)
        lower = min(lower, low)
        upper = max(upper, high)
    if not (isfinite(lower) and isfinite(upper)):
        return _NO_CURVATURE
    return HessianBounds(lower, upper, rigorous)


def estimate_hessian_bounds(
    values: Callable[[FloatArray], FloatArray], lower: ArrayLike, upper: ArrayLike
) -> tuple[HessianBounds, ...]:
    """Estimate Hessian eigenvalue ranges from finite differences at the box center.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    values : callable
        Receives one batch of design rows with shape (n, d) and returns real values
        of shape (n,) or (n, m). Supply the solver's counted callbacks to charge these
        rows to its evaluation budget. Callback errors propagate.
    lower, upper : array_like, shape (d,)
        Finite ordered bounds with d positive. Fixed coordinates have zero Hessian
        rows and columns in the estimate.

    Returns
    -------
    tuple of HessianBounds
        One estimate per output column. A nonfinite output makes its estimate
        unavailable. An overflowing difference quotient can invalidate the whole batch.
        No estimate is rigorous.

    Raises
    ------
    ValueError
        The box or response shape is invalid, or the box cannot hold distinct
        finite-difference points for a free coordinate.
    """
    left = as_vector(lower, name="lower")
    right = as_vector(upper, name="upper", size=left.size)
    if left.size == 0 or np.any(left > right):
        raise ValueError("The box must be nonempty with lower <= upper.")
    with np.errstate(under="ignore"):
        center = np.clip(left / 2 + right / 2, left, right)

    available: BoolArray | None = None

    def evaluate(points: FloatArray) -> FloatArray:
        """Isolate failed columns so they cannot affect the other differences."""
        nonlocal available
        responses = as_float_array(values(points), name="values")
        if responses.ndim == 1:
            responses = responses[:, None]
        if responses.ndim != 2 or responses.shape[0] != len(points) or responses.shape[1] == 0:
            raise ValueError("values must return one row per point and at least one column.")
        available = np.all(np.isfinite(responses), axis=0)
        return np.where(available, responses, 0.0)

    if np.array_equal(left, right):
        evaluate(center[None, :])
        assert available is not None
        return tuple(
            HessianBounds(0.0, 0.0, False) if valid else _NO_CURVATURE for valid in available
        )
    try:
        derivatives = hessian(
            evaluate,
            center[None, :],
            lower_bound=left,
            upper_bound=right,
            retain_evaluation_trace=False,
        )
    except (ValueError, ArithmeticError):
        if available is None:
            raise
        return (_NO_CURVATURE,) * len(available)

    assert available is not None and not isinstance(derivatives, tuple)
    results: list[HessianBounds] = []
    for valid, matrix in zip(available, derivatives.values[0], strict=True):
        if not valid:
            results.append(_NO_CURVATURE)
            continue
        entries = [[Interval(x, x, bound_rigorous=False) for x in row] for row in matrix]
        results.append(hessian_eigenvalue_bounds(entries))
    return tuple(results)
