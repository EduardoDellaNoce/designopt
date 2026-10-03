"""Calculate truss products and ratios without avoidable intermediate overflow.

Represent each value as a binary mantissa (scaled significant digits) multiplied by a power of
two. Combine mantissas separately from their exponents before combining material factors.
Reconstruct only the final quantity and reject nonzero results outside float64 range.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.core.arrays import FloatArray, as_float_array


def positive_product_quotient(
    numerators: tuple[object, ...],
    denominators: tuple[object, ...] = (),
    *,
    name: str,
    allow_zero: bool = False,
) -> FloatArray:
    """Compute products/quotients of nonnegative factors using binary exponents.

    NumPy matches shapes from their trailing axes and expands axes of length one. This is
    broadcasting; a length-one axis is a singleton dimension. Broadcasting pairs each sample
    with its corresponding factors without requiring repeated input arrays.

    Parameters
    ----------
    numerators, denominators : tuple of array-like
        Real finite factors whose shapes NumPy can expand to a common shape by repeating
        size-one axes. Denominators are positive; numerators are positive unless allow_zero
        is True.
    name : str
        Physical quantity named in a range/domain diagnostic.
    allow_zero : bool
        Allow genuine zero numerators, preserving exact zero demands.

    Returns
    -------
    ndarray
        Product of expanded numerator factors divided by the denominator product.
        Intermediate products cannot overflow merely because the final quantity is
        representable.

    Raises
    ------
    ValueError
        A factor violates its domain or a nonzero result is outside float64 range.

    Notes
    -----
    Split each factor into a binary mantissa (scaled significant digits) and an exponent (power
    of two). Combine mantissas while adding or subtracting exponents, then reconstruct the
    result with ldexp. Preserve genuine zero numerators when allow_zero is true.
    """
    factors = [as_float_array(value, name=name) for value in (*numerators, *denominators)]
    if not factors:
        raise ValueError(f"{name} requires at least one factor")
    factors = list(np.broadcast_arrays(*factors))
    mantissa = np.ones_like(factors[0])
    exponent = np.zeros(factors[0].shape, dtype=np.int64)
    zero = np.zeros(factors[0].shape, dtype=bool)
    for index, factor in enumerate(factors):
        denominator = index >= len(numerators)
        if (
            not np.all(np.isfinite(factor))
            or np.any(factor < 0.0)
            or (np.any(factor == 0.0) and (denominator or not allow_zero))
        ):
            raise ValueError(f"{name} factors must be finite and positive")
        if not denominator:
            zero |= factor == 0.0
        fraction, power = np.frexp(np.where(factor == 0.0, 1.0, factor))
        mantissa = mantissa / fraction if denominator else mantissa * fraction
        exponent += -power if denominator else power
        mantissa, adjustment = np.frexp(mantissa)
        exponent += adjustment
    # Some supported NumPy platforms expose ldexp only with a 32-bit exponent.
    # Clip the accumulated exponent instead of wrapping its integer value.
    # This preserves overflow or underflow detection; restore genuine zeros below.
    exponent_limits = np.iinfo(np.int32)
    reconstruction_exponent = np.clip(exponent, exponent_limits.min, exponent_limits.max).astype(
        np.int32
    )
    with np.errstate(over="ignore", under="ignore"):
        result = np.ldexp(mantissa, reconstruction_exponent)
    result = np.where(zero, 0.0, result)
    if np.any(~np.isfinite(result)) or np.any((result == 0.0) & ~zero):
        raise ValueError(f"{name} numeric range is not representable")
    return np.asarray(result, dtype=np.float64)


def require_available_values(
    values: object,
    *,
    name: str,
    allow_absent: bool = False,
) -> FloatArray:
    """Validate produced real measures, optionally retaining absent -infinity.

    Parameters
    ----------
    values : array-like
        Produced measure or response matrix; its shape is retained.
    name : str
        Output quantity named in the diagnostic.
    allow_absent : bool
        Accept -infinity for explicitly unavailable measures; default False.

    Returns
    -------
    ndarray
        Real values whose available entries are all finite.

    Raises
    ------
    ValueError
        NaN, positive infinity, complex data, or an unsupported absent value occurs.

    Notes
    -----
    Convert values with the shared real-array validator. Accept negative infinity only when
    allow_absent explicitly marks missing measures; all available measures must remain finite.
    """
    array = as_float_array(values, name=name)
    valid = np.isfinite(array) | (allow_absent & np.isneginf(array))
    if not np.all(valid):
        raise ValueError(f"{name} available values must be finite")
    return array
