# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Multi-objective test functions with known Pareto fronts.

Position variables control the tradeoff between objectives. Distance variables
move the design away from the reference front. The Pareto front contains the
objective vectors that no other attainable vector improves in one objective
without worsening another. All objectives here are minimized.

On a disconnected front, setting the distance cost to its minimum can still
give dominated points. For ZDT3 and DTLZ7, a coordinate u must set a new
record for the reduction of the last objective. Each interval ends at a local
maximum of this reduction. The next interval starts just after the previous
record is matched. The interval boundaries below solve those scalar equations
to floating-point precision.
"""

from __future__ import annotations

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.validation import validate_integer
from designoptpy.point.problem import as_points


def zdt(points: FloatArray, *, number: int = 1) -> FloatArray:
    """Evaluate a Zitzler-Deb-Thiele (ZDT) two-objective problem.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Zitzler, Deb and Thiele (2000), *Comparison of Multiobjective Evolutionary
    Algorithms*, defines the problems and fronts. Zero distance variables give
    the front candidates for the continuous problems. ZDT5 needs all ones in
    the trailing bit groups.

    Parameters
    ----------
    points : ndarray of shape (samples, n)
        Design rows with at least two variables in [0, 1]. ZDT4 allows [-5, 5]
        after the first coordinate. ZDT5 takes 80 bits, a group of 30 followed
        by ten groups of five.
    number : int
        Problem 1 to 6. The published continuous sizes are 30 variables for
        problems 1 to 3 and 10 for 4 and 6.

    Returns
    -------
    ndarray of shape (samples, 2)
        Objective rows.

    Raises
    ------
    TypeError
        The number is not an integer.
    ValueError
        The problem number, points or dimensions are outside the stated domain.
    """
    number = validate_integer(number, "number", minimum=1)
    if number > 6:
        raise ValueError("number must be in [1, 6]")
    x = as_points(points)
    if number == 5:
        if x.shape[1] != 80 or np.any((x != 0) & (x != 1)):
            raise ValueError("ZDT5 requires 80 binary variables")
        first = 1 + x[:, :30].sum(axis=1)
        ones = x[:, 30:].reshape(len(x), 10, 5).sum(axis=2)
        distance = np.where(ones == 5, 1, 2 + ones).sum(axis=1)
        return np.column_stack((first, distance / first))

    if x.shape[1] < 2 or np.any((x[:, 0] < 0) | (x[:, 0] > 1)):
        raise ValueError("ZDT requires at least two variables and the first in [0, 1]")
    first, tail = x[:, 0], x[:, 1:]
    if number == 4:
        if np.any(np.abs(tail) > 5):
            raise ValueError("ZDT4 distance variables must lie in [-5, 5]")
        distance = 1 + np.sum(tail**2 + 10 * (1 - np.cos(4 * np.pi * tail)), axis=1)
    else:
        if np.any((tail < 0) | (tail > 1)):
            raise ValueError("ZDT distance variables must lie in [0, 1]")
        if number == 6:
            first = 1 - np.exp(-4 * first) * np.sin(6 * np.pi * first) ** 6
            distance = 1 + 9 * np.mean(tail, axis=1) ** 0.25
        else:
            distance = 1 + 9 * np.mean(tail, axis=1)
    if number in (2, 6):
        second = distance * (1 - (first / distance) ** 2)
    else:
        second = distance * (1 - np.sqrt(first / distance))
        if number == 3:
            second -= first * np.sin(10 * np.pi * first)
    return np.column_stack((first, second))


def _products(factors: FloatArray, complements: FloatArray) -> FloatArray:
    """Build the objectives from a shortening prefix and its next complementary factor."""
    ones = np.ones((len(factors), 1))
    prefixes = np.cumprod(np.column_stack((ones, factors)), axis=1)
    return prefixes[:, ::-1] * np.column_stack((ones, complements[:, ::-1]))


def _sphere(position: FloatArray) -> FloatArray:
    """Map quarter-turns to the positive unit sphere, keeping axis endpoints exact."""
    angles = position * (np.pi / 2)
    return _products(np.where(position == 1, 0, np.cos(angles)), np.sin(angles))


def dtlz(points: FloatArray, *, number: int = 2, objectives: int = 3) -> FloatArray:
    """Evaluate a Deb-Thiele-Laumanns-Zitzler (DTLZ) problem.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Deb et al. (2002), *Scalable Multi-Objective Optimization Test Problems*,
    defines the seven functions. The first M-1 coordinates set the position.
    The distance term is smallest at 0.5 in the other coordinates for DTLZ1
    to DTLZ5 and at zero for DTLZ6 and DTLZ7.

    Parameters
    ----------
    points : ndarray of shape (samples, n)
        Variables in [0, 1], with n >= M.
    number : int
        Problem 1 to 7. DTLZ4 uses exponent 100.
    objectives : int
        Number M of objectives, at least two.

    Returns
    -------
    ndarray of shape (samples, M)
        Objective rows.

    Raises
    ------
    TypeError
        The problem number or objective count is not an integer.
    ValueError
        An input is outside the stated domain.
    """
    number = validate_integer(number, "number", minimum=1)
    objectives = validate_integer(objectives, "objectives", minimum=2)
    if number > 7:
        raise ValueError("number must be in [1, 7]")
    x = as_points(points)
    if x.shape[1] < objectives or np.any((x < 0) | (x > 1)):
        raise ValueError("DTLZ needs at least as many variables in [0, 1] as objectives")
    position, tail = x[:, : objectives - 1], x[:, objectives - 1 :]
    if number == 7:
        distance = 1 + 9 * np.mean(tail, axis=1)
        reduction = position * (1 + np.sin(3 * np.pi * position))
        return np.column_stack((position, (1 + distance) * objectives - np.sum(reduction, axis=1)))
    if number in (1, 3):
        offset = tail - 0.5
        cost: FloatArray = 100 * np.sum(
            offset**2 + 2 * np.sin(10 * np.pi * offset) ** 2, axis=1, keepdims=True
        )
    elif number == 6:
        cost = np.sum(tail**0.1, axis=1, keepdims=True)
    else:
        cost = np.sum((tail - 0.5) ** 2, axis=1, keepdims=True)
    if number == 1:
        return (1 + cost) * 0.5 * _products(position, 1 - position)
    if number == 4:
        position = position**100
    if number in (5, 6):
        remaining = (0.5 + cost * position[:, 1:]) / (1 + cost)
        position = np.column_stack((position[:, 0], remaining))
    return (1 + cost) * _sphere(position)


def wfg(
    points: FloatArray,
    *,
    number: int = 4,
    objectives: int = 3,
    position_variables: int | None = None,
) -> FloatArray:
    """Evaluate Walking Fish Group (WFG) problem 4 or 5.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Huband et al. (2006), *A Review of Multiobjective Test Problems and a
    Scalable Test Problem Toolkit*, defines a multimodal shift for WFG4 and
    a deceptive shift for WFG5. Both reach the same scaled sphere when each
    distance variable is 0.35 of its upper bound.

    Parameters
    ----------
    points : ndarray of shape (samples, n)
        Coordinate i lies in [0, 2i] with indices starting at one.
    number : int
        Problem 4 or 5.
    objectives : int
        Number M of objectives, at least two.
    position_variables : int or None
        Positive multiple of M-1 below n. None selects M-1.

    Returns
    -------
    ndarray of shape (samples, M)
        Objective rows.

    Raises
    ------
    TypeError
        A number or count is not an integer.
    ValueError
        An input is outside the stated domain.
    """
    number = validate_integer(number, "number")
    objectives = validate_integer(objectives, "objectives", minimum=2)
    if number not in (4, 5):
        raise ValueError("number must be 4 or 5")
    groups = objectives - 1
    k = (
        groups
        if position_variables is None
        else validate_integer(position_variables, "position_variables", minimum=1)
    )
    x = as_points(points)
    if k >= x.shape[1] or k % groups:
        raise ValueError("position_variables must be a multiple of M-1 below the design width")
    normalized = x / (2 * np.arange(1, x.shape[1] + 1))
    if np.any((normalized < 0) | (normalized > 1)):
        raise ValueError("WFG variable i must lie in [0, 2i]")
    deviation = np.abs(normalized - 0.35)
    span = np.where(normalized < 0.35, 0.35, 0.65)
    if number == 4:
        relative = deviation / span
        shifted = (2 * np.sin(30.5 * np.pi * relative) ** 2 + 10 * relative**2) / 12
    else:
        # The central well reaches 1 at each shoulder, then falls to 0.05 at the box.
        shifted = np.where(
            deviation <= 0.001, deviation / 0.001, 1 - 0.95 * (deviation - 0.001) / (span - 0.001)
        )
    position = shifted[:, :k].reshape(len(x), groups, k // groups).mean(axis=2)
    distance: FloatArray = shifted[:, k:].mean(axis=1, keepdims=True)
    return distance + 2 * np.arange(1, objectives + 1) * _sphere(1 - position)


def pareto_reference_front(name: str, parameters: FloatArray) -> FloatArray:
    """Map normalized positions to closed-form reference objectives.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The formulas follow :func:`zdt`, :func:`dtlz` and :func:`wfg`. DTLZ5 and DTLZ6
    return only the zero-cost curve. For more than three objectives the front
    also includes points outside that curve (Ishibuchi et al., 2016, section II).

    Parameters
    ----------
    name : str
        "ZDT1" to "ZDT6", "DTLZ1" to "DTLZ7", "WFG4" or "WFG5".
    parameters : ndarray of shape (samples, M-1)
        Position rows in [0, 1] for M objectives. ZDT needs one column.
        ZDT5 uses the number of set bits in its first group (0 to 30) instead.
        DTLZ4 uses the position before the exponent. For DTLZ5 and DTLZ6 only
        the first coordinate changes the tradeoff. WFG uses positions after
        the shift and group reduction.

    Returns
    -------
    ndarray of shape (samples, M)
        Reference objectives. For ZDT3, valid intervals are approximately
        [0, 0.08300], (0.18223, 0.25776], (0.40931, 0.45388], (0.61840, 0.65251]
        and (0.82333, 0.85183]. For DTLZ7 each position must lie in [0, 0.25141]
        or (0.63163, 0.85940]. The check uses full precision.

    Raises
    ------
    ValueError
        The name is unknown, the parameters are invalid or a point lies in a gap.
    """
    p = as_points(parameters, name="parameters")
    if p.shape[1] == 0:
        raise ValueError("parameters need at least one column")
    if name.startswith("ZDT") and p.shape[1] != 1:
        raise ValueError("ZDT needs one parameter per row")
    u = p[:, 0]
    if name == "ZDT5":
        if np.any((u < 0) | (u > 30) | (u != np.floor(u))):
            raise ValueError("ZDT5 needs an integer bit count in [0, 30]")
        return np.column_stack((1 + u, 10 / (1 + u)))
    if np.any((p < 0) | (p > 1)):
        raise ValueError("parameters must lie in [0, 1]")
    if name in ("ZDT1", "ZDT4"):
        return np.column_stack((u, 1 - np.sqrt(u)))
    if name in ("ZDT2", "ZDT6"):
        first = 1 - np.exp(-4 * u) * np.sin(6 * np.pi * u) ** 6 if name == "ZDT6" else u
        return np.column_stack((first, 1 - first**2))
    if name == "ZDT3":
        valid = u <= 0.08300153492691165
        for left, right in (
            (0.1822287280293998, 0.2577623633878302),
            (0.4093136748086569, 0.4538821040888302),
            (0.6183967944392658, 0.6525117038046626),
            (0.8233317983266327, 0.851832865436414),
        ):
            valid |= (u > left) & (u <= right)
        if not np.all(valid):
            raise ValueError("a position lies in a gap of the ZDT3 front")
        return np.column_stack((u, 1 - np.sqrt(u) - u * np.sin(10 * np.pi * u)))
    if name == "DTLZ1":
        return 0.5 * _products(p, 1 - p)
    if name in ("DTLZ2", "DTLZ3"):
        return _sphere(p)
    if name == "DTLZ4":
        return _sphere(p**100)
    if name in ("DTLZ5", "DTLZ6"):
        return _sphere(np.column_stack((u, np.full_like(p[:, 1:], 0.5))))
    if name == "DTLZ7":
        valid = (p <= 0.2514118360889171) | ((p > 0.6316265307000614) & (p <= 0.8594008566447239))
        if not np.all(valid):
            raise ValueError("a position lies in a gap of the DTLZ7 front")
        reduction = p * (1 + np.sin(3 * np.pi * p))
        return np.column_stack((p, 2 * (p.shape[1] + 1) - np.sum(reduction, axis=1)))
    if name in ("WFG4", "WFG5"):
        return 2 * np.arange(1, p.shape[1] + 2) * _sphere(1 - p)
    raise ValueError(f"unknown reference front {name!r}")
