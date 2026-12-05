# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate bead travel time and simplified vehicle crash responses.

The module holds the physical models of three engineering examples: a bead that slides
down a curve, a two-variable crash, and a five-variable crash. Other examples use them:
``bead_slide_solution_spaces.py`` uses the bead slide, and ``crash_box_solution_space.py``,
``crash_score_landscape.py``, ``crash_point_optimization.py``, ``xray_session.py``, and
``xray_stored_data.py`` use the crash functions. Importing the module runs no simulation,
and the example draws no figure.

Run the module to solve the fastest-descent curve of a bead and compare two travel times::

    python engineering_applications.py            # records the run below RESULTS
    python engineering_applications.py --no-save  # writes no file

A recorded run writes its console output to a new
``RESULTS/engineering_applications/<timestamp>`` folder below the current folder and prints
that folder first. The script then prints the line
``brachistochrone <radius> <angle> <time>`` with the cycloid radius, its terminal angle, and
the travel time from the closed formula. It then prints
``sampled-polyline time``, the travel time along the sampled cycloid. On the default grid,
the two times agree to about six significant digits; a finer grid makes them agree better.
In an interactive session, call :func:`run` and inspect the returned solution and its
``evidence``.

Bead slide and the brachistochrone
----------------------------------
A bead starts at rest at the origin and slides without friction under constant gravity to an
endpoint a horizontal distance ``x`` away and a height ``y`` lower. The fastest path is the
brachistochrone. It is a cycloid: the curve that a point on a circle traces while the circle
rolls along a straight line. With radius ``r`` and angle ``theta``, the cycloid is
``x = r*(theta - sin(theta))`` and ``y = r*(1 - cos(theta))``.

:func:`solve_brachistochrone` eliminates the radius. The ratio of the two equations gives
``(theta - sin(theta))/(1 - cos(theta)) = x/y``. On ``0 < theta < 2*pi`` the left side
increases monotonically from 0 to infinity, so the equation has exactly one root there. With
``xs, ys`` the distances divided by their maximum, the solver finds the root of
``f(theta) = xs*v(theta) - ys*h(theta)``, with ``h = (theta - sin(theta))/theta**2`` and
``v = (1 - cos(theta))/theta**2``. The division by ``theta**2`` removes the false root at
zero. Then ``f(0) = xs/2 > 0`` and ``f(2*pi) = -ys/(2*pi) < 0``, so ``[0, 2*pi]`` is a
bracket: an interval with a sign change of ``f``. A positive ``f`` means that the angle lies
below the root. Brent's method (SciPy ``brentq``) keeps the bracket and takes a bisection
step when an interpolation step does not shrink the bracket enough. It therefore converges
for every continuous residual with a sign change, and it needs no initial guess.

The radius comes from the larger endpoint factor: ``r = x/(theta - sin(theta))`` when
``theta - sin(theta) >= 1 - cos(theta)``, else ``r = y/(1 - cos(theta))``. The smaller
factor goes to zero at one end of the bracket and would amplify its rounding error. An
independent check then compares the reconstructed endpoint with ``(x, y)``. The cycloid is
homogeneous in the endpoint: scaling ``x`` and ``y`` by ``c`` scales ``r`` by ``c`` and keeps
``theta``. A check relative to each distance therefore does not depend on the length unit.

Near ``theta = 0``, ``theta`` and ``sin(theta)`` are nearly equal, and their direct
difference loses leading digits. This loss is called cancellation. Below ``abs(theta) = 1``,
a Taylor series evaluates ``theta - sin(theta)`` instead, and the half-angle identity
``1 - cos(theta) = 2*sin(theta/2)**2`` evaluates the vertical factor. Both keep near-vertical
endpoints accurate.

Limits of the solve. Extreme aspect ratios leave a coordinate unresolved: double precision
cannot resolve the smaller coordinate to the default endpoint tolerance, so the endpoint
check fails. Some shallow endpoints fail from a ratio ``x/y`` of about ``1e12``, steep
endpoints fail from a ratio ``y/x`` of about ``6e14``, and every endpoint fails from about
``1e16``. The threshold depends on the endpoint, the root tolerances, and the endpoint
tolerance. For a shallow
endpoint with ``x/y`` beyond about ``2e32``, the computed ``f(2*pi)`` stays positive:
``sin(pi)`` is about ``1.2e-16`` instead of 0, so ``v(2*pi)`` is about ``7.6e-34`` instead
of 0. This range
includes every scaled vertical distance that underflows to zero. The bracket then has no
sign change, and Brent's method raises ``ValueError`` without evidence. For a steep endpoint
from ``y/x`` of about ``1e16``, the solve converges to the angle 0 and fails the
``"radius"``, ``"first-arch"``, and ``"endpoint-residual"`` checks.

:func:`bead_slide_time` estimates the travel time along any curve. It replaces the curve by
straight segments (a polyline). On a straight segment, gravity gives a constant tangential
acceleration, so the mean speed is exactly ``(v0 + v1)/2`` and the segment time is
``2*length/(v0 + v1)``. Conservation of energy gives the speed ``sqrt(2*g*drop)``. At the
start, the speed is zero, and the time per distance is unbounded, but the integrated time
stays finite. This is the launch singularity. Only the polyline geometry approximates the
curve, so more points (polyline refinement) make the time converge to the time of the curve.

Crash models
------------
Two structures absorb the crash energy. Each structure collapses at a constant force
``F1`` or ``F2`` over a critical displacement ``d1`` or ``d2``. The model returns three
responses:

- The energy balance ``0.5*m*v0**2 - F1*d1 - F2*d2``: the initial kinetic energy minus the
  available absorption work. A nonpositive value means sufficient absorption capacity. A
  negative balance is an absorption margin, not a negative kinetic energy.
- The peak acceleration ``max(F1, F2)/m``. Each structure presses on the vehicle with its
  collapse force, and Newton's second law ``F = m*a`` turns the larger force into the
  acceleration.
- The deformation order ``F1 - F2``. A nonpositive value means that the first structure
  collapses before the second (``F1 <= F2``).

The model uses constant forces. It does not simulate the stopping event, and it does not
limit the work to the initial energy.

A good design meets all performance requirements. The crash model has no physical
feasibility requirement, so every good design is also valid. For the two-variable crash, the
good forces meet ``d1*F1 + d2*F2 >= E`` and ``0 <= F1 <= F2 <= M``.
:func:`car_crash_good_geometry` finds this region and its largest axis-aligned box in closed
form:

1. It computes the kinetic energy ``E = m*v0**2/2`` and the permitted force
   ``M = m*a_max``, with the peak-acceleration limit ``a_max``.
2. With equal forces, the smallest force that absorbs ``E`` is ``E/(d1 + d2)``. The region
   has no positive area when ``M <= E/(d1 + d2)``.
3. The region is a polygon with the vertices ``(E/(d1+d2), E/(d1+d2))``, ``(M, M)``, and the
   point where the energy line meets ``F2 = M``. When that point has ``F1 < 0``, the energy
   line meets ``F1 = 0`` first at ``F2 = E/d2``, and the region is a quadrilateral.
4. A box with ``F1`` in ``[l, u]`` and ``F2`` in ``[u2, M]`` absorbs the least energy at
   its corner ``(l, u2)``, and its force order is tightest at ``(u, u2)``. The largest box
   makes the order tight, ``u2 = u``, and the energy tight when ``l > 0``. It therefore has
   the bounds ``[l, u; u, M]``, with ``l = max(0, (E - d2*u)/d1)`` and the area
   ``(u - l)*(M - u)``.
5. Before ``l`` reaches zero, at ``u = E/d2``, this quadratic is largest at
   ``u = (M + E/(d1 + d2))/2``. After that, the area is ``u*(M - u)``, largest at
   ``u = M/2``. The function clamps each stationary point to its interval and keeps the
   larger area.

:func:`good_area_fraction` gives the exact share of good designs in a box, its purity. The
region of good designs is an intersection of half-planes, so it is a convex polygon.
Sutherland-Hodgman clipping cuts it with the four half-planes of the box. Clipping a convex
polygon by a half-plane gives the convex intersection, so the clipped polygon is exact. The
shoelace formula then gives its area. It uses coordinates relative to the lower box corner,
which are small beside the forces, so its cross products lose fewer digits to cancellation.

Numerical domain
----------------
The supported domain is ordinary engineering magnitudes in double precision, for example
``F1`` and ``F2`` in ``[1e5, 1e6] N`` with ``[m, d1, d2, v0] = [2000 kg, 0.3 m, 0.3 m,
15.6 m/s]``. The crash formulas use their plain form and do not rescale products that leave
the double-precision range. A crash response that is not finite raises ``ValueError`` that
names the response. Near a zero energy balance, the kinetic energy and the absorption work
are nearly equal. Their difference then has an absolute rounding error of a few machine
epsilons (the relative spacing of double-precision numbers, about ``2.2e-16``) times the
kinetic energy. A balance smaller than this error does not establish its sign.

References
----------
Zimmermann, M. and von Hoessle, J. E. (2013), "Computing solution spaces for robust design",
*International Journal for Numerical Methods in Engineering*, 94, 290-307.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from designoptpy.core.arrays import ImmutableArrayRecord, as_float_array, as_samples, as_vector
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive

type FloatArray = NDArray[np.float64]
type Curve = Callable[[FloatArray], FloatArray]
#: Why the angle solve of :func:`solve_brachistochrone` stopped (meanings on
#: :attr:`CycloidSolveEvidence.termination`).
type CycloidSolveTermination = Literal[
    "converged", "iteration-limit", "evaluation-limit", "callback-stop"
]
#: Qualification checks of a cycloid reference, in the order of the check (meanings on
#: :attr:`CycloidSolveEvidence.failed_checks`).
type CycloidCheck = Literal["termination", "radius", "first-arch", "endpoint-residual"]


@dataclass(frozen=True, slots=True, eq=False)
class CycloidSolveStep(ImmutableArrayRecord):
    """Store one residual evaluation of the cycloid angle solve, as the callback receives it.

    Attributes
    ----------
    evaluation : int
        One-based count of residual evaluations so far, bracket ends included. The first two
        records are the bracket ends.
    angle : float
        Evaluated cycloid angle, in radians, in ``[0, 2*pi]``.
    residual : float
        Scaled residual ``f(angle)`` of the angle equation (see the module docstring). A
        positive value means that the angle lies below the root.
    """

    evaluation: int
    angle: float
    residual: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CycloidSolveEvidence(ImmutableArrayRecord):
    """Store how the cycloid angle solve ended and which qualification checks it failed.

    A qualified solve returns this record in :attr:`BrachistochroneSolution.evidence`. An
    unqualified solve raises :class:`UnqualifiedCycloidError` with the record in its
    ``evidence`` attribute, so a failed solve can be inspected.

    Attributes
    ----------
    termination : {"converged", "iteration-limit", "evaluation-limit", "callback-stop"}
        Why the angle solve stopped. ``"converged"``: Brent's method met its tolerances.
        ``"iteration-limit"``: ``max_iterations`` was reached first. ``"evaluation-limit"``:
        the next residual evaluation would exceed ``max_function_evaluations``.
        ``"callback-stop"``: the callback returned true. Only ``"converged"`` qualifies.
    iterations : int or None
        Iterations of Brent's method (``scipy.optimize.RootResults.iterations``), at least
        zero. ``None`` when an allowance stop or a callback stop interrupted the solver, which
        then reports no count.
    function_evaluations : int
        Residual evaluations, both bracket ends included, at least one. The count includes the
        evaluation that the callback stopped.
    angle : float
        Returned root of a converged or iteration-limited solve, or the last evaluated angle
        after a stop, in radians, in ``[0, 2*pi]``.
    angle_residual : float
        Scaled residual ``f(angle)``, evaluated again without counting and without the
        callback. Dimensionless.
    radius : float or None
        Generating-circle radius from the larger endpoint factor, in the length unit of the
        distances. ``None`` when the larger factor is zero or the radius is not positive and
        finite.
    endpoint_residual : ndarray of shape (2,) or None
        Signed endpoint errors ``[r*(theta - sin(theta)) - x, y - r*(1 - cos(theta))]``
        (:func:`brachistochrone_endpoint_error`), in the length unit of the distances.
        ``None`` when ``radius`` is ``None``.
    failed_checks : tuple of {"termination", "radius", "first-arch", "endpoint-residual"}
        Failed qualification checks, in this check order. ``"termination"``: the solve did not
        converge. ``"radius"``: ``radius`` is ``None``. ``"first-arch"``: the angle is not in
        ``0 < theta < 2*pi``. ``"endpoint-residual"``: ``endpoint_residual`` is ``None`` or not
        finite, or ``abs(e_i) > endpoint_tolerance * d_i`` for a coordinate, with
        ``d = [x, y]``. Empty for a qualified solve.
    max_function_evaluations : int or None
        Evaluation allowance of the solve, at least one, or ``None`` for no allowance.
    endpoint_tolerance : float
        Positive finite relative endpoint tolerance of the ``"endpoint-residual"`` check.
    """

    termination: CycloidSolveTermination
    iterations: int | None
    function_evaluations: int
    angle: float
    angle_residual: float
    radius: float | None
    endpoint_residual: FloatArray | None
    failed_checks: tuple[CycloidCheck, ...]
    max_function_evaluations: int | None
    endpoint_tolerance: float


class UnqualifiedCycloidError(RuntimeError):
    """Signal a cycloid reference that failed at least one qualification check.

    It is a ``RuntimeError``, so code that catches ``RuntimeError`` also catches it.

    Parameters
    ----------
    message : str
        Error text: ``"brachistochrone reference is unqualified: "`` and the reasons, joined
        by ``"; "``, in check order.
    evidence : CycloidSolveEvidence
        Evidence of the failed solve. Its ``failed_checks`` is not empty.

    Attributes
    ----------
    evidence : CycloidSolveEvidence
        The ``evidence`` input, for inspection of the failed solve.
    """

    def __init__(self, message: str, evidence: CycloidSolveEvidence) -> None:
        """Store the message and the evidence of the failed solve."""
        super().__init__(message)
        self.evidence = evidence


class _CycloidSolveStopError(Exception):
    """End the bracketed angle solve early, after an allowance stop or a callback stop.

    SciPy ``brentq`` has no option for an evaluation allowance or a callback, so an exception
    is the only way to end it early.

    Parameters
    ----------
    termination : {"evaluation-limit", "callback-stop"}
        Reason for the stop.
    """

    def __init__(self, termination: CycloidSolveTermination) -> None:
        """Store the reason for the stop."""
        super().__init__(termination)
        self.termination: CycloidSolveTermination = termination


@dataclass(frozen=True, slots=True, eq=False)
class BrachistochroneSolution(ImmutableArrayRecord):
    """Store the cycloid of a bead's fastest descent from the origin to a lower endpoint.

    This path is the brachistochrone (see the module docstring).

    Attributes
    ----------
    radius : float
        Radius of the generating circle, in the same length unit as the endpoint distances.
    terminal_angle : float
        Cycloid parameter at the endpoint, in radians and between zero and ``2*pi``.
    horizontal_distance : float
        Positive horizontal displacement from the origin to the endpoint.
    vertical_distance : float
        Positive downward displacement from the origin to the endpoint.
    evidence : CycloidSolveEvidence or None, default=None
        Evidence of the angle solve of :func:`solve_brachistochrone`, with no failed check.
        ``None`` only for a record built by hand.
    """

    radius: float
    terminal_angle: float
    horizontal_distance: float
    vertical_distance: float
    evidence: CycloidSolveEvidence | None = None

    @property
    def travel_time(self) -> float:
        """Return the frictionless travel time from the closed formula ``sqrt(r/g) * theta``.

        Returns
        -------
        float
            Descent time in seconds, with the gravitational acceleration ``g = 9.80 m/s²``.
            The time is physically consistent only for distances in metres.
        """

        return float(np.sqrt(self.radius / 9.80) * self.terminal_angle)

    def absolute_height(self, horizontal_positions: FloatArray) -> FloatArray:
        """Evaluate the cycloid height above its final point.

        Parameters
        ----------
        horizontal_positions : array_like
            Positions between zero and :attr:`horizontal_distance`, expressed
            in the same length unit as the solved endpoint.

        Returns
        -------
        ndarray
            Interpolated heights with the same shape as
            ``horizontal_positions``. The final point has height zero and the
            origin has height :attr:`vertical_distance`.

        Raises
        ------
        ValueError
            If a position is not finite or lies outside the solved horizontal interval.

        Notes
        -----
        The method samples the cycloid at 4097 angles and inverts it with piecewise cubic
        Hermite interpolation (PCHIP). PCHIP preserves shape: it adds no extrema between
        monotone samples. The samples use the small-angle series and the half-angle identity
        of the module docstring, and they keep the endpoint coordinates and heights exactly.
        """

        positions = as_float_array(horizontal_positions, name="horizontal_positions")
        if not np.all(np.isfinite(positions)):
            raise ValueError("horizontal_positions must be finite")
        if np.any((positions < 0.0) | (positions > self.horizontal_distance)):
            raise ValueError("horizontal_positions must lie between the endpoints")
        angles = np.linspace(0.0, self.terminal_angle, 4097)
        horizontal = self.radius * _angle_minus_sine(angles)
        height = self.vertical_distance - self.radius * (2.0 * np.sin(angles / 2.0) ** 2)
        horizontal[-1] = self.horizontal_distance
        height[0], height[-1] = self.vertical_distance, 0.0
        interpolated = np.asarray(
            PchipInterpolator(horizontal, height)(positions), dtype=np.float64
        )
        interpolated[positions == 0.0] = self.vertical_distance
        interpolated[positions == self.horizontal_distance] = 0.0
        return interpolated


@dataclass(frozen=True, slots=True, eq=False)
class CrashGoodGeometry(ImmutableArrayRecord):
    """Store the analytic region of good crash designs and its largest box.

    The record is an analytic reference for a computed box solution space in the force plane
    ``(F1, F2)`` (see the module docstring).

    Attributes
    ----------
    polygon : ndarray of shape (4, 2) or (5, 2)
        Closed vertex list of the region of good designs, in newtons. The last row repeats the
        first vertex. Four rows describe a triangle, and five rows describe a quadrilateral.
    box : ndarray of shape (2, 2)
        Bounds ``[lower; upper]`` of the largest axis-aligned box inside the region, in newtons.
        Column zero is ``F1`` and column one is ``F2``.
    """

    polygon: FloatArray
    box: FloatArray


_SERIES_ANGLE_LIMIT = 1.0
"""Angles with ``abs(theta)`` below this limit evaluate ``theta - sin(theta)`` by its series."""


def _angle_minus_sine_series_ratio(angle: float | FloatArray) -> FloatArray:
    """Return ``(theta - sin(theta)) / (theta**3 / 6)`` from its Taylor series.

    Parameters
    ----------
    angle : float or ndarray
        Angles in radians with ``abs(angle) < 1``, where the series is accurate.

    Returns
    -------
    ndarray
        The ratio, with the shape of ``angle``. It lies between 0.95 and 1.

    Notes
    -----
    Each term of ``theta**3/3! - theta**5/5! + ...`` is the previous one times
    ``-theta**2 / ((2k)(2k + 1))``. The nested (Horner) loop sums the terms through
    ``theta**17/17!``. For ``abs(theta) < 1``, the first omitted term, ``theta**19/19!``, is
    below ``0.25 * eps`` relative to the sum, so more terms add no accuracy.
    """

    square = np.square(np.asarray(angle, dtype=np.float64))
    ratio = np.ones_like(square)
    for k in range(8, 1, -1):
        ratio = 1.0 - square / ((2 * k) * (2 * k + 1)) * ratio
    return ratio


def _angle_minus_sine(angle: float | FloatArray) -> FloatArray:
    """Return ``theta - sin(theta)`` to near machine precision at every angle.

    Parameters
    ----------
    angle : float or ndarray
        Finite angles in radians.

    Returns
    -------
    ndarray
        ``theta - sin(theta)``, with the shape of ``angle``. Near the series threshold,
        rounding analysis gives a relative error bound of about ``3 * eps``.

    Notes
    -----
    The direct difference has a relative cancellation error of about ``3 * eps / theta**2``,
    for example ``7e-10`` at ``theta = 1e-3``. At ``theta = 1`` this bound falls to about
    ``3 * eps``, so the series of :func:`_angle_minus_sine_series_ratio` replaces the
    difference below ``abs(theta) = 1``.
    """

    values = np.asarray(angle, dtype=np.float64)
    series = values**3 / 6.0 * _angle_minus_sine_series_ratio(values)
    return np.where(np.abs(values) < _SERIES_ANGLE_LIMIT, series, values - np.sin(values))


def brachistochrone_endpoint_error(
    radius_angle: ArrayLike,
    distance_xy: ArrayLike,
) -> FloatArray:
    """Compute signed cycloid endpoint residuals for a nonlinear solver.

    Parameters
    ----------
    radius_angle : array_like of shape (2,)
        Candidate generating-circle radius and terminal angle in radians.
    distance_xy : array_like of shape (2,)
        Required positive horizontal and downward endpoint displacements.

    Returns
    -------
    ndarray of shape (2,)
        ``[r*(theta - sin(theta)) - x, y - r*(1 - cos(theta))]``: the signed horizontal
        and vertical endpoint errors. A zero vector means the candidate cycloid connects
        the requested points. A negative horizontal error means the cycloid ends short of
        the endpoint.

    Raises
    ------
    ValueError
        If either input is not a finite two-element vector.

    Notes
    -----
    The residuals are signed and not squared. A squared residual has a double root: its
    derivative is zero at the solution. Newton-type solvers then converge slowly and resolve
    the parameters only to about the square root of machine precision. Squaring also removes
    the sign, which tells on which side of the endpoint the cycloid ends. The factors use the
    small-angle series and the half-angle identity of the module docstring.
    :func:`solve_brachistochrone` uses this function only for its endpoint check.
    """

    candidate = _vector(radius_angle, size=2, name="radius_angle")
    distance = _vector(distance_xy, size=2, name="distance_xy")
    radius, angle = candidate
    horizontal_factor = float(_angle_minus_sine(angle))
    vertical_factor = 2.0 * np.sin(angle / 2.0) ** 2
    return np.array(
        [
            radius * horizontal_factor - distance[0],
            distance[1] - radius * vertical_factor,
        ],
        dtype=np.float64,
    )


def solve_brachistochrone(
    horizontal_distance: float,
    vertical_distance: float,
    *,
    root_absolute_tolerance: float = 1e-14,
    root_relative_tolerance: float = 1e-14,
    max_iterations: int = 100,
    endpoint_tolerance: float = 1e-8,
    max_function_evaluations: int | None = None,
    callback: Callable[[CycloidSolveStep], bool] | None = None,
) -> BrachistochroneSolution:
    """Find the frictionless bead's fastest-descent path to a lower endpoint.

    The function solves the angle equation of the module docstring on the bracket
    ``[0, 2*pi]`` with Brent's method, so it needs no initial guess. It then computes the
    radius and checks the cycloid. An optional evaluation allowance caps the residual
    evaluations, and an optional callback sees every evaluation and can stop the solve.

    Parameters
    ----------
    horizontal_distance : float
        Positive finite horizontal endpoint displacement.
    vertical_distance : float
        Positive finite downward endpoint displacement.
    root_absolute_tolerance : float, default=1e-14
        Positive finite absolute angle tolerance of the bracketed root solver, in radians.
    root_relative_tolerance : float, default=1e-14
        Finite relative angle tolerance, at least four times machine epsilon.
    max_iterations : int, default=100
        Positive maximum number of Brent iterations.
    endpoint_tolerance : float, default=1e-8
        Positive finite relative tolerance for each reconstructed endpoint coordinate. A
        tighter tolerance rejects less extreme aspect ratios.
    max_function_evaluations : int or None, default=None
        Evaluation allowance: the largest number of residual evaluations, bracket ends
        included, an integer of at least one. ``None`` sets no allowance. The count is
        compared with the allowance before each evaluation. Brent's method evaluates the
        bracket ends first, so an allowance of 1 or 2 always stops the solve.
    callback : callable or None, default=None
        Function ``callback(step) -> bool``, called after each residual evaluation with a
        :class:`CycloidSolveStep`. A true return stops the solve. An exception of the
        callback propagates. A callback that prints each step shows the progress of the solve.

    Returns
    -------
    BrachistochroneSolution
        Positive cycloid radius, terminal angle, endpoint distances, and the solve evidence
        in ``evidence`` (termination ``"converged"`` and no failed check).

    Raises
    ------
    ValueError
        If an endpoint distance or a solver option is outside its domain, for example
        ``"max_function_evaluations must be None or a positive integer"``. The check runs
        before the first residual evaluation. SciPy ``brentq`` also raises ``ValueError``,
        without evidence, for a shallow endpoint with ``x/y`` beyond about ``2e32`` (see the
        module docstring).
    TypeError
        If ``callback`` is neither ``None`` nor callable.
    UnqualifiedCycloidError
        If the solved cycloid fails a qualification check
        (:attr:`CycloidSolveEvidence.failed_checks`). A stop at the allowance or by the
        callback never qualifies. The error holds the evidence of the failed solve.

    Notes
    -----
    After a stop by the allowance or the callback, the evidence reports the last evaluated
    angle and no iteration count, because a private exception ends ``brentq``.
    """

    distances = _vector([horizontal_distance, vertical_distance], size=2, name="endpoint distances")
    if np.any(distances <= 0.0):
        raise ValueError("endpoint distances must be positive")
    tolerances = _vector(
        [root_absolute_tolerance, root_relative_tolerance, endpoint_tolerance],
        size=3,
        name="solver tolerances",
    )
    if np.any(tolerances <= 0.0) or root_relative_tolerance < 4.0 * np.finfo(float).eps:
        raise ValueError("solver tolerances must be positive and root_relative_tolerance >= 4*eps")
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer")
    if max_function_evaluations is not None and (
        isinstance(max_function_evaluations, bool)
        or not isinstance(max_function_evaluations, (int, np.integer))
        or max_function_evaluations < 1
    ):
        raise ValueError("max_function_evaluations must be None or a positive integer")
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable or None")
    horizontal_distance, vertical_distance = float(distances[0]), float(distances[1])
    scaled = distances / np.max(distances)

    def residual(angle: float) -> float:
        """Return ``f(angle) = xs*v(angle) - ys*h(angle)`` of the module docstring.

        Parameters
        ----------
        angle : float
            Candidate terminal angle in radians, in ``[0, 2*pi]``.

        Returns
        -------
        float
            Scaled residual; positive below the root.
        """
        if angle < _SERIES_ANGLE_LIMIT:
            horizontal = angle / 6.0 * float(_angle_minus_sine_series_ratio(angle))
            vertical = 0.5 if angle == 0.0 else 2.0 * (np.sin(angle / 2.0) / angle) ** 2
        else:
            horizontal = (angle - np.sin(angle)) / angle**2
            vertical = 2.0 * (np.sin(angle / 2.0) / angle) ** 2
        return float(scaled[0] * vertical - scaled[1] * horizontal)

    # Step 1: count each residual evaluation. The allowance check runs before an evaluation,
    # and the callback runs after it.
    function_evaluations = 0
    last_angle = math.nan

    def counted_residual(angle: float) -> float:
        """Evaluate the residual once, with the allowance check and the callback.

        Raises
        ------
        _CycloidSolveStopError
            Before an evaluation at the allowance, or after an evaluation whose callback
            returned true.
        """
        nonlocal function_evaluations, last_angle
        if (
            max_function_evaluations is not None
            and function_evaluations == max_function_evaluations
        ):
            raise _CycloidSolveStopError("evaluation-limit")
        value = residual(angle)
        function_evaluations += 1
        last_angle = float(angle)
        if callback is not None and callback(
            CycloidSolveStep(function_evaluations, last_angle, value)
        ):
            raise _CycloidSolveStopError("callback-stop")
        return value

    # Step 2: solve the angle equation on the bracket [0, 2*pi] with Brent's method.
    termination: CycloidSolveTermination
    iterations: int | None
    try:
        root, record = brentq(
            counted_residual,
            0.0,
            2.0 * np.pi,
            xtol=root_absolute_tolerance,
            rtol=root_relative_tolerance,
            maxiter=max_iterations,
            full_output=True,
            disp=False,
        )
    except _CycloidSolveStopError as stop:
        termination, iterations, angle = stop.termination, None, last_angle
    else:
        termination = "converged" if record.converged else "iteration-limit"
        iterations, angle = int(record.iterations), float(root)
    # The residual at the returned angle, computed again without counting and without callback.
    angle_residual = residual(angle)

    # Step 3: the radius from the larger endpoint factor, and the signed endpoint errors.
    horizontal_factor = float(_angle_minus_sine(angle))
    vertical_factor = 2.0 * math.sin(angle / 2.0) ** 2
    radius: float | None = None
    if max(horizontal_factor, vertical_factor) > 0.0:
        candidate_radius = (
            horizontal_distance / horizontal_factor
            if horizontal_factor >= vertical_factor
            else vertical_distance / vertical_factor
        )
        if math.isfinite(candidate_radius) and candidate_radius > 0.0:
            radius = float(candidate_radius)
    endpoint_residual = (
        None
        if radius is None
        else brachistochrone_endpoint_error(
            [radius, angle], [horizontal_distance, vertical_distance]
        )
    )

    # Step 4: the qualification checks, in the order of CycloidCheck.
    failed_checks: list[CycloidCheck] = []
    reasons: list[str] = []
    if termination != "converged":
        failed_checks.append("termination")
        if termination == "iteration-limit":
            reasons.append(
                f"the angle solve did not converge within max_iterations={max_iterations}"
            )
        elif termination == "evaluation-limit":
            reasons.append(
                "the angle solve reached the evaluation allowance of "
                f"{max_function_evaluations} residual evaluations"
            )
        else:
            reasons.append("the callback stopped the angle solve")
    if radius is None:
        failed_checks.append("radius")
        reasons.append("the radius is not positive and finite")
    if not 0.0 < angle < 2.0 * np.pi:
        failed_checks.append("first-arch")
        reasons.append(f"the angle {angle!r} is not on the first arch, between 0 and 2*pi")
    if (
        endpoint_residual is None
        or not np.all(np.isfinite(endpoint_residual))
        or np.any(np.abs(endpoint_residual) > endpoint_tolerance * distances)
    ):
        failed_checks.append("endpoint-residual")
        reasons.append(
            "the endpoint residual is unresolved: an endpoint error exceeds "
            "endpoint_tolerance times its distance"
        )
    evidence = CycloidSolveEvidence(
        termination=termination,
        iterations=iterations,
        function_evaluations=function_evaluations,
        angle=angle,
        angle_residual=angle_residual,
        radius=radius,
        endpoint_residual=endpoint_residual,
        failed_checks=tuple(failed_checks),
        max_function_evaluations=(
            None if max_function_evaluations is None else int(max_function_evaluations)
        ),
        endpoint_tolerance=float(endpoint_tolerance),
    )
    if failed_checks:
        raise UnqualifiedCycloidError(
            "brachistochrone reference is unqualified: " + "; ".join(reasons), evidence
        )
    assert radius is not None
    return BrachistochroneSolution(
        radius,
        angle,
        float(horizontal_distance),
        float(vertical_distance),
        evidence=evidence,
    )


def bead_slide_time(
    curves: Sequence[Curve],
    system_parameters: ArrayLike,
) -> FloatArray:
    """Estimate the descent time along each height curve with a polyline.

    The function samples each curve on the horizontal grid
    ``distance_x * linspace(0, 1, number_points)**2``, whose short first segments resolve the
    rapid speed change after release. It sums the exact time of each straight segment under
    the gravitational acceleration ``9.80 m/s²`` (see the module docstring).

    Parameters
    ----------
    curves : sequence of callable
        Curve functions ``height = f(horizontal_position)``. Each callable must accept a
        one-dimensional grid and return one finite height per grid point. Heights are
        absolute: the curve must start at ``distance_y``, finish at zero (both to a relative
        ``1e-8``), and never rise above its start.
    system_parameters : array_like of shape (3,)
        ``[distance_x, distance_y, number_points]``. Distances must be positive and
        ``number_points`` must be an integer of at least two. Use metres for distances to
        obtain times in seconds.

    Returns
    -------
    ndarray of shape (n_curves,)
        Estimated descent time of each curve. A straight descent is exact at any grid size. A
        flat segment at the start height gives ``inf``, because the bead starts at rest.

    Raises
    ------
    ValueError
        If the parameters are invalid. Also if a curve returns the wrong shape, NaN or
        infinite values, or inconsistent endpoints, or if it rises above its start.
    """

    parameters = _vector(system_parameters, size=3, name="system_parameters")
    distance_x, distance_y, raw_count = parameters
    count = int(raw_count)
    if distance_x <= 0.0 or distance_y <= 0.0 or raw_count != count or count < 2:
        raise ValueError("parameters require positive distances and at least two points")
    horizontal = distance_x * np.linspace(0.0, 1.0, count) ** 2
    result = np.empty(len(curves), dtype=np.float64)
    for index, curve in enumerate(curves):
        height = as_float_array(curve(horizontal), name="curve height")
        if height.shape != horizontal.shape or np.any(~np.isfinite(height)):
            raise ValueError("each curve must return one finite height per horizontal point")
        if (
            abs(height[0] - distance_y) > 1e-8 * distance_y
            or abs(height[-1]) > 1e-8 * distance_y
            or np.any(height > distance_y + 1e-12 * distance_y)
        ):
            raise ValueError("curve endpoints must join distance_y to zero without rising")
        speed = np.sqrt(2.0 * 9.80 * np.maximum(distance_y - height, 0.0))
        segment_length = np.hypot(np.diff(horizontal), np.diff(height))
        with np.errstate(divide="ignore", invalid="ignore"):
            result[index] = np.sum(2.0 * segment_length / (speed[:-1] + speed[1:]))
    return result


def car_crash_2d(designs: ArrayLike, system_parameters: ArrayLike) -> FloatArray:
    """Return the energy balance, peak acceleration, and deformation order of a crash.

    The two forces ``F1`` and ``F2`` vary per design; the mass, the critical displacements,
    and the speed are shared. The module docstring explains the model and its domain.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2)
        Finite, nonnegative compression forces ``[F1, F2]`` for each design, normally in newtons.
    system_parameters : array_like of shape (4,)
        Shared ``[mass, d1, d2, initial_speed]``, normally in kilograms,
        metres, metres, and metres per second. Mass and both critical displacements must be
        positive. Speed must be nonnegative. Every value must be finite.

    Returns
    -------
    ndarray of shape (n_samples, 3)
        Column 0 is the signed energy balance ``0.5*mass*v0**2 - F1*d1 - F2*d2`` ``[J]``.
        Column 1 is the peak acceleration ``max(F1, F2) / mass`` ``[m/s²]``. Column 2 is the
        deformation-order signal ``F1 - F2`` ``[N]``.

    Raises
    ------
    ValueError
        If the designs or parameters have invalid shapes, or contain NaN (not a number) or
        infinite values. Also if a force is negative, the mass or a critical displacement is
        not positive, the speed is negative, or a computed response is not finite. The
        message names the parameter or the response.
    """

    samples = _samples(designs, width=2, name="designs")
    mass, displacement_1, displacement_2, speed = _vector(
        system_parameters,
        size=4,
        name="system_parameters",
    )
    if np.any(samples < 0.0):
        raise ValueError("designs must contain nonnegative forces F1 and F2")
    if mass <= 0.0:
        raise ValueError("vehicle mass in system_parameters must be positive")
    if displacement_1 <= 0.0 or displacement_2 <= 0.0:
        raise ValueError("critical displacements d1 and d2 in system_parameters must be positive")
    if speed < 0.0:
        raise ValueError("initial speed in system_parameters must be nonnegative")
    force_1, force_2 = samples.T
    return _car_crash_outputs(force_1, force_2, mass, displacement_1, displacement_2, speed)


def car_crash_5d(designs: ArrayLike, initial_vehicle_speed: float) -> FloatArray:
    """Return the crash responses for variable forces, vehicle mass, and critical displacements.

    The model is that of :func:`car_crash_2d`, but each design row also sets the mass and the
    critical displacements. All rows share the impact speed.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 5)
        Rows contain ``[F1, F2, mass, d1, d2]``. The usual consistent units are
        newtons, newtons, kilograms, metres, and metres. Forces and critical displacements
        must be nonnegative, and mass must be positive. Every value must be finite.
    initial_vehicle_speed : float
        Shared finite, nonnegative impact speed, normally in metres per second.

    Returns
    -------
    ndarray of shape (n_samples, 3)
        Signed energy balance, peak acceleration ``max(F1, F2) / mass``, and deformation-order
        signal, with the same column definitions as :func:`car_crash_2d`.

    Raises
    ------
    ValueError
        If the design matrix is invalid. Also if speed is not a finite, nonnegative real
        scalar, a force or critical displacement is negative, a mass is not positive, or a
        computed response is not finite. The message names the parameter or the response.

    Notes
    -----
    Unlike :func:`car_crash_2d`, a zero critical displacement is allowed, so a design can
    switch a structure off. That structure then absorbs no energy, but its force still enters
    the peak acceleration. The X-Ray workbook example (``xray_session.py``) uses ``F1`` and
    ``F2`` in ``[0, 1e6] N``, mass in ``[1500, 2500] kg``, ``d1`` and ``d2`` in ``[0, 0.6] m``,
    and ``v0 = 15.4 m/s``.
    """

    samples = _samples(designs, width=5, name="designs")
    speed_value = as_float_array(initial_vehicle_speed, name="initial_vehicle_speed")
    if speed_value.ndim != 0 or not np.isfinite(speed_value):
        raise ValueError("initial_vehicle_speed must be a finite scalar")
    if speed_value < 0.0:
        raise ValueError("initial_vehicle_speed must be nonnegative")
    speed = float(speed_value)
    force_1, force_2, mass, displacement_1, displacement_2 = samples.T
    if np.any(samples[:, :2] < 0.0):
        raise ValueError("designs must contain nonnegative forces F1 and F2")
    if np.any(mass <= 0.0):
        raise ValueError("vehicle masses in designs must be positive")
    if np.any(samples[:, 3:] < 0.0):
        raise ValueError("critical displacements d1 and d2 in designs must be nonnegative")
    return _car_crash_outputs(
        force_1,
        force_2,
        mass,
        displacement_1,
        displacement_2,
        speed,
    )


def car_crash_good_geometry(
    system_parameters: ArrayLike,
    maximum_acceleration: float,
) -> CrashGoodGeometry:
    """Return the region of good crash designs and its largest axis-aligned box.

    The good forces ``(F1, F2)`` of :func:`car_crash_2d` absorb the initial kinetic energy,
    keep the force order ``F1 <= F2``, and stay below the force that the acceleration limit
    permits. The function computes this region and its largest box in closed form (see the
    module docstring). Both serve as analytic references to check a computed box solution
    space. The function does not choose an initial design.

    Parameters
    ----------
    system_parameters : array_like of shape (4,)
        Shared ``[mass, d1, d2, initial_speed]`` in kilograms, metres, metres, and metres per
        second. Mass and both critical displacements must be positive, and speed must be
        nonnegative, as :func:`car_crash_2d` checks.
    maximum_acceleration : float
        Positive finite peak-acceleration limit in metres per second squared.

    Returns
    -------
    CrashGoodGeometry
        Closed polygon vertices and the largest box ``[lower; upper]``, all in newtons.

    Raises
    ------
    ValueError
        If ``system_parameters`` fails the checks of :func:`car_crash_2d`. Also if
        ``maximum_acceleration`` is not a positive finite real scalar. Also if the kinetic
        energy or the permitted force is not finite. Also if the region of good designs is
        empty because the permitted force is too small for the initial energy
        (``M < E/(d1 + d2)``), or if it is the single point ``F1 = F2 = M`` without positive
        area (``M = E/(d1 + d2)``).
    """

    car_crash_2d(np.empty((0, 2)), system_parameters)
    mass, displacement_1, displacement_2, speed = (
        float(value) for value in _vector(system_parameters, size=4, name="system_parameters")
    )
    limit_value = as_float_array(maximum_acceleration, name="maximum_acceleration")
    if limit_value.ndim != 0 or not np.isfinite(limit_value) or limit_value <= 0.0:
        raise ValueError("maximum_acceleration must be a positive finite real scalar")
    # Step 1: kinetic energy E and permitted force M. Python float products overflow to inf.
    energy = 0.5 * mass * speed * speed
    maximum_force = mass * float(limit_value)
    if not (np.isfinite(energy) and np.isfinite(maximum_force)):
        raise ValueError("crash kinetic energy or permitted force is not finite")
    # Step 2: the equal-force point absorbs E with the smallest forces on F1 = F2.
    equal_force = energy / (displacement_1 + displacement_2)
    if maximum_force < equal_force:
        raise ValueError(
            "crash good region is empty: the acceleration limit cannot absorb the energy"
        )
    if maximum_force == equal_force:
        raise ValueError(
            "crash good region has zero area: it is the single equal-force point "
            "F1 = F2 = E/(d1 + d2), and a box needs positive area"
        )
    # Step 3: the energy line meets F2 = M at minimum_force_1 and F1 = 0 at transition.
    minimum_force_1 = (energy - displacement_2 * maximum_force) / displacement_1
    transition = energy / displacement_2
    if minimum_force_1 >= 0.0:
        polygon = [
            [equal_force, equal_force],
            [maximum_force, maximum_force],
            [minimum_force_1, maximum_force],
            [equal_force, equal_force],
        ]
    else:
        polygon = [
            [equal_force, equal_force],
            [maximum_force, maximum_force],
            [0.0, maximum_force],
            [0.0, transition],
            [equal_force, equal_force],
        ]
    # Step 5, first quadratic: it applies while the lower F1 bound is positive.
    split_force = min((maximum_force + equal_force) / 2.0, transition, maximum_force)
    split_force = max(split_force, equal_force)
    lower_force_1 = max(0.0, (energy - displacement_2 * split_force) / displacement_1)
    area = (split_force - lower_force_1) * (maximum_force - split_force)
    # Step 5, second quadratic: it applies on the boundary F1 = 0.
    if transition <= maximum_force:
        alternative = max(maximum_force / 2.0, equal_force, transition)
        if alternative * (maximum_force - alternative) > area:
            split_force, lower_force_1 = alternative, 0.0
    box = np.array([[lower_force_1, split_force], [split_force, maximum_force]])
    return CrashGoodGeometry(np.array(polygon), box)


def good_area_fraction(geometry: CrashGoodGeometry, box: Box) -> float | None:
    """Return the exact share of a two-force box that holds good designs.

    The share is ``area(box ∩ good polygon) / area(box)``. It is the purity of the box: the
    probability that a uniform design of the box is good. Unlike a share of random draws, it
    has no sampling error. The module docstring explains the clipping method.

    Parameters
    ----------
    geometry : CrashGoodGeometry
        Analytic region of good designs from :func:`car_crash_good_geometry`, in newtons.
    box : Box
        Box with two coordinates, ``F1`` and ``F2``, in newtons.

    Returns
    -------
    float or None
        The share in ``[0, 1]``. ``None`` means unavailable: a box with a zero-width side has
        no area, so the share is undefined.

    Raises
    ------
    ValueError
        If ``box`` does not have two coordinates. Also if the share is not finite, for example
        when the box area overflows the double-precision range.

    Notes
    -----
    The share is available only because this model has a known polygon of good designs. For
    a general model, estimate the purity from new samples, for example with
    :func:`designoptpy.sso.estimate_solution_space_purity`.
    """

    if box.dimension != 2:
        raise ValueError("the good share of a crash box requires two force coordinates")
    lower = [float(value) for value in box.lower]
    upper = [float(value) for value in box.upper]
    box_area = (upper[0] - lower[0]) * (upper[1] - lower[1])
    if box_area == 0.0:
        return None
    # Step 1: the stored polygon is closed; its last vertex repeats the first.
    vertices = [(float(row[0]), float(row[1])) for row in geometry.polygon[:-1]]
    # Step 2: each half-plane keeps one side of `coordinate = bound`; a lower bound keeps
    # the larger values.
    for coordinate, bound, keep_larger in (
        (0, lower[0], True),
        (0, upper[0], False),
        (1, lower[1], True),
        (1, upper[1], False),
    ):
        # A vertex on the bound line counts as inside.
        inside = [
            vertex[coordinate] >= bound if keep_larger else vertex[coordinate] <= bound
            for vertex in vertices
        ]
        other = 1 - coordinate
        clipped: list[tuple[float, float]] = []
        for index, current in enumerate(vertices):
            following_index = (index + 1) % len(vertices)
            following = vertices[following_index]
            if inside[index]:
                clipped.append(current)
            if inside[index] != inside[following_index]:
                # The edge crosses the bound line, so its two coordinate values differ.
                fraction = (bound - current[coordinate]) / (
                    following[coordinate] - current[coordinate]
                )
                crossing = [0.0, 0.0]
                crossing[coordinate] = bound
                crossing[other] = current[other] + fraction * (following[other] - current[other])
                clipped.append((crossing[0], crossing[1]))
        vertices = clipped
        if not vertices:
            return 0.0
    # Step 3: shoelace formula, with coordinates relative to the lower box corner.
    twice_area = 0.0
    for index, current in enumerate(vertices):
        following = vertices[(index + 1) % len(vertices)]
        x0, y0 = current[0] - lower[0], current[1] - lower[1]
        x1, y1 = following[0] - lower[0], following[1] - lower[1]
        twice_area += x0 * y1 - x1 * y0
    share = (abs(twice_area) / 2.0) / box_area
    if not np.isfinite(share):
        raise ValueError("the good share of the crash box is outside the finite arithmetic range")
    return min(max(share, 0.0), 1.0)


def _car_crash_outputs(
    force_1: FloatArray,
    force_2: FloatArray,
    mass: FloatArray | float,
    displacement_1: FloatArray | float,
    displacement_2: FloatArray | float,
    speed: float,
) -> FloatArray:
    """Return the three crash measures from validated inputs and check that each is finite.

    Parameters
    ----------
    force_1, force_2 : ndarray of shape (n_samples,)
        Finite, nonnegative collapse forces for each row.
    mass, displacement_1, displacement_2 : ndarray of shape (n_samples,) or float
        Positive masses and finite, nonnegative critical displacements, per row or shared by
        all rows.
    speed : float
        Finite, nonnegative shared impact speed. Use one consistent force, mass, length, and
        time system.

    Returns
    -------
    ndarray of shape (n_samples, 3)
        Signed energy balance, peak acceleration, and first-minus-second force residual.

    Raises
    ------
    ValueError
        If the energy balance or the peak acceleration is not finite. The message names the
        response.

    Notes
    -----
    The product ``speed * speed`` overflows to infinity for a Python float, but ``speed**2``
    raises ``OverflowError``. The overflow warnings are suppressed, so the finiteness check
    after the formulas is the single range signal. The deformation order needs no check: for
    finite, nonnegative forces, ``|F1 - F2| <= max(F1, F2)``, so it cannot overflow.
    """

    with np.errstate(over="ignore", invalid="ignore"):
        # Erem = 1/2*m*v0^2 - F1*d1 - F2*d2
        energy_balance = (
            0.5 * mass * speed * speed - force_1 * displacement_1 - force_2 * displacement_2
        )
        # amax = max(F1, F2)/m
        peak_acceleration = np.maximum(force_1, force_2) / mass
        # order = F1 - F2
        deformation_order = force_1 - force_2
    for name, values in (
        ("energy balance", energy_balance),
        ("peak acceleration", peak_acceleration),
    ):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"crash {name} is not finite")
    return np.column_stack((energy_balance, peak_acceleration, deformation_order))


def _samples(
    value: ArrayLike,
    *,
    width: int | None = None,
    name: str,
) -> FloatArray:
    """Convert input to a finite design matrix, one design per row, and check its width.

    Parameters
    ----------
    value : ArrayLike
        Value that NumPy can convert to a real floating-point array.
    width : int or None, default=None
        Required number of columns, or ``None`` to accept any matrix width.
    name : str
        Input name used in validation errors.

    Returns
    -------
    ndarray
        Finite, two-dimensional ``float64`` view or copy.

    Raises
    ------
    ValueError
        If the input is complex, has the wrong matrix width, or contains nonfinite values.
    """

    samples = as_samples(value, name=name)
    if samples.ndim != 2 or (width is not None and samples.shape[1] != width):
        expected = "a matrix" if width is None else f"a sample-major matrix with {width} columns"
        raise ValueError(f"{name} must be {expected}")
    if np.any(~np.isfinite(samples)):
        raise ValueError(f"{name} must contain finite values")
    return samples


def _vector(value: ArrayLike, *, size: int, name: str) -> FloatArray:
    """Convert input to a finite vector with ``size`` entries.

    The length check keeps one shared parameter from being read as another.

    Parameters
    ----------
    value : ArrayLike
        Input convertible to a real floating-point vector.
    size : int
        Required number of entries.
    name : str
        Input name used in validation errors.

    Returns
    -------
    ndarray of shape (size,)
        Finite real vector.

    Raises
    ------
    ValueError
        If the input is complex, has the wrong shape or length, or contains nonfinite values.
    """

    vector = as_vector(value, name=name)
    if vector.shape != (size,) or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector with {size} entries")
    return vector


def run(
    *,
    horizontal_distance: float = 10.0,
    vertical_distance: float = 5.0,
    number_points: int = 1001,
    root_absolute_tolerance: float = 1e-14,
    root_relative_tolerance: float = 1e-14,
    endpoint_tolerance: float = 1e-8,
    results_folder: str | Path | None = "RESULTS",
) -> tuple[BrachistochroneSolution, float]:
    """Compare the travel time of the cycloid reference with its sampled-polyline time.

    The function prints the cycloid radius, terminal angle, and formula-based travel time, and
    then the sampled-polyline travel time (see the module docstring).

    Parameters
    ----------
    horizontal_distance, vertical_distance : float, default=10.0 and 5.0
        Positive finite horizontal distance and downward drop, in metres.
    number_points : int, default=1001
        Integer number of at least two quadratically spaced horizontal points for the polyline.
    root_absolute_tolerance, root_relative_tolerance : float, default=1e-14
        Positive finite absolute and relative angle tolerances of
        :func:`solve_brachistochrone`. The relative tolerance is at least four times machine
        epsilon.
    endpoint_tolerance : float, default=1e-8
        Positive finite relative tolerance for each reconstructed endpoint coordinate.
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new ``engineering_applications/<timestamp>`` run folder that records the
        console output. A relative path is relative to the current folder. The console prints
        the run folder first, and the console streams are restored after success or an
        exception. ``None`` writes no file.

    Returns
    -------
    solution, numerical_time : tuple[BrachistochroneSolution, float]
        Cycloid parameters and the sampled-polyline time in seconds.

    Raises
    ------
    ValueError
        If an input is outside its domain. The check runs before the run folder opens, so an
        invalid call writes no file.
    UnqualifiedCycloidError
        A ``RuntimeError``; if the reference solve fails a qualification check.

    Notes
    -----
    The function has no option for the iteration limit of :func:`solve_brachistochrone`
    (100). Brent's method converges for every residual with a sign change, and endpoint
    ratios ``vertical/horizontal`` from ``1e-3`` to ``1e3`` needed at most 19 iterations. A
    stop at the limit can only raise :class:`UnqualifiedCycloidError`. The root tolerances
    and the endpoint check are the accuracy controls.
    """
    # Check the inputs before the run folder opens, so an invalid call creates no folder. The
    # checks repeat those of solve_brachistochrone and bead_slide_time.
    distances = _vector([horizontal_distance, vertical_distance], size=2, name="endpoint distances")
    if np.any(distances <= 0.0):
        raise ValueError("endpoint distances must be positive")
    tolerances = _vector(
        [root_absolute_tolerance, root_relative_tolerance, endpoint_tolerance],
        size=3,
        name="solver tolerances",
    )
    if np.any(tolerances <= 0.0) or root_relative_tolerance < 4.0 * np.finfo(float).eps:
        raise ValueError("solver tolerances must be positive and root_relative_tolerance >= 4*eps")
    point_count = _vector([number_points], size=1, name="number_points")[0]
    if point_count < 2.0 or point_count != np.floor(point_count):
        raise ValueError("number_points must be an integer of at least two")
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(folder_name="engineering_applications", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}")
        cycloid = solve_brachistochrone(
            horizontal_distance,
            vertical_distance,
            root_absolute_tolerance=root_absolute_tolerance,
            root_relative_tolerance=root_relative_tolerance,
            endpoint_tolerance=endpoint_tolerance,
        )
        numerical_time = float(
            bead_slide_time(
                [cycloid.absolute_height], [horizontal_distance, vertical_distance, number_points]
            )[0]
        )
        print("brachistochrone", cycloid.radius, cycloid.terminal_angle, cycloid.travel_time)
        print("sampled-polyline time", numerical_time)
    return cycloid, numerical_time


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Solve the bead-slide brachistochrone and record the run below RESULTS in the "
            "current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no run folder")
    arguments = parser.parse_args()
    # run() prints its results and records them in the run folder.
    run(results_folder=None if arguments.no_save else "RESULTS")
