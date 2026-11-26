# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate bead travel time and simplified vehicle crash responses.

The module provides the physical models of a bead slide, a two-variable crash, and a
five-variable crash.
Running the module solves a bead's fastest-descent curve and prints
its parameters and formula-based and numerical travel times.
car_crash_good_geometry returns the analytic region of good designs of the
two-variable crash and its largest box, a reference for computed solution spaces.
good_area_fraction returns the exact share of a force box that holds good designs.
The adjacent crash_box_solution_space.py lesson uses both functions for a box study.
The adjacent crash_score_landscape.py, crash_point_optimization.py, and xray_session.py
examples also use the crash functions.
Importing the module performs no simulation and creates no figures.

Supported numeric domain: ordinary engineering magnitudes in double precision.
The crash formulas use their plain form, for example ``0.5*m*v0**2 - F1*d1 - F2*d2``.
They do not rescale products that leave the double-precision range.
A crash response that is not finite raises ValueError that names the quantity.
The cycloid functions keep a small-angle series, because near-vertical endpoints are
ordinary geometry inside this domain.

By default, :func:`run` records its console output in a new
``RESULTS/engineering_applications/<timestamp>`` folder below the current folder. Direct
execution calls :func:`run` with this default. To write no file, call
``run(results_folder=None)`` or run the script with ``--no-save``. The example draws no figure.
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
#: Why the angle solve of :func:`solve_brachistochrone` stopped: ``"converged"`` (Brent's method
#: met its tolerances), ``"iteration-limit"`` (``max_iterations`` reached first),
#: ``"evaluation-limit"`` (the next residual evaluation would exceed
#: ``max_function_evaluations``), or ``"callback-stop"`` (the callback returned true).
type CycloidSolveTermination = Literal[
    "converged", "iteration-limit", "evaluation-limit", "callback-stop"
]
#: Qualification checks of a cycloid reference, in the order of the check: the solve converged,
#: the radius is positive and finite, the angle lies on the first arch, and the endpoint errors
#: meet the endpoint tolerance.
type CycloidCheck = Literal["termination", "radius", "first-arch", "endpoint-residual"]


@dataclass(frozen=True, slots=True, eq=False)
class CycloidSolveStep(ImmutableArrayRecord):
    """Store one residual evaluation of the cycloid angle solve, as the callback receives it.

    :func:`solve_brachistochrone` creates one record after each evaluation of the scaled angle
    residual and passes it to its ``callback``.

    Attributes
    ----------
    evaluation : int
        One-based count of residual evaluations so far, bracket ends included. The first two
        records are the bracket ends.
    angle : float
        Evaluated cycloid angle, in radians, in ``[0, 2*pi]``.
    residual : float
        Scaled residual ``f(angle)`` of the angle equation (see
        :func:`solve_brachistochrone`). A positive value means that the angle lies below the
        root.
    """

    evaluation: int
    angle: float
    residual: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CycloidSolveEvidence(ImmutableArrayRecord):
    """Store how the cycloid angle solve ended and which qualification checks it failed.

    :func:`solve_brachistochrone` builds this record for every solve. A qualified solve returns
    it in :attr:`BrachistochroneSolution.evidence`. An unqualified solve raises
    :class:`UnqualifiedCycloidError` with the record in its ``evidence`` attribute, so a
    failed solve can be inspected.

    Attributes
    ----------
    termination : {"converged", "iteration-limit", "evaluation-limit", "callback-stop"}
        Why the angle solve stopped (:data:`CycloidSolveTermination`).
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
        Failed qualification checks, in the order of :data:`CycloidCheck`. Empty for a
        qualified solve.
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

    :func:`solve_brachistochrone` raises this error. It is a ``RuntimeError``, so code that
    catches ``RuntimeError`` also catches it.

    Parameters
    ----------
    message : str
        Error text: ``"brachistochrone reference is unqualified: "`` and the reasons.
    evidence : CycloidSolveEvidence
        Evidence of the failed solve. Its ``failed_checks`` is not empty.

    Attributes
    ----------
    evidence : CycloidSolveEvidence
        The ``evidence`` input, for inspection of the failed solve.
    """

    def __init__(self, message: str, evidence: CycloidSolveEvidence) -> None:
        """Store the message and the evidence of the failed solve.

        Parameters
        ----------
        message : str
            Error text.
        evidence : CycloidSolveEvidence
            Evidence of the failed solve.

        Returns
        -------
        None
            No return value.
        """
        super().__init__(message)
        self.evidence = evidence


class _CycloidSolveStopError(Exception):
    """End the bracketed angle solve early, after an allowance stop or a callback stop.

    The counted residual of :func:`solve_brachistochrone` raises this private signal, and the
    function catches it around ``scipy.optimize.brentq``. Brent's method has no option for an
    evaluation allowance or a callback, so an exception is the only way to end it early.

    Parameters
    ----------
    termination : {"evaluation-limit", "callback-stop"}
        Reason for the stop.
    """

    def __init__(self, termination: CycloidSolveTermination) -> None:
        """Store the reason for the stop.

        Parameters
        ----------
        termination : {"evaluation-limit", "callback-stop"}
            Reason for the stop.

        Returns
        -------
        None
            No return value.
        """
        super().__init__(termination)
        self.termination: CycloidSolveTermination = termination


@dataclass(frozen=True, slots=True, eq=False)
class BrachistochroneSolution(ImmutableArrayRecord):
    """Store cycloid parameters for a frictionless bead's fastest descent between two points.

    This path is the brachistochrone.
    Its start is the origin, and its endpoint lies below the origin.
    A cycloid is the curve traced by a point on a circle as that circle rolls along a straight line.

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
        """Return the formula-based frictionless travel time under gravity.

        No explicit inputs.

        Returns
        -------
        float
            Descent time in seconds, computed with gravitational acceleration
            ``9.80 m/s²``. Endpoint distances and ``radius`` must therefore be
            expressed in metres for the time to be physically consistent.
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
            If any requested position lies outside the solved horizontal interval.

        Notes
        -----
        The cycloid is parameterized on a dense angular grid and inverted with
        shape-preserving cubic interpolation.
        This is piecewise cubic Hermite interpolation (PCHIP).

        Shape-preserving interpolation constructs a smooth curve without introducing
        extra extrema between monotone data points.
        Below ``abs(theta) = 1``, a Taylor series evaluates ``theta - sin(theta)`` without
        subtracting nearly equal values (:func:`_angle_minus_sine`). This avoids loss of
        significant digits, called cancellation. A half-angle identity evaluates the vertical
        drop. The grid retains the specified endpoint coordinates and heights exactly.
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

    A good design meets all performance requirements. This model has no physical
    feasibility requirement, so every good design is also valid.
    :func:`car_crash_good_geometry` returns this record. It is an analytic reference for a
    computed box solution space in the force plane ``(F1, F2)``.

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
    ``theta - sin(theta) = theta**3/3! - theta**5/5! + theta**7/7! - ...``. Each term is the
    previous one times ``-theta**2 / ((2k)(2k + 1))``. The nested (Horner) loop sums the terms
    through ``theta**17/17!``, from the last term to the first. For ``abs(theta) < 1``, the
    first omitted term, ``theta**19/19!``, is below ``0.25 * eps`` relative to the sum.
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
    Near zero, ``theta`` and ``sin(theta)`` are nearly equal, so their direct difference loses
    leading digits; this loss is called cancellation. Its relative error is about
    ``3 * eps / theta**2``: ``7e-10`` at ``theta = 1e-3``. At ``theta = 1``,
    the subtraction has a rounding bound of about ``3 * eps``. Below ``abs(theta) = 1``,
    the Taylor series of
    :func:`_angle_minus_sine_series_ratio` replaces the difference.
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
    A residual is the difference between a predicted endpoint coordinate and its required
    value. The residuals are signed and not squared. A squared residual has a double root:
    its derivative is zero at the solution. Newton-type solvers then converge slowly and
    resolve the parameters only to about the square root of machine precision. Squaring
    also removes the sign, which tells on which side of the endpoint the cycloid ends.

    A Taylor series for ``theta - sin(theta)`` below ``abs(theta) = 1``
    (:func:`_angle_minus_sine`) and the half-angle identity
    ``1 - cos(theta) = 2*sin(theta/2)**2`` retain accuracy near a vertical descent. Direct
    subtraction of nearly equal values there loses significant digits; this loss is
    called cancellation. Near the series threshold, rounding analysis gives a relative
    error bound of about ``3*eps`` for the horizontal factor. The half-angle identity
    avoids the vertical subtraction. :func:`solve_brachistochrone`
    does not use this function: it eliminates the radius and solves one bracketed angle
    equation.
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

    The function returns the radius and terminal angle of the cycloid joining
    the specified positive horizontal and downward distances, with the evidence of the solve.
    The path assumes constant gravity and no friction.
    A bracketed angle solve selects the physical solution without an initial guess.
    An optional evaluation allowance caps the residual evaluations, and an optional callback
    sees every evaluation and can stop the solve. The function then checks the solved cycloid.
    A cycloid that fails a check raises :class:`UnqualifiedCycloidError` with the evidence.

    Parameters
    ----------
    horizontal_distance : float
        Positive horizontal endpoint displacement.
    vertical_distance : float
        Positive downward endpoint displacement.
    root_absolute_tolerance : float, default=1e-14
        Positive finite absolute angle tolerance of the bracketed root solver, in radians.
    root_relative_tolerance : float, default=1e-14
        Finite relative angle tolerance, at least four times machine epsilon.
    max_iterations : int, default=100
        Positive maximum number of bracketed root iterations.
    endpoint_tolerance : float, default=1e-8
        Positive finite relative tolerance for each reconstructed endpoint coordinate.
    max_function_evaluations : int or None, default=None
        Evaluation allowance: the largest number of residual evaluations, an integer of at
        least one, bracket ends included. ``None`` sets no allowance. A solve that needs one
        more evaluation stops with the termination ``"evaluation-limit"``, which never
        qualifies.
    callback : callable or None, default=None
        Function ``callback(step) -> bool`` called after each residual evaluation with a
        :class:`CycloidSolveStep`. A true return stops the solve with the termination
        ``"callback-stop"``, which never qualifies. An exception of the callback propagates.
        A callback that prints each step shows the progress of the solve.

    Returns
    -------
    BrachistochroneSolution
        Positive cycloid radius, terminal angle, endpoint distances,
        derived travel-time/height evaluators, and the solve evidence in ``evidence``
        (termination ``"converged"`` and no failed check).

    Raises
    ------
    ValueError
        If an endpoint distance or a solver option is outside its documented domain:
        ``"max_function_evaluations must be None or a positive integer"`` for the allowance.
        The check runs before the first residual evaluation. SciPy ``brentq`` also raises
        ``ValueError``, without evidence, when rounding leaves no sign change on the bracket:
        a shallow endpoint with ``x/y`` beyond about ``2e32`` (see Notes).
    TypeError
        If ``callback`` is neither ``None`` nor callable.
    UnqualifiedCycloidError
        A ``RuntimeError`` subclass. Raised if the solved cycloid fails a qualification
        check. Its ``evidence`` holds the record of the failed solve. The message is
        ``"brachistochrone reference is unqualified: "`` followed by the reasons, joined by
        ``"; "``, in the order of the checks.

    Notes
    -----
    The solve enforces the parametric equations
    ``x = r(theta - sin(theta))`` and ``y = r(1 - cos(theta))``. A bracketed
    scalar solve on the physical angle interval avoids initial-guess dependence.

    A bracket identifies an angle interval containing a sign change of the scalar residual.
    A residual is the difference between the predicted endpoint relationship and its required value.

    Theory of the angle equation. The ratio of the two parametric equations eliminates the
    radius: ``(theta - sin(theta))/(1 - cos(theta)) = x/y``. On ``0 < theta < 2*pi`` the left
    side increases monotonically from 0 to infinity, so the equation has exactly one root
    there. The solved function has no false root at zero. With ``xs, ys`` the distances
    divided by their maximum, it is ``f(theta) = xs*v(theta) - ys*h(theta)`` with
    ``h = (theta - sin(theta))/theta**2`` and ``v = (1 - cos(theta))/theta**2``. Then
    ``f(0) = xs/2 > 0`` and ``f(2*pi) = -ys/(2*pi) < 0``, so ``[0, 2*pi]`` is a bracket.
    A positive ``f`` means the angle lies below the root. Below ``theta = 1``, a series
    replaces the direct difference in ``h`` to avoid cancellation.

    Evaluation allowance and callback. The allowance is a hard cap on residual evaluations.
    Before each evaluation, the count is compared with the allowance; at the allowance, the
    solve stops. Brent's method evaluates the bracket ends first (angle 0, then ``2*pi``), so
    an allowance of 1 or 2 always stops. After each evaluation, the callback receives the
    count, the angle, and the residual. Brent's method has no option for either control, so a
    private exception ends it; the evidence then reports the last evaluated angle and no
    iteration count.

    Radius. The radius comes from the larger endpoint factor: ``r = x/(theta - sin(theta))``
    when ``theta - sin(theta) >= 1 - cos(theta)``, else ``r = y/(1 - cos(theta))``. The
    smaller factor vanishes at one end of the bracket and would amplify its rounding error.

    Qualification checks, in this order (:data:`CycloidCheck`):

    1. ``"termination"``: the angle solve converged.
    2. ``"radius"``: the radius is positive and finite.
    3. ``"first-arch"``: ``0 < theta < 2*pi``.
    4. ``"endpoint-residual"``: the endpoint errors ``e`` exist, are finite, and meet
       ``abs(e_i) <= endpoint_tolerance * d_i`` for each coordinate, with ``d = [x, y]``.

    The cycloid
    is homogeneous in the endpoint: scaling ``x`` and ``y`` by ``c`` scales ``r`` by ``c`` and
    keeps ``theta``, so each error scales by ``c`` too. A test relative to each distance
    therefore does not depend on the length unit. The default checks each coordinate
    to 1e-8 of itself. Extreme aspect ratios can leave a coordinate unresolved because
    of angle rounding or the chosen root tolerances. Beyond an aspect ratio ``y/x`` or ``x/y``
    of about ``1e14``, double precision cannot resolve the smaller coordinate to the default
    tolerance. The independent endpoint check
    then raises :class:`UnqualifiedCycloidError`. A tighter endpoint tolerance can reject less
    extreme aspect ratios. The threshold depends on the endpoint and solver settings.

    Far beyond that limit, rounding at the bracket ends decides the outcome. For a shallow
    endpoint with ``x/y`` beyond about ``2e32``, the computed ``f(2*pi)`` stays positive. In
    double precision, ``sin(pi)`` is about ``1.2e-16`` instead of 0, so ``v(2*pi)`` is about
    ``7.6e-34`` instead of 0, and ``ys*h(2*pi)`` is smaller than ``xs*v(2*pi)``. This range
    includes every scaled vertical distance that underflows to zero. The interval
    ``[0, 2*pi]`` then has no sign change, so Brent's method (SciPy ``brentq``) raises
    ``ValueError("f(a) and f(b) must have different signs")`` after the two bracket-end
    evaluations. That error carries no evidence. For a steep endpoint, ``f(0) = xs/2`` is
    positive or underflows to zero, so the bracket holds. From a ratio ``y/x`` of about
    ``1e16``, the solve converges to the angle 0 and raises :class:`UnqualifiedCycloidError`
    with the failed checks ``"radius"``, ``"first-arch"``, and ``"endpoint-residual"``.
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
        """Return the scaled cycloid angle residual without the artificial zero-angle root.

        The function divides the endpoint factors by angle squared.
        Below an angle of 1, the series of :func:`_angle_minus_sine_series_ratio` replaces
        the direct difference to avoid cancellation.

        Cancellation loses significant digits when nearly equal terms are subtracted.
        A series expansion evaluates the small-angle relationship using powers of the angle.

        Parameters
        ----------
        angle : float
            Candidate terminal angle in radians on the first cycloid arch.

        Returns
        -------
        float
            Scaled horizontal-to-vertical endpoint residual.
            A sign change brackets the physical root.
            The enclosing function supplies positive endpoint distances normalized by their maximum.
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

        Parameters
        ----------
        angle : float
            Candidate terminal angle in radians, in ``[0, 2*pi]``.

        Returns
        -------
        float
            Scaled residual of :func:`residual`.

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
    """Estimate descent time along each supplied height curve.

    Place the horizontal points quadratically, most closely near the start at rest.
    Integrate time exactly along each straight segment under ``9.80 m/s²`` gravity.
    Conservation of energy sets speed from the loss of
    height, including the integrable launch singularity.

    Parameters
    ----------
    curves : sequence of callable
        Curve functions ``height = f(horizontal_position)``. Each callable
        must accept a one-dimensional grid and return one finite height per
        grid point. Heights are absolute: the curve must start at
        ``distance_y``, finish at zero, and never rise above its start.
    system_parameters : array_like of shape (3,)
        ``[distance_x, distance_y, number_points]``. Distances must be positive
        and ``number_points`` must be an integer of at least two. Use metres
        for distances to obtain times in seconds.

    Returns
    -------
    ndarray of shape (n_curves,)
        Estimated descent time for every curve, in seconds when lengths are in metres.

    Raises
    ------
    ValueError
        If the configuration is invalid. Also if a curve returns the wrong shape, NaN
        (not a number) or infinite values, or inconsistent endpoints, or if it rises above
        its start.

    Notes
    -----
    The horizontal grid is ``distance_x * linspace(0, 1, number_points)**2``.
    Its short initial segments resolve the rapid speed change after release.
    On each straight segment, gravity has a constant tangential acceleration.
    The mean speed is therefore exactly ``(v0 + v1)/2``, and segment time is
    ``2*length/(v0 + v1)``. Only the smooth curve's polyline geometry is approximated.

    A flat segment at the initial height has infinite travel time because
    the bead starts at rest. Smooth-curve accuracy is controlled by polyline
    refinement; every straight descent is exact at any supported grid size.

    A callable is a function or object supporting a function call.
    The launch singularity is an unbounded time-per-distance value at zero speed whose
    integrated time remains finite.
    Polyline refinement adds straight segments to approximate the supplied smooth curve
    more closely.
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
    """Return signed energy balance, peak acceleration, and deformation order.

    Two structures absorb energy with constant collapse forces ``F1`` and ``F2`` over critical
    displacements ``d1`` and ``d2``.
    The model subtracts their available absorption work from initial kinetic energy.
    It divides the larger collapse force by vehicle mass for the peak acceleration.
    The force difference indicates whether the first structure collapses before the second.
    This simplified model uses constant forces and does not represent a time-resolved crash
    simulation.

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

    Notes
    -----
    Energy balance is initial kinetic energy minus the available force-displacement
    work. A nonpositive value means sufficient absorption capacity in this model.
    A negative balance is an absorption margin, not negative physical kinetic energy.
    The model does not simulate the stopping event or limit work to the initial energy.
    Each structure presses on the vehicle with its collapse force while it deforms.
    Newton's second law, ``F = m*a``, turns the larger force into the peak acceleration.
    Under the intended collapse order ``F1 <= F2``, the peak acceleration is ``F2 / mass``.
    The signed order signal records whether this order holds.

    Supported input domain: ordinary engineering magnitudes in double precision.
    A typical domain has ``F1`` and ``F2`` in ``[1e5, 1e6] N`` with
    ``[mass, d1, d2, v0] = [2000 kg, 0.3 m, 0.3 m, 15.6 m/s]``.
    Each response uses its plain formula. Outside the domain, a product can overflow,
    and the response that is not finite raises ValueError.
    Near a zero balance, kinetic energy and absorption work are nearly equal.
    Their difference then has an absolute rounding error of a few machine epsilons
    times the kinetic energy. Machine epsilon, about ``2.2e-16``, is the relative spacing
    of double-precision numbers. A balance smaller than this error does not establish its sign.

    References
    ----------
    Zimmermann, M. and von Hoessle, J. E. (2013), "Computing solution spaces
    for robust design", *International Journal for Numerical Methods in
    Engineering*, 94, 290-307.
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
    """Return crash measures for variable forces, vehicle mass, and deformation distances.

    The function uses the same constant-force energy, peak-acceleration, and deformation-order
    equations as car_crash_2d. All rows share the specified impact speed. The five design columns
    provide the remaining model inputs.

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
    A zero critical displacement is allowed. That
    structure then absorbs no energy, but its force still enters the peak acceleration.
    A negative energy balance denotes available absorption margin.
    See :func:`car_crash_2d` for the signed energy and order interpretations
    and for the supported input domain and rounding near a zero balance.
    The X-Ray workbook example uses ``F1`` and ``F2`` in ``[0, 1e6] N`` and mass in
    ``[1500, 2500] kg``. It uses ``d1`` and ``d2`` in ``[0, 0.6] m`` and ``v0 = 15.4 m/s``.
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

    A good design meets all performance requirements. The good forces ``(F1, F2)``
    of :func:`car_crash_2d` meet three conditions. They absorb the initial kinetic energy.
    They keep the force order ``F1 <= F2``. They stay below the force that the acceleration
    limit permits. This function computes that region and its largest axis-aligned box in
    closed form. These results serve as analytic references to check a computed box solution
    space.
    This model has no physical feasibility requirement, so every good design is valid.
    The function does not choose an initial design. A caller states that choice itself.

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
        empty because the permitted force cannot absorb the initial energy.

    Notes
    -----
    The steps are:

    1. The function computes the kinetic energy ``E = m*v0**2/2`` and the permitted force
       ``M = m*maximum_acceleration``.
    2. The constraints are ``d1*F1 + d2*F2 >= E`` and ``0 <= F1 <= F2 <= M``. With equal
       forces, the smallest force that absorbs ``E`` is ``E/(d1 + d2)``. The region is empty
       when ``M <= E/(d1 + d2)``.
    3. The function builds the polygon. Its vertices are ``(E/(d1+d2), E/(d1+d2))``,
       ``(M, M)``, and the point where the energy line meets ``F2 = M``. When that point has
       ``F1 < 0``, the energy line meets ``F1 = 0`` first at ``F2 = E/d2``, and the region is
       a quadrilateral.
    4. Energy is smallest at the lower-left box corner ``(l, u)``. When ``l > 0``, the energy
       boundary is tight there. Force order is tight at ``(u, u)``, the lower-right corner
       when ``F1`` is horizontal and ``F2`` vertical. A maximal box therefore has the bounds
       ``[l, u; u, M]``, with ``l = max(0, (E - d2*u)/d1)``. Its area is ``(u - l)*(M - u)``.
    5. Before ``l`` reaches zero, at ``u = E/d2``, this quadratic is maximized at
       ``u = (M + E/(d1 + d2))/2``. Afterwards, the area is ``u*(M - u)``, maximized at
       ``u = M/2`` within that second interval. The function clamps each stationary point to
       its interval and keeps the larger area.

    The formulas use their plain form, so ordinary engineering magnitudes are the supported
    domain.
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
    if maximum_force <= equal_force:
        raise ValueError(
            "crash good region is empty: the acceleration limit cannot absorb the energy"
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
    probability that a uniform design of the box is good. A good design meets every
    performance requirement. The share has no sampling error, unlike a share of random draws.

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
    The steps are:

    1. Drop the repeated last vertex of the closed polygon.
    2. Clip the open vertex list with the four half-planes ``F1 >= lower[0]``,
       ``F1 <= upper[0]``, ``F2 >= lower[1]``, and ``F2 <= upper[1]``, in this order. A vertex
       on the bound counts as inside. An edge that crosses the bound adds the crossing point,
       with the bound coordinate set exactly. An empty list gives the share ``0.0`` at once.
       This method is Sutherland-Hodgman clipping.
    3. Compute the area of the clipped polygon with the shoelace formula, on coordinates
       relative to the lower box corner, and divide it by the box area. Clamp the share to
       ``[0, 1]`` against rounding.

    Theory: the good region is an intersection of half-planes, so its polygon is convex.
    Clipping a convex polygon by a half-plane gives the convex intersection. The clipped list
    is therefore the exact intersection polygon, and the share is exact up to rounding.
    Coordinates relative to the box corner are small beside the forces, so the cross products
    of the shoelace formula lose fewer digits to cancellation. The share is available only
    because this model has a known polygon of good designs. For a general model, estimate the
    purity from new samples, for example with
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
    NumPy applies shared values to every row through broadcasting, which expands compatible axes.
    Array operations evaluate all design rows together; this is vectorization.
    The energy balance subtracts the two work terms in sequence. This order differs from
    the grouping ``0.5*m*v0^2 - (F1*d1 + F2*d2)`` only by rounding.
    The product ``speed * speed`` overflows to infinity for a Python float, but
    ``speed**2`` raises OverflowError.
    Overflow and invalid-operation warnings are suppressed during the formulas.
    The finiteness check after the formulas is the single range signal.
    The deformation order needs no check: for finite, nonnegative forces,
    ``|F1 - F2| <= max(F1, F2)``, so the difference cannot overflow.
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
    """Convert input to a finite design matrix and check its column count.

    Each row represents one design.
    The function applies the shared sample validator before it checks this model's required
    width.

    Parameters
    ----------
    value : ArrayLike
        Value coercible to a floating-point NumPy array.
    width : int or None, optional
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

    Notes
    -----
    Coercible means NumPy can convert the input to an array. Float64 stores each
    floating-point value in 64 bits.
    """

    samples = as_samples(value, name=name)
    if samples.ndim != 2 or (width is not None and samples.shape[1] != width):
        expected = "a matrix" if width is None else f"a sample-major matrix with {width} columns"
        raise ValueError(f"{name} must be {expected}")
    if np.any(~np.isfinite(samples)):
        raise ValueError(f"{name} must contain finite values")
    return samples


def _vector(value: ArrayLike, *, size: int, name: str) -> FloatArray:
    """Convert input to a finite vector with the specified number of entries.

    The function applies the shared vector validator, then checks the required length.

    Parameters
    ----------
    value : ArrayLike
        Input convertible to a real-valued floating-point vector.
    size : int
        Required number of entries.
    name : str
        Input name used in validation errors.

    Returns
    -------
    ndarray of shape (size,)
        Finite real vector accepted by the physical model.

    Raises
    ------
    ValueError
        If the input is complex, has the wrong shape or length, or contains nonfinite values.

    Notes
    -----
    Shared physical parameters use one vector for all design rows. Checking its length prevents
    misinterpreting one quantity as another. Nonfinite values cannot describe the model's inputs.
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
    """Compare the cycloid reference with its sampled-polyline descent time.

    The function prints the cycloid radius, terminal angle, and formula-based travel time, and
    then the sampled-polyline travel time.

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
        Parent of a new timestamped ``engineering_applications`` run folder that records the
        console output. A relative path is relative to the current folder. The console prints
        the run folder first. None writes no file.

    Returns
    -------
    solution, numerical_time : tuple[BrachistochroneSolution, float]
        Cycloid parameters and the sampled-polyline time in seconds. Inspect these values
        interactively or step through this function with a debugger.

    Raises
    ------
    ValueError
        If an input is outside its documented domain. The check runs before the run folder
        opens, so an invalid call writes no file.
    RuntimeError
        If the reference solve fails its endpoint check (see :func:`solve_brachistochrone`).

    Notes
    -----
    The polyline time converges to the cycloid's formula-based time as the grid is refined.
    Solver convergence and the independent endpoint check remain separate result signals.
    The run context restores console streams after success or an exception.

    The reference solve keeps the iteration limit of :func:`solve_brachistochrone` (100), and
    this function has no option for it. The solve is a bracketed root search (Brent's method)
    on the angle interval ``[0, 2*pi]``, which holds a sign change of the residual. Brent's
    method keeps a bracket and takes a bisection step when an interpolation step does not
    shrink the bracket enough, so it converges for every continuous residual with a sign change.
    In a measurement with this function, endpoint ratios ``vertical/horizontal`` from ``1e-3``
    to ``1e3`` needed at most 19 iterations. A stop at the limit returns no solution: the solve
    raises ``RuntimeError``. An option for the limit here could therefore only produce that
    error.
    The root tolerances and the endpoint check remain the accuracy controls.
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
