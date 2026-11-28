# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw the restriction curves of a hollow steel bar and the band of valid sections.

Problem. One hollow circular steel bar (a tube) of length 1 m carries an axial compressive
force of 60 kN. Its outer radius ``R`` and its wall thickness ``t`` are the two design
variables. Five requirements limit the section; each one has an equality boundary ``t(R)``:

1. stiffness: the axial displacement ``F*L/(E*A)`` stays below 1.5 times the displacement of
   the reference section (``R = 50 mm``, ``t = 5 mm``). Accepted side: ``t`` above the
   boundary.
2. mass: the mass ``rho*A*L`` stays below the mass of the reference section. Accepted side:
   ``t`` below the boundary.
3. yield: the stress ``F/A`` stays below the yield strength divided by 3. Accepted side:
   ``t`` above.
4. global (Euler) buckling: the Euler load divided by 10 is at least ``F``. Accepted side:
   ``t`` at or above.
5. local (thin-shell) buckling: the local critical stress divided by 20 is at least ``F/A``.
   Accepted side: ``t`` at or above.

Stiffness and strength want more area, and mass wants less, so the requirements compete. A
section meets all of them only inside a band between the stiffness, yield, and buckling
boundaries below and the mass boundary above. The buckling boundaries depend on the radius
in another way than the area boundaries do, so they bound the band at small radii.

Assumptions. Linear elasticity, an ideal pinned-end Euler column of effective length ``L``,
the thin-shell local critical stress ``E / sqrt(3*(1 - nu**2)) * t / R`` (the formula of
:func:`designoptpy.truss.evaluate_truss_bar_properties_movable_nodes`), and no imperfection
(knock-down) factor. The safety factors are illustrative, not calibrated design factors.

Output. :func:`run` computes the boundaries on a radius grid and the requirement flags of
uniformly drawn sections. It prints, for each requirement, its accepted side and the
smallest grid radius with a boundary, then the number of samples that meet each requirement
and all of them, and the elapsed time. It shows one figure: the five boundaries in
centimetres and millimetres and the sampled sections that meet every requirement.

By default, :func:`run` records a new ``RESULTS/truss_bar_restrictions/<timestamp>`` run
folder below the current folder. It holds ``Console Output.txt``, the figure
``truss_bar_restrictions.png``, the arrays in ``restrictions.npz``, and ``Results.json``, the
problem, the counts, the seed, and the summary of each requirement. Direct execution calls
:func:`run` with this default. To write no file, call ``run(results_folder=None)`` or run
the script with ``--no-save``; ``--no-show`` opens no figure window.

For experiments, call :func:`thickness_boundaries` and :func:`requirement_flags` directly,
or :func:`compute_bar_restrictions` for a sampled study. Change the material or the factors
with ``dataclasses.replace(BarRestrictionProblem(), ...)``.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_samples,
    as_vector,
)
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import random_sample
from designoptpy.core.validation import validate_integer
from designoptpy.truss import tube_section_properties

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

#: Requirement names, in the row order of :func:`thickness_boundaries` and the column order of
#: :func:`requirement_flags`.
REQUIREMENT_NAMES: Final[tuple[str, ...]] = (
    "stiffness",
    "mass",
    "yield",
    "global buckling",
    "local buckling",
)
_ACCEPTED_SIDES: Final[tuple[str, ...]] = ("above", "below", "above", "above", "above")
"""Side of each boundary where the wall thickness meets the requirement."""


def _real(value: object, name: str) -> float:
    """Return a finite real number as a built-in float.

    Parameters
    ----------
    value : object
        Candidate value: a Python or NumPy integer or float. A Boolean is not a number here.
    name : str
        Field name used in the error messages.

    Returns
    -------
    float
        ``value`` as a finite float.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is not finite.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _range(value: object, name: str, *, zero_allowed: bool) -> tuple[float, float]:
    """Return a finite increasing pair ``(low, high)`` of floats.

    Parameters
    ----------
    value : object
        Candidate pair of real numbers.
    name : str
        Field name used in the error messages.
    zero_allowed : bool
        Whether ``low`` may be zero (``0 <= low``) or must be positive (``0 < low``).

    Returns
    -------
    tuple[float, float]
        The pair as floats.

    Raises
    ------
    TypeError
        If an entry is not a real number.
    ValueError
        If ``value`` is not a pair, an entry is not finite, or the pair is not increasing from
        a nonnegative (or positive) lower end.
    """
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must hold two values")
    low, high = (_real(entry, name) for entry in value)
    if (low < 0.0 if zero_allowed else low <= 0.0) or not low < high:
        bound = "0 <= low < high" if zero_allowed else "0 < low < high"
        raise ValueError(f"{name} must satisfy {bound}")
    return low, high


@dataclass(frozen=True, slots=True, kw_only=True)
class BarRestrictionProblem:
    """Store the bar, the material, the load, and the requirement factors of the study.

    The defaults are the steel study. The factors are illustrative, not calibrated design
    factors. Another material is one ``dataclasses.replace`` away, for example aluminium:
    ``replace(BarRestrictionProblem(), young_modulus=70e9, poisson_ratio=0.33,
    density=2700.0, yield_strength=310e6)``.

    Attributes
    ----------
    length : float, default=1.0
        Bar length ``L`` in metres, also the effective buckling length.
    young_modulus : float, default=210e9
        Young's modulus ``E`` in pascals.
    poisson_ratio : float, default=0.3
        Poisson ratio ``nu``, with magnitude below one.
    density : float, default=7850.0
        Density ``rho`` in kilograms per cubic metre.
    yield_strength : float, default=250e6
        Yield strength ``sigma_y`` in pascals.
    compressive_force : float, default=60000.0
        Axial compressive force ``F`` in newtons.
    reference_radius : float, default=0.05
        Outer radius of the reference section in metres.
    reference_thickness : float, default=0.005
        Wall thickness of the reference section in metres, below ``reference_radius``.
    displacement_factor : float, default=1.5
        Displacement limit as a multiple of the reference displacement.
    mass_factor : float, default=1.0
        Mass limit as a multiple of the reference mass.
    yield_safety_factor : float, default=3.0
        Divisor of the yield strength.
    global_buckling_safety_factor : float, default=10.0
        Divisor of the Euler load.
    local_buckling_safety_factor : float, default=20.0
        Divisor of the local critical stress.
    radius_range : tuple[float, float], default=(0.001, 0.15)
        Outer-radius range of the boundary grid in metres, ``0 < low < high``.
    sample_radius_range : tuple[float, float], default=(0.01, 0.15)
        Outer-radius range of the sampled sections in metres, ``0 <= low < high``.
    sample_thickness_range : tuple[float, float], default=(0.0, 0.014)
        Wall-thickness range of the sampled sections in metres, ``0 <= low < high``.

    Raises
    ------
    TypeError
        If a value is not a real number.
    ValueError
        If a scalar other than ``poisson_ratio`` is not positive and finite, ``poisson_ratio``
        is not finite with magnitude below one, ``reference_thickness`` is not below
        ``reference_radius``, or a range breaks its rule. The message names the field.
    """

    length: float = 1.0
    young_modulus: float = 210e9
    poisson_ratio: float = 0.3
    density: float = 7850.0
    yield_strength: float = 250e6
    compressive_force: float = 60_000.0
    reference_radius: float = 0.05
    reference_thickness: float = 0.005
    displacement_factor: float = 1.5
    mass_factor: float = 1.0
    yield_safety_factor: float = 3.0
    global_buckling_safety_factor: float = 10.0
    local_buckling_safety_factor: float = 20.0
    radius_range: tuple[float, float] = (0.001, 0.15)
    sample_radius_range: tuple[float, float] = (0.01, 0.15)
    sample_thickness_range: tuple[float, float] = (0.0, 0.014)

    def __post_init__(self) -> None:
        """Validate every field and store the numbers as floats.

        No explicit inputs. The method reads the fields of this record.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError, ValueError
            As listed in the class documentation.
        """
        for item in fields(self):
            name = item.name
            if name.endswith("range"):
                pair = _range(getattr(self, name), name, zero_allowed=name != "radius_range")
                object.__setattr__(self, name, pair)
                continue
            number = _real(getattr(self, name), name)
            if name == "poisson_ratio":
                if not abs(number) < 1.0:
                    raise ValueError("poisson_ratio must have a magnitude below one")
            elif number <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, number)
        if not self.reference_thickness < self.reference_radius:
            raise ValueError("reference_thickness must be below reference_radius")


def _problem(problem: BarRestrictionProblem | None) -> BarRestrictionProblem:
    """Return the given problem, or the default problem for ``None``.

    Parameters
    ----------
    problem : BarRestrictionProblem or None
        Candidate problem.

    Returns
    -------
    BarRestrictionProblem
        The problem to use.

    Raises
    ------
    TypeError
        If ``problem`` is neither ``None`` nor a ``BarRestrictionProblem``.
    """
    if problem is None:
        return BarRestrictionProblem()
    if not isinstance(problem, BarRestrictionProblem):
        raise TypeError("problem must be a BarRestrictionProblem")
    return problem


def _reference_responses(problem: BarRestrictionProblem) -> tuple[float, float]:
    """Return the axial displacement and the mass of the reference section.

    Parameters
    ----------
    problem : BarRestrictionProblem
        Bar, material, load, and reference section.

    Returns
    -------
    tuple[float, float]
        Displacement ``F*L/(E*A_ref)`` in metres and mass ``rho*A_ref*L`` in kilograms, with
        the reference area ``A_ref = pi * t_ref * (2*R_ref - t_ref)`` in square metres. The
        factored area avoids the cancellation of two nearly equal squared radii.
    """
    area = (
        math.pi
        * problem.reference_thickness
        * (2.0 * problem.reference_radius - problem.reference_thickness)
    )
    displacement = problem.compressive_force * problem.length / (problem.young_modulus * area)
    return displacement, problem.density * area * problem.length


def _thickness_for_area(radius: FloatArray, area: float) -> FloatArray:
    """Return the wall thickness that gives a tube of outer radius ``radius`` the area ``area``.

    Parameters
    ----------
    radius : FloatArray
        Positive outer radii in metres, shape (n,).
    area : float
        Positive section area in square metres.

    Returns
    -------
    FloatArray
        ``R - sqrt(R**2 - area/pi)`` where ``R**2 >= area/pi``, NaN elsewhere (even a solid bar
        of this radius has less area). The square root is taken only on the admissible entries.
    """
    inner_squared = radius**2 - area / np.pi
    thickness = np.full(radius.shape, np.nan)
    admissible = inner_squared >= 0.0
    thickness[admissible] = radius[admissible] - np.sqrt(inner_squared[admissible])
    return thickness


def _local_buckling_residual(thickness: float, radius: float, k_value: float) -> float:
    """Return the local-buckling residual ``g(t) = -t**3 + 2*R*t**2 - K*R``.

    Parameters
    ----------
    thickness : float
        Wall thickness ``t`` in metres.
    radius : float
        Outer radius ``R`` in metres.
    k_value : float
        ``K = SF_l * F / (pi * C)`` in square metres (see :func:`thickness_boundaries`).

    Returns
    -------
    float
        ``g(t)``, in cubic metres. A value at or above zero meets the local buckling
        requirement.

    Notes
    -----
    The requirement is ``C*t/R / SF_l >= F/A`` with the area ``A = pi*t*(2R - t)``.
    Multiplying both sides by the positive factor ``SF_l * R * t * (2R - t) / C`` (for
    ``0 < t < 2R``) gives ``t**2 * (2R - t) >= K*R``, which is ``g(t) >= 0``.
    """
    return -(thickness**3) + 2.0 * radius * thickness**2 - k_value * radius


def thickness_boundaries(
    radius: ArrayLike, *, problem: BarRestrictionProblem | None = None
) -> FloatArray:
    """Return the wall thickness on the equality boundary of each requirement.

    For each outer radius ``R``, the function returns the wall thickness ``t`` where a
    requirement holds with equality. Five steps compute the rows:

    1. Reference area ``A_ref = pi * t_ref * (2*R_ref - t_ref)``, the reference displacement
       ``delta_ref = F*L/(E*A_ref)``, and the reference mass ``m_ref = rho*A_ref*L``.
    2. Three equality areas: stiffness ``A_s = F*L / (E * displacement_factor * delta_ref)``,
       mass ``A_m = mass_factor * m_ref / (rho*L)``, and yield
       ``A_y = yield_safety_factor * F / sigma_y``. Each gives the boundary
       ``t = R - sqrt(R**2 - A/pi)``.
    3. Global buckling: the equality second moment ``I_g = SF_g * F * L**2 / (pi**2 * E)``
       gives ``t = R - (R**4 - 4*I_g/pi)**0.25``.
    4. Local buckling: with ``C = E / sqrt(3*(1 - nu**2))`` and ``K = SF_l * F / (pi*C)``,
       the boundary is the root of ``g(t) = -t**3 + 2*R*t**2 - K*R`` on ``[0, R]``, found by
       Brent's method (a bracketing root finder that combines bisection with
       interpolation; ``scipy.optimize.brentq`` with ``xtol=1e-15``). A root counts only
       when ``|g(root)| <= 1e-10 * max(R**3, K*R)``.
    5. The five rows are stacked in :data:`REQUIREMENT_NAMES` order.

    Parameters
    ----------
    radius : array_like of shape (n,)
        One-dimensional finite positive outer radii in metres. An empty array is allowed.
    problem : BarRestrictionProblem, optional
        Bar, material, load, and factors. ``None`` uses the default steel study.

    Returns
    -------
    FloatArray
        Boundaries of shape (5, n) in metres, rows in :data:`REQUIREMENT_NAMES` order. NaN
        marks a radius where the requirement has no equality boundary.

    Raises
    ------
    TypeError
        If ``problem`` is not a ``BarRestrictionProblem``.
    ValueError
        If ``radius`` is not a one-dimensional array of finite positive real values.

    Notes
    -----
    Accepted sides: a section meets the stiffness, yield, global buckling, and local
    buckling requirements with ``t`` above the boundary, and the mass requirement with ``t``
    below it. A larger wall gives more area and a larger second moment of area.

    A NaN entry has one meaning per row. Stiffness and yield: ``R**2 < A/pi``, so even a
    solid bar of radius ``R`` has too little area, and no thickness meets the requirement.
    Mass: ``R**2 < A_m/pi``, so every section of this radius is lighter than the limit, and
    every thickness meets it. Global buckling: ``R**4 < 4*I_g/pi``, so even a solid bar
    buckles. Local buckling: ``g(R) = R*(R**2 - K) < 0``, that is ``R < sqrt(K)``, so no
    thickness meets it. A NaN boundary alone therefore does not establish that a section is
    infeasible. For large ``R`` the local boundary tends to ``sqrt(K/2)``, nearly flat.

    The local root is unique: ``g'(t) = t*(4R - 3t) > 0`` on ``(0, R]``, so ``g`` increases
    there. With ``g(0) = -K*R < 0`` and ``g(R) >= 0``, exactly one root lies on ``[0, R]``.
    The local critical stress assumes a thin wall; near-solid sections do not meet this
    assumption, so the local boundary is a model limit there. The Euler load is the ideal
    pinned-end load with the effective length ``L``, without an imperfection (knock-down)
    factor, and the material is linear elastic.

    Supported domain: ordinary engineering magnitudes. The root tolerance gives about 1e-12
    relative accuracy for millimetre walls.
    """
    problem = _problem(problem)
    radii = as_vector(radius, name="radius")
    if np.any(radii <= 0.0):
        raise ValueError("radius must hold finite positive values")
    force = problem.compressive_force
    length = problem.length
    modulus = problem.young_modulus

    # 1. Reference section, displacement, and mass.
    reference_displacement, reference_mass = _reference_responses(problem)

    # 2. Equality areas of stiffness, mass, and yield.
    stiffness_area = (
        force * length / (modulus * problem.displacement_factor * reference_displacement)
    )
    mass_area = problem.mass_factor * reference_mass / (problem.density * length)
    yield_area = problem.yield_safety_factor * force / problem.yield_strength
    stiffness = _thickness_for_area(radii, stiffness_area)
    mass = _thickness_for_area(radii, mass_area)
    yield_boundary = _thickness_for_area(radii, yield_area)

    # 3. Global (Euler) buckling: equality second moment of area.
    euler_inertia = problem.global_buckling_safety_factor * force * length**2 / (np.pi**2 * modulus)
    inner_fourth = radii**4 - 4.0 * euler_inertia / np.pi
    global_buckling = np.full(radii.shape, np.nan)
    admissible = inner_fourth >= 0.0
    global_buckling[admissible] = radii[admissible] - inner_fourth[admissible] ** 0.25

    # 4. Local (thin-shell) buckling: the root of the cubic g on [0, R].
    shell_constant = modulus / math.sqrt(3.0 * (1.0 - problem.poisson_ratio**2))
    k_value = problem.local_buckling_safety_factor * force / (np.pi * shell_constant)
    local_buckling = np.full(radii.shape, np.nan)
    for index, outer in enumerate(radii.tolist()):
        at_solid = _local_buckling_residual(outer, outer, k_value)
        if at_solid < 0.0:
            continue
        root = (
            outer
            if at_solid == 0.0
            else float(
                brentq(_local_buckling_residual, 0.0, outer, args=(outer, k_value), xtol=1e-15)
            )
        )
        if abs(_local_buckling_residual(root, outer, k_value)) <= 1e-10 * max(
            outer**3, k_value * outer
        ):
            local_buckling[index] = root

    # 5. Rows in REQUIREMENT_NAMES order.
    return np.vstack((stiffness, mass, yield_boundary, global_buckling, local_buckling))


def requirement_flags(
    samples: ArrayLike, *, problem: BarRestrictionProblem | None = None
) -> BoolArray:
    """Return which requirements each sampled section meets.

    Parameters
    ----------
    samples : array_like of shape (n, 2)
        Finite real rows ``[R, t]``: outer radius and wall thickness in metres.
    problem : BarRestrictionProblem, optional
        Bar, material, load, and factors. ``None`` uses the default steel study.

    Returns
    -------
    BoolArray
        Flags of shape (n, 5), columns in :data:`REQUIREMENT_NAMES` order. Entry ``[i, j]`` is
        True when sample ``i`` has a valid geometry ``0 < t < R`` and meets requirement ``j``:
        displacement ``F*L/(E*A) < displacement_factor * delta_ref``, mass
        ``rho*A*L < mass_factor * m_ref``, stress ``F/A < sigma_y / SF_y`` (all strict),
        Euler load ``pi**2*E*I/L**2 / SF_g >= F``, and local stress
        ``C*t/R / SF_l >= F/A``. A row of invalid geometry is all False: a solid bar
        (``t == R``) or a wall thicker than the radius is not a valid sample.

    Raises
    ------
    TypeError
        If ``problem`` is not a ``BarRestrictionProblem``.
    ValueError
        If ``samples`` is not a finite real matrix with two columns.

    Notes
    -----
    The area ``A`` and the second moment of area ``I`` come from
    :func:`designoptpy.truss.tube_section_properties`, the same quantities as
    ``pi*(R**2 - (R - t)**2)`` and ``pi/4*(R**4 - (R - t)**4)``. Its factored area avoids the
    cancellation of two nearly equal squared radii for a thin wall. The requirements are
    evaluated only on rows of valid geometry. The strict and inclusive comparisons follow
    the accepted sides of :func:`thickness_boundaries`.
    """
    problem = _problem(problem)
    sections = as_samples(samples, name="samples")
    if sections.shape[1] != 2:
        raise ValueError("samples must hold the outer radius and the wall thickness per row")
    outer, thickness = sections[:, 0], sections[:, 1]
    valid = (thickness > 0.0) & (thickness < outer)
    flags = np.zeros((sections.shape[0], len(REQUIREMENT_NAMES)), dtype=np.bool_)
    if not np.any(valid):
        return flags
    force = problem.compressive_force
    length = problem.length
    modulus = problem.young_modulus
    reference_displacement, reference_mass = _reference_responses(problem)
    shell_constant = modulus / math.sqrt(3.0 * (1.0 - problem.poisson_ratio**2))

    radius_valid, thickness_valid = outer[valid], thickness[valid]
    properties = tube_section_properties(radius_valid, thickness_valid)
    area, inertia = properties.area, properties.moment_of_inertia
    stress = force / area
    flags[valid, 0] = force * length / (modulus * area) < (
        problem.displacement_factor * reference_displacement
    )
    flags[valid, 1] = problem.density * area * length < problem.mass_factor * reference_mass
    flags[valid, 2] = stress < problem.yield_strength / problem.yield_safety_factor
    flags[valid, 3] = (
        np.pi**2 * modulus * inertia / length**2 / problem.global_buckling_safety_factor >= force
    )
    flags[valid, 4] = (
        shell_constant * thickness_valid / radius_valid / problem.local_buckling_safety_factor
        >= stress
    )
    return flags


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BarRestrictionResult(ImmutableArrayRecord):
    """Store the boundaries, the sampled sections, and their requirement flags.

    Attributes
    ----------
    problem : BarRestrictionProblem
        Problem of the study.
    radius : FloatArray
        Boundary grid of shape (radius_count,) in metres.
    thickness_boundaries : FloatArray
        Boundaries of shape (5, radius_count) in metres, rows in :data:`REQUIREMENT_NAMES`
        order, NaN where no boundary exists (see :func:`thickness_boundaries`).
    samples : FloatArray
        Sampled sections of shape (number_samples, 2), ``[outer radius, thickness]`` in metres.
    valid_geometry : BoolArray
        Shape (number_samples,): True where ``0 < t < R``.
    satisfies : BoolArray
        Shape (number_samples, 5): requirement met and geometry valid (see
        :func:`requirement_flags`).
    satisfies_all : BoolArray
        Shape (number_samples,): True where a section meets every requirement.
    initial_rng_state : Mapping[str, object]
        State of the bit generator before the first draw, for an exact replay.
    """

    problem: BarRestrictionProblem
    radius: FloatArray
    thickness_boundaries: FloatArray
    samples: FloatArray
    valid_geometry: BoolArray
    satisfies: BoolArray
    satisfies_all: BoolArray
    initial_rng_state: Mapping[str, object]


def compute_bar_restrictions(
    *,
    problem: BarRestrictionProblem | None = None,
    number_samples: int = 1000,
    radius_count: int = 100,
    rng: np.random.Generator | int | None = 13,
) -> BarRestrictionResult:
    """Compute the boundaries on a radius grid and the flags of uniformly sampled sections.

    Parameters
    ----------
    problem : BarRestrictionProblem, optional
        Bar, material, load, factors, and ranges. ``None`` uses the default steel study.
    number_samples : int, default=1000
        Positive number of sections drawn uniformly in ``sample_radius_range`` times
        ``sample_thickness_range``.
    radius_count : int, default=100
        Positive number of grid radii, evenly spaced over ``radius_range``. One radius is the
        upper end of the range, ``radius_range[1]``.
    rng : numpy.random.Generator, int, or None, default=13
        Source of the draws, converted by ``numpy.random.default_rng``. A Generator is used
        directly and advances. An integer seed gives the same samples on each call. None uses
        fresh operating-system entropy. NumPy's global random state stays unchanged.

    Returns
    -------
    BarRestrictionResult
        The grid, the boundaries, the samples, their geometry and requirement flags, and the
        initial generator state.

    Raises
    ------
    TypeError
        If ``problem`` is not a ``BarRestrictionProblem``, a count is not an integer, or
        ``rng`` is not a generator source that NumPy accepts.
    ValueError
        If a count is below one.
    """
    problem = _problem(problem)
    number_samples = validate_integer(number_samples, "number_samples", minimum=1)
    radius_count = validate_integer(radius_count, "radius_count", minimum=1)
    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    lower = (problem.sample_radius_range[0], problem.sample_thickness_range[0])
    upper = (problem.sample_radius_range[1], problem.sample_thickness_range[1])
    samples = random_sample(Box(np.array(lower), np.array(upper)), number_samples, rng=generator)
    low, high = problem.radius_range
    # One grid radius is the upper end of the range, as one-point linspace grids end there.
    radius = np.linspace(low, high, radius_count) if radius_count >= 2 else np.array([high])
    outer, thickness = samples[:, 0], samples[:, 1]
    satisfies = requirement_flags(samples, problem=problem)
    return BarRestrictionResult(
        problem=problem,
        radius=radius,
        thickness_boundaries=thickness_boundaries(radius, problem=problem),
        samples=samples,
        valid_geometry=(thickness > 0.0) & (thickness < outer),
        satisfies=satisfies,
        satisfies_all=np.all(satisfies, axis=1),
        initial_rng_state=initial_rng_state,
    )


def plot_bar_restrictions(axes: Axes, result: BarRestrictionResult) -> tuple[Line2D, ...]:
    """Draw the five boundaries and the sections that meet every requirement on caller axes.

    The horizontal axis is the outer radius in centimetres (``radius * 100``) and the
    vertical axis the wall thickness in millimetres (``thickness * 1000``). The sections with
    ``satisfies_all`` appear as small dots in ``GOOD_COLOR`` (gid ``valid-sections``, label
    ``Sections that meet every requirement``); nothing is drawn when no section qualifies.
    Each boundary is a line of width 1.5 with ``item_color(j)`` and its own line style (gid
    ``boundary-<name>`` with hyphens, label the capitalized requirement name). The fifth line
    repeats the first color, because four item colors exist; its dash pattern tells it apart.
    The legend sits at the upper right, and the limits are automatic.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Caller axes. The function keeps the caller's font and sizes.
    result : BarRestrictionResult
        Result of :func:`compute_bar_restrictions`. The plot does not re-evaluate the model.

    Returns
    -------
    tuple[matplotlib.lines.Line2D, ...]
        The five boundary lines in :data:`REQUIREMENT_NAMES` order.

    Notes
    -----
    Matplotlib breaks a line at NaN, so a radius without a boundary leaves a gap. A gap is not
    by itself infeasibility: below the start of the mass boundary every thickness meets the
    mass requirement (see :func:`thickness_boundaries`).
    """
    from designoptpy.core.plotting.style import GOOD_COLOR, ITEM_LINESTYLES, item_color

    styles = (*ITEM_LINESTYLES, (0, (5, 1, 1, 1, 1, 1)))
    accepted = result.samples[result.satisfies_all]
    if accepted.shape[0]:
        axes.scatter(
            accepted[:, 0] * 100.0,
            accepted[:, 1] * 1000.0,
            s=6,
            color=GOOD_COLOR,
            marker="o",
            linewidths=0,
            zorder=1,
            label="Sections that meet every requirement",
            gid="valid-sections",
        )
    lines: list[Line2D] = []
    for index, (name, boundary) in enumerate(
        zip(REQUIREMENT_NAMES, result.thickness_boundaries, strict=True)
    ):
        (line,) = axes.plot(
            result.radius * 100.0,
            boundary * 1000.0,
            linewidth=1.5,
            color=item_color(index),
            linestyle=styles[index],
            label=name.capitalize(),
            gid=f"boundary-{name.replace(' ', '-')}",
            zorder=2,
        )
        lines.append(line)
    axes.set_xlabel("Outer radius $R$ (cm)")
    axes.set_ylabel("Wall thickness $t$ (mm)")
    axes.legend(loc="upper right")
    return tuple(lines)


def _check_bool(value: object, name: str) -> bool:
    """Return a Boolean switch unchanged.

    Parameters
    ----------
    value : object
        Candidate switch.
    name : str
        Argument name used in the error message.

    Returns
    -------
    bool
        The value itself.

    Raises
    ------
    TypeError
        If the value is not a Python Boolean.
    """
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


def run(
    *,
    problem: BarRestrictionProblem | None = None,
    number_samples: int = 1000,
    radius_count: int = 100,
    rng: np.random.Generator | int | None = 13,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> BarRestrictionResult:
    """Compute and draw the restriction curves of the hollow bar and count the valid sections.

    The function computes :func:`compute_bar_restrictions` and prints, for each requirement,
    its accepted side and the smallest grid radius in centimetres where its boundary exists
    (or ``none``). Then it prints the number of samples that meet each requirement and all
    of them, out of ``number_samples``, and the elapsed time. It draws one 6.4 x 4.8 inch
    figure with :func:`plot_bar_restrictions` when the call saves, shows, or keeps figures.

    Parameters
    ----------
    problem : BarRestrictionProblem, optional
        Bar, material, load, factors, and ranges. ``None`` uses the default steel study.
    number_samples : int, default=1000
        Positive number of uniformly drawn sections.
    radius_count : int, default=100
        Positive number of grid radii of the boundaries.
    rng : numpy.random.Generator, int, or None, default=13
        Source of the draws, converted by ``numpy.random.default_rng`` before the run folder
        is created. NumPy's global random state stays unchanged.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/truss_bar_restrictions/<timestamp>``. A relative path starts at the
        current folder. The run folder holds ``Console Output.txt``, a copy of the console
        output; the figure ``truss_bar_restrictions.png`` (150 dots per inch);
        ``restrictions.npz`` with the arrays ``radius``, ``thickness_boundaries``,
        ``samples``, ``valid_geometry``, ``satisfies``, and ``satisfies_all``; and
        ``Results.json``, the problem, the counts, the seed, and per requirement its accepted
        side, the first grid radius with a boundary, and the number of samples that meet it.
        None writes no file.
    show_figures : bool, default=True
        Show the figure in a window after the run folder closes. Without ``keep_figures``,
        the call waits until the user closes the window, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns, for further interaction.
        With ``show_figures``, the window opens and the call returns without waiting.

    Returns
    -------
    BarRestrictionResult
        The boundaries, the samples, and their flags.

    Raises
    ------
    TypeError
        If ``problem`` is not a ``BarRestrictionProblem``, a count is not an integer, ``rng``
        is not a generator source, or ``show_figures`` or ``keep_figures`` is not a bool.
    ValueError
        If a count is below one. These checks run before the run folder is created.

    Notes
    -----
    The uniform samples are an illustration of the band, not a proof: a finite sample can miss
    a thin part of it. The boundaries are deterministic; the sample counts depend on ``rng``.
    With ``results_folder=None`` and both figure options false, no figure is drawn. A figure
    that fails to draw or save is closed before the error propagates.
    """
    started = time.perf_counter()
    problem = _problem(problem)
    number_samples = validate_integer(number_samples, "number_samples", minimum=1)
    radius_count = validate_integer(radius_count, "radius_count", minimum=1)
    generator = np.random.default_rng(rng)
    _check_bool(show_figures, "show_figures")
    _check_bool(keep_figures, "keep_figures")
    seed = rng if isinstance(rng, int) and not isinstance(rng, bool) else None
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("truss_bar_restrictions", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        result = compute_bar_restrictions(
            problem=problem,
            number_samples=number_samples,
            radius_count=radius_count,
            rng=generator,
        )
        requirements: list[dict[str, object]] = []
        print("Boundary of each requirement on the radius grid:", flush=True)
        for name, side, boundary, satisfied in zip(
            REQUIREMENT_NAMES,
            _ACCEPTED_SIDES,
            result.thickness_boundaries,
            result.satisfies.T,
            strict=True,
        ):
            finite = np.flatnonzero(np.isfinite(boundary))
            first = float(result.radius[finite[0]]) if finite.size else None
            start = "none" if first is None else f"from R = {first * 100.0:.3f} cm"
            print(f"  {name}: accepted side {side}; boundary {start}", flush=True)
            requirements.append(
                {
                    "name": name,
                    "accepted_side": side,
                    "first_boundary_radius": first,
                    "satisfied_samples": int(np.count_nonzero(satisfied)),
                }
            )
        print(f"Sampled sections that meet each requirement, out of {number_samples}:", flush=True)
        for record in requirements:
            print(f"  {record['name']}: {record['satisfied_samples']}", flush=True)
        valid_count = int(np.count_nonzero(result.valid_geometry))
        all_count = int(np.count_nonzero(result.satisfies_all))
        print(f"  valid geometry (0 < t < R): {valid_count}", flush=True)
        print(f"  every requirement: {all_count}", flush=True)

        folder = None if archive is None else archive.path
        if folder is not None:
            np.savez_compressed(
                folder / "restrictions.npz",
                radius=result.radius,
                thickness_boundaries=result.thickness_boundaries,
                samples=result.samples,
                valid_geometry=result.valid_geometry,
                satisfies=result.satisfies,
                satisfies_all=result.satisfies_all,
            )
        if folder is not None or show_figures or keep_figures:
            # Matplotlib and the plotting helpers load only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style

            # plt.ioff() keeps interactive mode from displaying the figure before the show
            # step; figure_style() gives the figure the font, sizes, and layout of the library.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figure = plt.figure(figsize=figure_size("landscape"))
                    figures.append(figure)
                    plot_bar_restrictions(figure.add_subplot(), result)
                    if folder is not None:
                        save_figure(figure, folder / "truss_bar_restrictions.png")
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if folder is not None:
            write_run_results(
                folder,
                run_name="truss_bar_restrictions",
                elapsed_seconds=elapsed,
                settings={
                    "problem": {item.name: getattr(problem, item.name) for item in fields(problem)},
                    "number_samples": number_samples,
                    "radius_count": radius_count,
                    "seed": seed,
                },
                results={
                    "requirements": requirements,
                    "valid_geometry_samples": valid_count,
                    "satisfies_all_samples": all_count,
                    "arrays_file": "restrictions.npz",
                },
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for created in figures:
                plt.close(created)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Draw the restriction curves of a hollow steel bar, record the run below RESULTS "
            "in the current folder, and show the figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
