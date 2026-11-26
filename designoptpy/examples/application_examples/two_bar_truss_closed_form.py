# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate a two-bar tube truss in closed form, with the bar lengths as design variables.

Problem. Two tubes (hollow circular bars) meet at a tip at the horizontal distance ``l`` from
a wall. The upper bar 0 runs from a wall support above the tip level to the tip and carries
tension. The lower bar 1 runs from a wall support below the tip level to the tip and carries
compression. A downward force ``F`` acts at the tip. Each bar has a wall thickness ``t``, an
outer diameter ``D``, and a length ``L``. The lengths are design variables, so the support
heights follow from them. :func:`two_bar_tube_truss` returns the yield and buckling reserves,
the mass, the tip displacement, and 23 diagnostic quantities of each design in closed form.

Assumptions. The joints are pins, the material is linear elastic, the displacements are
small, the equilibrium uses the undeformed angles, and each compressed bar buckles as an ideal
pinned-end Euler column. SI units: metres, newtons, pascals, kilograms.

Check. The truss is statically determinate: equilibrium of the tip alone fixes the two bar
forces. The stiffness solver :func:`designoptpy.truss.analyze_truss` must therefore give the
same forces and the same vertical tip displacement. :func:`run` evaluates four reference
designs, A to D, with a steel upper bar and an aluminium lower bar, and prints the closed-form
requirement measures and both answers side by side. It prints the elapsed time last.

By default, :func:`run` records a new ``RESULTS/two_bar_truss_closed_form/<timestamp>`` run
folder below the current folder. It holds ``Console Output.txt`` and ``Results.json``, the
materials, the load, and the closed-form and solver values of each reference row. Direct
execution calls :func:`run` with this default. To write no file, call
``run(results_folder=None)`` or run the script with ``--no-save``. The example draws no
figure. For experiments, call :func:`two_bar_tube_truss` with your own designs and
:class:`BarMaterial` records.
"""

from __future__ import annotations

import argparse
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import as_samples
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.mapping import MappingResult
from designoptpy.truss import TrussModel, analyze_truss, tube_section_properties

#: Names of the 29 output columns of :func:`two_bar_tube_truss`, in order. ``[0]`` is the upper
#: bar (tension) and ``[1]`` the lower bar (compression). The first six columns are the
#: requirement measures; the other columns are diagnostics.
TWO_BAR_TRUSS_COLUMNS: Final[tuple[str, ...]] = (
    "yield_reserve[0]",
    "yield_reserve[1]",
    "buckling_reserve[0]",
    "buckling_reserve[1]",
    "mass",
    "tip_displacement",
    "angle[0]",
    "angle[1]",
    "support_height[0]",
    "support_height[1]",
    "inner_diameter[0]",
    "inner_diameter[1]",
    "area[0]",
    "area[1]",
    "moment_of_inertia[0]",
    "moment_of_inertia[1]",
    "unit_force[0]",
    "unit_force[1]",
    "axial_force[0]",
    "axial_force[1]",
    "yield_force[0]",
    "yield_force[1]",
    "buckling_force[0]",
    "buckling_force[1]",
    "bar_mass[0]",
    "bar_mass[1]",
    "axial_stiffness[0]",
    "axial_stiffness[1]",
    "compliance",
)


def _positive_finite(value: object, name: str) -> float:
    """Return a positive finite real number as a built-in float.

    Parameters
    ----------
    value : object
        Candidate value: a Python or NumPy integer or float. A Boolean is not a number here.
    name : str
        Name used in the error messages.

    Returns
    -------
    float
        ``value`` as a float in ``(0, +inf)``.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is not positive and finite.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{name} must be positive and finite")
    return number


@dataclass(frozen=True, slots=True, kw_only=True)
class BarMaterial:
    """Store the material of one bar.

    Attributes
    ----------
    young_modulus : float
        Positive finite Young's modulus in pascals.
    density : float
        Positive finite density in kilograms per cubic metre.
    yield_strength : float
        Positive finite yield strength in pascals.

    Raises
    ------
    TypeError
        If a field is a Boolean or not a real number.
    ValueError
        If a field is not positive and finite. The message names the field.
    """

    young_modulus: float
    density: float
    yield_strength: float

    def __post_init__(self) -> None:
        """Validate the three material values and store them as floats.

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
        for name in ("young_modulus", "density", "yield_strength"):
            object.__setattr__(self, name, _positive_finite(getattr(self, name), name))


#: Steel of the upper reference bar: 210 GPa, 7800 kg/m^3, yield strength 355 MPa.
STEEL: Final[BarMaterial] = BarMaterial(young_modulus=210e9, density=7800.0, yield_strength=355e6)
#: Aluminium of the lower reference bar: 70 GPa, 2700 kg/m^3, yield strength 100 MPa.
ALUMINIUM: Final[BarMaterial] = BarMaterial(
    young_modulus=70e9, density=2700.0, yield_strength=100e6
)
#: Downward tip force of the reference designs, in newtons.
REFERENCE_FORCE: Final[float] = 1000.0
#: Horizontal distance of the tip from the wall in the reference designs, in metres.
REFERENCE_TIP_DISTANCE: Final[float] = 1.0
#: Reference designs ``[t0, D0, L0, t1, D1, L1]`` in metres. A has a horizontal upper bar; C
#: has two solid bars at 45 degrees (``L = sqrt(2)``, a hand check with unit forces
#: ``1/sqrt(2)``); D has a horizontal lower bar.
REFERENCE_DESIGNS: Final[dict[str, tuple[float, float, float, float, float, float]]] = {
    "A": (0.01, 0.1, 1.0, 0.02, 0.1, 1.5),
    "B": (0.003, 0.06, 1.2, 0.004, 0.08, 1.4),
    "C": (0.05, 0.1, math.sqrt(2.0), 0.05, 0.1, math.sqrt(2.0)),
    "D": (0.002, 0.05, 1.25, 0.002, 0.05, 1.0),
}


def two_bar_tube_truss(
    designs: ArrayLike,
    *,
    upper_material: BarMaterial,
    lower_material: BarMaterial,
    force: float,
    tip_distance: float,
) -> MappingResult:
    """Return the closed-form responses of two-bar tube trusses with given bar lengths.

    Geometry (bar 0 is the upper bar, bar 1 the lower bar; ``l`` is ``tip_distance``)::

        wall
         |
         o  support 0, at the height h0 above the tip level
         | \\
         |   \\   bar 0: tension, length L0, angle alpha0 to the horizontal
         |     \\
         |       o  tip, downward force F
         |     /
         |   /   bar 1: compression, length L1, angle alpha1 to the horizontal
         | /
         o  support 1, at the depth h1 below the tip level
         |
         |<--- l --->|

    Each bar length sets its angle and its support height: ``alpha_i = arccos(l / L_i)`` and
    ``h_i = sin(alpha_i) * L_i``.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 6)
        Finite real rows ``[t0, D0, L0, t1, D1, L1]`` in metres: wall thickness, outer
        diameter, and length of the upper bar, then of the lower bar. Every entry is positive,
        each wall is at most half its diameter (``t == D/2`` is a solid bar), each length is
        at least ``tip_distance``, and no row has both lengths equal to ``tip_distance``. An
        empty ``(0, 6)`` batch is allowed.
    upper_material, lower_material : BarMaterial
        Materials of bar 0 and bar 1.
    force : float
        Positive finite downward tip force in newtons.
    tip_distance : float
        Positive finite horizontal distance ``l`` of the tip from the wall in metres.

    Returns
    -------
    MappingResult
        ``performance`` of shape (n_samples, 29) with the columns of
        :data:`TWO_BAR_TRUSS_COLUMNS`, ``physical_feasibility`` ``None``, and ``metadata``
        :data:`TWO_BAR_TRUSS_COLUMNS`. Per bar ``i`` (zero-based):

        - ``yield_reserve[i] = (Fy_i - |N_i|) / Fy_i`` (dimensionless; at or above zero: no
          yield) with the yield force ``yield_force[i] = A_i * sigma_y_i`` (N);
        - ``buckling_reserve[i] = (Fb_i + N_i) / Fb_i`` (dimensionless; at or above zero: no
          buckling) with the Euler force ``buckling_force[i] = pi**2 * E_i * I_i / L_i**2``
          (N);
        - ``mass`` (kg), the sum of ``bar_mass[i] = rho_i * A_i * L_i``;
        - ``tip_displacement = F * compliance`` (m, positive downward, along the force) with
          ``compliance = s0**2 / k0 + s1**2 / k1`` (m/N) and the axial stiffness
          ``axial_stiffness[i] = E_i * A_i / L_i`` (N/m);
        - ``angle[i]`` (rad), ``support_height[i]`` (m), ``inner_diameter[i] = D_i - 2*t_i``
          (m), ``area[i]`` (m^2), ``moment_of_inertia[i]`` (m^4);
        - ``unit_force[i]``: ``s0 = cos(alpha1) / sin(alpha0 + alpha1)`` and
          ``s1 = cos(alpha0) / sin(alpha0 + alpha1)`` (dimensionless), the bar forces per unit
          tip force;
        - ``axial_force[i]`` (N, tension positive): ``N0 = F * s0`` and ``N1 = -F * s1``.

    Raises
    ------
    TypeError
        If a material is not a ``BarMaterial``, or ``force`` or ``tip_distance`` is not a real
        number.
    ValueError
        If ``designs`` is not a finite real matrix (also for NaN, infinity, or complex values),
        has another width than six, or holds an entry at or below zero; if ``force`` or
        ``tip_distance`` is not positive and finite; or if a row has a wall thicker than half
        its diameter, a bar shorter than ``tip_distance``, or two horizontal bars. These
        checks cover the whole batch before any computation: the model has no physical
        feasibility output, so a caller bounds the design space instead.

    Notes
    -----
    The tip is a pin joint. With the compression ``C1 = -N1``, horizontal equilibrium
    ``N0*cos(alpha0) = C1*cos(alpha1)`` and vertical equilibrium
    ``N0*sin(alpha0) + C1*sin(alpha1) = F`` give the unit forces above. The tip displacement
    follows from the unit-load method (Castigliano's theorem for a statically determinate
    truss): ``u = sum(N_i * n_i * L_i / (E_i * A_i))`` with ``n_i = N_i / F``. Two horizontal
    bars cannot carry a vertical force: ``sin(alpha0 + alpha1) = 0``, so this case raises.

    The upper bar is in tension, so its buckling reserve exceeds one and has no buckling
    meaning. It is kept so that both bars have the same columns.

    The area and the second moment of area come from
    :func:`designoptpy.truss.tube_section_properties` with the outer radius ``D/2``:
    ``A = pi*t*(D - t)`` and ``I = A*((D/2)**2 + (D/2 - t)**2)/4``, which equal
    ``pi/4*(D**2 - d**2)`` and ``pi/64*(D**4 - d**4)`` with the inner diameter ``d``.

    Supported domain: ordinary engineering magnitudes in double precision.
    ``arccos(l / L)`` loses relative accuracy when ``L`` is within a few units in the last
    place of ``l``, an almost horizontal bar.
    """
    samples = as_samples(designs, name="designs")
    if samples.shape[1] != 6:
        raise ValueError("designs must hold t, D, L of the upper bar and then of the lower bar")
    if np.any(samples <= 0.0):
        raise ValueError("design dimensions and lengths must be positive")
    for name, material in (("upper_material", upper_material), ("lower_material", lower_material)):
        if not isinstance(material, BarMaterial):
            raise TypeError(f"{name} must be a BarMaterial")
    force = _positive_finite(force, "force")
    tip_distance = _positive_finite(tip_distance, "tip_distance")
    thickness = samples[:, [0, 3]]
    diameter = samples[:, [1, 4]]
    length = samples[:, [2, 5]]
    if np.any(thickness > diameter / 2.0):
        raise ValueError("wall thickness must not exceed half the outer diameter")
    if np.any(length < tip_distance):
        raise ValueError("each bar length must reach the tip: length must be at least tip_distance")
    if np.any(np.all(length == tip_distance, axis=1)):
        raise ValueError("both bars cannot be horizontal")
    young_modulus = np.array([upper_material.young_modulus, lower_material.young_modulus])
    density = np.array([upper_material.density, lower_material.density])
    yield_strength = np.array([upper_material.yield_strength, lower_material.yield_strength])

    # 1. Angles to the horizontal and support heights from the bar lengths.
    angle = np.arccos(tip_distance / length)
    support_height = np.sin(angle) * length

    # 2. Section properties of the tubes.
    inner_diameter = diameter - 2.0 * thickness
    section = tube_section_properties(diameter / 2.0, thickness)
    area = section.area
    inertia = section.moment_of_inertia

    # 3. Unit forces from tip equilibrium and the axial forces (tension positive).
    angle_sum = np.sin(angle[:, 0] + angle[:, 1])
    unit_force = np.column_stack((np.cos(angle[:, 1]) / angle_sum, np.cos(angle[:, 0]) / angle_sum))
    axial_force = force * unit_force * np.array([1.0, -1.0])

    # 4. Yield and Euler buckling forces and their reserves.
    yield_force = area * yield_strength
    yield_reserve = (yield_force - np.abs(axial_force)) / yield_force
    buckling_force = np.pi**2 * young_modulus * inertia / length**2
    buckling_reserve = (buckling_force + axial_force) / buckling_force

    # 5. Bar masses and the total mass.
    bar_mass = density * area * length
    mass = bar_mass.sum(axis=1)

    # 6. Axial stiffness, compliance, and tip displacement (unit-load method).
    axial_stiffness = young_modulus * area / length
    compliance = np.sum(unit_force**2 / axial_stiffness, axis=1)
    tip_displacement = force * compliance

    performance = np.column_stack(
        (
            yield_reserve,
            buckling_reserve,
            mass,
            tip_displacement,
            angle,
            support_height,
            inner_diameter,
            area,
            inertia,
            unit_force,
            axial_force,
            yield_force,
            buckling_force,
            bar_mass,
            axial_stiffness,
            compliance,
        )
    )
    return MappingResult(
        performance=performance, physical_feasibility=None, metadata=TWO_BAR_TRUSS_COLUMNS
    )


def run(*, results_folder: str | Path | None = "RESULTS") -> MappingResult:
    """Evaluate the reference designs in closed form and check them with the stiffness solver.

    The function evaluates :data:`REFERENCE_DESIGNS` A to D with :data:`STEEL` for the upper
    bar, :data:`ALUMINIUM` for the lower bar, :data:`REFERENCE_FORCE`, and
    :data:`REFERENCE_TIP_DISTANCE`. For each row it prints the six requirement measures with
    their names. Then it builds the same truss as a
    :class:`~designoptpy.truss.TrussModel` (supports at ``(0, h0)`` and ``(0, -h1)``, tip at
    ``(l, 0)``), solves it with :func:`~designoptpy.truss.analyze_truss`, and prints the
    closed-form and solver axial forces and vertical tip displacements side by side. Last, it
    prints the elapsed time.

    Parameters
    ----------
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new timestamped ``two_bar_truss_closed_form`` run folder. A relative path
        is relative to the current folder. The console prints the run folder first. The run
        folder holds ``Console Output.txt``, a copy of the console output, and
        ``Results.json``: the materials and the load, the column names, and for each reference
        row its design, its 29 closed-form outputs, and the solver axial forces and tip
        displacement. None writes no file.

    Returns
    -------
    MappingResult
        Closed-form result of the four reference rows, in the order A to D.

    Notes
    -----
    Both answers agree to rounding because the truss is statically determinate: equilibrium
    alone fixes the bar forces, and the solver finds the same forces from the stiffness
    equations. The solver gives the vertical tip displacement as ``-tip_displacement``,
    because its coordinates point upward. It also reports a horizontal tip displacement,
    which the closed form does not return.
    """
    started = time.perf_counter()
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("two_bar_truss_closed_form", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        names = list(REFERENCE_DESIGNS)
        designs = np.array([REFERENCE_DESIGNS[name] for name in names])
        result = two_bar_tube_truss(
            designs,
            upper_material=STEEL,
            lower_material=ALUMINIUM,
            force=REFERENCE_FORCE,
            tip_distance=REFERENCE_TIP_DISTANCE,
        )
        assert result.performance is not None
        outputs = result.performance
        print(
            "Closed-form requirement measures (steel upper bar, aluminium lower bar, "
            f"F = {REFERENCE_FORCE:g} N, l = {REFERENCE_TIP_DISTANCE:g} m):",
            flush=True,
        )
        print(
            f"{'row':<4}" + "".join(f"{name:>22}" for name in TWO_BAR_TRUSS_COLUMNS[:6]),
            flush=True,
        )
        for name, row in zip(names, outputs, strict=True):
            print(f"{name:<4}" + "".join(f"{value:>22.12g}" for value in row[:6]), flush=True)

        column = {name: index for index, name in enumerate(TWO_BAR_TRUSS_COLUMNS)}
        print(
            "Stiffness-solver check: axial forces N0 and N1 in N (tension positive); closed-form "
            "-u and solver vertical v and horizontal h tip displacements in m (upward positive):",
            flush=True,
        )
        print(
            f"{'row':<4}{'N0 closed':>14}{'N0 solver':>14}{'N1 closed':>14}{'N1 solver':>14}"
            f"{'-u closed':>16}{'v solver':>16}{'h solver':>16}",
            flush=True,
        )
        rows: list[dict[str, object]] = []
        for name, design, row in zip(names, designs, outputs, strict=True):
            height_0 = row[column["support_height[0]"]]
            height_1 = row[column["support_height[1]"]]
            solver = analyze_truss(
                TrussModel(
                    node_positions=np.array(
                        [[0.0, height_0], [0.0, -height_1], [REFERENCE_TIP_DISTANCE, 0.0]]
                    ),
                    connectivity=np.array([[0, 2], [1, 2]]),
                    cross_section_areas=row[[column["area[0]"], column["area[1]"]]],
                    young_moduli=np.array([STEEL.young_modulus, ALUMINIUM.young_modulus]),
                    node_forces=np.array([[0.0, 0.0], [0.0, 0.0], [0.0, -REFERENCE_FORCE]]),
                    prescribed_displacements=np.array([[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]]),
                )
            )
            horizontal, vertical = solver.displacements[2]
            print(
                f"{name:<4}{row[column['axial_force[0]']]:>14.6f}{solver.axial_force[0]:>14.6f}"
                f"{row[column['axial_force[1]']]:>14.6f}{solver.axial_force[1]:>14.6f}"
                f"{-row[column['tip_displacement']]:>16.6e}{vertical:>16.6e}{horizontal:>16.6e}",
                flush=True,
            )
            rows.append(
                {
                    "name": name,
                    "design": design,
                    "outputs": row,
                    "solver_axial_force": solver.axial_force,
                    "solver_tip_displacement": [float(horizontal), float(vertical)],
                }
            )
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="two_bar_truss_closed_form",
                elapsed_seconds=elapsed,
                settings={
                    "upper_material": _material_record(STEEL),
                    "lower_material": _material_record(ALUMINIUM),
                    "force": REFERENCE_FORCE,
                    "tip_distance": REFERENCE_TIP_DISTANCE,
                },
                results={"columns": list(TWO_BAR_TRUSS_COLUMNS), "rows": rows},
            )
    return result


def _material_record(material: BarMaterial) -> dict[str, float]:
    """Return the values of one material as a plain mapping for ``Results.json``.

    Parameters
    ----------
    material : BarMaterial
        Material to record.

    Returns
    -------
    dict[str, float]
        ``young_modulus`` (Pa), ``density`` (kg/m^3), and ``yield_strength`` (Pa).
    """
    return {
        "young_modulus": material.young_modulus,
        "density": material.density,
        "yield_strength": material.yield_strength,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the closed-form two-bar tube truss, check it with the stiffness solver, "
            "and record the run below RESULTS in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no run folder")
    arguments = parser.parse_args()
    # run() prints its results and records them in the run folder.
    run(results_folder=None if arguments.no_save else "RESULTS")
