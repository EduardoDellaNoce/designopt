# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Analyze a planar three-bar truss and check its bar forces against hand statics.

Problem. The bottom bar joins the supports at (0, 0) m and (1, 0) m. Two inclined bars join
the supports to the apex at (0.5, 0.75) m. Every bar has a ``1e-4 m²`` area and a 210
gigapascal (GPa) Young's modulus. A 10 kilonewton (kN) load acts downward at the apex. The
left support is fixed. The right support is a roller: it moves horizontally, and its vertical
displacement is fixed. In ``prescribed_displacements``, NaN (not a number) marks a free degree
of freedom.

Steps:

1. :func:`run` solves the truss with the stiffness solver.
2. :func:`three_bar_member_forces` derives the same bar forces from joint equilibrium by hand,
   so the two answers can be compared.
3. :func:`run_tube_designs` evaluates sampled two-bar tube designs, and
   :func:`meets_strength_limits` marks the designs whose stress and buckling ratios are at
   most one.

Theory. The assembled bar stiffness equations determine nodal motion and support reactions. Bar
forces act along each bar. The three-bar structure is statically determinate: equilibrium alone
fixes the bar forces, so a hand calculation gives them. For a tube, the outer radius and the
wall fraction determine the area and the second moment of area. Area controls axial stiffness,
stress, and mass. The second moment of area controls the ideal Euler buckling load. The buckling
ratio compares the compressive axial force with this load. A stress-to-yield or buckling ratio
of one means that the bar reaches its yield strength or its Euler load, so ``ratio <= 1`` is
each strength requirement.

Limits. The model assumes pin joints, axial bar action, linear elasticity, and small
displacements. Bending and large changes in geometry require a different structural model.
Joint restraint, imperfections, and large deflection can change real buckling resistance.

Output. :func:`run` prints the displacements, the stresses, the computed and hand-derived bar
forces side by side, and the number of sampled tube designs that meet both limits. Positive
force and stress mean tension. The example draws no figure.

By default, :func:`run` records its console output in a new
``RESULTS/truss_analysis/<timestamp>`` folder below the current folder. Direct execution calls
:func:`run` with this default. To write no file, call ``run(results_folder=None)`` or run the
script with ``--no-save``.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.mapping import MappingResult
from designoptpy.truss import (
    TrussModel,
    TrussResult,
    analyze_truss,
    evaluate_truss_bar_properties_fixed_material,
    two_bar_definition,
)


def run(*, results_folder: str | Path | None = "RESULTS") -> TrussResult:
    """Solve the three-bar truss, compare it with hand statics, and check sampled tubes.

    The function prints the displacements, the stresses, and the bar forces next to the
    forces of :func:`three_bar_member_forces`. It then evaluates the 200 tube designs of
    :func:`run_tube_designs` and prints how many meet :func:`meets_strength_limits`. The
    module docstring defines the truss.

    Parameters
    ----------
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new timestamped ``truss_analysis`` run folder that records the console
        output. A relative path is relative to the current folder. The console prints the run
        folder first. None writes no file.

    Returns
    -------
    TrussResult
        Nodal displacements in metres and support reactions in newtons, one row per node.
        Bar axial forces in newtons, strains, and stresses in pascals follow the bar order
        bottom, left, right. Positive force and stress mean tension; negative values mean
        compression. The result holds no tube design; call :func:`run_tube_designs` and
        :func:`meets_strength_limits` to inspect them.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(folder_name="truss_analysis", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}")
        model = TrussModel(
            node_positions=np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.75]]),
            connectivity=np.array([[0, 1], [0, 2], [1, 2]]),
            cross_section_areas=np.full(3, 1.0e-4),
            young_moduli=np.full(3, 210.0e9),
            node_forces=np.array([[0.0, 0.0], [0.0, 0.0], [0.0, -10_000.0]]),
            prescribed_displacements=np.array([[0.0, 0.0], [np.nan, 0.0], [np.nan, np.nan]]),
        )
        result = analyze_truss(model)
        print("Nodal displacements (m), one row per node:")
        print(result.displacements)
        print("Bar stresses (MPa), tension positive:")
        print(result.stress / 1e6)
        print("Bar axial forces (N), tension positive:")
        print(f"{'bar':<8}{'computed':>14}{'hand statics':>14}")
        for bar, computed, hand in zip(
            ("bottom", "left", "right"), result.axial_force, three_bar_member_forces(), strict=True
        ):
            print(f"{bar:<8}{computed:>14.2f}{hand:>14.2f}")
        tube_designs = run_tube_designs()
        meets = meets_strength_limits(tube_designs)
        print(
            f"{int(np.count_nonzero(meets))} of {meets.size} sampled tube designs meet "
            "the stress and buckling limits."
        )
    return result


def three_bar_member_forces(
    *, load: float = 10_000.0, half_span: float = 0.5, height: float = 0.75
) -> FloatArray:
    """Return the bar forces of the symmetric three-bar truss from joint equilibrium.

    Parameters
    ----------
    load : float, default=10000
        Downward apex load in newtons.
    half_span : float, default=0.5
        Horizontal distance in metres from each support to the apex.
    height : float, default=0.75
        Apex height in metres above the bottom bar.

    Returns
    -------
    ndarray of shape (3,)
        Axial forces in newtons for the bars bottom, left, and right. Positive values are
        tension. The inclined bars are in compression.

    Notes
    -----
    Each inclined bar has length ``L = sqrt(half_span**2 + height**2)``. By symmetry, each
    inclined bar carries half of the load vertically, so its force ``N`` satisfies
    ``N * height / L = -load / 2``. This gives ``N = -load * L / (2 * height)``. The roller
    support has no horizontal reaction. At that support the bottom bar therefore balances the
    horizontal part of the inclined-bar force: ``T = load * half_span / (2 * height)``.
    """
    length = np.hypot(half_span, height)
    inclined = -load * length / (2.0 * height)
    bottom = load * half_span / (2.0 * height)
    return np.array([bottom, inclined, inclined])


def run_tube_designs(*, number_samples: int = 200) -> MappingResult:
    """Sample tube designs and return their truss performance and feasibility measures.

    The function draws radii in ``[0.01, 0.02]`` metres and wall-thickness/radius fractions in
    ``[0.05, 0.30]``. These ranges give a positive area and a wall thinner than the radius.
    It uses a 210 gigapascal (GPa) Young's modulus, a 7800 kg/m³ density, and a 250 megapascal
    (MPa) yield strength. The structure is :func:`~designoptpy.truss.two_bar_definition`, two
    bars under a 60 kilonewton (kN) downward load. Under this load, most sampled tubes exceed
    at least one strength limit: a small area gives a high stress, and the Euler load falls
    quickly as the radius decreases.

    Parameters
    ----------
    number_samples : int, default=200
        Positive number of six-variable designs. A private generator with seed 7 draws them,
        so the samples repeat and no global random state changes.

    Returns
    -------
    MappingResult
        ``performance`` holds displacement in metres, mass in kilograms, and the
        dimensionless stress-to-yield and buckling ratios of the two tubular bars.
        ``metadata`` holds the performance column names. ``physical_feasibility`` holds one
        ``thickness - radius`` deficit per bar; nonpositive values mean each wall is thinner
        than its radius. Its last column is the structural-rejection column: ``-inf`` for an
        evaluated design and ``+inf`` for a design that the model rejected.

    Raises
    ------
    ValueError
        If the sample count is not a positive integer or a truss response cannot be evaluated.
    """
    if (
        isinstance(number_samples, bool)
        or not isinstance(number_samples, int)
        or number_samples < 1
    ):
        raise ValueError("number_samples must be a positive integer")
    generator = np.random.default_rng(7)
    radius = generator.uniform(0.01, 0.02, (number_samples, 2))
    wall_fraction = generator.uniform(0.05, 0.30, (number_samples, 2))
    designs = np.stack((radius, radius * wall_fraction, np.full_like(radius, 210e9)), axis=2)
    return evaluate_truss_bar_properties_fixed_material(
        designs.reshape(number_samples, 6),
        two_bar_definition(),
        density=7800.0,
        yield_strength=250e6,
    )


def meets_strength_limits(evaluation: MappingResult) -> BoolArray:
    """Mark tube designs whose stress and buckling ratios are at most one.

    Parameters
    ----------
    evaluation : MappingResult
        Result of :func:`run_tube_designs` or of a tube evaluator, with performance column
        names in ``metadata``.

    Returns
    -------
    ndarray of bool, shape (n_samples,)
        True when every ``stress_to_yield_ratio`` and ``buckling_ratio`` column is at most one
        and every physical feasibility deficit is nonpositive.

    Raises
    ------
    ValueError
        If the evaluation has no performance or no physical feasibility. Also if ``metadata``
        does not name every performance column, or if it names no ``stress_to_yield_ratio`` or
        no ``buckling_ratio`` column.

    Notes
    -----
    A design that the model rejected has ``+inf`` in every performance column and in its
    structural-rejection column, and therefore fails. Displacement and mass have no limit
    here. Both ratio groups must be present, because a check over zero columns would pass
    every design.
    """
    names = evaluation.metadata
    performance = evaluation.performance
    feasibility = evaluation.physical_feasibility
    if (
        not isinstance(names, tuple)
        or performance is None
        or feasibility is None
        or len(names) != performance.shape[1]
    ):
        raise ValueError(
            "evaluation must hold performance, feasibility, and one name per performance column"
        )
    stress_columns = [
        index for index, name in enumerate(names) if str(name).startswith("stress_to_yield_ratio")
    ]
    buckling_columns = [
        index for index, name in enumerate(names) if str(name).startswith("buckling_ratio")
    ]
    if not stress_columns or not buckling_columns:
        raise ValueError("evaluation must name stress_to_yield_ratio and buckling_ratio columns")
    meets_ratios = np.all(performance[:, stress_columns + buckling_columns] <= 1.0, axis=1)
    return np.asarray(meets_ratios & np.all(feasibility <= 0.0, axis=1), dtype=np.bool_)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Analyze the three-bar truss and the sampled tube designs, and record the run "
            "below RESULTS in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no run folder")
    arguments = parser.parse_args()
    # run() prints its results and records them in the run folder.
    run(results_folder=None if arguments.no_save else "RESULTS")
