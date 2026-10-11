"""Analyze a planar triangular truss and report its displacements and stresses.

Use a stiffness solve for the supported three-bar structure. The tube example also
evaluates bounded
radius and wall-fraction designs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.truss import (
    TrussBarEvaluation,
    TrussModel,
    TrussResult,
    analyze_truss,
    evaluate_truss_bar_properties_fixed_material,
    two_bar_definition,
)


def run() -> TrussResult:
    """Solve a stable planar three-bar truss under a downward point load.

    Use ``1e-4 m²`` bar areas, 210 gigapascals (GPa) Young's modulus, and a 10 kilonewton (kN) apex
    load.
    Fix the left support. Let the right roller move horizontally while fixing its
    vertical
    displacement.
    ``NaN (not a number)`` marks a free degree of freedom in prescribed_displacements.
    The assembled bar stiffness equations determine nodal motion and support reactions.
    Bar forces act along each bar. Positive force means tension; negative force means compression.
    This relation assumes pin joints, axial bar action, linear elasticity, and small displacements.
    Bending and large changes in geometry require a different structural model.

    Returns
    -------
    TrussResult
        Assembled stiffness solution containing nodal displacements, support
        reactions, bar strain, bar stress, and bar forces.
    """

    model = TrussModel(
        node_positions=np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.75]]),
        connectivity=np.array([[0, 1], [0, 2], [1, 2]]),
        cross_section_areas=np.full(3, 1.0e-4),
        young_moduli=np.full(3, 210.0e9),
        node_forces=np.array([[0.0, 0.0], [0.0, 0.0], [0.0, -10_000.0]]),
        prescribed_displacements=np.array([[0.0, 0.0], [np.nan, 0.0], [np.nan, np.nan]]),
    )
    return analyze_truss(model)


def run_tube_designs(*, number_samples: int = 4) -> TrussBarEvaluation:
    """Sample tube designs and return their truss performance and feasibility measures.

    Draw radii in ``[0.01, 0.02]`` metres and wall-thickness/radius fractions in ``[0.05, 0.30]``.
    These ranges give positive area and thickness below radius.
    Use 210 gigapascals (GPa) Young's modulus and 7800 kg/m³ density.
    Yield strength is 250 megapascals (MPa).

    Parameters
    ----------
    number_samples : int, default=4
        Positive number of six-variable designs. A private generator uses seed 7.

    Returns
    -------
    TrussBarEvaluation
        Displacement, mass, stress-to-yield ratios, and buckling ratios for two tubular bars.
        Performance column names are retained in the result. Displacement uses metres,
        mass uses kilograms, and strength ratios are dimensionless.
        Nonpositive physical-feasibility deficits mean each wall thickness is below its radius.

    Raises
    ------
    ValueError
        If the sample count is not a positive integer or a truss response cannot be evaluated.

    Notes
    -----
    The outer radius and wall fraction determine each tube's area and bending moment of inertia.
    Area controls axial stiffness and mass.
    The bending moment of inertia controls buckling resistance.
    Stress-to-yield and buckling ratios no greater than one satisfy those strength requirements.
    The stiffness solve assumes axial, linearly elastic bars with small displacements.
    The buckling ratio compares compressive axial force with the model's ideal Euler limit.
    Joint restraint, imperfections, and large deflection can change real buckling resistance.
    A seed sets the random generator's initial state. Sampling uses no global random state.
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


if __name__ == "__main__":
    result = run()
    print("displacements")
    print(result.displacements)
    print("stress")
    print(result.stress)
