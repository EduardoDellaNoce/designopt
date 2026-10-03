"""Analyze a planar triangular truss and report displacement and stress.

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
    """Solve a stable three-bar planar truss under a vertical point load.

    The model is a triangular, two-dimensional truss with 1e-4 m² bar areas,
    210 GPa Young's modulus, and a 10 kN downward force at the apex. The left
    support is fixed and the right support is a horizontal roller. ``NaN`` in
    the prescribed-displacement matrix marks a free degree of freedom.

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
    """Sample physically evaluable tubes using radius and wall fraction.

    Radii are in [0.01,0.02] metres and thickness/radius in [0.05,0.30]. Each
    tube therefore has positive area and thickness below its radius. Young's
    modulus is 210 GPa, density 7800 kg/m³ and yield strength 250 MPa. The
    returned stress_to_yield_ratio and buckling_ratio columns have acceptance
    upper limit one. Numerically unevaluable candidates raise ValueError;
    a search should use this bounded parameterization to avoid invalid tubes.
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
