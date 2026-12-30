# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How does a symmetric two-bar truss carry a vertical load?

Two pin-jointed bars meet at the apex. Both supports are fixed. Symmetry
requires equal vertical reactions and zero horizontal motion at the apex.
This linear model assumes small displacements and ignores buckling.

Try doubling the area. Compare the displacement and the reactions.
"""

import numpy as np

from designoptrs import TrussModel, analyze_truss
from designoptrs.contracts import TrussResult


def run() -> TrussResult:
    """Analyze the truss in meters and newtons and return the structural response."""
    area = 1e-4  # square meters
    force = 1000.0
    model = TrussModel(
        [[-1, 0], [1, 0], [0, 1]],
        [[0, 2], [1, 2]],
        area,
        200e9,
        [[0.0, 0.0], [0.0, 0.0], [0.0, -force]],
        [[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]],  # NaN marks a free displacement.
    )
    result = analyze_truss(model, keep_diagnostics=True)
    np.testing.assert_allclose(result["reactions"][:2, 1], force / 2)
    # Each bar carries half the load through its vertical component at 45 degrees.
    np.testing.assert_allclose(result["axial_force"], -force / np.sqrt(2))
    np.testing.assert_allclose(result["displacements"][2, 0], 0, atol=1e-12)
    print("Apex displacement (m)", result["displacements"][2])
    print("Support reactions (N)", result["reactions"][:2])
    print(
        "Axial forces (N)",
        result["axial_force"],
        "conditioning warning",
        result["conditioning_warning"],
    )
    return result


if __name__ == "__main__":
    run()
