"""Analyze a planar triangular truss and report displacement and stress.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
from designopt.truss import TrussModel, TrussResult, analyze_truss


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
        prescribed_displacements=np.array(
            [[0.0, 0.0], [np.nan, 0.0], [np.nan, np.nan]]
        ),
    )
    return analyze_truss(model)


if __name__ == "__main__":
    result = run()
    print("displacements")
    print(result.displacements)
    print("stress")
    print(result.stress)
