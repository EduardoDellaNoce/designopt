"""Analyze a planar triangular truss and report displacement and stress.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.engineering import TrussModel, TrussResult, analyze_truss


def run() -> TrussResult:
    """Solve a stable three-bar planar truss with one vertical load."""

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
