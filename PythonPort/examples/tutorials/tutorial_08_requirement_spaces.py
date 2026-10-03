"""Tutorial 08: compare labels under all four Omega requirement-space rules.

Each rule combines performance satisfaction and physical feasibility into acceptable and useful
labels.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.core.evaluation import RequirementSpace, requirement_space_labels


def run() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return acceptable and useful labels for every performance-feasibility combination.

    Apply each Omega rule to the same four controlled designs.
    The shared inputs make changes in label-combination policy directly visible.

    Returns
    -------
    dict[str, tuple[ndarray, ndarray]]
        Mapping from each :class:`RequirementSpace` value to its
        ``(acceptable, useful)`` Boolean label arrays. The four input rows span
        every combination of performance goodness and physical feasibility.

    Notes
    -----
    Evaluating all combinations side by side makes the semantic distinction
    between goodness, feasibility, acceptability, and usefulness explicit.
    """
    good = np.array([True, True, False, False])
    feasible = np.array([True, False, True, False])
    return {
        space.value: requirement_space_labels(space, good, feasible) for space in RequirementSpace
    }


if __name__ == "__main__":
    for name, labels in run().items():
        print(name, labels)
