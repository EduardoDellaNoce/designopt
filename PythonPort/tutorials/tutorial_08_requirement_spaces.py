"""Tutorial 08: inspect Omega requirement-space semantics.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.core.evaluation import RequirementSpace, requirement_space_labels


def run() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return acceptable/useful labels for all four requirement spaces."""
    good = np.array([True, True, False, False])
    feasible = np.array([True, False, True, False])
    return {
        space.value: requirement_space_labels(space, good, feasible) for space in RequirementSpace
    }


if __name__ == "__main__":
    for name, labels in run().items():
        print(name, labels)
