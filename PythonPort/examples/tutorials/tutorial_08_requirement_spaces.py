"""Tutorial 08: compare labels under all four Omega requirement-space rules.

Each rule combines performance satisfaction and physical feasibility into acceptable and
useful labels. Acceptance controls trimming and sampled purity. Usefulness supports the
retained geometry and its useful measure.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.core.evaluation import RequirementSpace, requirement_space_labels


def run() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return acceptable and useful labels for every performance-feasibility combination.

    No inputs.

    Apply each Omega rule to the same four controlled designs.
    The shared inputs make changes in label-combination policy directly visible.

    Returns
    -------
    dict[str, tuple[ndarray, ndarray]]
        Mapping from each :class:`RequirementSpace` value to its
        ``(acceptable, useful)`` Boolean label arrays. Input rows are, in order:
        good/feasible, good/infeasible, bad/feasible, and bad/infeasible.

    Notes
    -----
    Good means every performance requirement is satisfied. Feasible means every physical
    requirement is satisfied. Acceptable rows count toward purity and survive acceptance
    trimming. Useful rows support the retained geometry during leanness, which removes
    geometry unsupported by useful samples.

    The rules return these Boolean expressions, where ``true`` includes every row:

    - Omega-0: ``(good, true)``. Ignore physical feasibility in both labels.
    - Omega-1: ``(good & feasible, true)``. Require both conditions for acceptance.
    - Omega-2: ``(good, feasible)``. Keep the two conditions separate.
    - Omega-3: ``(good | ~feasible, feasible)``. Require good performance only for feasible rows.

    Omega-3 accepts infeasible rows so their poor performance does not trigger trimming.
    They remain not useful, so they do not support useful geometry or its measure.
    The rule changes labels; it does not change responses or prove physical feasibility.
    """
    good = np.array([True, True, False, False])
    feasible = np.array([True, False, True, False])
    return {
        space.value: requirement_space_labels(space, good, feasible) for space in RequirementSpace
    }


if __name__ == "__main__":
    print("Rows: good/feasible, good/infeasible, bad/feasible, bad/infeasible")
    for name, (acceptable, useful) in run().items():
        print(name, "acceptable", acceptable, "useful", useful)
