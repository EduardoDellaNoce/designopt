# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""What can a two-coordinate projection tell us about a three-coordinate design?

Box X-Ray samples designs for a chosen pair of coordinates. The hidden
coordinate also contributes to the sum of squares. A point inside the
projected unit circle can therefore represent a bad design.

Try widening the candidate box. How many projected rows hide a violation?
"""

import numpy as np

from designoptrs import DesignBox, DesignEvaluation, XRayDomain, compute_xray_projections
from designoptrs.contracts import FloatArray, XRayProjectionResult


def run() -> XRayProjectionResult[None]:
    """Return a sampled Box X-Ray projection and its full design rows."""

    def sphere(rows: FloatArray) -> DesignEvaluation:
        return DesignEvaluation(np.sum(rows**2, axis=1, keepdims=True) - 1)

    domain = XRayDomain(
        DesignBox([-1] * 3, [1] * 3),
        DesignBox([-0.6] * 3, [0.6] * 3),
        ["Squared radius"],
        desired_pairs=[[0, 1]],
        samples_per_pair=500,
    )
    result: XRayProjectionResult[None] = compute_xray_projections(domain, sphere, seed=17)
    projection = result["projections"][0]
    rows = projection["samples"]
    good = projection["is_good_performance"]
    np.testing.assert_array_equal(good, np.linalg.norm(rows, axis=1) <= 1)
    inside = np.linalg.norm(rows[:, :2], axis=1) <= 1
    print("Projected coordinates", projection["pair"], "samples", len(rows))
    print("Inside projected circle", inside.sum(), "of which bad", np.count_nonzero(inside & ~good))
    return result


if __name__ == "__main__":
    run()
