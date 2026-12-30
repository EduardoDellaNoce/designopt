# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Does a larger sample change the box measure?

Within each pair both cases start with the same random seed. Each new pair
uses a different seed. Summarize within-pair differences so that each run
has a matched reference. A larger sampled box can still contain bad designs.

Try adding more seeds. Compare the mean difference with its standard error.
"""

import numpy as np

from designoptrs import DesignBox, DesignEvaluation, paired_difference_statistics, run_box_batch
from designoptrs.contracts import BoxBatchCase, DescriptiveStatistics, FloatArray


def run() -> DescriptiveStatistics:
    """Compare two sample sizes and return statistics of the paired measure differences."""

    def disk(rows: FloatArray) -> DesignEvaluation:
        return DesignEvaluation(np.sum(rows**2, axis=1, keepdims=True) - 1)

    cases: list[BoxBatchCase] = [
        {"id": "small", "options": {"number_samples": 20}},
        {"id": "large", "reference_id": "small", "options": {"number_samples": 60}},
    ]
    pairs: list[tuple[float, float]] = []
    for seed in (1, 5, 9, 15):
        runs = run_box_batch(
            disk,
            DesignBox([-0.2] * 2, [0.2] * 2),
            DesignBox([-1] * 2, [1] * 2),
            cases,
            seed=seed,
            retain_optimization_results=False,
        )
        reference, case = (run["result"]["metrics"] for run in runs)
        pairs.append((case["final_measure"], reference["final_measure"]))
        print(
            "Seed",
            seed,
            "rows (large, small)",
            case["evaluated_rows"],
            reference["evaluated_rows"],
            "measures",
            pairs[-1],
        )
    stats = paired_difference_statistics(pairs)
    if stats["mean"] is None:
        raise RuntimeError("No complete pair was available.")
    np.testing.assert_allclose(stats["mean"], np.mean([a - b for a, b in pairs]), atol=1e-12)
    print("Mean difference", stats["mean"], "standard error", stats["standard_error"])
    return stats


if __name__ == "__main__":
    run()
