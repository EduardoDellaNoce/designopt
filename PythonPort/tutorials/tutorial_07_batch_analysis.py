"""Tutorial 07: run independent, reproducible option cases.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.solution_spaces import BatchCase, BatchResult, run_batch


def run() -> BatchResult:
    """Compare two sample counts while resetting the seed for each case."""
    cases = (
        BatchCase("small", "", {"number_samples": 50}),
        BatchCase("large", "small", {"number_samples": 200}),
    )

    def runner(
        *,
        evaluator: object | None,
        rng: np.random.Generator,
        number_samples: int,
    ) -> dict[str, float]:
        del evaluator
        values = rng.normal(size=number_samples)
        return {"sample_mean": float(np.mean(values))}

    return run_batch(cases, runner, seed=11)


if __name__ == "__main__":
    print(run())
