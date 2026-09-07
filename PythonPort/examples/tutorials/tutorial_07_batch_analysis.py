"""Tutorial 07: run independent, reproducible option cases.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.sso import BatchCase, BatchResult, run_batch


def run() -> BatchResult:
    """Compare two sample counts with reproducible per-case random streams.

    The ``large`` case inherits from ``small`` and overrides only
    ``number_samples``. ``run_batch`` resets the seed for each case, so the
    first 50 standard-normal values are identical and the sample-count effect
    can be compared without unrelated random variation.

    Returns
    -------
    BatchResult
        Resolved options and ``sample_mean`` output for the 50- and 200-sample
        cases, together with any captured case failures.
    """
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
        """Draw one case's standard-normal sample and report its mean.

        Parameters
        ----------
        evaluator : object or None
            Optional evaluator supplied by the batch protocol. This numerical
            demonstration does not use it.
        rng : numpy.random.Generator
            Per-case generator initialized by :func:`run_batch`.
        number_samples : int
            Number of random values to draw for the case.

        Returns
        -------
        dict[str, float]
            Mapping with the scalar sample mean under ``"sample_mean"``.
        """

        del evaluator
        values = rng.normal(size=number_samples)
        return {"sample_mean": float(np.mean(values))}

    return run_batch(cases, runner, seed=11)


if __name__ == "__main__":
    print(run())
