"""Tutorial 07: compare sample counts using reproducible per-case random generators.

Each case starts from the same seed. The study therefore pairs shared initial draws
across
configurations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.sso import BatchCase, BatchResult, run_batch


def run() -> BatchResult:
    """Return sample means for two sample-count cases with paired initial random draws.

    The large case inherits small's options and overrides number_samples from 50 to 200.
    run_batch starts each generator from the same seed, so the first 50 normal draws
    match.
    This pairing reduces unrelated sample variation; one pair does not establish
    statistical
    significance.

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
            Optional evaluator supplied by the batch protocol (a required method and
            attribute interface). This numerical
            demonstration does not use it.
        rng : numpy.random.Generator
            Per-case generator initialized by :func:`run_batch`.
        number_samples : int
            Number of random values to draw for the case.

        Returns
        -------
        dict[str, float]
            Mapping with the scalar sample mean under ``"sample_mean"``.

        Notes
        -----
        A mapping stores output names as keys and their values as results.
        Standard-normal samples follow a normal distribution with zero mean and unit
        standard deviation.
        """

        del evaluator
        values = rng.normal(size=number_samples)
        return {"sample_mean": float(np.mean(values))}

    return run_batch(cases, runner, seed=11)


if __name__ == "__main__":
    print(run())
