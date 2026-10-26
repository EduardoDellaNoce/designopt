"""Tutorial 07: compare sample counts using reproducible per-case random generators.

Each case starts from the same seed. The study therefore pairs shared initial draws across
configurations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.sso import BatchCase, BatchResult, run_batch


def run() -> BatchResult:
    """Return sample means for two sample-count cases with paired initial random draws.

    No inputs.

    The large case inherits small's options and overrides number_samples from 50 to 200.
    run_batch gives every case a copy of one generator built from the seed rng=11, so the
    first 50 normal draws match.
    This pairing reduces unrelated sample variation; one pair does not establish statistical
    significance.

    Returns
    -------
    BatchResult
        Resolved options and ``sample_mean`` output for the 50- and 200-sample
        cases, together with any captured case failures.

    Notes
    -----
    The mean of ``n`` standard-normal draws has expected value 0 and standard deviation
    ``1 / sqrt(n)``, the standard error: about 0.141 for 50 draws and 0.071 for 200 draws.
    These values are the analytic reference for the two sample means.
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
            Optional evaluator that the batch protocol supplies. A protocol is a required set
            of methods and attributes. This numerical demonstration does not use it.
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

    return run_batch(cases, runner, rng=11)


if __name__ == "__main__":
    print(run())
    # The mean of n standard-normal draws has expected value 0 and standard error 1 / sqrt(n).
    print(
        f"Reference: expected mean 0, standard error {1.0 / np.sqrt(50):.4f} for 50 draws "
        f"and {1.0 / np.sqrt(200):.4f} for 200 draws"
    )
    # Independent check: the same seed reproduces the small case without run_batch.
    reproduced = np.mean(np.random.default_rng(11).normal(size=50))
    print(f"Mean of the first 50 draws from default_rng(11): {reproduced:+.4f}")
