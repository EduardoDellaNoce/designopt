# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 07: compare sample counts using reproducible per-case random generators.

Each case starts from the same seed. The study therefore pairs shared initial draws across
configurations.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core.io import RunArchive
from designoptpy.sso import BatchCase, BatchResult, run_batch


def run(
    *,
    sample_counts: tuple[int, int] = (50, 200),
    rng: np.random.Generator | int | None = 11,
    results_folder: str | Path | None = None,
) -> BatchResult:
    """Return sample means for two sample-count cases with paired initial random draws.

    The large case inherits small's options and overrides its sample count.
    run_batch gives every case a copy of the selected generator, so shared initial draws match.
    This pairing reduces unrelated sample variation; one pair does not establish statistical
    significance.

    Parameters
    ----------
    results_folder : str or pathlib.Path, optional
        Parent of a new timestamped run folder with a console log. No files are
        written by this option when omitted. Source files are never copied.
    sample_counts : tuple of two int, default=(50, 200)
        Positive sample counts for the small and large cases, in that order.
    rng : numpy.random.Generator, int, or None, default=11
        Generator whose state is copied for each case, integer seed, or None for fresh entropy.
        A supplied generator stays unchanged because the batch runner copies it.

    Returns
    -------
    BatchResult
        Resolved options and ``sample_mean`` output for both sample-count
        cases, together with any captured case failures.

    Notes
    -----
    The mean of ``n`` standard-normal draws has expected value 0 and standard deviation
    ``1 / sqrt(n)``, the standard error. It is about 0.141 for 50 draws and 0.071 for 200
    draws.
    These values are the analytic reference for the two sample means.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_07_batch_analysis", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        if len(sample_counts) != 2 or any(
            isinstance(count, bool) or not isinstance(count, int) or count < 1
            for count in sample_counts
        ):
            raise ValueError("sample_counts must contain two positive integers")
        cases = (
            BatchCase("small", "", {"number_samples": sample_counts[0]}),
            BatchCase("large", "small", {"number_samples": sample_counts[1]}),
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

        return run_batch(cases, runner, rng=rng)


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
