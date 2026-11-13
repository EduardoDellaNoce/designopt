# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Find a candidate box inside a spherical region and validate it with independent samples.

Optimization and validation use separate random generators.
The validation purity describes sampled feasibility, with a 95 percent Wilson interval.

Direct execution records its console output in a new ``RESULTS/solution_space_sphere/<timestamp>``
folder below the current folder. To write no file, import :func:`run` and call it without
``results_folder``.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.sso import (
    BoxSsoOptions,
    MappingEvaluator,
    SolutionSpacePurityEstimate,
    estimate_solution_space_purity,
    optimize_box,
)


def run(
    *,
    options: BoxSsoOptions | None = None,
    rng: np.random.Generator | int | None = 11,
    validation_samples: int = 10_000,
    validation_rng: np.random.Generator | int | None = 23,
    results_folder: str | Path | None = None,
) -> tuple[Box, SolutionSpacePurityEstimate]:
    """Search for a box inside the unit sphere and validate it with independent samples.

    Squared distance from the origin defines acceptable designs by ``sum(x**2) <= 1``.
    Solution Space Optimization (SSO) searches inside ``[-1.25, 1.25] ** 3``.
    Its random generator starts from a fixed seed, the initial generator value, so the box repeats.
    A second generator draws validation samples from the returned box.
    Finite samples support an empirical result; they cannot prove that every point is feasible.

    Parameters
    ----------
    results_folder : str or pathlib.Path, optional
        Parent of a new timestamped run folder with a console log. No files are
        written by this option when omitted. Source files are never copied.
    options : BoxSsoOptions, optional
        Search settings. Omitted uses 300 samples and 16 iterations, split into ten
        exploration iterations and six consolidation iterations.
    rng : numpy.random.Generator, int, or None, default=11
        Search generator, integer seed, or None for fresh entropy.
    validation_samples : int, default=10000
        Positive number of independent uniform validation samples.
    validation_rng : numpy.random.Generator, int, or None, default=23
        Validation generator, integer seed, or None for fresh entropy. Keep this separate
        from the search generator so validation does not reuse the search evidence.

    Returns
    -------
    solution : Box
        Candidate three-dimensional axis-aligned solution box.
    validation : SolutionSpacePurityEstimate
        Evidence of the independent uniform box samples: ``empirical_purity`` is the
        fraction inside the unit sphere, and ``purity_interval`` its 95 percent Wilson
        interval.

    Notes
    -----
    The validation purity is a Monte Carlo estimate rather than a geometric
    guarantee that every point in the box is feasible. The Wilson interval states how
    much the estimate can vary with a finite number of samples.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("solution_space_sphere", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        def squared_radius(designs: FloatArray) -> FloatArray:
            """Return squared radius as an (n_samples, 1) raw-performance matrix.

            Parameters
            ----------
            designs : FloatArray
                Finite real design matrix of shape (n_samples, n_variables), one design per row.

            Returns
            -------
            FloatArray
                squared radius as an (n_samples, 1) raw-performance matrix.

            Notes
            -----
            Summing squared coordinates gives squared Euclidean distance from the origin.
            """
            return np.sum(designs**2, axis=1, keepdims=True)

        evaluator = MappingEvaluator(
            squared_radius,
            performance_upper=1.0,
        )
        design_space = Box(np.full(3, -1.25), np.full(3, 1.25))
        result = optimize_box(
            evaluator,
            np.zeros(3),
            design_space,
            options=(
                BoxSsoOptions(
                    number_samples=300,
                    maximum_iterations=16,
                    maximum_exploration_iterations=10,
                    maximum_consolidation_iterations=6,
                )
                if options is None
                else options
            ),
            rng=np.random.default_rng(rng),
        )
        # Draw fresh samples from the returned box with a separate generator, evaluate them, and
        # count the accepted fraction with its finite-sample uncertainty.
        validation = estimate_solution_space_purity(
            evaluator,
            result.candidate_box,
            result.candidate_box,
            validation_samples,
            rng=np.random.default_rng(validation_rng),
        )
        assert validation is not None
        return result.candidate_box, validation


if __name__ == "__main__":
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the search runs.
    logging.basicConfig(level=logging.INFO)
    # Record the console output of the whole script in a new run folder below RESULTS.
    with RunArchive(folder_name="solution_space_sphere", results_folder=Path("RESULTS")) as archive:
        print(f"Run folder: {archive.path}")
        solution, validation = run()
        print(solution.as_array())
        print(f"validation purity: {validation.empirical_purity:.4f}")
        print(f"95 percent Wilson interval: {validation.purity_interval}")
