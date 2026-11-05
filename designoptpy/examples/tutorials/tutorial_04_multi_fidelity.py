# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 04: replace selected approximate evaluations with exact model results.

A threshold policy chooses which samples receive high-fidelity correction near the requirement
boundary.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.sso import MappingEvaluator, MultiFidelityEvaluator, score_threshold_decision


def run(
    *, performance_threshold: float = 0.15, results_folder: str | Path | None = None
) -> DesignEvaluation:
    """Return corrected evaluations for three two-variable designs.

    The approximate model underestimates squared radius by ten percent.
    Send samples within the selected performance-score threshold to the exact model.
    This threshold corrects selected boundary labels while retaining other approximate results.

    Parameters
    ----------
    results_folder : str or pathlib.Path, optional
        Parent of a new timestamped run folder with a console log. No files are
        written by this option when omitted. Source files are never copied.
    performance_threshold : float, default=0.15
        Nonnegative distance from the requirement boundary for high-fidelity correction.
        Larger thresholds request more exact evaluations and can correct more approximate labels.

    Returns
    -------
    DesignEvaluation
        Combined evaluation for three two-dimensional designs. Its metadata
        records fidelity selection, and its performance deficits use the
        high-fidelity result where the decision policy requested correction.

    Notes
    -----
    Fidelity is the model's level of approximation. Metadata records which model
    evaluated each selected row.
    A deficit is a signed requirement-violation measure; nonpositive values satisfy the
    selected limit.
    The evaluator calls the decision as ``decision(samples, low_evaluation)``.
    ``functools.partial`` binds the threshold option to the built-in decision.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_04_multi_fidelity", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        def approximate_radius(designs: FloatArray) -> FloatArray:
            """Return 90 percent of squared radius as an (n_samples, 1) performance matrix.

            Parameters
            ----------
            designs : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                90 percent of squared radius as an (n_samples, 1) performance matrix.

            Notes
            -----
            This controlled ten-percent underprediction can misclassify designs near the
            unit-circle boundary.
            """
            return (0.9 * np.sum(designs**2, axis=1))[:, None]

        low = MappingEvaluator(
            approximate_radius,
            performance_upper=1.0,
        )

        def exact_radius(designs: FloatArray) -> FloatArray:
            """Return squared radius as an (n_samples, 1) raw-performance matrix.

            Parameters
            ----------
            designs : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                squared radius as an (n_samples, 1) raw-performance matrix.

            Notes
            -----
            Summing squared coordinates gives squared Euclidean distance from the origin.
            """
            return np.sum(designs**2, axis=1, keepdims=True)

        high = MappingEvaluator(
            exact_radius,
            performance_upper=1.0,
        )
        evaluator = MultiFidelityEvaluator(
            low,
            high,
            partial(score_threshold_decision, performance_threshold=performance_threshold),
        )
        return evaluator.evaluate(np.array([[0.0, 0.0], [1.02, 0.0], [2.0, 0.0]]))


if __name__ == "__main__":
    print("Combined performance deficits:")
    print(run().performance_deficit)
    # Exact deficits r**2 - 1 for the radii 0, 1.02, and 2 of the three lesson designs.
    print("Exact deficits:", np.array([0.0, 1.02, 2.0]) ** 2 - 1.0)
    print("The far design keeps its approximate deficit 0.9 * 4 - 1 = 2.6 with the same label.")
