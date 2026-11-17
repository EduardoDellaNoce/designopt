# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 05: hold early choices fixed and optimize later variables for each design.

Compensation searches later-variable values that satisfy the same system requirements.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.sso import CompensationEvaluationMetadata, CompensationEvaluator, MappingEvaluator


def run(
    *, maximum_optimizations: int | None = None, results_folder: str | Path | None = "RESULTS"
) -> DesignEvaluation:
    """Optimize ``b`` for four fixed values of ``a`` and return their deficits.

    The function searches ``b`` within ``[0, 1]`` for each fixed ``a``.
    It accepts squared error ``(a + b - 1)**2 <= 0.01`` around the target ``a + b = 1``.
    Compensation seeks a satisfying candidate within this band.
    A-space is the fixed early-variable space. B-space is the optimized later-variable space.
    Append optimized full designs to the reuse set for subsequent evaluations.
    The function prints the B-space optima and the deficits beside the exact compensations
    and the recomputed squared errors.

    Parameters
    ----------
    maximum_optimizations : int or None, optional
        Nonnegative cap on refined starts for each A-space design. None refines every
        available start until a valid design is found. A smaller cap can miss a compensation.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_05_compensation/<timestamp>``. A relative path starts
        at the current folder. The run folder holds ``Console Output.txt``, a copy of the
        console output. None writes no file. Source files are never copied.

    Returns
    -------
    DesignEvaluation
        Performance deficits for the compensated designs. ``metadata`` is a
        :class:`CompensationEvaluationMetadata` containing each row's optimal
        B-space value, full design, and nested optimization result.

    Raises
    ------
    TypeError
        If the compensation evaluator returns metadata of another type.

    Notes
    -----
    Metadata is additional evaluation data. A deficit is a signed requirement-violation
    measure; nonpositive values satisfy the selected limit.
    Taking the square root gives the equivalent absolute-error band ``abs(a + b - 1) <= 0.1``.
    Satisfaction therefore does not require exact equality.
    A nonnegative ``performance_upper`` sets the squared-error limit.
    Its square root sets the band's half-width.
    The analytic reference is the exact compensation ``b = 1 - a``. Every ``b`` in
    ``[max(0, 0.9 - a), min(1, 1.1 - a)]`` satisfies the requirement.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_05_compensation", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        def compensation_error(designs: FloatArray) -> FloatArray:
            """Return (a + b - 1)**2 as an (n_samples, 1) raw-performance matrix.

            Parameters
            ----------
            designs : FloatArray
                Finite real matrix of shape (n_samples, 2), containing fixed a then optimized b.

            Returns
            -------
            FloatArray
                (a + b - 1)**2 as an (n_samples, 1) raw-performance matrix.

            Notes
            -----
            Values at most 0.01 satisfy the demonstration's compensation band.
            """
            return (designs[:, 0] + designs[:, 1] - 1.0)[:, None] ** 2

        base_evaluator = MappingEvaluator(
            compensation_error,
            performance_upper=1e-2,
        )
        evaluator = CompensationEvaluator(
            base_evaluator=base_evaluator,
            a_space_mask=np.array([True, False]),
            design_space_lower=np.array([0.0, 0.0]),
            design_space_upper=np.array([1.0, 1.0]),
            b_space_initial_design=np.array([0.5]),
            maximum_optimizations=maximum_optimizations,
            append_new_closest=True,
            save_b_space_optimal=True,
        )
        evaluation = evaluator.evaluate(np.array([[0.0], [0.25], [0.75], [1.0]]))
        output = evaluation.metadata
        if not isinstance(output, CompensationEvaluationMetadata):
            raise TypeError("compensation evaluator returned unexpected metadata")
        print("B-space optima:")
        optima = [
            optimal for sample in output.samples if (optimal := sample.b_space_optimal) is not None
        ]
        print(np.vstack(optima))
        print("Performance deficits:")
        print(evaluation.performance_deficit)
        # Independent check: recompute the squared error of each fixed a with its returned b.
        a_values = np.array([0.0, 0.25, 0.75, 1.0])
        b_values = np.vstack(optima)[:, 0]
        print("Exact compensations b = 1 - a:", 1.0 - a_values)
        print("Recomputed squared errors (a + b - 1)**2:", (a_values + b_values - 1.0) ** 2)
        return evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Tutorial 05 and record it below RESULTS in the current folder."
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder; only print the results"
    )
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS")
