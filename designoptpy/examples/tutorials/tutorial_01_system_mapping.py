# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 01: predict model outputs for multiple design rows in one call.

A bottom-up mapping converts design variables and shared parameters into performance measures.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from designoptpy.core import CallableMapping
from designoptpy.core.io import RunArchive

FloatArray = NDArray[np.float64]


def euclidean_distance(designs: FloatArray, target: FloatArray) -> FloatArray:
    """Return each design's Euclidean distance from the shared target point.

    Subtract the target from every row and take the Euclidean vector norm.
    The output retains one column to satisfy the mapping interface for one performance measure.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, n_variables)
        Design matrix with one sample per row.
    target : ndarray of shape (n_variables,)
        Reference coordinates broadcast across every design row.

    Returns
    -------
    ndarray of shape (n_samples, 1)
        One Euclidean distance (L2 norm) per design. The retained singleton column
        satisfies the bottom-up mapping interface for one performance measure.

    Notes
    -----
    NumPy treats the target vector as having a length-one row axis and expands it
    across all design rows. This compatible-axis expansion is broadcasting.
    Array subtraction and norms evaluate the batch together; this is vectorization.
    keepdims retains a length-one response axis, called a singleton dimension.
    """
    return np.linalg.norm(designs - target, axis=1, keepdims=True)


def run(*, results_folder: str | Path | None = "RESULTS") -> FloatArray:
    """Return distances for three designs through the standard mapping interface.

    CallableMapping passes one shared target vector when parameter_mode is single.
    The response retains one performance column for all three rows.
    The function prints the distances beside the hand-computed reference.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_01_system_mapping/<timestamp>``. A relative path starts
        at the current folder. The run folder holds ``Console Output.txt``, a copy of the
        printed text. None writes no file. Source files are never copied.

    Returns
    -------
    ndarray of shape (3, 1)
        Distance of each demonstration design from ``[1, 1, 1]``. The middle
        design is the target and therefore has zero distance.

    Notes
    -----
    ``parameter_mode="single"`` passes one shared target vector to the
    vectorized mapping function, rather than one parameter row per sample.

    A vectorized function accepts multiple design rows in one call. The singleton column
    is a column of width one.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_01_system_mapping", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        mapping = CallableMapping(
            euclidean_distance,
            np.array([1.0, 1.0, 1.0]),
            parameter_mode="single",
        )
        result = mapping.response(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 1.0, 1.0]]))
        if result.performance is None:
            raise RuntimeError("the distance mapping must return a performance column")
        print("Mapped distances:")
        print(result.performance)
        # Hand calculation: |[0,0,0] - [1,1,1]| = sqrt(3), the target itself gives 0,
        # and [2,1,1] differs from the target by 1 in one coordinate.
        print("Hand-computed distances [sqrt(3), 0, 1]:")
        print(np.array([[np.sqrt(3.0)], [0.0], [1.0]]))
        return result.performance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Tutorial 01 and record it below RESULTS in the current folder."
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder; only print the results"
    )
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS")
