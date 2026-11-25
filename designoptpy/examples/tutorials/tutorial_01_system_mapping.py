# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 01: predict model outputs for multiple design rows, then judge them with limits.

A bottom-up mapping converts design variables and shared parameters into performance measures.
An evaluator compares each measure ``y`` with its admissible interval ``[L, U]`` and returns a
deficit: the signed, normalized violation of the more restrictive limit,
``d(y) = max((L - y) / s, (y - U) / s)`` with a positive scale ``s``. A deficit is negative
inside the interval, zero on a limit, and positive outside. A design meets its requirements
only when every deficit is at most zero.

Worked example for ``2 <= y <= 5`` with ``s = 3``:

======  ==============  ==============  =======  ==========
``y``   ``(L - y)/s``   ``(y - U)/s``   deficit  result
======  ==============  ==============  =======  ==========
1       +1/3            -4/3            +1/3     violated
3       -1/3            -2/3            -1/3     met
6       -4/3            +1/3            +1/3     violated
======  ==============  ==============  =======  ==========

The run prints the mapped distances, this table, the labels and ranking scores of the three
deficits, and one evaluator call for the distance requirement ``|x| <= 5``.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from designoptpy.core import (
    CallableMapping,
    deficit_labels,
    deficit_to_label_score,
    measure_to_deficit,
)
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.sso import MappingEvaluator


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


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SystemMappingLesson(ImmutableArrayRecord):
    """Outputs of the mapping lesson: distances, the worked deficit example, and an evaluator call.

    Attributes
    ----------
    distances : FloatArray, shape (3, 1)
        Distance of each demonstration design from ``[1, 1, 1]``: ``sqrt(3)``, 0, and 1.
    worked_measures : FloatArray, shape (3, 1)
        Measures of the worked deficit example, ``[[1], [3], [6]]``.
    worked_deficits : FloatArray, shape (3, 1)
        Deficits of the worked measures for ``2 <= y <= 5`` and scale 3:
        ``[[1/3], [-1/3], [1/3]]``.
    worked_labels : BoolArray, shape (3,)
        True where every deficit of the row is at most zero: ``[False, True, False]``.
    worked_scores : FloatArray, shape (3,)
        Ranking scores of the worked deficits. They order designs; their magnitude is not a
        probability that a design is good.
    evaluator_designs : FloatArray, shape (2, 3)
        Designs of the evaluator call, ``[[3, 4, 0], [6, 0, 0]]``.
    evaluator_deficits : FloatArray, shape (2, 1)
        Performance deficits of the distance requirement ``|x| <= 5``: ``[[0.0], [0.2]]``.
    evaluator_labels : BoolArray, shape (2,)
        Labels of the evaluator deficits: ``[True, False]``.
    """

    distances: FloatArray
    worked_measures: FloatArray
    worked_deficits: FloatArray
    worked_labels: BoolArray
    worked_scores: FloatArray
    evaluator_designs: FloatArray
    evaluator_deficits: FloatArray
    evaluator_labels: BoolArray


def run(*, results_folder: str | Path | None = "RESULTS") -> SystemMappingLesson:
    """Map three designs to distances, then turn measures into deficits, labels, and scores.

    The lesson works in three steps and prints each result.

    1. ``CallableMapping`` returns the distance of three designs from ``[1, 1, 1]`` in one
       call, beside the hand-computed distances ``[sqrt(3), 0, 1]``.
    2. ``measure_to_deficit`` turns the measures ``1``, ``3``, and ``6`` into deficits for the
       interval ``2 <= y <= 5`` with the scale 3. The lesson prints both limit terms of each
       measure beside the library deficit. ``deficit_to_label_score`` then gives the labels
       and the ranking scores.
    3. ``MappingEvaluator`` evaluates the distance from the origin with the upper limit 5 for
       ``[3, 4, 0]`` (distance 5, on the limit) and ``[6, 0, 0]`` (distance 6, outside).

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_01_system_mapping/<timestamp>``. A relative path starts
        at the current folder. The run folder holds ``Console Output.txt``, a copy of the
        printed text. None writes no file. Source files are never copied.

    Returns
    -------
    SystemMappingLesson
        The mapped distances, the worked measures, deficits, labels, and scores, and the
        designs, deficits, and labels of the evaluator call.

    Raises
    ------
    RuntimeError
        If the distance mapping returns no performance column.

    Notes
    -----
    ``parameter_mode="single"`` passes one shared target vector to the vectorized mapping
    function, rather than one parameter row per sample. A vectorized function accepts multiple
    design rows in one call. The singleton column is a column of width one.

    A deficit is the signed, normalized violation of a requirement. With the lower limit
    ``L``, the upper limit ``U``, a positive scale ``s``, and unit weights, the deficit of a
    measure ``y`` is ``d(y) = max((L - y) / s, (y - U) / s)``. Each term is the signed
    violation of one limit: negative inside, positive outside. The maximum selects the more
    restrictive limit. The deficit is therefore negative inside the interval, zero on a limit,
    and positive outside. A design meets its requirements only when every deficit is at most
    zero; this is its label. An absent lower limit is ``-inf`` and an absent upper limit is
    ``+inf``, so the term of an absent limit never selects. The scale normalizes units, so that
    deficits of measures with different units compare; it does not move the limits.

    The score ranks designs, for example to order trimming candidates. Its magnitude is not a
    probability that a design is good. Solution space optimization (SSO) uses the labels to
    search regions of good designs.

    ``MappingEvaluator`` turns measures into deficits with ``measure_to_deficit``. When no
    scale is given, it takes the limit magnitude, here 5, so the deficit of a distance ``r``
    is ``(r - 5) / 5``: 0 for ``[3, 4, 0]`` and 0.2 for ``[6, 0, 0]``. The distance problem has
    no physical feasibility requirement, so the label depends on the performance deficit only.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_01_system_mapping", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        # Step 1: map three designs to their distances from [1, 1, 1] in one call.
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

        # Step 2: the deficit of each measure for the interval [L, U] = [2, 5] and scale 3.
        lower, upper, scale = 2.0, 5.0, 3.0
        worked_measures = np.array([[1.0], [3.0], [6.0]])
        worked_deficits, _ = measure_to_deficit(worked_measures, lower, upper, scale)
        print(f"Deficits for {lower:g} <= y <= {upper:g} with scale s = {scale:g}:")
        for measure, deficit in zip(worked_measures[:, 0], worked_deficits[:, 0], strict=True):
            # The two limit terms, computed here; the deficit comes from the library.
            lower_term = (lower - measure) / scale
            upper_term = (measure - upper) / scale
            verdict = "requirement met" if deficit <= 0.0 else "requirement violated"
            print(
                f"  y = {measure:g}: lower term (L - y)/s = {lower_term:+.4f}, "
                f"upper term (y - U)/s = {upper_term:+.4f}, deficit {deficit:+.4f}, {verdict}"
            )
        worked_labels, worked_scores = deficit_to_label_score(worked_deficits)
        print("Labels (every deficit at most zero):", worked_labels)
        print("Scores:", worked_scores)
        print("The score ranks designs. Its magnitude is not a probability that a design is good.")

        # Step 3: an evaluator for the distance from the origin with the upper limit 5.
        evaluator = MappingEvaluator(
            CallableMapping(euclidean_distance, np.zeros(3), parameter_mode="single"),
            performance_upper=5.0,
        )
        evaluator_designs = np.array([[3.0, 4.0, 0.0], [6.0, 0.0, 0.0]])
        evaluation = evaluator.evaluate(evaluator_designs)
        evaluator_labels = deficit_labels(evaluation.performance_deficit)
        print(f"Evaluator deficits (r - 5)/5 of the designs {evaluator_designs.tolist()}:")
        print(evaluation.performance_deficit)
        print("Labels:", evaluator_labels)
        print("The first design lies on the limit (deficit 0); the second violates it.")
        return SystemMappingLesson(
            distances=result.performance,
            worked_measures=worked_measures,
            worked_deficits=worked_deficits,
            worked_labels=worked_labels,
            worked_scores=worked_scores,
            evaluator_designs=evaluator_designs,
            evaluator_deficits=evaluation.performance_deficit,
            evaluator_labels=evaluator_labels,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Tutorial 01 and record it below RESULTS in the current folder."
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder; only print the results"
    )
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS")
