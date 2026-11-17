# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 08: compare labels under all four Omega requirement-space rules.

Each rule combines performance satisfaction and physical feasibility into acceptable and
useful labels. Acceptance controls trimming and sampled purity. Usefulness supports the
retained geometry and its useful measure.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core.evaluation import RequirementSpace, requirement_space_labels
from designoptpy.core.io import RunArchive


def run(
    *, results_folder: str | Path | None = "RESULTS"
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return acceptable and useful labels for every performance-feasibility combination.

    The function applies each Omega rule to the same four controlled designs.
    The shared inputs make changes in label-combination policy directly visible.
    The function prints the label table, one rule per line.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_08_requirement_spaces/<timestamp>``. A relative path
        starts at the current folder. The run folder holds ``Console Output.txt``, a copy of
        the console output. None writes no file. Source files are never copied.

    Returns
    -------
    dict[str, tuple[ndarray, ndarray]]
        Mapping from each :class:`RequirementSpace` value to its
        ``(acceptable, useful)`` Boolean label arrays. Input rows are, in order:
        good/feasible, good/infeasible, bad/feasible, and bad/infeasible.

    Notes
    -----
    Good means every performance requirement is satisfied. Feasible (physically feasible) means
    every physical feasibility requirement is satisfied. Acceptable rows count toward purity and
    survive acceptance trimming. Useful rows support the retained geometry during leanness, which
    removes geometry unsupported by useful samples.

    The rules return these Boolean expressions, where ``true`` includes every row:

    - Omega-0: ``(good, true)``. It ignores physical feasibility in both labels.
    - Omega-1: ``(good & feasible, true)``. It requires both conditions for acceptance.
    - Omega-2: ``(good, feasible)``. It keeps the two conditions separate.
    - Omega-3: ``(good | ~feasible, feasible)``. It requires good performance only for feasible
      rows.

    Omega-3 accepts infeasible rows so their poor performance does not trigger trimming.
    They remain not useful, so they do not support useful geometry or its measure.
    The rule changes labels; it does not change responses or prove physical feasibility.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_08_requirement_spaces", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        good = np.array([True, True, False, False])
        feasible = np.array([True, False, True, False])
        labels = {
            space.value: requirement_space_labels(space, good, feasible)
            for space in RequirementSpace
        }
        print("Rows: good/feasible, good/infeasible, bad/feasible, bad/infeasible")
        for name, (acceptable, useful) in labels.items():
            print(name, "acceptable", acceptable, "useful", useful)
        return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Tutorial 08 and record it below RESULTS in the current folder."
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder; only print the results"
    )
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS")
