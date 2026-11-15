"""Convert lists of population candidate dictionaries into stacked NumPy arrays.

Behavior: population results, history records, and convergence callbacks describe each
candidate with one dictionary (`FeasiblePopulationCandidate` or `FeasibleParetoCandidate`).
`stack_population_candidates` copies such a list into one record of arrays: one row or one
entry per candidate, in list order. It changes no native record and calls no native code.

Theory: the dictionary form keeps the evidence of one candidate together, so a reader can
inspect one design at a time. Work over a whole population, such as a mask of feasible rows
or the mean violation, needs the same field of every candidate side by side. This layout is
called the stacked form, or structure of arrays. NumPy then works on each field in one call.
An unavailable objective has no number. The stacked form stores NaN in its place and keeps
the Boolean mask `objective_available`, which is the reliable signal. The Boolean mask
`objective_skipped` tells why a value is missing: True when the search did not call the
objective, False when the objective was called and its value was rejected.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast, overload

import numpy as np
from numpy.typing import ArrayLike

from .contracts import (
    BoolArray, FeasibleParetoCandidate, FeasiblePopulationCandidate, FloatArray, PhysicalCandidateEvidence,
    StackedParetoCandidates, StackedPopulationCandidates,
)


def _stack_rows(rows: Sequence[ArrayLike], name: str) -> FloatArray:
    """Copy equal-length vectors into one float64 matrix with one row per candidate.

    Input: one vector per candidate and the field name for error messages.
    Output: a matrix of shape (candidates, width), where width is the length of the first vector.
    A vector of another rank or length raises ValueError that names the first mismatched candidate.
    """
    arrays = [np.asarray(row, dtype=np.float64) for row in rows]
    width = arrays[0].shape[0] if arrays[0].ndim == 1 else -1
    for index, array in enumerate(arrays):
        if array.ndim != 1 or array.shape[0] != width:
            raise ValueError(
                f"candidate {index} has a {name} of shape {array.shape}; "
                f"every {name} must be a vector of the length of candidate 0"
            )
    return np.stack(arrays)


@overload
def stack_population_candidates(candidates: Sequence[FeasiblePopulationCandidate]) -> StackedPopulationCandidates:
    """Stack scalar-objective candidates; see the implementation for the complete contract."""
    ...


@overload
def stack_population_candidates(candidates: Sequence[FeasibleParetoCandidate]) -> StackedParetoCandidates:
    """Stack vector-objective candidates; see the implementation for the complete contract."""
    ...


def stack_population_candidates(
    candidates: Sequence[FeasiblePopulationCandidate] | Sequence[FeasibleParetoCandidate],
) -> StackedPopulationCandidates | StackedParetoCandidates:
    """Copy a list of population candidate dictionaries into stacked arrays.

    Input: a nonempty list of candidate dictionaries of one kind. Scalar candidates carry
    `objective_value` (`FeasiblePopulationCandidate`); vector candidates carry `objectives`
    (`FeasibleParetoCandidate`). Typical sources are `population` and `population_previous`
    of a convergence state, and the `population`, `archive`, `initial_population`, and
    `final_population` lists of population and Pareto results.

    Output: a record with n = len(candidates) rows or entries, in list order:
    `points` (n, d); `inequality` (n, p) and `equality` (n, q) from the residuals;
    the Boolean vectors `domain_feasible`, `physically_feasible`, `objective_available`,
    and `objective_skipped`; and the real vectors `raw_violation` and `violation`.
    `objective_skipped` copies the flag of each candidate: True when the search did not call
    the objective (`infeasible_objective="skip"`), so an unavailable objective with False
    was evaluated and rejected.
    Scalar candidates add `objective_values` (n,) with NaN where no objective is available.
    Vector candidates add `objectives` (n, m) with a NaN row where no vector is available.
    The width m is the length of the first available vector, or zero when no vector is available.

    The arrays are new copies. Infinite values stay unchanged, so an explicit rejecting residual
    keeps its infinite violation. An empty list, mixed kinds, or candidates whose points, residual
    families, or objective vectors differ in length raise ValueError, because no matrix can hold them.
    """
    if len(candidates) == 0:
        raise ValueError("stack_population_candidates needs at least one candidate dictionary")
    vector = "objectives" in candidates[0]
    for index, candidate in enumerate(candidates):
        if ("objectives" in candidate) != vector or ("objective_value" in candidate) == vector:
            raise ValueError(
                f"candidate {index} is not of the kind of candidate 0; "
                "scalar candidates hold objective_value and vector candidates hold objectives"
            )
    evidence = cast(Sequence[PhysicalCandidateEvidence], candidates)
    points = _stack_rows([candidate["point"] for candidate in evidence], "point")
    inequality = _stack_rows([candidate["residuals"].inequality for candidate in evidence], "inequality residual")
    equality = _stack_rows([candidate["residuals"].equality for candidate in evidence], "equality residual")
    domain_feasible: BoolArray = np.array([candidate["domain_feasible"] for candidate in evidence], dtype=np.bool_)
    physically_feasible: BoolArray = np.array(
        [candidate["physically_feasible"] for candidate in evidence], dtype=np.bool_
    )
    raw_violation: FloatArray = np.array([candidate["raw_violation"] for candidate in evidence], dtype=np.float64)
    violation: FloatArray = np.array([candidate["violation"] for candidate in evidence], dtype=np.float64)

    if not vector:
        scalar = cast(Sequence[FeasiblePopulationCandidate], candidates)
        scalars = [candidate["objective_value"] for candidate in scalar]
        return StackedPopulationCandidates(
            points=points,
            objective_values=np.array([np.nan if value is None else value for value in scalars], dtype=np.float64),
            objective_available=np.array([value is not None for value in scalars], dtype=np.bool_),
            objective_skipped=np.array([candidate["objective_skipped"] for candidate in scalar], dtype=np.bool_),
            inequality=inequality,
            equality=equality,
            domain_feasible=domain_feasible,
            physically_feasible=physically_feasible,
            raw_violation=raw_violation,
            violation=violation,
        )

    pareto = cast(Sequence[FeasibleParetoCandidate], candidates)
    available = [candidate["objectives"] for candidate in pareto]
    present = [np.asarray(row, dtype=np.float64) for row in available if row is not None]
    width = present[0].shape[0] if present and present[0].ndim == 1 else 0
    objectives = np.full((len(pareto), width), np.nan, dtype=np.float64)
    for index, row in enumerate(available):
        if row is None:
            continue
        values = np.asarray(row, dtype=np.float64)
        if values.shape != (width,):
            raise ValueError(
                f"candidate {index} has an objective vector of shape {values.shape}; "
                f"every available objective vector must have length {width}"
            )
        objectives[index] = values
    return StackedParetoCandidates(
        points=points,
        objectives=objectives,
        objective_available=np.array([row is not None for row in available], dtype=np.bool_),
        objective_skipped=np.array([candidate["objective_skipped"] for candidate in pareto], dtype=np.bool_),
        inequality=inequality,
        equality=equality,
        domain_feasible=domain_feasible,
        physically_feasible=physically_feasible,
        raw_violation=raw_violation,
        violation=violation,
    )
