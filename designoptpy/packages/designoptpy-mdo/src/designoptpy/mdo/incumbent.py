# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Keep feasible observations independently of solver termination and history retention.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

A solver can stop during a probe, before it returns any design. The first and
least costly feasible observations still describe what the model verified.
They include probes, so neither implies step acceptance or convergence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.point.problem import Bounds

if TYPE_CHECKING:
    from .archive import RunRecord, TrialRecord
    from .formulation import Observation


@dataclass(frozen=True, slots=True, eq=False)
class FeasibleDesign(ImmutableArrayRecord):
    """One bounded observation that passed the original constraints and agreement tests.

    Attributes
    ----------
    design, outputs : FloatArray
        Physical design and responses used to evaluate the cost, in declaration order.
    objective_value : float
        Sum of the original cost terms.
    number : int
        One-based evaluation batch or coordination exchange.
    row : int
        Zero-based row within the batch. A coordination exchange checks one row.
    discipline_rows : int
        Cumulative discipline work through the entire batch or exchange.
    scaled_error, violation : float
        Largest scaled agreement error and largest original constraint violation.
    """

    design: FloatArray
    outputs: FloatArray
    objective_value: float
    number: int
    row: int
    discipline_rows: int
    scaled_error: float
    violation: float


def agreement_error(trial: Observation) -> FloatArray:
    """Use the feedback residual for a reduced analysis and explicit equations otherwise."""
    if trial.analysis is not None:
        return np.maximum(trial.analysis.scaled_error, trial.local_error)
    error: FloatArray = np.maximum(
        np.max(np.abs(trial.scaled_consistency), axis=1, initial=0.0),
        np.max(np.abs(trial.scaled_governing), axis=1, initial=0.0),
    )
    return np.maximum(error, trial.local_error)


def _violation(trial: TrialRecord | Observation) -> FloatArray:
    error: FloatArray = np.maximum(
        np.max(trial.inequalities, axis=1, initial=0.0),
        np.max(np.abs(trial.equalities), axis=1, initial=0.0),
    )
    return error


def eligible_rows(run: RunRecord, trial: TrialRecord) -> BoolArray:
    """Check all saved solver bounds, including states and targets, without callbacks."""
    if not trial.objectives.size:
        return np.zeros(len(trial.packed), dtype=bool)
    lower = np.asarray(run.settings["packed_lower"], dtype=float)
    upper = np.asarray(run.settings["packed_upper"], dtype=float)
    return (
        np.all((trial.packed >= lower) & (trial.packed <= upper), axis=1)
        & trial.converged
        & (trial.agreement_error <= run.constraint_tolerance)
        & (_violation(trial) <= run.constraint_tolerance)
    )


@dataclass(slots=True)
class FeasibleHistory:
    """Retain the first and best checked observations, breaking ties by evaluation order."""

    first: FeasibleDesign | None = None
    best: FeasibleDesign | None = None

    def add(self, candidate: FeasibleDesign) -> None:
        """Keep the original first observation and update the minimum only on improvement."""
        if self.first is None:
            self.first = candidate
        if self.best is None or candidate.objective_value < self.best.objective_value:
            self.best = candidate

    def check_batch(self, trial: Observation, bounds: Bounds, tolerance: float) -> None:
        """Consider bounded rows that pass both model agreement and the original constraints."""
        if not len(trial.packed):
            return
        errors = agreement_error(trial)
        violations = _violation(trial)
        eligible = np.flatnonzero(
            (errors <= tolerance) & (violations <= tolerance) & bounds.contains(trial.packed)
        )
        if not eligible.size:
            return
        first = int(eligible[0])
        best = int(eligible[np.argmin(trial.objectives[eligible])])
        for i in dict.fromkeys((first, best)):
            cost = float(trial.objectives[i])
            if self.best is not None and cost >= self.best.objective_value:
                continue
            n = trial.problem.design_width
            self.add(
                FeasibleDesign(
                    trial.values[i, :n],
                    trial.values[i, n:],
                    cost,
                    trial.number,
                    i,
                    trial.discipline_rows,
                    float(errors[i]),
                    float(violations[i]),
                )
            )
