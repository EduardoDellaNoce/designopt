# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Observations shared by sequential scalar model searches.

The first batch combines supplied and sampled designs. Each subsequent decision
can use all finite observations. A model ranks possible trials, but only a real
observation can replace the incumbent. Its constraint residuals travel with it.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods.population import _initialize_population
from designoptpy.point.problem import ConstraintValues, OptimizationProblem
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SequentialModelResult(OptimizationResult):
    """Observed incumbent and training data for a sequential model search.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    observed_points : FloatArray, shape (m, d)
        Evaluated designs with finite merit, in observation order. Repeats remain.
    observed_values : FloatArray, shape (m,)
        Scalar merits at those designs, in the same order.
    final_constraints : ConstraintValues
        Residuals observed at the returned design. Empty before the first evaluation.
    model_fits : int
        Number of attempted fits, including unavailable models.
    acquisition_rows : int
        Number of candidate rows scored during trial selection.
    """

    observed_points: FloatArray
    observed_values: FloatArray
    final_constraints: ConstraintValues
    model_fits: int
    acquisition_rows: int


class SequentialSearch:
    """Track complete observations and the remaining budget of a capped problem."""

    def __init__(
        self,
        problem: OptimizationProblem,
        *,
        initial_evaluations: int,
        rng: Generator | int | None,
        evaluation: EvaluationOptions,
    ) -> None:
        with np.errstate(over="ignore"):
            if not np.all(np.isfinite(problem.bounds.width)):
                raise ValueError("Sequential model searches require finite bounds and widths.")
        if len(problem.initial_design) > initial_evaluations:
            raise ValueError("The initial designs cannot exceed the initial evaluation count.")
        self.problem = problem
        self.rng = np.random.default_rng(rng)
        self.initial_state = deepcopy(self.rng.bit_generator.state)
        self.evaluation = evaluation
        self.evaluator = ObjectiveEvaluator(problem, evaluation)
        budget = problem.evaluation_budget
        assert budget is not None and budget.total is not None
        cost = 1 if problem.constraints is None else 1 + problem.constraints.callback_count
        self.remaining = budget.total // cost
        self.evaluations = 0
        self.status: OptimizationStatus | None = None

        # A denied first batch still needs a design to identify the attempted start.
        count = max(1, min(self.remaining, initial_evaluations))
        if count <= len(problem.initial_design):
            initial = problem.project(problem.initial_design[:count])
        else:
            initial = _initialize_population(problem, count, self.rng, None, {})
        self.initial_point = self.point = initial[0]
        self.initial_value = self.value = float("nan")
        self.final_constraints = ConstraintValues.empty(0)
        self.points = np.empty((0, problem.bounds.dimension))
        self.values = np.empty(0)
        if not self.remaining:
            self.status = OptimizationStatus.MAX_EVALUATIONS
            return
        values = self._evaluate(initial)
        if values is not None:
            self.initial_value = float(values[0])
            if not self.values.size and self.status is None:
                self.status = OptimizationStatus.NO_FINITE_CANDIDATE

    def _evaluate(self, designs: FloatArray) -> FloatArray | None:
        """Keep training merits and the incumbent witness from the same observation."""
        try:
            values, constraints = self.evaluator.values_and_constraints(designs)
        except EvaluationBudgetExceededError:
            self.status = OptimizationStatus.MAX_EVALUATIONS
            return None
        finite = np.isfinite(values)
        if self.evaluations == 0:
            self.value = float(values[0])
            self.final_constraints = constraints.row(0)
        if finite.any():
            self.points = np.vstack((self.points, designs[finite]))
            self.values = np.concatenate((self.values, values[finite]))
            best = int(np.argmin(np.where(finite, values, np.inf)))
            if not np.isfinite(self.value) or values[best] < self.value:
                self.point = designs[best].copy()
                self.value = float(values[best])
                self.final_constraints = constraints.row(best)
        self.evaluations += len(designs)
        self.remaining -= len(designs)
        if not self.remaining:
            self.status = OptimizationStatus.MAX_EVALUATIONS
        return values

    def observe(self, trial: FloatArray) -> float | None:
        """Evaluate a single proposed design. A denied observation ends the search."""
        if not self.remaining:
            self.status = OptimizationStatus.MAX_EVALUATIONS
            return None
        observed = self._evaluate(trial[None, :])
        return None if observed is None else float(observed[0])

    def result(
        self,
        history: Sequence[IterationRecord],
        *,
        model_fits: int,
        acquisition_rows: int,
    ) -> SequentialModelResult:
        """Return the best observed merit, including a partial initial batch."""
        status = self.status or OptimizationStatus.MAX_ITERATIONS
        messages = {
            OptimizationStatus.MAX_ITERATIONS: "The model search reached its iteration limit.",
            OptimizationStatus.MAX_EVALUATIONS: "The evaluation budget limits the observations.",
            OptimizationStatus.STOPPED: "The callback stopped the model search.",
            OptimizationStatus.NO_FINITE_CANDIDATE: "No initial design had a finite merit.",
            OptimizationStatus.NUMERICAL_ERROR: "The model search could not score a trial.",
            OptimizationStatus.NO_FEASIBLE_STEP: "The candidate set supplied no new design.",
            OptimizationStatus.EVALUATIONS_COMPLETED: "The fixed design was evaluated.",
        }
        return SequentialModelResult(
            problem=self.problem,
            point=self.point,
            objective_value=self.value,
            initial_point=self.initial_point,
            initial_objective_value=self.initial_value,
            initial_rng_state=self.initial_state,
            observed_points=self.points,
            observed_values=self.values,
            final_constraints=self.final_constraints,
            status=status,
            message=messages[status],
            success=False,
            n_iterations=history[-1].iteration if history else 0,
            counts=EvaluationCounts(subproblems=model_fits),
            evaluation_options=self.evaluation,
            history=tuple(history),
            model_fits=model_fits,
            acquisition_rows=acquisition_rows,
        )
