# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared fixture of the modeled-feasibility tests of Bayesian optimization.

The problem minimizes ``(x - 0.5)^2`` on ``[0, 1]`` subject to ``0.04 - (x - 0.5)^2 <= 0``, so the
open interval ``(0.3, 0.7)`` is forbidden. Both initial designs, ``0.45`` and ``0.55``, are
infeasible. A nearest-neighbor model, fixed trial starts, and an optimizer that keeps its starts
make every probability of feasibility and every improvement hand-computable. The solver tests and
the progress-view tests use the same fixture, which is also the reference vector
``G346-feasibility-weighted-loop.json``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray
from designoptpy.point import GaussianProcessPrediction
from designoptpy.point.methods.bayesian_optimization import BayesianOptions, bayesian_optimization
from designoptpy.point.problem import Bounds, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import BayesianOptimizationResult


class NearestNeighborModel:
    """Predict the training value of the nearest training design, with its distance as deviation.

    Ties select the first training design. Latent and response predictions are equal, so the
    model gives hand-computable probabilities and improvements.
    """

    def __init__(self, points: FloatArray, values: FloatArray) -> None:
        """Keep copies of the training data.

        Parameters
        ----------
        points : FloatArray
            Training designs, shape (n, n_variables).
        values : FloatArray
            Training values, shape (n,).

        Returns
        -------
        None
            No return value.
        """
        self.points = np.array(points, dtype=np.float64)
        self.values = np.array(values, dtype=np.float64)

    def predict(
        self, points: ArrayLike, *, uncertainty_kind: Literal["response", "latent"] = "response"
    ) -> GaussianProcessPrediction:
        """Return the nearest training value and the distance to it for each row.

        Parameters
        ----------
        points : ArrayLike
            One design vector or design rows.
        uncertainty_kind : {"response", "latent"}, default="response"
            Latent and response predictions are equal.

        Returns
        -------
        GaussianProcessPrediction
            Means and deviations of shape (n_rows,).
        """
        rows = np.atleast_2d(np.asarray(points, dtype=np.float64))
        distances = np.linalg.norm(rows[:, None, :] - self.points[None, :, :], axis=2)
        nearest = np.argmin(distances, axis=1)
        return GaussianProcessPrediction(
            self.values[nearest],
            distances[np.arange(rows.shape[0]), nearest],
            "latent" if uncertainty_kind == "latent" else "response",
        )


def forbidden_interval_problem(
    *, constrained: bool = True, constraint_rows: list[int] | None = None
) -> OptimizationProblem:
    """Return ``(x - 0.5)^2`` on ``[0, 1]`` with the optional inequality ``0.04 - (x - 0.5)^2``.

    Parameters
    ----------
    constrained : bool, default=True, keyword-only
        Whether the problem has the inequality, which forbids the open interval ``(0.3, 0.7)``.
    constraint_rows : list[int] | None, default=None, keyword-only
        List that receives the row count of every constraint call.

    Returns
    -------
    OptimizationProblem
        Problem with the initial designs ``0.45`` and ``0.55``, both infeasible.
    """

    def inequality(points: FloatArray) -> FloatArray:
        """Return the residual ``0.04 - (x - 0.5)^2`` of each row.

        Parameters
        ----------
        points : FloatArray
            Design rows.

        Returns
        -------
        FloatArray
            One residual column.
        """
        if constraint_rows is not None:
            constraint_rows.append(points.shape[0])
        return 0.04 - (points[:, :1] - 0.5) ** 2

    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.5) ** 2,
        initial_design=[[0.45], [0.55]],
        lower=[0.0],
        upper=[1.0],
        constraints=NonlinearConstraints(inequality=inequality) if constrained else None,
    )


def two_trial_batches() -> Callable[[Bounds, int, Generator, str], FloatArray]:
    """Return a sampler that gives fixed trial starts in the first two iterations.

    No call-time inputs.

    Returns
    -------
    callable
        Sampler that returns ``[[0.1], [0.3], [0.95]]``, then ``[[0.2], [0.7], [0.85]]``, then
        ``[[0.15], [0.4], [0.6]]`` for every later call.
    """
    batches = [
        np.array([[0.1], [0.3], [0.95]]),
        np.array([[0.2], [0.7], [0.85]]),
    ]

    def sample(bounds: Bounds, count: int, rng: Generator, phase: str) -> FloatArray:
        """Return the next fixed batch of trial starts.

        Parameters
        ----------
        bounds : Bounds
            Design bounds; unused.
        count : int
            Requested row count; three in these tests.
        rng : Generator
            Random generator; unused.
        phase : str
            ``"trial"`` in these tests.

        Returns
        -------
        FloatArray
            Three fixed starts.
        """
        return batches.pop(0) if batches else np.array([[0.15], [0.4], [0.6]])

    return sample


def keep_start(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    bounds: Bounds,
    constraints: Sequence[dict[str, object]],
) -> FloatArray:
    """Return the start without calling the negative acquisition.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Negative search score; unused.
    start : FloatArray
        Trial start.
    bounds : Bounds
        Design bounds; unused.
    constraints : Sequence[dict[str, object]]
        SciPy constraints; empty under modeled feasibility.

    Returns
    -------
    FloatArray
        ``start``.
    """
    return start


def fixture_options(**changes: object) -> BayesianOptions:
    """Return the options of the modeled-feasibility fixture with optional changes.

    Parameters
    ----------
    **changes : object
        Fields that replace the fixture values.

    Returns
    -------
    BayesianOptions
        Two initial rows, three trial starts, one evaluation per iteration, and zero constraint
        tolerance.
    """
    settings: dict[str, object] = {
        "initial_evaluations": 2,
        "trial_batch_size": 3,
        "evaluate_from_batch": 1,
        "constraint_tolerance": 0.0,
        "max_iterations": 2,
    }
    settings.update(changes)
    return BayesianOptions(**settings)  # type: ignore[arg-type]


def modeled_feasibility_run(
    constraint_rows: list[int] | None = None,
) -> BayesianOptimizationResult:
    """Run the two modeled-feasibility iterations of the fixture.

    Parameters
    ----------
    constraint_rows : list[int] | None, default=None
        List that receives the row count of every constraint call.

    Returns
    -------
    BayesianOptimizationResult
        Result with two records: kind ``"feasibility"``, then ``"feasibility_weighted"``.
    """
    return bayesian_optimization(
        forbidden_interval_problem(constraint_rows=constraint_rows),
        options=fixture_options(modeled_feasibility=True),
        sampling_function=two_trial_batches(),
        acquisition_optimizer=keep_start,
        model_trainer=lambda points, values, options, context: NearestNeighborModel(points, values),
    )
