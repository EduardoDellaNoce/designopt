# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve a constrained point problem or search a design region with explicit work limits.

The recipes check each result with independent formula-based or sampled evidence.
Use MPLBACKEND=Agg to export figures without a display.
Designs and responses are dimensionless; physical models must preserve consistent units.

Agg is Matplotlib's image-rendering implementation for runs without a display.
The MPLBACKEND environment setting selects it before plotting imports.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.point import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    PatternSearchOptions,
    solve,
)
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.point.results import OptimizationResult
from designoptpy.sso import BoxOptimizationResult, BoxSsoOptions, MappingEvaluator, optimize_box


@dataclass(frozen=True, slots=True, eq=False)
class CheckedRegion(ImmutableArrayRecord):
    """Store a box-search result and independently sampled acceptance evidence.

    validation_samples and validation_acceptable use a separate seed from optimization.
    Their acceptable fraction is purity. Finite samples cannot certify every point in the region.

    A seed sets the initial random-generator state. Separate seeds keep validation
    sampling independent of optimization.
    """

    optimization: BoxOptimizationResult
    validation_samples: FloatArray
    validation_acceptable: np.ndarray
    purity: float


def _point_problem() -> OptimizationProblem:
    """Create a dimensionless quadratic objective with ``x+y <= 1`` and bounds ``[0,2]^2``.

    No inputs.

    Squared distance to ``[1, 1]`` measures the objective.
    The constraint places the optimum at ``[0.5, 0.5]``.

    Returns
    -------
    OptimizationProblem
        Sample-major quadratic objective, feasible initial design, bounds, and nonlinear inequality.
        The work budget permits 400 callback rows in total, objective and constraint rows
        together.
    """

    def point_objective(designs: FloatArray) -> FloatArray:
        """Return squared distance to [1, 1] as an (n_samples,) objective vector.

        Parameters
        ----------
        designs : FloatArray
            Finite real design matrix of shape (n_samples, 2), one design per row.

        Returns
        -------
        FloatArray
            squared distance to [1, 1] as an (n_samples,) objective vector.
        """
        return np.sum((designs - 1.0) ** 2, axis=1)

    def point_inequality(designs: FloatArray) -> FloatArray:
        """Return x0 + x1 - 1 as an (n_samples, 1) inequality matrix.

        Parameters
        ----------
        designs : FloatArray
            Finite real design matrix of shape (n_samples, 2), one design per row.

        Returns
        -------
        FloatArray
            x0 + x1 - 1 as an (n_samples, 1) inequality matrix.

        Notes
        -----
        Nonpositive residuals enforce the half-plane x0 + x1 <= 1.
        """
        return np.sum(designs, axis=1, keepdims=True) - 1.0

    return OptimizationProblem(
        objective=point_objective,
        initial_design=np.array([[0.25, 0.25]]),
        bounds=Bounds(np.zeros(2), np.full(2, 2.0)),
        constraints=NonlinearConstraints(inequality=point_inequality),
        evaluation_budget=EvaluationBudget(total=400),
    )


def run_point(*, results_folder: str | Path | None = None) -> OptimizationResult:
    """Solve the constrained quadratic and reject an unsuccessful or infeasible result.

    Squared distance to ``[1, 1]``, residual ``x+y-1 <= 0``, and bounds ``[0, 2]^2``
    give the analytic optimum ``[0.5, 0.5]`` with objective 0.5.
    Sequential least squares programming (SLSQP) receives at most 40 iterations.
    One total limit permits at most 400 objective and constraint rows together.
    The function checks termination and the final residual independently before accepting
    the result.

    Parameters
    ----------
    results_folder : str or pathlib.Path, optional
        Parent of a new timestamped run folder with a console log. No files are
        written by this option when omitted. Source files are never copied.

    Returns
    -------
    OptimizationResult
        Successful constrained result with retained evidence. Compare its point and objective
        with the analytic optimum.

    Raises
    ------
    TypeError
        If the selected solver returns an incompatible result type.
    RuntimeError
        If termination is unsuccessful or the independent inequality check fails.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("starting_recipes_run_point", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        problem = _point_problem()
        result = solve(
            problem,
            "scipy-minimize",
            options=ScipyMinimizeOptions(
                method="SLSQP", scipy_options={"maxiter": 40, "ftol": 1e-10}
            ),
        )
        if not isinstance(result, OptimizationResult):
            raise TypeError("constrained point solver must return OptimizationResult")
        if not result.success or np.sum(result.point) - 1.0 > 1e-6:
            raise RuntimeError(
                "point outcome did not pass termination and independent feasibility checks"
            )
        return result


def run_budget_limited_point(*, results_folder: str | Path | None = None) -> OptimizationResult:
    """Return the feasible initial design after a one-row objective budget ends pattern search.

    The retained point is [0.25,0.25] with objective 1.125 and status MAX_EVALUATIONS.
    This feasible incumbent is the best evaluated design so far. It does not establish an optimum.
    The problem budget still allows 400 objective and constraint rows in total.

    Parameters
    ----------
    results_folder : str or pathlib.Path, optional
        Parent of a new timestamped run folder with a console log. No files are
        written by this option when omitted. Source files are never copied.

    Returns
    -------
    OptimizationResult
        Feasible incumbent, evaluation counts, and budget-exhausted termination status.

    Raises
    ------
    TypeError
        If the selected solver returns an incompatible result type.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            "starting_recipes_run_budget_limited_point", results_folder=Path(results_folder)
        )
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        result = solve(
            _point_problem(), "pattern-search", options=PatternSearchOptions(max_evaluations=1)
        )
        if not isinstance(result, OptimizationResult):
            raise TypeError("constrained point solver must return OptimizationResult")
        return result


def run_region(
    *,
    iterations: int = 6,
    validation_samples: int = 500,
    figure_path: str | Path | None = None,
    results_folder: str | Path | None = None,
) -> CheckedRegion:
    """Return a box search and its validation samples from an independent generator.

    Squared radius must be no greater than one.
    Each Solution Space Optimization (SSO) iteration samples 100 designs from the current box.
    The search starts from the feasible origin.
    The final validation uses a separate seed and does not consume search work.
    If figure_path is supplied, the function saves a Portable Network Graphics (PNG) figure.
    It always clears the rendering data of the figure after use.

    Parameters
    ----------
    results_folder : str or pathlib.Path, optional
        Parent of a new timestamped run folder with a console log. No files are
        written by this option when omitted. Source files are never copied.
    iterations : int, default=6
        At least two total iterations. The search gives ``iterations // 2`` to exploration and
        the remainder to consolidation.
    validation_samples : int, default=500
        Positive number of independent uniform validation rows inside the returned box.
    figure_path : str or pathlib.Path, optional
        The function saves an unmanaged headless figure at this path and always clears its
        rendering data after use.
        File-writing errors propagate after cleanup.

    Returns
    -------
    CheckedRegion
        Box-search evidence, validation coordinates, acceptable labels, and their fraction.
        Coordinates have shape ``(validation_samples, 2)``. Labels have one entry per row.

    Raises
    ------
    ValueError
        If iterations is not an integer of at least two or validation_samples is not positive.

    Notes
    -----
    A seed sets the initial state of a random generator, so a run can be repeated exactly.
    The search generator uses seed 7 and validation uses seed 23. Separate generators keep
    validation draws outside the search sequence.
    Finite validation samples estimate acceptable fraction; they do not certify the whole box.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("starting_recipes_run_region", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
            if figure_path is None:
                assert archive.path is not None
                figure_path = archive.path / "figure.png"
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 2:
            raise ValueError("iterations must be an integer of at least two")
        if (
            isinstance(validation_samples, bool)
            or not isinstance(validation_samples, int)
            or validation_samples < 1
        ):
            raise ValueError("validation_samples must be a positive integer")
        domain = Box(np.full(2, -1.25), np.full(2, 1.25))

        def squared_radius(designs: FloatArray) -> FloatArray:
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

        evaluator = MappingEvaluator(squared_radius, performance_upper=1.0)
        result = optimize_box(
            evaluator,
            np.zeros(2),
            domain,
            options=BoxSsoOptions(
                number_samples=100,
                maximum_iterations=iterations,
                maximum_exploration_iterations=iterations // 2,
                maximum_consolidation_iterations=iterations - iterations // 2,
                logging_level="off",
            ),
            rng=np.random.default_rng(7),
        )
        samples = np.random.default_rng(23).uniform(
            result.candidate_box.lower, result.candidate_box.upper, size=(validation_samples, 2)
        )
        acceptable = np.sum(samples**2, axis=1) <= 1.0
        if figure_path is not None:
            # Matplotlib and the plotting views load only when a figure is requested, so a run
            # without figures does not pay their import time.
            from matplotlib.figure import Figure

            figure = Figure()
            try:
                axes = figure.subplots()
                axes.scatter(samples[:, 0], samples[:, 1], c=acceptable, s=10)
                axes.set_aspect("equal")
                figure.savefig(figure_path, dpi=150)
            finally:
                figure.clear()
        return CheckedRegion(result, samples, acceptable, float(np.mean(acceptable)))


if __name__ == "__main__":
    point = run_point()
    region = run_region()
    print(point.status.value, point.point, point.objective_value)
    print("Analytic optimum [0.5, 0.5] with objective 0.5")
    print(region.optimization.candidate_box.as_array())
    print(f"Independent sampled purity {region.purity:.4f}")
