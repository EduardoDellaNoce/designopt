# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Starting recipes: solve a point problem and search a region, with explicit work limits.

The script holds three short workflows to copy into your own work. Each one limits its work
and checks its result with independent evidence:

- :func:`run_point` minimizes the squared distance to ``[1, 1]`` subject to ``x + y <= 1``
  inside ``[0, 2] ** 2`` with sequential least squares programming (SLSQP). The constraint
  moves the optimum to ``[0.5, 0.5]``, with the objective 0.5. The recipe rejects a result
  that did not succeed or that violates the constraint.
- :func:`run_budget_limited_point` gives pattern search a one-row objective budget. The
  search stops at once and returns the feasible initial design. This incumbent is the best
  evaluated design, not an optimum.
- :func:`run_region` searches a box of good designs inside the unit disk
  ``x**2 + y**2 <= 1`` with Solution Space Optimization (SSO). It then estimates the purity of
  the box: the fraction of acceptable designs among new uniform validation designs.

A seed sets the initial state of a random generator, so a run repeats exactly. The region
recipe gives the search and the validation separate seeds. The validation therefore does not
reuse the evidence that shaped the box. Finite validation samples estimate the purity; they
cannot certify every design in the box.

Designs and responses are dimensionless. A physical model must use consistent units.

Run ``uv run python examples/tutorials/starting_recipes.py`` from ``designoptpy``. It calls
:func:`run_point` and then :func:`run_region`. Each recipe records its own timestamped run
folder below ``RESULTS`` in the current folder, so a run creates two folders. The script
then shows the region figure: the validation designs, colored by their acceptable label.
``--no-save`` writes no file, and ``--no-show`` opens no window. Import
:func:`run_budget_limited_point` to call it.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True, eq=False)
class CheckedRegion(ImmutableArrayRecord):
    """Box-search result with independent validation evidence.

    Attributes
    ----------
    optimization : BoxOptimizationResult
        The box search.
    validation_samples : FloatArray, shape (n, 2)
        Uniform validation designs in the returned box, drawn with a seed that the search
        does not use.
    validation_acceptable : ndarray of bool, shape (n,)
        True for a validation design with ``x**2 + y**2 <= 1``.
    purity : float
        Fraction of acceptable validation designs, in ``[0, 1]``.
    """

    optimization: BoxOptimizationResult
    validation_samples: FloatArray
    validation_acceptable: np.ndarray
    purity: float


def _point_problem() -> OptimizationProblem:
    """Return the constrained quadratic problem of the point recipes.

    Returns
    -------
    OptimizationProblem
        The objective (squared distance to ``[1, 1]``), the feasible initial design
        ``[0.25, 0.25]``, the bounds ``[0, 2] ** 2``, the inequality ``x0 + x1 - 1 <= 0``,
        and an evaluation budget of 400 callback rows, objective and constraint rows together.
    """

    def point_objective(designs: FloatArray) -> FloatArray:
        """Return the squared distance of each design row to ``[1, 1]``, shape (n_samples,)."""
        return np.sum((designs - 1.0) ** 2, axis=1)

    def point_inequality(designs: FloatArray) -> FloatArray:
        """Return the residual ``x0 + x1 - 1`` of each design row, shape (n_samples, 1)."""
        return np.sum(designs, axis=1, keepdims=True) - 1.0

    return OptimizationProblem(
        objective=point_objective,
        initial_design=np.array([[0.25, 0.25]]),
        bounds=Bounds(np.zeros(2), np.full(2, 2.0)),
        constraints=NonlinearConstraints(inequality=point_inequality),
        evaluation_budget=EvaluationBudget(total=400),
    )


def run_point(*, results_folder: str | Path | None = "RESULTS") -> OptimizationResult:
    """Solve the constrained quadratic and reject an unsuccessful or infeasible result.

    SLSQP runs at most 40 iterations, and the problem budget allows at most 400 objective and
    constraint rows together. The function prints the status, the point, and the objective beside
    the analytic optimum.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new run folder ``<results_folder>/starting_recipes_run_point/<timestamp>``,
        which holds ``Console Output.txt``. A relative path starts at the current folder. None
        writes no file.

    Returns
    -------
    OptimizationResult
        The successful, feasible result.

    Raises
    ------
    TypeError
        If the solver returns another result type.
    RuntimeError
        If the solver reports no success, or the independent check finds the residual
        ``x0 + x1 - 1`` above ``1e-6``.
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
        print(result.status.value, result.point, result.objective_value)
        print("Analytic optimum [0.5, 0.5] with objective 0.5")
        if not result.success or np.sum(result.point) - 1.0 > 1e-6:
            raise RuntimeError(
                "point outcome did not pass termination and independent feasibility checks"
            )
        return result


def run_budget_limited_point(
    *, results_folder: str | Path | None = "RESULTS"
) -> OptimizationResult:
    """Return the feasible initial design after a one-row objective budget stops pattern search.

    The result holds the point ``[0.25, 0.25]``, the objective 1.125, and the status
    ``max_evaluations``. The function prints them, the budget and convergence flags, and the
    number of objective rows.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new run folder
        ``<results_folder>/starting_recipes_run_budget_limited_point/<timestamp>``, which holds
        ``Console Output.txt``. A relative path starts at the current folder. None writes no
        file.

    Returns
    -------
    OptimizationResult
        The feasible incumbent, its evaluation counts, and the budget-exhausted status.

    Raises
    ------
    TypeError
        If the solver returns another result type.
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
        print(result.status.value, result.point, result.objective_value)
        print(
            f"Budget exhausted {result.budget_exhausted}, converged {result.converged}, "
            f"objective rows {result.counts.objective}"
        )
        return result


def run_region(
    *,
    iterations: int = 6,
    validation_samples: int = 500,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> CheckedRegion:
    """Search a box inside the unit disk and validate it with an independent generator.

    The search starts from the origin in ``[-1.25, 1.25] ** 2`` and samples 100 designs per
    iteration with the seed 7. The validation uses the seed 23 and costs no search work. The
    function prints the returned box and the sampled purity, and draws one figure of the
    validation designs, colored by their acceptable label. A figure that fails to draw or save
    is closed before the error propagates.

    Parameters
    ----------
    iterations : int, default=6
        Total iterations, at least 2. The search gives ``iterations // 2`` to exploration and
        the rest to consolidation.
    validation_samples : int, default=500
        Positive number of uniform validation designs in the returned box.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new run folder ``<results_folder>/starting_recipes_run_region/<timestamp>``,
        which holds ``Console Output.txt`` and ``figure.png``. A relative path starts at the
        current folder. None writes no file.
    show_figures : bool, default=True
        Show the figure in a window after the run folder closes. Without ``keep_figures``, the
        call waits until the window closes, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open after the call returns. With ``show_figures``, the call does not
        wait; without it, call ``matplotlib.pyplot.show()`` to display the figure.

    Returns
    -------
    CheckedRegion
        The box search, the validation designs of shape ``(validation_samples, 2)``, their
        labels, and the purity.

    Raises
    ------
    ValueError
        If ``iterations`` is not an integer of at least 2, or ``validation_samples`` is not a
        positive integer.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 2:
        raise ValueError("iterations must be an integer of at least two")
    if (
        isinstance(validation_samples, bool)
        or not isinstance(validation_samples, int)
        or validation_samples < 1
    ):
        raise ValueError("validation_samples must be a positive integer")
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("starting_recipes_run_region", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        domain = Box(np.full(2, -1.25), np.full(2, 1.25))

        def squared_radius(designs: FloatArray) -> FloatArray:
            """Return the squared radius of each design row, shape (n_samples, 1)."""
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
        region = CheckedRegion(result, samples, acceptable, float(np.mean(acceptable)))
        print("Returned box (lower row, upper row):")
        print(result.candidate_box.as_array())
        print(f"Independent sampled purity {region.purity:.4f}")
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn, so a run without figures does not
            # pay its import time.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_style

            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            # figure_style() gives the figure the font, the golden landscape size, and the
            # layout of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                # pyplot registers the figure, so plt.show() can display it in a window.
                figure = plt.figure()
                try:
                    axes = figure.subplots()
                    axes.scatter(samples[:, 0], samples[:, 1], c=acceptable, s=10)
                    axes.set_aspect("equal")
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "figure.png")
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    plt.close(figure)
                    raise
            figures.append(figure)
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return region


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the point recipe and the region recipe, record each below RESULTS in the "
            "current folder, and show the region figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folders and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    results_folder = None if arguments.no_save else "RESULTS"
    run_point(results_folder=results_folder)
    run_region(results_folder=results_folder, show_figures=not arguments.no_show)
