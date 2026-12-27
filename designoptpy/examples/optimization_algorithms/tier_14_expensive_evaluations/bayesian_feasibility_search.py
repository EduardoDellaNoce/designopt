# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Find a feasible minimum by Bayesian optimization with a modeled probability of feasibility.

Problem: minimize ``f(x) = (x - 0.5)^2`` on ``[0, 1]`` subject to
``c(x) = 0.04 - (x - 0.5)^2 <= 0``. The constraint forbids the open interval ``(0.3, 0.7)``, so
the feasible set is ``[0, 0.3]`` and ``[0.7, 1]``. The exact feasible optima are ``x = 0.3``
and ``x = 0.7`` with the objective ``0.04``. The search starts from the two supplied designs
``0.45`` and ``0.55``; both lie in the forbidden interval (``c = 0.0375``), and
``initial_evaluations=2`` adds no other initial row.

Method: :func:`~designoptpy.point.bayesian_optimization` with ``modeled_feasibility=True``,
``constraint_tolerance=0``, and the seed 41. Each iteration fits one Gaussian process to the
objective and one to the constraint residual. The acquisition search has no constraint and makes
no constraint query. It maximizes a score of the two models:

- Without a feasible observation, the score is the probability of feasibility ``PF(x)``, so the
  first iteration seeks feasibility (``acquisition_kind == "feasibility"``).
- With a feasible observation, the score is the expected improvement over the best feasible
  objective times ``PF(x)`` (``"feasibility_weighted"``), the expected feasible improvement.

Run with --no-show to suppress windows or --no-save to skip recording.
Try --trial-batch-size 10. Fewer starts reduce work and may miss a peak.
In the surrogate view the diamond marks the smallest measured cost, even
if infeasible. Check bayesian_observations.png for feasibility. Acquisition
curves omit the true objective so that drawing them needs no measurement.

Theory: ``PF(x) = Phi((t - mu(x)) / sigma(x))`` for the tolerance ``t``, the latent mean ``mu``
and deviation ``sigma`` of the constraint model, and the standard normal distribution function
``Phi``. The score rewards designs that are likely feasible and likely better, and it needs no
feasible region in the search. The probability guides the search only: an actual evaluation
decides feasibility, so only evaluated feasible rows can become the incumbent. The two models
are assumed independent.

The two initial residuals are equal, so the first constraint model is flat with a tiny latent
deviation: its probability of feasibility underflows to zero on the whole interval, every score
of the first iteration is zero, and the search evaluates its first trial start. The lesson
prints this as ``largest PF 0``. Once the observations hold feasible and infeasible residuals,
the constraint model separates the two regions, and the later iterations weight the expected
improvement by a probability near one outside the forbidden interval.
"""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from scipy.special import ndtr

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.point import (
    BayesianOptimizationResult,
    BayesianOptions,
    NonlinearConstraints,
    OptimizationProblem,
    bayesian_optimization,
)
from designoptpy.point.methods.bayesian_optimization import BayesianIteration

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

INITIAL_DESIGNS: Final[FloatArray] = np.array([[0.45], [0.55]], dtype=np.float64)
"""The two supplied initial designs; both lie in the forbidden interval."""

ANALYTIC_OPTIMA: Final[FloatArray] = np.array([[0.3, 0.04], [0.7, 0.04]], dtype=np.float64)
"""The exact feasible optima as ``(x, objective)`` rows."""

SEED: Final = 41
"""Seed of the random generator of the trial starts."""

MAX_ITERATIONS: Final = 30
"""Acquisition iterations of the lesson (the solver default)."""


def objective(points: FloatArray) -> FloatArray:
    """Return ``(x - 0.5)^2`` for each design row.

    Parameters
    ----------
    points : FloatArray
        Design rows of shape ``(n, 1)`` in ``[0, 1]``.

    Returns
    -------
    FloatArray
        One objective value per row, shape ``(n,)``.
    """
    return np.asarray((points[:, 0] - 0.5) ** 2, dtype=np.float64)


def constraint(points: FloatArray) -> FloatArray:
    """Return the inequality residual ``0.04 - (x - 0.5)^2`` for each design row.

    Parameters
    ----------
    points : FloatArray
        Design rows of shape ``(n, 1)``.

    Returns
    -------
    FloatArray
        Residuals of shape ``(n, 1)``; a residual at or below zero is feasible.
    """
    return np.asarray(0.04 - (points[:, :1] - 0.5) ** 2, dtype=np.float64)


def solve(*, trial_batch_size: int = 100) -> BayesianOptimizationResult:
    """Check the first feasibility scores and return the modeled search.

    Parameters
    ----------
    trial_batch_size : int
        Positive number of acquisition starts at each iteration.

    Returns
    -------
    BayesianOptimizationResult
        All measured costs, residuals and acquisition records.

    Raises
    ------
    ValueError
        The number of starts is below one.
    ArithmeticError
        The first acquisition disagrees with the normal feasibility probabilities.
    """
    options = BayesianOptions(
        modeled_feasibility=True,
        constraint_tolerance=0.0,
        initial_evaluations=INITIAL_DESIGNS.shape[0],
        trial_batch_size=trial_batch_size,
        max_iterations=MAX_ITERATIONS,
        rng=SEED,
    )
    problem = OptimizationProblem.from_bounds(
        objective,
        INITIAL_DESIGNS,
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=constraint),
    )
    result = bayesian_optimization(problem, options=options)
    first = result.history[0]
    assert isinstance(first, BayesianIteration) and first.previous_feasibility_model is not None
    model = first.previous_feasibility_model.inequality_models[0]
    prediction = model.predict(first.candidate_points, uncertainty_kind="latent")
    sigma = prediction.standard_deviation
    chance = (prediction.mean <= 0).astype(float)
    positive = sigma > 0
    chance[positive] = ndtr(-prediction.mean[positive] / sigma[positive])
    print("Largest predicted probability of feasibility", chance.max())
    print("First measured trial", first.evaluated_points[0], "cost", first.evaluated_objectives[0])
    if not np.allclose(chance, first.predicted_improvement) or not np.allclose(
        first.candidate_points[np.argmax(chance)], first.evaluated_points[0]
    ):
        raise ArithmeticError("The first trial must maximize predicted feasibility.")
    return result


def run(
    *,
    trial_batch_size: int = 100,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> BayesianOptimizationResult:
    """Run the modeled-feasibility search, print its evidence, and save, show, or keep the figure.

    Parameters
    ----------
    trial_batch_size : int, default=100
        Positive number of acquisition starts per iteration. Fewer starts run faster and search
        the score less thoroughly.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/bayesian_feasibility_search/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        the console output, plots and ``Results.json``. None writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then it closes the figure.
    keep_figures : bool, default=False
        Keep the figure open as a pyplot figure after the call. With ``show_figures``, the
        window opens without waiting. With ``results_folder=None`` and both options false, the
        call draws no figure.

    Returns
    -------
    BayesianOptimizationResult
        Result of the search with its retained iteration records.

    Raises
    ------
    TypeError
        If ``trial_batch_size`` is not an integer, or ``show_figures`` or ``keep_figures`` is not
        a Boolean.
    ValueError
        If ``trial_batch_size`` is below one. Every check runs before the run folder is created.
    """
    trial_batch_size = validate_integer(trial_batch_size, "trial_batch_size", minimum=1)
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    started = time.perf_counter()
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("bayesian_feasibility_search", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(
            f"Bayesian search with modeled feasibility, {trial_batch_size} acquisition starts "
            f"per iteration, up to {MAX_ITERATIONS} iterations...",
            flush=True,
        )
        result = solve(trial_batch_size=trial_batch_size)
        residuals = result.evaluated_constraints.inequality[:, 0]
        feasible = result.evaluated_constraints.feasible(0.0)
        print(f"Status: {result.status.value}", flush=True)
        print(
            f"Evaluations: {result.counts.objective} objective rows, "
            f"{result.counts.constraints} constraint rows",
            flush=True,
        )
        print(
            f"Model fits {result.model_fits}. Acquisition rows {result.acquisition_rows}. "
            f"iterations: {result.n_iterations}",
            flush=True,
        )
        print("Analytic feasible optimum: objective 0.04 at x=0.3 or x=0.7", flush=True)
        best_feasible: dict[str, RunResultsValue] | None = None
        if np.any(feasible):
            rows = np.flatnonzero(feasible)
            best = int(rows[np.argmin(result.evaluated_objectives[rows])])
            best_feasible = {
                "x": float(result.evaluated_points[best, 0]),
                "objective": float(result.evaluated_objectives[best]),
                "residual": float(residuals[best]),
            }
            print(
                f"Best feasible observation: x={best_feasible['x']:.6g}, "
                f"objective {best_feasible['objective']:.6g}, "
                f"residual {best_feasible['residual']:.3g}",
                flush=True,
            )
        else:
            print("No feasible observation was obtained", flush=True)
        records = [item for item in result.history if isinstance(item, BayesianIteration)]
        for record in records:
            largest = (
                ""
                if record.predicted_feasibility is None
                else f", largest PF {float(np.max(record.predicted_feasibility)):.3g}"
            )
            outputs = record.acquisition_optimizer_outputs
            converged = sum(output.converged is True for output in outputs)
            print(
                f"  Iteration {record.iteration}: {record.acquisition_kind}{largest}, "
                f"{converged} of {len(outputs)} acquisition searches converged",
                flush=True,
            )
        print(
            "Acquisition maxima are proposals. Only evaluated feasible rows can become the "
            "incumbent.",
            flush=True,
        )
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style
            from designoptpy.point import plotting as plots

            with plt.ioff(), plt.rc_context(figure_style()):
                existing = set(plt.get_fignums())
                try:
                    figure = plt.figure(figsize=figure_size("golden_landscape"))
                    _draw_observations(figure.subplots(), result, feasible)
                    views = {
                        "bayesian_observations": figure,
                        "summary": plots.plot_results(result).figure,
                        "dashboard": plots.plot_point_optimization_results(result).figure,
                        "progress": plots.plot_objective_value_progress_nd(result).figure,
                        "surrogate": plots.plot_bayesian(result).figure,
                        "history": plots.plot_bayesian_history(result).figure,
                    }
                    for i, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
                        views[f"variable_{i}"] = view.figure
                    frames = plots.plot_bayesian_progress_1d(
                        result, objective_curve="omit", frame_stride=10
                    )
                    for i, frame in enumerate(frames):
                        views[f"acquisition_{i}"] = frame.figure
                    figures.extend(views.values())
                    if archive is not None:
                        assert archive.path is not None
                        for name, view_figure in views.items():
                            save_figure(view_figure, archive.path / f"{name}.png")
                except BaseException:
                    for number in set(plt.get_fignums()) - existing:
                        plt.close(number)
                    raise
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="bayesian_feasibility_search",
                elapsed_seconds=time.perf_counter() - started,
                settings={
                    "trial_batch_size": trial_batch_size,
                    "initial_evaluations": INITIAL_DESIGNS.shape[0],
                    "max_iterations": MAX_ITERATIONS,
                    "constraint_tolerance": 0.0,
                    "seed": SEED,
                },
                results={
                    "status": result.status.value,
                    "n_iterations": result.n_iterations,
                    "model_fits": result.model_fits,
                    "acquisition_rows": result.acquisition_rows,
                    "best_feasible": best_feasible,
                    "observations": {
                        "x": result.evaluated_points[:, 0],
                        "objective": result.evaluated_objectives,
                        "residual": residuals,
                        "feasible": feasible,
                    },
                    "acquisition_kinds": [record.acquisition_kind for record in records],
                },
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for created in figures:
                plt.close(created)
    return result


def _draw_observations(axes: Axes, result: BayesianOptimizationResult, feasible: BoolArray) -> None:
    """Draw the observations against their objective, colored by feasibility, and the optima.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style. The function adds the
        artists, labels, and title to ``axes`` and the legend to its figure.
    result : BayesianOptimizationResult
        Result whose evaluated designs and objectives are drawn.
    feasible : BoolArray
        Feasibility flag of each observation.

    Notes
    -----
    Feasible observations are green circles and infeasible ones red diagonal crosses, so the
    two classes stay apart also without color. The analytic optima are larger dark-grey plus
    signs.
    """
    from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, NEUTRAL_COLOR

    mask = feasible
    x = result.evaluated_points[:, 0]
    values = result.evaluated_objectives
    axes.plot(
        x[mask],
        values[mask],
        linestyle="none",
        marker="o",
        color=GOOD_COLOR,
        label="Feasible observations",
    )
    axes.plot(
        x[~mask],
        values[~mask],
        linestyle="none",
        marker="x",
        markersize=7,
        markeredgewidth=1.5,
        color=BAD_COLOR,
        label="Infeasible observations",
    )
    axes.plot(
        ANALYTIC_OPTIMA[:, 0],
        ANALYTIC_OPTIMA[:, 1],
        linestyle="none",
        marker="+",
        markersize=14,
        markeredgewidth=2.0,
        color=NEUTRAL_COLOR,
        label="Analytic feasible optima",
    )
    axes.grid(True)
    axes.set_xlabel("x")
    axes.set_ylabel("Objective")
    # The legend sits below the axes, so it covers no observation.
    axes.figure.legend(loc="outside lower center", ncols=2)
    axes.set_title("Bayesian search observations by feasibility")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run a Bayesian search with modeled feasibility, record it below RESULTS in the "
            "current folder, and show the figure."
        )
    )
    parser.add_argument(
        "--trial-batch-size",
        type=int,
        default=100,
        metavar="N",
        help="positive number of acquisition starts per iteration (default 100)",
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    if arguments.trial_batch_size < 1:
        parser.error("--trial-batch-size must be a positive integer")
    run(
        trial_batch_size=arguments.trial_batch_size,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
