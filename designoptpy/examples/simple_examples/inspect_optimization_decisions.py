# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve known point-optimization problems and print selected decisions from nine methods.

Run from designoptpy with ``python examples/simple_examples/inspect_optimization_decisions.py``.
Read tutorial 06 and ``optimization_algorithms/tier_01_first_steps/steepest_descent.py`` first.

Problems. Each has a known answer, so the histories can illustrate the decisions of each method:

- The bounded quadratic ``|x - [0.25, -0.5]|^2`` has its minimum at ``[0.25, -0.5]``.
- The constrained problem minimizes ``(x - 2)**2`` subject to the equality ``x = 1``.
- The one-variable Forrester function ``(6x - 2)**2 * sin(12x - 4)`` on ``[0, 1]`` has its
  global minimum near x = 0.7572 with value -6.0207. Its second, local minimum near x = 0.14
  can attract a purely local search.
- The residual problem fits a line with slope two and intercept one to three observations.

Decisions. Each printed line shows one decision of one method:

- Trust region: the predicted reduction is the decrease that the local quadratic model expects;
  the actual reduction is the observed decrease. Their ratio measures model agreement. When the
  prediction is positive, it decides acceptance and the next region radius.
- Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS): curvature describes how the
  gradient changes as the design moves. L-BFGS stores curvature as vector pairs (a design step
  and its gradient change), and it keeps a pair only when it gives usable positive curvature.
- Nelder-Mead moves a simplex, a set of dimension-plus-one vertices, through reflection,
  expansion, contraction, or shrinkage to replace poor vertices without derivatives.
- Covariance matrix adaptation evolution strategy (CMA-ES) adapts the sampling distribution of
  its population. The covariance eigenvalues give the relative squared spread along the
  principal sampling axes. The global step size also scales that spread, so the eigenvalues
  alone are not physical variances.
- Differential evolution builds each trial from a donor: one population member plus the scaled
  difference of two others. A trial replaces its target only when it is strictly better; the
  accepted count shows how many trials survived selection.
- Bayesian optimization fits a Gaussian-process surrogate to the observed objective values. It
  evaluates next where the expected improvement over the best value is largest. The expected
  improvement averages the possible improvements under the surrogate prediction. It is large
  where the prediction is low or uncertain, so the search balances the use of the current model
  against the exploration of unknown regions.
- Augmented Lagrangian: the equality multiplier balances the objective gradient against the
  constraint gradient. Here it holds the design at one, although the unconstrained minimum is
  two.
- Gauss-Newton: a residual is the predicted line value minus its observed value. The Jacobian
  holds the first derivative of each residual with respect to each parameter. Gauss-Newton
  solves the linearized residual problem; Jacobian rank two means that the observations
  determine both line parameters.
- Levenberg-Marquardt adds damping to this solve. More damping gives a more cautious step. The
  values before and after a trial show how the damping responds to the agreement of the trial
  with the residual model.

A call of :func:`run`, and also direct execution, prints the decisions and draws two library
views: the population stages of differential evolution and the Bayesian frames. It records the
console output and saves the views as Portable Network Graphics (PNG) files in a new
``RESULTS/inspect_optimization_decisions/<timestamp>`` folder below the current folder. Then it
shows the views and waits until their windows close. ``results_folder=None``, or the script
option ``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, shows no window.
``keep_figures=True`` keeps the figures open after the call for interactive inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point.least_squares import LeastSquaresProblem
from designoptpy.point.methods.augmented_lagrangian import (
    AugmentedLagrangianIteration,
    augmented_lagrangian,
)
from designoptpy.point.methods.bayesian_optimization import (
    BayesianIteration,
    BayesianOptions,
    bayesian_optimization,
)
from designoptpy.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationIteration,
    CovarianceMatrixAdaptationOptions,
    covariance_matrix_adaptation,
)
from designoptpy.point.methods.differential_evolution import (
    DifferentialEvolutionIteration,
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designoptpy.point.methods.gauss_newton import GaussNewtonIteration, gauss_newton
from designoptpy.point.methods.levenberg_marquardt import (
    LevenbergMarquardtIteration,
    levenberg_marquardt,
)
from designoptpy.point.methods.limited_memory_bfgs import (
    LimitedMemoryBFGSIteration,
    limited_memory_bfgs,
)
from designoptpy.point.methods.nelder_mead import NelderMeadIteration, nelder_mead
from designoptpy.point.methods.trust_region import TrustRegionIteration, trust_region
from designoptpy.point.plotting import (
    PlotResult,
    plot_bayesian_progress_1d,
    plot_population_progress,
)
from designoptpy.point.problem import NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationResult


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[str, OptimizationResult]:
    """Return nine optimizer results, print selected retained decisions, and draw two views.

    The problems and decisions are described in the module docstring. CMA-ES, differential
    evolution, and Bayesian optimization each start their own generator from a fixed seed, so
    every run prints the same decisions. The population-stage view shows the mutation, donor,
    recombination, and selection stages of the last differential-evolution generation. The
    Bayesian frames show the surrogate, its uncertainty, and the expected improvement before
    and after each Bayesian iteration; frame 0 shows the initial data.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/inspect_optimization_decisions/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the Portable
        Network Graphics (PNG) files ``differential_evolution_stages.png`` and
        ``bayesian_frame_<n>.png``. None writes no file.
    show_figures : bool, default=True
        Show the views after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the views open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting, so the caller can interact with them. Without
        ``show_figures``, nothing is displayed until the caller calls ``pyplot.show()``.
        With ``results_folder=None`` and both options False, the call draws no figure.

    Returns
    -------
    dict[str, OptimizationResult]
        Results by method name, with read-only histories for further exploration.

    Notes
    -----
    The surrogate views need ``retain_surrogates=True``, the default of ``BayesianOptions``.
    The views are shown only after the run folder closes. While the run folder is open, it
    copies the console output of the whole process, so a waiting window must not hold it open.
    An error while the views are drawn or saved closes them.
    """
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("inspect_optimization_decisions", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        def bounded_objective(points: FloatArray) -> FloatArray:
            """Return the squared distance of each design row to [0.25, -0.5]."""
            return np.sum((points - [0.25, -0.5]) ** 2, axis=1)

        box_problem = OptimizationProblem.from_bounds(
            objective=bounded_objective,
            initial_design=[1.5, 1.5],
            lower=[-2.0, -2.0],
            upper=[2.0, 2.0],
        )
        trust = trust_region(box_problem)
        limited_memory = limited_memory_bfgs(box_problem)
        simplex = nelder_mead(box_problem)
        evolution = covariance_matrix_adaptation(
            box_problem,
            options=CovarianceMatrixAdaptationOptions(rng=8),
        )

        # The original objective is retained separately from each augmented objective.
        def equality_objective(points: FloatArray) -> FloatArray:
            """Return ``(x - 2)**2`` for each design row."""
            return (points[:, 0] - 2.0) ** 2

        def unit_equality(points: FloatArray) -> FloatArray:
            """Return ``x - 1`` as an equality-residual matrix of shape (n_samples, 1)."""
            return points[:, :1] - 1.0

        constrained_problem = OptimizationProblem.from_bounds(
            objective=equality_objective,
            initial_design=[0.0],
            lower=[-3.0],
            upper=[3.0],
            constraints=NonlinearConstraints(equality=unit_equality),
        )
        constrained = augmented_lagrangian(constrained_problem)
        evolution_stages = differential_evolution(
            box_problem,
            options=DifferentialEvolutionOptions(population_size=12, max_iterations=30, rng=5),
        )

        # The Forrester et al. (2008) function; a fine grid locates its minimum at 0.7572.
        def forrester_objective(points: FloatArray) -> FloatArray:
            """Return the Forrester function of each design row."""
            return (6.0 * points[:, 0] - 2.0) ** 2 * np.sin(12.0 * points[:, 0] - 4.0)

        line_problem = OptimizationProblem.from_bounds(
            objective=forrester_objective,
            initial_design=[0.5],
            lower=[0.0],
            upper=[1.0],
        )
        # Each iteration maximizes the expected improvement from trial_batch_size random starts,
        # with one SLSQP run per start: 6 * 100 = 600 local acquisition searches here. The
        # count trades search cost against the chance to miss the best peak of the expected
        # improvement. 100 is the library default; a smaller count is faster, but it draws
        # other random starts and can select other designs.
        bayesian = bayesian_optimization(
            line_problem,
            options=BayesianOptions(
                max_iterations=6, initial_evaluations=4, trial_batch_size=100, rng=3
            ),
        )

        # Each row is a parameter set; each residual column corresponds to a datum.
        observations: FloatArray = np.array([1.0, 3.0, 5.0])
        observation_times: FloatArray = np.array([0.0, 1.0, 2.0])

        def line_residuals(parameters: FloatArray) -> FloatArray:
            """Return predicted-minus-observed line residuals of shape (n_samples, 3).

            Each parameter row holds the slope, then the intercept. Broadcasting (expansion of
            length-one array axes) pairs every parameter row with every observation, so one
            array expression computes the complete batch.
            """
            return parameters[:, :1] * observation_times + parameters[:, 1:] - observations

        def line_jacobian(point: FloatArray) -> FloatArray:
            """Return the line-residual Jacobian of shape (3, 2): columns time and one.

            The residuals are linear, so the Jacobian does not depend on ``point``.
            """
            return np.column_stack((observation_times, np.ones(3)))

        residual_problem = LeastSquaresProblem(
            residual=line_residuals,
            initial_design=np.array([0.0, 0.0]),
            jacobian=line_jacobian,
        )
        gauss = gauss_newton(residual_problem)
        damped = levenberg_marquardt(residual_problem)
        results: dict[str, OptimizationResult] = {
            "trust-region": trust,
            "limited-memory-bfgs": limited_memory,
            "nelder-mead": simplex,
            "cma-es": evolution,
            "differential-evolution": evolution_stages,
            "bayesian-optimization": bayesian,
            "augmented-lagrangian": constrained,
            "gauss-newton": gauss,
            "levenberg-marquardt": damped,
        }
        for name, result in results.items():
            print(name, result.status.value, result.point, "objective", result.objective_value)

        print("Trust-region: model agreement guides trial acceptance and the next region radius.")
        trust_step = cast(TrustRegionIteration, trust.history[0])
        print(
            "Trust model: predicted/actual reduction",
            trust_step.predicted_reduction,
            trust_step.actual_reduction,
        )
        print("L-BFGS: a usable positive-curvature pair updates the approximate inverse Hessian.")
        memory_step = cast(LimitedMemoryBFGSIteration, limited_memory.history[0])
        print("L-BFGS: curvature pair retained", memory_step.update_applied)
        print(
            "Nelder-Mead: the operation moves or shrinks simplex vertices to improve the objective."
        )
        simplex_step = cast(NelderMeadIteration, simplex.history[0])
        print("Nelder-Mead: first simplex operation", simplex_step.operation)
        print("CMA-ES: covariance eigenvalues show relative squared spread along sampling axes.")
        evolution_step = cast(CovarianceMatrixAdaptationIteration, evolution.history[-1])
        print(
            "CMA-ES: normalized covariance eigenvalues",
            np.linalg.eigvalsh(evolution_step.covariance),
        )
        print("Differential evolution: a trial replaces its target only when it is better.")
        generation = cast(DifferentialEvolutionIteration, evolution_stages.history[-1])
        print(
            "Differential evolution: trials accepted in the last generation",
            int(np.count_nonzero(generation.accepted)),
            "of",
            generation.accepted.size,
        )
        print("Bayesian optimization: the next design maximizes the expected improvement.")
        acquisition = cast(BayesianIteration, bayesian.history[0])
        print(
            "Bayesian optimization: first evaluated design and the largest expected improvement",
            acquisition.evaluated_points[0],
            float(np.max(acquisition.predicted_improvement)),
        )
        print("Augmented Lagrangian: the multiplier keeps x=1 while the objective favors x=2.")
        multiplier_step = cast(AugmentedLagrangianIteration, constrained.history[-1])
        print("Augmented Lagrangian: equality multiplier", multiplier_step.equality_multipliers)
        print("Gauss-Newton: rank two identifies both slope and intercept of the observed line.")
        gauss_step = cast(GaussNewtonIteration, gauss.history[0])
        print(
            "Gauss-Newton: Jacobian rank and accepted parameters",
            gauss_step.jacobian_rank,
            gauss_step.point,
        )
        print("Levenberg-Marquardt: larger damping makes the residual-model step more cautious.")
        damped_step = cast(LevenbergMarquardtIteration, damped.history[0])
        print(
            "Levenberg-Marquardt: damping before/after trial",
            damped_step.damping,
            damped_step.next_damping,
        )
        # Without a run folder and without a request to show or keep them, the views are
        # not drawn.
        if archive is not None or show_figures or keep_figures:
            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff():
                try:
                    stages = plot_population_progress(
                        evolution_stages, stage="differential_evolution"
                    )
                    if not isinstance(stages, PlotResult):
                        raise TypeError("a static population view must return a PlotResult")
                    figures.append(stages.figure)
                    frames = plot_bayesian_progress_1d(bayesian)
                    figures.extend(frame.figure for frame in frames)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(
                            stages.figure, archive.path / "differential_evolution_stages.png"
                        )
                        for index, frame in enumerate(frames):
                            save_figure(frame.figure, archive.path / f"bayesian_frame_{index}.png")
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
    if show_figures:
        # A blocking show returns when the user closes the windows.
        plt.show(block=not keep_figures)
    if not keep_figures:
        for figure in figures:
            plt.close(figure)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Print the decisions of nine optimization methods, record the run below RESULTS "
            "in the current folder, and show the population and Bayesian views."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
