"""Solve known point-optimization problems and print selected decisions from seven methods.

Run from PythonPort with ``python examples/simple_examples/inspect_optimization_decisions.py``.
The bounded quadratic has minimum [0.25, -0.5]. An equality fixes the constrained design
at one.
The residual problem fits a line with slope two and intercept one.
These formula-based results let the histories illustrate each method's decisions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import cast

import numpy as np

from designopt.point.least_squares import LeastSquaresProblem
from designopt.point.methods.augmented_lagrangian import (
    AugmentedLagrangianIteration,
    augmented_lagrangian,
)
from designopt.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationIteration,
    CovarianceMatrixAdaptationOptions,
    covariance_matrix_adaptation,
)
from designopt.point.methods.gauss_newton import GaussNewtonIteration, gauss_newton
from designopt.point.methods.levenberg_marquardt import (
    LevenbergMarquardtIteration,
    levenberg_marquardt,
)
from designopt.point.methods.limited_memory_bfgs import (
    LimitedMemoryBFGSIteration,
    limited_memory_bfgs,
)
from designopt.point.methods.nelder_mead import NelderMeadIteration, nelder_mead
from designopt.point.methods.trust_region import TrustRegionIteration, trust_region
from designopt.point.problem import NonlinearConstraints, OptimizationProblem
from designopt.point.results import OptimizationResult


def run() -> dict[str, OptimizationResult]:
    """Return seven optimizer results and print selected retained decisions.

    Use known bounded, constrained, and least-squares problems to explain the histories.
    Covariance matrix adaptation evolution strategy (CMA-ES) uses a local seeded (using
    a specified random-generator initial value) generator.
    Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) retains curvature
    information through vector pairs: design steps and their gradient changes.
    Curvature describes how the gradient changes as the design moves.
    A residual is the predicted line value minus its observed value.
    The Jacobian stores each residual's first derivative with respect to each parameter.
    NumPy pairs every parameter row with every observation through broadcasting,
    which expands compatible length-one array axes. This vectorized residual callback
    computes a complete batch through array arithmetic.

    Returns
    -------
    dict[str, OptimizationResult]
        Results by method name, with immutable (cannot be changed) histories for further
        exploration.
        CMA-ES uses a local seeded generator so the example is repeatable.

    Notes
    -----
    Trust-region predicted reduction is the local quadratic model's expected objective decrease.
    Actual reduction is the observed decrease. Their ratio measures model agreement and guides
    acceptance and the next region radius when the prediction is positive.
    L-BFGS stores a step and its gradient change when they provide usable positive curvature.
    Nelder-Mead moves a simplex, a set of dimension-plus-one vertices, through reflection,
    expansion, contraction, or shrinkage to replace poor vertices without derivatives.
    CMA-ES covariance eigenvalues describe relative squared spread along principal sampling axes.
    The global step size also scales that spread; eigenvalues alone are not physical variances.
    The equality multiplier balances the objective gradient against the constraint gradient.
    Here it enforces the design value one even though the unconstrained minimum is two.
    Gauss-Newton solves the linearized residual problem. Jacobian rank two means both line
    parameters can be determined from these observations.
    Levenberg-Marquardt adds damping to this solve. More damping gives a more cautious step;
    the before/after values show the response to the trial's agreement with the residual model.
    """
    box_problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - [0.25, -0.5]) ** 2, axis=1),
        initial_design=[1.5, 1.5],
        lower=[-2.0, -2.0],
        upper=[2.0, 2.0],
    )
    trust = trust_region(box_problem)
    limited_memory = limited_memory_bfgs(box_problem)
    simplex = nelder_mead(box_problem)
    evolution = covariance_matrix_adaptation(
        box_problem,
        options=CovarianceMatrixAdaptationOptions(generator=np.random.default_rng(8)),
    )
    # The original objective is retained separately from each augmented objective.
    constrained_problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-3.0],
        upper=[3.0],
        constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 1.0),
    )
    constrained = augmented_lagrangian(constrained_problem)

    # Each row is a parameter set; each residual column corresponds to a datum.
    observations = np.array([1.0, 3.0, 5.0])
    observation_times = np.array([0.0, 1.0, 2.0])
    residual_problem = LeastSquaresProblem(
        residual=lambda parameters: (
            parameters[:, :1] * observation_times + parameters[:, 1:] - observations
        ),
        initial_design=np.array([0.0, 0.0]),
        jacobian=lambda point: np.column_stack((observation_times, np.ones(3))),
    )
    gauss = gauss_newton(residual_problem)
    damped = levenberg_marquardt(residual_problem)
    results: dict[str, OptimizationResult] = {
        "trust-region": trust,
        "limited-memory-bfgs": limited_memory,
        "nelder-mead": simplex,
        "cma-es": evolution,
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
    print("Nelder-Mead: the operation moves or shrinks simplex vertices to improve the objective.")
    simplex_step = cast(NelderMeadIteration, simplex.history[0])
    print("Nelder-Mead: first simplex operation", simplex_step.operation)
    print("CMA-ES: covariance eigenvalues show relative squared spread along sampling axes.")
    evolution_step = cast(CovarianceMatrixAdaptationIteration, evolution.history[-1])
    print(
        "CMA-ES: normalized covariance eigenvalues", np.linalg.eigvalsh(evolution_step.covariance)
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
    return results


if __name__ == "__main__":
    run()
