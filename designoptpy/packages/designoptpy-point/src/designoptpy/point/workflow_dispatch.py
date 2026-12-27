# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select a solver by name, specification, or callable, and run workflow policies around it.

Dispatch is the selection of a solver implementation for one call of :func:`solve`. A bundled
solver has a name and a :class:`SolverSpec`. The spec holds import paths, so dispatch imports the
implementation only when a call selects it (lazy loading). A custom spec can therefore name a
module that nothing has imported yet, and no shared solver registry changes. Each spec declares a
problem family. Scalar and Pareto solvers use an ``OptimizationProblem``. Other families
need their own callbacks and account for their own work. A scalar objective, for example,
cannot identify the residuals of a least-squares model.

The module docstring of :mod:`designoptpy.point.problem` defines feasible.

Each solver call runs inside the accounting boundary, which :mod:`designoptpy.point.results`
defines. A custom solver callable also runs inside this boundary, so its result reports the rows
that it caused.

Workflow policies
-----------------
A workflow policy runs around a named scalar or Pareto solver and leaves the solver unchanged.
One accounting boundary covers the whole workflow. Its counts therefore include recovery,
selection, and final checks.

Evaluation logging records each objective and nonlinear constraint callback call. The loggers
keep the callback layout (:class:`~designoptpy.point.ConstraintLogger`), so each user callback runs
as often as without logging. A log is an observation: it changes no design and no count.

Feasible-start recovery is a phase-one search. It minimizes the nonlinear constraint violation
(:func:`~designoptpy.point.nonlinear_constraint_violation`) and keeps the bounds, the linear
constraints, and the integer variables as hard constraints of that search. The solver then starts
from the recovered design. Recovery is an attempt, not a feasibility certificate: the solver
starts there also when recovery stops at an infeasible design.

Best-feasible selection compares the start, the retained history, and the final design, and
returns the best feasible one with a finite merit. A stopping test certifies only the final
design. A replacement design therefore never reports convergence
(:class:`~designoptpy.point.OptimizationStatus`, BEST_FEASIBLE_SELECTED). The selection can reuse
the constraint residuals that a history record holds for the same design. This reuse assumes a
deterministic constraint model.

Refinement starts a second scalar solver from the design that the first solver returns. A local
refinement usually ends at no higher cost, but it can stop at a worse iterate or end slightly
outside a constraint. The workflow therefore returns the refinement design only when it passes its
final check and costs no more than a qualified search design.

A returned-design tolerance ``t`` judges every returned design of the workflow with one rule:
``c <= t`` and ``|h| <= t`` for each linear and nonlinear residual column. Bounds and integer
coordinates stay exact, and the solvers keep searching with the tolerances of the constraint
sources. One rule for every returned design makes the phase comparison and the final verdict
agree. Example: minimize ``x`` subject to ``0.5 - x <= 0`` with the source tolerance ``1e-6``. A
search returns ``0.5`` and a refinement ``0.4999995``. With the source tolerance, both pass, and
the cheaper refinement is returned, although an exact check rejects it. With ``t = 0``, the search
design is returned. ``t`` must not exceed the smallest source tolerance. The final check can then
only be stricter than the search, so a converged status can only change to INFEASIBLE, and the
status and ``feasible`` stay consistent.

A constraint back-off ``d`` solves a tightened problem: each inequality becomes
``c(x) + d <= 0``, and each finite bound moves inward by its back-off ``s``
(:func:`~designoptpy.point.backed_off_bounds`). The tightened problem accepts residuals within its
own tolerance. A design that meets the tightened problem within the tolerance ``t`` meets each
original requirement with a margin of at least ``s - t``, where ``s = d`` for an inequality. A
small model error or rounding then cannot make it infeasible. The workflow judges the returned
design once against the original constraints, so ``feasible`` keeps its meaning. Tradeoff: the
design can cost more than a design on the original boundary.
To first order, the extra cost is the sum of each active back-off times its Lagrange multiplier.

A workflow converts the ``rng`` field of the solver options into one NumPy ``Generator`` before
the run. Integer recovery and the solver then advance that one generator in sequence. One integer
seed thus reproduces both phases, and the phases do not draw equal random numbers.

When a workflow returns, its retained phase results and recovery results get the callbacks of the
caller's problem in place of the counted callbacks. This also holds for the phases of a nested
workflow result that a custom solver returns. A later ``merit_function`` call, for example for a
plot, then charges nothing to the finished run and cannot raise ``EvaluationBudgetExceededError``.
With module-level callbacks, the result can be saved with ``pickle``. The ``inner_result`` records
of the augmented Lagrangian and penalty methods are an exception. They keep the counted callbacks,
so their merit can raise ``EvaluationBudgetExceededError`` after the run used its whole budget, and
a result that retains them cannot be saved with ``pickle``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, is_dataclass, replace
from functools import partial
from importlib import import_module
from typing import Literal, cast

import numpy as np

from designoptpy.core.choices import check_choice_names, choice_key, parse_choice
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.composite import CompositeProblem
from designoptpy.point.equations import EquationProblem
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.least_squares import LeastSquaresProblem
from designoptpy.point.multi_fidelity import MultiFidelityProblem
from designoptpy.point.options import FeasibleStartOptions
from designoptpy.point.problem import OptimizationProblem, _as_real_scalar
from designoptpy.point.program_models import LinearProgram
from designoptpy.point.results import MultiobjectiveOptimizationResult, OptimizationResult
from designoptpy.point.stochastic import StochasticProblem

# Each bundled solver validates its own options class. A custom solver can accept a
# caller-defined options value, so this alias does not list the solver option types.
type SolverOptions = object
type SolverResult = OptimizationResult | MultiobjectiveOptimizationResult
# Every solver is called as solver(problem) or solver(problem, options=options).
type SolverFunction = Callable[..., SolverResult]
type _ProblemFamily = Literal[
    "scalar",
    "multiobjective",
    "residual",
    "equation",
    "composite",
    "stochastic",
    "multi-fidelity",
    "linear-program",
]
_PROBLEM_FAMILIES: tuple[_ProblemFamily, ...] = (
    "scalar",
    "multiobjective",
    "residual",
    "equation",
    "composite",
    "stochastic",
    "multi-fidelity",
    "linear-program",
)
_SPECIALIZED_PROBLEMS: dict[
    _ProblemFamily,
    type[
        LeastSquaresProblem
        | EquationProblem
        | CompositeProblem
        | StochasticProblem
        | MultiFidelityProblem
        | LinearProgram
    ],
] = {
    "residual": LeastSquaresProblem,
    "equation": EquationProblem,
    "composite": CompositeProblem,
    "stochastic": StochasticProblem,
    "multi-fidelity": MultiFidelityProblem,
    "linear-program": LinearProgram,
}


@dataclass(frozen=True, slots=True)
class SolverSpec:
    """Describe one solver by import paths, so that dispatch imports it only when selected.

    Pass a spec to :func:`solve` to add a solver without a change to a shared registry. The record
    is frozen: its fields cannot change after construction.

    Parameters
    ----------
    name : str
        Readable solver name.
    function : str
        Dotted import path ``"module.attribute"`` of the solver callable.
    options_type : str | None
        Dotted import path of the options class. :func:`solve` rejects options of another type.
        None declares no options type. :func:`solve` then calls ``function(problem)`` without
        an ``options`` keyword, or passes a supplied options value unchanged.
    integers : bool, default=False
        Whether the solver accepts declared integer variables.
    problem_family : str, default="scalar"
        Input and result family. Use "scalar" or "multiobjective" for an optimization problem.
        The "residual", "equation", "composite", "stochastic", "multi-fidelity" and
        "linear-program" families each require a matching problem type.
        The spec stores the canonical spelling.
    local : bool, default=False
        A bundled scalar solver with this flag can run a local search from one supplied design.
        Its own bounds and constraint requirements still apply.

    Raises
    ------
    ValueError
        ``function`` or ``options_type`` is not a dotted path, or ``problem_family`` is unknown.
        A local solver must use the scalar family.
    TypeError
        ``problem_family`` is not text, or ``integers`` or ``local`` is not a boolean.
    """

    name: str
    function: str
    options_type: str | None
    integers: bool = False
    problem_family: _ProblemFamily = "scalar"
    local: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        for name in ("function", "options_type"):
            path = getattr(self, name)
            if path is not None and (not isinstance(path, str) or "." not in path):
                raise ValueError(f"{name} must be a dotted import path.")
        object.__setattr__(
            self,
            "problem_family",
            parse_choice(self.problem_family, _PROBLEM_FAMILIES, name="problem_family"),
        )
        if not isinstance(self.integers, bool):
            raise TypeError("integers must be a boolean.")
        if not isinstance(self.local, bool):
            raise TypeError("local must be a boolean.")
        if self.local and self.problem_family != "scalar":
            raise ValueError("A local solver must use the scalar problem family.")

    def load(self) -> tuple[Callable[..., SolverResult], type[object] | None]:
        """Import and return the solver callable and its options class.

        Returns
        -------
        tuple[Callable, type | None]
            The solver callable, and the options class or None when ``options_type`` is None.

        Raises
        ------
        TypeError
            ``function`` does not resolve to a callable, or ``options_type`` does not resolve to a
            class.
        ImportError, AttributeError
            A path names a missing module or attribute.
        """
        module, _, name = self.function.rpartition(".")
        function = getattr(import_module(module), name)
        options_type = None
        if self.options_type is not None:
            module, _, name = self.options_type.rpartition(".")
            options_type = getattr(import_module(module), name)
            if not isinstance(options_type, type):
                raise TypeError("options_type must resolve to a class.")
        if not callable(function):
            raise TypeError("function must resolve to a callable.")
        return cast(Callable[..., SolverResult], function), options_type


_SOLVERS = (
    SolverSpec(
        "trust-region",
        "designoptpy.point.methods.trust_region.trust_region",
        "designoptpy.point.methods.trust_region.TrustRegionOptions",
        local=True,
    ),
    SolverSpec(
        "limited-memory-bfgs",
        "designoptpy.point.methods.limited_memory_bfgs.limited_memory_bfgs",
        "designoptpy.point.methods.limited_memory_bfgs.LimitedMemoryBFGSOptions",
        local=True,
    ),
    SolverSpec(
        "truncated-newton",
        "designoptpy.point.methods.truncated_newton.truncated_newton",
        "designoptpy.point.methods.truncated_newton.TruncatedNewtonOptions",
        local=True,
    ),
    SolverSpec(
        "spectral-projected-gradient",
        "designoptpy.point.methods.spectral_projected_gradient.spectral_projected_gradient",
        "designoptpy.point.methods.spectral_projected_gradient.SpectralProjectedGradientOptions",
        local=True,
    ),
    SolverSpec(
        "feasible-directions",
        "designoptpy.point.methods.feasible_directions.feasible_directions",
        "designoptpy.point.methods.feasible_directions.FeasibleDirectionsOptions",
        local=True,
    ),
    SolverSpec(
        "interior-point",
        "designoptpy.point.methods.interior_point.interior_point",
        "designoptpy.point.methods.interior_point.InteriorPointOptions",
        local=True,
    ),
    SolverSpec(
        "filter-sqp",
        "designoptpy.point.methods.filter_sqp.filter_sqp",
        "designoptpy.point.methods.filter_sqp.FilterSqpOptions",
        local=True,
    ),
    SolverSpec(
        "generalized-reduced-gradient",
        "designoptpy.point.methods.generalized_reduced_gradient.generalized_reduced_gradient",
        "designoptpy.point.methods.generalized_reduced_gradient.GeneralizedReducedGradientOptions",
        local=True,
    ),
    SolverSpec(
        "trust-region-sqp",
        "designoptpy.point.methods.trust_region_sqp.trust_region_sqp",
        "designoptpy.point.methods.trust_region_sqp.TrustRegionSqpOptions",
        local=True,
    ),
    SolverSpec(
        "reduced-hessian-sqp",
        "designoptpy.point.methods.reduced_hessian_sqp.reduced_hessian_sqp",
        "designoptpy.point.methods.reduced_hessian_sqp.ReducedHessianSqpOptions",
        local=True,
    ),
    SolverSpec(
        "cobyqa",
        "designoptpy.point.methods.cobyqa.cobyqa",
        "designoptpy.point.methods.cobyqa.CobyqaOptions",
        local=True,
    ),
    SolverSpec(
        "gradient-projection",
        "designoptpy.point.methods.gradient_projection.gradient_projection",
        "designoptpy.point.methods.gradient_projection.GradientProjectionOptions",
        local=True,
    ),
    SolverSpec(
        "powell-conjugate-directions",
        "designoptpy.point.methods.powell_conjugate_directions.powell_conjugate_directions",
        "designoptpy.point.methods.powell_conjugate_directions.PowellConjugateDirectionsOptions",
        local=True,
    ),
    SolverSpec(
        "cobyla",
        "designoptpy.point.methods.cobyla.cobyla",
        "designoptpy.point.methods.cobyla.CobylaOptions",
        local=True,
    ),
    SolverSpec(
        "uobyqa",
        "designoptpy.point.methods.uobyqa.uobyqa",
        "designoptpy.point.methods.uobyqa.UobyqaOptions",
        local=True,
    ),
    SolverSpec(
        "newuoa",
        "designoptpy.point.methods.newuoa.newuoa",
        "designoptpy.point.methods.newuoa.NewuoaOptions",
        local=True,
    ),
    SolverSpec(
        "lincoa",
        "designoptpy.point.methods.lincoa.lincoa",
        "designoptpy.point.methods.lincoa.LincoaOptions",
        local=True,
    ),
    SolverSpec(
        "bobyqa",
        "designoptpy.point.methods.bobyqa.bobyqa",
        "designoptpy.point.methods.bobyqa.BobyqaOptions",
        local=True,
    ),
    SolverSpec(
        "implicit-filtering",
        "designoptpy.point.methods.implicit_filtering.implicit_filtering",
        "designoptpy.point.methods.implicit_filtering.ImplicitFilteringOptions",
        local=True,
    ),
    SolverSpec(
        "subplex",
        "designoptpy.point.methods.subplex.subplex",
        "designoptpy.point.methods.subplex.SubplexOptions",
        local=True,
    ),
    SolverSpec(
        "augmented-lagrangian",
        "designoptpy.point.methods.augmented_lagrangian.augmented_lagrangian",
        "designoptpy.point.methods.augmented_lagrangian.AugmentedLagrangianOptions",
        local=True,
    ),
    SolverSpec(
        "nelder-mead",
        "designoptpy.point.methods.nelder_mead.nelder_mead",
        "designoptpy.point.methods.nelder_mead.NelderMeadOptions",
        local=True,
    ),
    SolverSpec(
        "covariance-matrix-adaptation",
        "designoptpy.point.methods.covariance_matrix_adaptation.covariance_matrix_adaptation",
        "designoptpy.point.methods.covariance_matrix_adaptation.CovarianceMatrixAdaptationOptions",
        local=True,
    ),
    SolverSpec(
        "steepest-descent",
        "designoptpy.point.methods.steepest_descent.steepest_descent",
        "designoptpy.point.options.LocalOptions",
        local=True,
    ),
    SolverSpec(
        "conjugate-gradient",
        "designoptpy.point.methods.conjugate_gradient.conjugate_gradient",
        "designoptpy.point.options.ConjugateGradientOptions",
        local=True,
    ),
    SolverSpec(
        "quasi-newton",
        "designoptpy.point.methods.quasi_newton.quasi_newton",
        "designoptpy.point.options.QuasiNewtonOptions",
        local=True,
    ),
    SolverSpec(
        "modified-newton",
        "designoptpy.point.methods.modified_newton.modified_newton",
        "designoptpy.point.options.ModifiedNewtonOptions",
        local=True,
    ),
    SolverSpec(
        "genetic-algorithm",
        "designoptpy.point.methods.genetic_algorithm.genetic_algorithm",
        "designoptpy.point.methods.genetic_algorithm.GeneticAlgorithmOptions",
        True,
    ),
    SolverSpec(
        "differential-evolution",
        "designoptpy.point.methods.differential_evolution.differential_evolution",
        "designoptpy.point.methods.differential_evolution.DifferentialEvolutionOptions",
        True,
    ),
    SolverSpec(
        "particle-swarm",
        "designoptpy.point.methods.particle_swarm.particle_swarm",
        "designoptpy.point.methods.particle_swarm.ParticleSwarmOptions",
        True,
    ),
    SolverSpec(
        "nonlinear-branch-and-bound",
        "designoptpy.point.methods.nonlinear_branch_and_bound.nonlinear_branch_and_bound",
        "designoptpy.point.methods.nonlinear_branch_and_bound.NonlinearBranchAndBoundOptions",
        integers=True,
    ),
    SolverSpec(
        "outer-approximation",
        "designoptpy.point.methods.outer_approximation.outer_approximation",
        "designoptpy.point.methods.outer_approximation.OuterApproximationOptions",
        integers=True,
    ),
    SolverSpec(
        "spatial-branch-and-bound",
        "designoptpy.point.methods.spatial_branch_and_bound.spatial_branch_and_bound",
        "designoptpy.point.methods.spatial_branch_and_bound.SpatialBranchAndBoundOptions",
        integers=True,
    ),
    SolverSpec(
        "dividing-rectangles",
        "designoptpy.point.methods.dividing_rectangles.dividing_rectangles",
        "designoptpy.point.methods.dividing_rectangles.DividingRectanglesOptions",
    ),
    SolverSpec(
        "esch",
        "designoptpy.point.methods.esch.esch",
        "designoptpy.point.methods.esch.EschOptions",
        integers=True,
    ),
    SolverSpec(
        "controlled-random-search",
        "designoptpy.point.methods.controlled_random_search.controlled_random_search",
        "designoptpy.point.methods.controlled_random_search.ControlledRandomSearchOptions",
        True,
    ),
    SolverSpec(
        "stochastic-ranking-evolution-strategy",
        "designoptpy.point.methods.stochastic_ranking_evolution_strategy.stochastic_ranking_evolution_strategy",
        "designoptpy.point.methods.stochastic_ranking_evolution_strategy.StochasticRankingEvolutionStrategyOptions",
    ),
    SolverSpec(
        "natural-evolution-strategy",
        "designoptpy.point.methods.natural_evolution_strategy.natural_evolution_strategy",
        "designoptpy.point.methods.natural_evolution_strategy.NaturalEvolutionStrategyOptions",
    ),
    SolverSpec(
        "artificial-bee-colony",
        "designoptpy.point.methods.artificial_bee_colony.artificial_bee_colony",
        "designoptpy.point.methods.artificial_bee_colony.ArtificialBeeColonyOptions",
        True,
    ),
    SolverSpec(
        "ant-colony",
        "designoptpy.point.methods.ant_colony.ant_colony",
        "designoptpy.point.methods.ant_colony.AntColonyOptions",
    ),
    SolverSpec(
        "simulated-annealing",
        "designoptpy.point.methods.simulated_annealing.simulated_annealing",
        "designoptpy.point.methods.simulated_annealing.SimulatedAnnealingOptions",
    ),
    SolverSpec(
        "stogo",
        "designoptpy.point.methods.stogo.stogo",
        "designoptpy.point.methods.stogo.StogoOptions",
    ),
    SolverSpec(
        "basin-hopping",
        "designoptpy.point.methods.basin_hopping.basin_hopping",
        "designoptpy.point.methods.basin_hopping.BasinHoppingOptions",
    ),
    SolverSpec(
        "simplicial-homology",
        "designoptpy.point.methods.simplicial_homology_global_optimization."
        "simplicial_homology_global_optimization",
        "designoptpy.point.methods.simplicial_homology_global_optimization."
        "SimplicialHomologyOptions",
    ),
    SolverSpec(
        "multistart",
        "designoptpy.point.methods.multistart.multistart",
        "designoptpy.point.methods.multistart.MultistartOptions",
    ),
    SolverSpec(
        "strength-pareto-evolution",
        "designoptpy.point.methods.strength_pareto_evolution.strength_pareto_evolution",
        "designoptpy.point.methods.strength_pareto_evolution.StrengthParetoEvolutionOptions",
        True,
        problem_family="multiobjective",
    ),
    SolverSpec(
        "hypervolume-evolution",
        "designoptpy.point.methods.hypervolume_evolution.hypervolume_evolution",
        "designoptpy.point.methods.hypervolume_evolution.HypervolumeEvolutionOptions",
        True,
        problem_family="multiobjective",
    ),
    SolverSpec(
        "decomposition-evolution",
        "designoptpy.point.methods.decomposition_evolution.decomposition_evolution",
        "designoptpy.point.methods.decomposition_evolution.DecompositionEvolutionOptions",
        True,
        problem_family="multiobjective",
    ),
    SolverSpec(
        "scalarized-pareto-front",
        "designoptpy.point.methods.scalarized_pareto_front.scalarized_pareto_front",
        "designoptpy.point.methods.scalarized_pareto_front.ScalarizedParetoFrontOptions",
        problem_family="multiobjective",
    ),
    SolverSpec(
        "sampling",
        "designoptpy.point.methods.sampling_optimization.sampling_optimization",
        "designoptpy.point.methods.sampling_optimization.SamplingOptions",
        True,
    ),
    SolverSpec(
        "radial-basis",
        "designoptpy.point.methods.radial_basis_optimization.radial_basis_optimization",
        "designoptpy.point.methods.radial_basis_optimization.RadialBasisOptions",
    ),
    SolverSpec(
        "tree-parzen",
        "designoptpy.point.methods.tree_parzen_estimator.tree_parzen_estimator",
        "designoptpy.point.methods.tree_parzen_estimator.TreeParzenEstimatorOptions",
        True,
    ),
    SolverSpec(
        "random-forest",
        "designoptpy.point.methods.random_forest_optimization.random_forest_optimization",
        "designoptpy.point.methods.random_forest_optimization.RandomForestOptions",
        True,
    ),
    SolverSpec(
        "multiobjective-bayesian",
        "designoptpy.point.methods.multiobjective_bayesian_optimization."
        "multiobjective_bayesian_optimization",
        "designoptpy.point.methods.multiobjective_bayesian_optimization.MultiobjectiveBayesianOptions",
        True,
        problem_family="multiobjective",
    ),
    SolverSpec(
        "bayesian",
        "designoptpy.point.methods.bayesian_optimization.bayesian_optimization",
        "designoptpy.point.methods.bayesian_optimization.BayesianOptions",
    ),
    SolverSpec(
        "slp",
        "designoptpy.point.methods.sequential_linear_programming.sequential_linear_programming",
        "designoptpy.point.methods.sequential_linear_programming.SlpOptions",
        local=True,
    ),
    SolverSpec(
        "sqp",
        "designoptpy.point.methods.sequential_quadratic_programming.sequential_quadratic_programming",
        "designoptpy.point.methods.sequential_quadratic_programming.SqpOptions",
        local=True,
    ),
    SolverSpec(
        "mma",
        "designoptpy.point.methods.method_of_moving_asymptotes.method_of_moving_asymptotes",
        "designoptpy.point.methods.method_of_moving_asymptotes.MmaOptions",
        local=True,
    ),
    SolverSpec(
        "pattern-search",
        "designoptpy.point.methods.pattern_search.pattern_search",
        "designoptpy.point.methods.pattern_search.PatternSearchOptions",
        local=True,
    ),
    SolverSpec(
        "pareto-search",
        "designoptpy.point.methods.pareto_search.pareto_search",
        "designoptpy.point.methods.pareto_search.ParetoSearchOptions",
        True,
        problem_family="multiobjective",
    ),
    SolverSpec(
        "scipy-minimize",
        "designoptpy.point.adapters.scipy_minimize",
        "designoptpy.point.adapters.ScipyMinimizeOptions",
        local=True,
    ),
    SolverSpec(
        "scipy-differential-evolution",
        "designoptpy.point.adapters.scipy_differential_evolution",
        "designoptpy.point.adapters.ScipyDifferentialEvolutionOptions",
        True,
    ),
)
_LEAST_SQUARES_SOLVERS = {
    "dogbox": SolverSpec(
        "dogbox",
        "designoptpy.point.methods.dogbox.dogbox",
        "designoptpy.point.methods.dogbox.DogboxOptions",
        problem_family="residual",
    ),
    "trust-region-reflective": SolverSpec(
        "trust-region-reflective",
        "designoptpy.point.methods.trust_region_reflective.trust_region_reflective",
        "designoptpy.point.methods.trust_region_reflective.TrustRegionReflectiveOptions",
        problem_family="residual",
    ),
    "gauss-newton": SolverSpec(
        "gauss-newton",
        "designoptpy.point.methods.gauss_newton.gauss_newton",
        "designoptpy.point.methods.gauss_newton.GaussNewtonOptions",
        problem_family="residual",
    ),
    "levenberg-marquardt": SolverSpec(
        "levenberg-marquardt",
        "designoptpy.point.methods.levenberg_marquardt.levenberg_marquardt",
        "designoptpy.point.methods.levenberg_marquardt.LevenbergMarquardtOptions",
        problem_family="residual",
    ),
}
_SPECIALIZED_SOLVERS = (
    *_LEAST_SQUARES_SOLVERS.values(),
    SolverSpec(
        "branch-and-bound",
        "designoptpy.point.methods.branch_and_bound.branch_and_bound",
        "designoptpy.point.methods.branch_and_bound.BranchAndBoundOptions",
        integers=True,
        problem_family="linear-program",
    ),
    SolverSpec(
        "powell-hybrid",
        "designoptpy.point.methods.powell_hybrid.powell_hybrid",
        "designoptpy.point.methods.powell_hybrid.PowellHybridOptions",
        problem_family="equation",
    ),
    SolverSpec(
        "broyden",
        "designoptpy.point.methods.broyden.broyden",
        "designoptpy.point.methods.broyden.BroydenOptions",
        problem_family="equation",
    ),
    SolverSpec(
        "proximal-gradient",
        "designoptpy.point.methods.proximal_gradient.proximal_gradient",
        "designoptpy.point.methods.proximal_gradient.ProximalGradientOptions",
        problem_family="composite",
    ),
    SolverSpec(
        "stochastic-gradient",
        "designoptpy.point.methods.stochastic_gradient.stochastic_gradient",
        "designoptpy.point.methods.stochastic_gradient.StochasticGradientOptions",
        problem_family="stochastic",
    ),
    SolverSpec(
        "successive-halving",
        "designoptpy.point.methods.successive_halving.successive_halving",
        "designoptpy.point.methods.successive_halving.SuccessiveHalvingOptions",
        problem_family="multi-fidelity",
    ),
)
# Check names across all families before building the lookup table.
_ALL_SOLVERS = (*_SOLVERS, *_SPECIALIZED_SOLVERS)
check_choice_names([entry.name for entry in _ALL_SOLVERS])
_SOLVER_NAMES = {choice_key(entry.name): entry for entry in _ALL_SOLVERS}


def list_solvers(*, problem_family: _ProblemFamily | None = None) -> tuple[SolverSpec, ...]:
    """Return the bundled solver specifications without importing a solver.

    Parameters
    ----------
    problem_family : str | None
        Select one family from :class:`SolverSpec`. None returns every bundled solver.

    Returns
    -------
    tuple[SolverSpec, ...]
        Immutable specifications that dispatch uses. Constraint support is not part of a
        specification; each solver documents its own.

    Raises
    ------
    ValueError
        The problem family is unknown.
    """
    if problem_family is not None:
        problem_family = parse_choice(problem_family, _PROBLEM_FAMILIES, name="problem_family")
    return tuple(
        entry
        for entry in _ALL_SOLVERS
        if problem_family is None or entry.problem_family == problem_family
    )


def describe_solver(name: str) -> SolverSpec:
    """Return the specification of one bundled solver without importing it.

    Use ``options_type`` of the result to find the options class of the solver.

    Parameters
    ----------
    name : str
        Bundled solver name, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Returns
    -------
    SolverSpec
        Immutable specification of the solver.

    Raises
    ------
    TypeError
        ``name`` is not text.
    ValueError
        ``name`` identifies no bundled solver. The message lists the canonical names.
    """
    if not isinstance(name, str):
        raise TypeError("solver name must be text.")
    key = choice_key(name)
    entry = _SOLVER_NAMES.get(key)
    if entry is None:
        supported = ", ".join(repr(spec.name) for spec in _ALL_SOLVERS)
        raise ValueError(f"unknown solver {name!r}; supported names are {supported}.")
    return entry


def solve(
    problem: OptimizationProblem
    | LeastSquaresProblem
    | EquationProblem
    | CompositeProblem
    | StochasticProblem
    | MultiFidelityProblem
    | LinearProgram,
    solver: str | SolverFunction | SolverSpec = "scipy-minimize",
    *,
    options: SolverOptions | None = None,
    log_evaluations: bool = False,
    log_history_limit: int | None = None,
    feasible_start: FeasibleStartOptions | None = None,
    return_best_feasible: bool = False,
    reuse_history_residuals: bool = True,
    refinement: str | SolverSpec | None = None,
    refinement_options: SolverOptions | None = None,
    return_constraint_tolerance: float | None = None,
    constraint_backoff: float = 0.0,
    backoff_tolerance: float | None = None,
) -> SolverResult:
    """Solve a problem with a named, specified, or custom solver, with optional workflow policies.

    The workflow options add a policy around a named scalar or Pareto solver: evaluation logging,
    feasible-start recovery, best-feasible selection, refinement, a returned-design tolerance, and a
    constraint back-off. All are off by default. The module docstring explains each policy.

    Parameters
    ----------
    problem : OptimizationProblem or specialized problem
        Scalar and Pareto solvers use ``OptimizationProblem``. A ``LeastSquaresProblem``,
        ``EquationProblem``, ``CompositeProblem``, ``StochasticProblem``, ``MultiFidelityProblem``
        or ``LinearProgram`` requires a named solver or specification of the matching family.
        These problems do not accept workflow policies.
    solver : str | SolverFunction | SolverSpec
        Bundled solver name, solver specification, or custom solver callable; default
        ``"scipy-minimize"``. A name matches under the choice-name rule of
        :mod:`designoptpy.core.choices`, so ``"Quasi_Newton"`` selects ``"quasi-newton"``.
        ``"scipy-minimize"`` and ``"scipy-differential-evolution"`` select adapters that wrap
        SciPy. A custom solver is called as ``solver(problem)``, or as
        ``solver(problem, options=options)`` when ``options`` is not None, and returns an
        ``OptimizationResult`` or ``MultiobjectiveOptimizationResult``. Dispatch does not inspect
        its parameter list, so a ``functools.partial`` object or a closure can adapt a solver with
        another parameter list.
    options : SolverOptions | None
        Options record of the selected bundled solver, for example ``ScipyMinimizeOptions`` for
        ``"scipy-minimize"``. A custom solver receives the value unchanged. None selects the
        defaults of the solver.
    log_evaluations : bool
        True retains every objective and nonlinear constraint callback call in ``objective_log``
        and ``constraint_log``. Default False. The counts report the user-callback rows, with or
        without logging.
    log_history_limit : int | None
        Nonnegative maximum of retained calls in each log when ``log_evaluations`` is True. None
        retains all calls, and zero retains none. The call and row counters of a log stay complete.
    feasible_start : FeasibleStartOptions | None
        Recovery settings; default None skips recovery. A scalar solver starts from the first
        feasible initial row. A Pareto solver keeps its initial rows only when all of them are
        feasible. Otherwise recovery starts from the initial row with the smallest summed violation
        of every constraint source, linear rows included. Continuous problems recover with SciPy
        SLSQP. Integer problems recover with SciPy differential evolution, which uses the ``rng`` of
        ``options`` when ``feasible_start`` supplies no ``rng``.
    return_best_feasible : bool
        True returns the best feasible design among the start, the retained history, and the final
        design. Only finite merits qualify. Keep the original result if none qualify. Default False.
        Scalar solvers only. A returned earlier design has status BEST_FEASIBLE_SELECTED and
        ``success`` False.
    reuse_history_residuals : bool
        Default True: best-feasible selection reuses the constraint residuals that the history
        records of the gradient methods (steepest descent, conjugate gradient, quasi-Newton,
        modified Newton, L-BFGS, and trust region) hold for the same design. Stored residuals count
        only when their columns and tolerances match the problem constraints. Set False for a
        constraint model that can change between calls. Every candidate is then evaluated again, at
        the cost of one constraint row per retained record. Effective only with
        ``return_best_feasible``.
    refinement : str | SolverSpec | None
        Bundled scalar solver that starts from the returned design of ``solver``. The result is then
        a :class:`~designoptpy.point.results.SequentialOptimizationResult`. Default None. Logging,
        recovery, best-feasible selection, and the returned-design tolerance apply to both phases.
    refinement_options : SolverOptions | None
        Options of the refinement solver, with the rules of ``options``. Requires ``refinement``.
    return_constraint_tolerance : float | None
        Residual tolerance ``t`` of every returned-design decision: the final verdict (``feasible``,
        ``success``, and INFEASIBLE in place of a converged status), the best-feasible candidates,
        and both phase verdicts of a refinement. Default None keeps the source tolerances. ``t``
        must be finite, nonnegative, and at most ``problem.constraint_tolerance``, the smallest
        source tolerance. Without a constraint source, that is ``DEFAULT_CONSTRAINT_TOLERANCE``, and
        ``t`` changes no verdict. Scalar solvers only. The final check of each phase and of the
        workflow reuses an observation of the returned design when one exists: the selected row of a
        sampling or Bayesian result, or, under a finite budget, the result's own record or a
        matching verified observation. Otherwise it costs one counted constraint query.
    constraint_backoff : float
        Back-off ``d`` of the tightened problem; default 0.0 (no tightening). Finite and
        nonnegative. With ``d > 0``, each nonlinear and linear inequality becomes ``c(x) + d <= 0``,
        and the bounds move inward as :func:`~designoptpy.point.backed_off_bounds` states.
        Equalities, fixed coordinates, and infinite bounds stay unchanged. The start rows are
        clipped into the tightened bounds. Without ``refinement``, the solver phase solves the
        tightened problem; with ``refinement``, only the refinement phase does. Recovery and
        best-feasible selection of a tightened phase also use the tightened problem and its
        tolerance. The returned design is then judged with one counted query of the original
        constraints, one row per nonlinear callback, with ``return_constraint_tolerance`` when it is
        set. Under a finite budget, a returned tightened refinement design keeps the verdict of that
        query, so no second query runs. The status of a tightened phase describes the tightened
        run: INFEASIBLE there means that the run missed the tightened constraints, while
        ``feasible`` describes the original constraints. Counts and logs record the original
        residuals. Scalar solvers only. Requires continuous variables. A global gap certificate
        from DIRECT or spatial branch-and-bound cannot use a back-off. The smaller box can
        exclude minimizers. For a custom solver specification, the result can reveal this
        conflict only after the search.
    backoff_tolerance : float | None
        Acceptance tolerance of both constraint sources of the tightened problem. Default None uses
        ``s_min / 10``, with the smallest back-off ``s_min`` of
        :func:`~designoptpy.point.backed_off_bounds`, so each original requirement keeps at least
        0.9 times its back-off as margin. Finite and nonnegative; requires ``constraint_backoff >
        0``.

    Returns
    -------
    SolverResult
        The result of the selected solver, with its termination status and histories. With
        ``refinement``, the top-level fields come from the phase that ``returned_phase`` names, and
        the refinement history identifiers continue after the search iterations. Recovery evidence
        is in ``feasibility_result``.

    Raises
    ------
    ValueError
        The solver name is unknown, or a workflow option does not apply: it meets a custom
        callable, a specialized problem, or a Pareto solver (all options except logging and
        recovery), or ``refinement`` names a solver that is not scalar. ``refinement_options`` is
        given without ``refinement``. ``return_constraint_tolerance``, ``constraint_backoff``, or
        ``backoff_tolerance`` is negative or not finite, or the tolerance exceeds the smallest
        source tolerance. ``backoff_tolerance`` is given without a positive back-off. A back-off
        meets a problem with integer variables, or a continuous-only solver meets one. A
        specialized problem meets a custom callable or a solver of a different family.
    TypeError
        The options or a workflow option has the wrong type, a specialized solver meets an
        ``OptimizationProblem``, or a custom solver returns another type.
    """

    if not isinstance(log_evaluations, bool) or not isinstance(return_best_feasible, bool):
        raise TypeError("log_evaluations and return_best_feasible must be booleans.")
    if not isinstance(reuse_history_residuals, bool):
        raise TypeError("reuse_history_residuals must be a boolean.")
    if feasible_start is not None and not isinstance(feasible_start, FeasibleStartOptions):
        raise TypeError("feasible_start must be FeasibleStartOptions or None.")
    if refinement is not None and not isinstance(refinement, (str, SolverSpec)):
        raise TypeError("refinement must be a bundled solver name or SolverSpec.")
    if refinement is None and refinement_options is not None:
        raise ValueError("refinement_options requires refinement.")
    if return_constraint_tolerance is not None:
        return_constraint_tolerance = _as_real_scalar(
            return_constraint_tolerance, name="return_constraint_tolerance"
        )
        if not np.isfinite(return_constraint_tolerance) or return_constraint_tolerance < 0.0:
            raise ValueError("return_constraint_tolerance must be finite and nonnegative.")
    constraint_backoff = _as_real_scalar(constraint_backoff, name="constraint_backoff")
    if not np.isfinite(constraint_backoff) or constraint_backoff < 0.0:
        raise ValueError("constraint_backoff must be finite and nonnegative.")
    if backoff_tolerance is not None:
        backoff_tolerance = _as_real_scalar(backoff_tolerance, name="backoff_tolerance")
        if not np.isfinite(backoff_tolerance) or backoff_tolerance < 0.0:
            raise ValueError("backoff_tolerance must be finite and nonnegative.")
        if constraint_backoff == 0.0:
            raise ValueError("backoff_tolerance requires constraint_backoff > 0.")
    workflow_requested = (
        log_evaluations
        or feasible_start is not None
        or return_best_feasible
        or refinement is not None
        or return_constraint_tolerance is not None
        or constraint_backoff > 0.0
    )
    if isinstance(
        problem,
        (
            LeastSquaresProblem,
            EquationProblem,
            CompositeProblem,
            StochasticProblem,
            MultiFidelityProblem,
            LinearProgram,
        ),
    ):
        problem_name = type(problem).__name__
        if callable(solver) or workflow_requested:
            raise ValueError(f"{problem_name} requires a named solver without workflow options.")
        spec = solver if isinstance(solver, SolverSpec) else describe_solver(solver)
        expected = _SPECIALIZED_PROBLEMS.get(spec.problem_family)
        if expected is None or not isinstance(problem, expected):
            raise ValueError(f"{spec.name} cannot solve a {problem_name}.")
        function, options_type = spec.load()
        return _with_options(function, _checked_options(options, options_type), options_type)(
            problem
        )
    if callable(solver):
        if workflow_requested:
            raise ValueError("workflow options apply only to named solvers.")
        from designoptpy.point.workflow_wrappers import _with_caller_callbacks

        custom = _call_custom_solver(problem, solver, options=options)
        # Narrow the union to each result family accepted by the generic helper.
        if isinstance(custom, OptimizationResult):
            return _with_caller_callbacks(custom, problem)
        return _with_caller_callbacks(custom, problem)
    if (
        return_constraint_tolerance is not None
        and return_constraint_tolerance > problem.constraint_tolerance
    ):
        raise ValueError(
            "return_constraint_tolerance must not exceed the constraint tolerance of the problem."
        )
    if constraint_backoff > 0.0 and problem.has_integer_variables:
        raise ValueError("constraint_backoff requires a problem without integer_variables.")
    if constraint_backoff > 0.0:
        from designoptpy.point.methods.dividing_rectangles import DividingRectanglesOptions

        tightened = options if refinement is None else refinement_options
        if (
            isinstance(tightened, DividingRectanglesOptions)
            and tightened.lipschitz_constant is not None
        ):
            raise ValueError("constraint_backoff would restrict the domain of the global gap test.")
    entry = _named_entry(solver, problem)
    function, options_type = entry.load()
    effective_options = _checked_options(options, options_type)
    if not workflow_requested:
        return _with_options(function, effective_options, options_type)(problem)

    # Load the workflow policies, like the solvers, only when a caller selects them.
    from designoptpy.point.workflow_wrappers import (
        _run_pareto_workflow,
        _run_scalar_workflow,
        _run_sequential_workflow,
        _with_caller_callbacks,
    )

    # The random generator of a stochastic solver also seeds integer recovery when
    # feasible_start has none. One Generator serves both phases.
    effective_options, recovery_generator = _shared_generator(effective_options)
    run = _with_options(function, effective_options, options_type)
    # Each workflow runs counted callbacks, which count rows and enforce the evaluation budget.
    # When it returns, its retained phase and recovery results get the caller's callbacks back.
    # Later inspection, such as a merit plot, then neither charges the finished run nor depends
    # on its local counting functions.
    if entry.problem_family == "multiobjective":
        if return_best_feasible or refinement is not None:
            raise ValueError("return_best_feasible and refinement apply only to scalar solvers.")
        if return_constraint_tolerance is not None:
            raise ValueError("return_constraint_tolerance applies only to scalar solvers.")
        if constraint_backoff > 0.0:
            raise ValueError("constraint_backoff applies only to scalar solvers.")
        pareto = _run_pareto_workflow(
            problem,
            cast(Callable[[OptimizationProblem], MultiobjectiveOptimizationResult], run),
            log_evaluations=log_evaluations,
            log_history_limit=log_history_limit,
            feasible_start=feasible_start,
            recovery_generator=recovery_generator,
        )
        if feasible_start is not None:
            from designoptpy.point.methods.scalarized_pareto_front import (
                ScalarizedParetoFrontResult,
                _check_grid_row_limit,
            )

            # Only the workflow count includes the initial feasibility search.
            if isinstance(pareto, ScalarizedParetoFrontResult):
                pareto = _check_grid_row_limit(pareto)
        return _with_caller_callbacks(pareto, problem)
    scalar_run = cast(Callable[[OptimizationProblem], OptimizationResult], run)
    if refinement is None:
        scalar = _run_scalar_workflow(
            problem,
            scalar_run,
            log_evaluations=log_evaluations,
            log_history_limit=log_history_limit,
            feasible_start=feasible_start,
            return_best_feasible=return_best_feasible,
            reuse_history_residuals=reuse_history_residuals,
            recovery_generator=recovery_generator,
            evaluation_policy=getattr(effective_options, "evaluation", EvaluationOptions()),
            return_constraint_tolerance=return_constraint_tolerance,
            constraint_backoff=constraint_backoff,
            backoff_tolerance=backoff_tolerance,
        )
        return _with_caller_callbacks(scalar, problem)
    refinement_entry = _named_entry(refinement, problem)
    if refinement_entry.problem_family != "scalar":
        raise ValueError("refinement must name a scalar solver.")
    refinement_function, refinement_options_type = refinement_entry.load()
    refinement_effective_options, refinement_generator = _shared_generator(
        _checked_options(refinement_options, refinement_options_type)
    )
    sequential = _run_sequential_workflow(
        problem,
        scalar_run,
        cast(
            Callable[[OptimizationProblem], OptimizationResult],
            _with_options(
                refinement_function, refinement_effective_options, refinement_options_type
            ),
        ),
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
        reuse_history_residuals=reuse_history_residuals,
        search_generator=recovery_generator,
        refinement_generator=refinement_generator,
        search_policy=getattr(effective_options, "evaluation", EvaluationOptions()),
        refinement_policy=getattr(refinement_effective_options, "evaluation", EvaluationOptions()),
        return_constraint_tolerance=return_constraint_tolerance,
        refinement_backoff=constraint_backoff,
        backoff_tolerance=backoff_tolerance,
    )
    return _with_caller_callbacks(sequential, problem)


def _with_options(
    function: SolverFunction, options: object, options_type: type[object] | None
) -> SolverFunction:
    """Return the solver with its ``options`` keyword bound, or unchanged when it has none.

    A specification without an options type may name a solver without an ``options``
    parameter. Its call omits the keyword when no options value is supplied.

    Parameters
    ----------
    function : SolverFunction
        Loaded solver callable.
    options : object
        Checked options value, or None.
    options_type : type | None
        Options class of the solver specification, or None.

    Returns
    -------
    SolverFunction
        Callable that takes only the problem.
    """
    if options_type is None and options is None:
        return function
    return partial(function, options=options)


def _shared_generator(options: object) -> tuple[object, np.random.Generator | None]:
    """Convert the ``rng`` field of an options record into one shared NumPy ``Generator``.

    ``numpy.random.default_rng`` converts the field once. Without this step, an integer seed would
    start the recovery and the solver from the same state, and both phases would draw equal numbers.

    Parameters
    ----------
    options : object
        Checked solver options: an options record, a custom value, or None.

    Returns
    -------
    tuple[object, numpy.random.Generator | None]
        A copy of the options whose ``rng`` is the converted Generator, and that Generator. A value
        that is not a dataclass record with an ``rng`` field, including None, is returned unchanged
        with None.
    """
    if not is_dataclass(options) or isinstance(options, type) or not hasattr(options, "rng"):
        return options, None
    generator = np.random.default_rng(getattr(options, "rng", None))
    return replace(options, rng=generator), generator


def _named_entry(solver: str | SolverSpec, problem: OptimizationProblem) -> SolverSpec:
    """Resolve a bundled scalar or Pareto solver and check its integer support.

    Parameters
    ----------
    solver : str | SolverSpec
        Bundled solver name, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`, or a solver specification.
    problem : OptimizationProblem
        Problem whose integer variables the solver must support.

    Returns
    -------
    SolverSpec
        Specification of a scalar or Pareto solver. No solver is imported.

    Raises
    ------
    TypeError
        The solver needs a specialized problem type.
    ValueError
        The name is unknown, or the problem has integer variables and the solver handles only
        continuous variables.
    """
    key = choice_key(solver.name if isinstance(solver, SolverSpec) else solver)
    bundled = _SOLVER_NAMES.get(key)
    entry = solver if isinstance(solver, SolverSpec) else bundled
    if entry is None:
        supported = ", ".join(repr(item.name) for item in _SOLVERS)
        raise ValueError(f"unknown solver {solver!r}; supported names are {supported}.")
    for spec in (entry, bundled):
        if spec is not None and spec.problem_family in _SPECIALIZED_PROBLEMS:
            required = _SPECIALIZED_PROBLEMS[spec.problem_family]
            raise TypeError(f"{spec.name} requires {required.__name__}.")
    if problem.has_integer_variables and not entry.integers:
        problem.require_continuous(entry.name)
    return entry


def _checked_options(options: SolverOptions | None, options_type: type[object] | None) -> object:
    """Return the options value after a check against the declared options class.

    Parameters
    ----------
    options : SolverOptions | None
        Supplied options value; None selects the solver defaults.
    options_type : type | None
        Options class of the solver specification, or None for no check.

    Returns
    -------
    object
        ``options``, unchanged.

    Raises
    ------
    TypeError
        ``options`` is not None and is not an instance of ``options_type``.
    """
    if options_type is not None and options is not None and not isinstance(options, options_type):
        raise TypeError(f"solver options must be {options_type.__name__}.")
    return options


@account_evaluations
def _call_custom_solver(
    problem: OptimizationProblem,
    solver: SolverFunction,
    *,
    options: SolverOptions | None,
) -> SolverResult:
    """Call a custom solver inside the accounting boundary and check its result type.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with counted callbacks, supplied by the accounting boundary.
    solver : SolverFunction
        Custom solver callable.
    options : SolverOptions | None
        Value passed unchanged as the ``options`` keyword, or None to omit the keyword.

    Returns
    -------
    SolverResult
        Result of the solver, with the counts and final check of the boundary.

    Raises
    ------
    TypeError
        The solver returns neither an ``OptimizationResult`` nor a
        ``MultiobjectiveOptimizationResult``.
    """
    result = solver(problem) if options is None else solver(problem, options=options)
    if not isinstance(result, (OptimizationResult, MultiobjectiveOptimizationResult)):
        raise TypeError("custom solver must return a normalized optimization result.")
    return result
