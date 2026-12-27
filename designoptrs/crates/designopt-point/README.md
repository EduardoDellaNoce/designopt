# designopt-point

`designopt-point` finds one best design: a point that minimizes an objective inside bounds and constraints.
It covers local gradient methods, derivative-free searches, population methods, Bayesian optimization,
constrained methods, and linear, quadratic, and least-squares programs.
Every solver returns its evidence: a status, a feasibility verdict, evaluation counts, timing,
and optional iteration records. Progress callbacks observe every step.

## Install

```shell
cargo add designopt-point designopt-core ndarray@0.17
```

## Solve a problem

`workflow::solve` runs any solver on one `PointProblem`. The default solver is sequential quadratic programming.

```rust
use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::workflow::{PointProblem, PointSolver, SolverSelection, WorkflowOptions, solve};
use ndarray::{ArrayView1, array};

fn main() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2)) };
    let bounds = PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.0, 0.0].view());
    let solver = PointSolver::default();
    let result = solve(&mut problem, SolverSelection::Native(&solver), &WorkflowOptions::default())?;
    assert!(result.success, "{:?}: {}", result.status, result.message);
    println!("{:.3}", result.point); // [1.000, -2.000]
    Ok(())
}
```

`Ok(result)` means that the solver returned an outcome, not that it converged.
Read `success`, `status`, and `feasible` before you use the design.
A solver that stops at its budget, or ends infeasible, still returns its best design.

The example [`bounded_quadratic`](examples/bounded_quadratic.rs) calls `limited_memory_bfgs` directly,
prints each step from its progress callback, and prints the status, counts, and time at the end:

```shell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-point --example bounded_quadratic
```

Use `benchmarks` to check a solver against known minima, active constraints or Pareto fronts.
For a symmetric model matrix, `bunch_kaufman` counts positive, negative and zero eigenvalues and supplies factors for linear solves.

## Choose a solver

| Method | Entry point | When to use it |
| --- | --- | --- |
| Projected limited-memory BFGS | `limited_memory_bfgs` | Smooth objectives with many variables and simple bounds. A good first choice. |
| Steepest descent, conjugate gradients, quasi-Newton, modified Newton | `gradient_methods` | Compare gradient directions, test Powell restarts or choose a quasi-Newton update. |
| Strong and approximate Wolfe searches | `line_search` | Use gradients to reject steps that are too short even when the objective decreases. |
| Trust region | `trust_region::trust_region` | Choose a dogleg step for positive definite models. Compare the dense Moré–Sorensen solution with a Lanczos subspace step. |
| Projected directions | `truncated_newton`, `spectral_projected_gradient` | Use Hessian products or choose a spectral step from successive gradients. |
| Composite objectives | `proximal_gradient` | Minimize a smooth term plus a penalty with a known proximal operator. |
| Finite sample averages | `stochastic_gradient` | Train on batches and verify stationarity on the full sample. |
| Nelder-Mead simplex | `nelder_mead::nelder_mead` | Few variables in a finite box, without derivatives. |
| Linear interpolation | `cobyla::cobyla` | Reduce constraint violation before improving the objective. |
| Full quadratic interpolation | `uobyqa::uobyqa` | Fit all curvature terms from samples without bounds. |
| Minimum-change quadratic interpolation | `newuoa::newuoa` | Use fewer samples and retain curvature that the new observations cannot determine. |
| Box-constrained quadratic interpolation | `bobyqa::bobyqa` | Keep every sample inside the box and rebuild a degenerate model. |
| Linearly constrained quadratic interpolation | `lincoa::lincoa` | Use `NonlinearConstraints::from_linear` to keep trust steps feasible. The objective must also accept samples outside the affine constraints. |
| Pattern search | `pattern_search`, `pattern_search_with_constraints` | Compare coordinate and mesh adaptive polls. A progressive barrier allows controlled infeasibility. |
| Direction sets | `powell_conjugate_directions`, `line_search::brent_search` | Minimize along signed line intervals and update the directions. |
| Subspaces and stencils | `subplex`, `implicit_filtering` | Search smaller variable groups or reduce the stencil size as the search progresses. |
| Partition a finite box | `dividing_rectangles` | Compare global and local divisions. Supply a valid Lipschitz constant to check a global gap. |
| Subdivide a smooth domain | `stogo::stogo` | Rank boxes by sampled slopes and run local searches inside each box. The ranking gives no certificate. |
| Evolve mixed-integer designs | `population::esch` | Recombine parents and replace coordinates with bounded Cauchy draws. |
| Explore several basins | `simulated_annealing`, `basin_hopping`, `multistart` | Accept uphill moves, perturb local minima or filter starts. Local attempts share the outer row budget. |
| Reflect a simplex or rank by constraints | `population::controlled_random_search`, `population::stochastic_ranking_evolution_strategy` | Choose reflection with mutation or stochastic comparisons of objective and violation. |
| Learn where to sample | `population::natural_evolution_strategy`, `population::artificial_bee_colony`, `population::ant_colony` | Adapt a distribution, recruit around food sources or sample a ranked archive. |
| Differential evolution, particle swarm, genetic algorithm, CMA-ES | `population` | Use adaptive mutation, mixed-integer operators or covariance adaptation with restarts in a finite box. |
| Pareto search | `population::pareto_search` | Keep a nondominated archive. Estimate front geometry, spread survivors along reference directions or focus on aspiration points. |
| Select tradeoffs | `population::strength_pareto_evolution`, `population::hypervolume_evolution`, `population::decomposition_evolution` | Select by dominance and density, exclusive volume or neighborhood scores. |
| Solve scalar tradeoffs | `scalarized_pareto_front`, `normal_boundary_intersection`, `goal_attainment` | Estimate a front or study target values with a local solver. |
| Pareto analysis | `multiobjective` | Normalize objectives, generate directions and measure each point’s contribution to the dominated volume. |
| Grid search with local refinement | `simplicial_homology_global_optimization` | Compare neighboring vertices on a low-dimensional grid. A stable number of minima gives a heuristic stop. |
| Model-based search | `radial_basis_optimization`, `tree_parzen_estimator`, `random_forest_optimization` | Rank trials by interpolation, density ratios or predicted improvement. The last two accept integer variables. |
| Increasing resources | `successive_halving` | Compare designs at a low cost before promoting a subset. Hyperband runs several starting budgets. |
| Expensive tradeoffs | `multiobjective_bayesian_optimization` | Use ParEGO or expected hypervolume improvement. Above two objectives, the latter requires a sample count. |
| Bayesian optimization | `bayesian::bayesian_optimization` | Expensive objectives: a Gaussian-process model chooses each evaluation. |
| SQP, SLP, method of moving asymptotes | `constrained` | Smooth nonlinear constraints. Conservative MMA supports reciprocal and quadratic models. |
| Feasible directions and gradient projection | `feasible_directions`, `gradient_projection` | Start inside inequalities or restore active constraints after a tangent step. |
| Primal-dual interior point | `interior_point` | Follow the log barrier with inertia corrections and a feasibility restoration phase. |
| Trust-region and filter SQP | `trust_region_sqp`, `filter_sqp` | Split the step into normal and tangential parts or keep a filter of cost and violation pairs. |
| Reduced-space methods | `reduced_hessian_sqp`, `generalized_reduced_gradient` | Use a dense basis to work in fewer coordinates. The reduced-gradient method restores feasibility at each accepted step. |
| Nonlinear quadratic interpolation | `cobyqa` | Fit objective and constraint models without derivatives. |
| Penalty, barrier, augmented Lagrangian | `constrained` | Constraints turned into a merit function for an inner unconstrained solver. |
| Conic programs | `conic_program`, `conic_interior_point` | Combine nonnegative, second-order and positive semidefinite blocks. Check the returned gap or infeasibility certificate. |
| Integer linear programs | `branch_and_bound` | Mark integer variables explicitly. Compare branching with optional Gomory cuts. |
| Convex integer problems | `nonlinear_branch_and_bound`, `outer_approximation` | Supply exact derivatives and confirm convexity before using tangent bounds. |
| Nonconvex boxes | `spatial_branch_and_bound`, `intervals` | Use interval Hessian bounds for certification. Sampled curvature gives only an estimate. |
| Linear and quadratic programs | `programming` | Use `simplex` for pivot tableaux or `solve_linear_interior_point` for primal-dual steps. For convex quadratic programs, `solve_quadratic_program` accepts `ActiveSetOptions`, `QuadraticInteriorPointOptions` or `AdmmOptions`. |
| Nonlinear least squares | `least_squares`, `trust_region_reflective`, `dogbox` | Fit residuals with a robust loss. Compare reflected steps with rectangular trust regions near bounds. |
| Linear least squares | `linear_least_squares` | Fit a matrix model with nonnegative or bounded coefficients. |
| Square equations | `powell_hybrid`, `broyden` | Find a root. A stationary residual above tolerance gives no success. |

`workflow::PointSolver` selects every scalar solver, also by name (`"sqp"`, `"limited-memory-bfgs"`, `"bayesian"`, and so on).
Its `WorkflowOptions` add best-feasible selection, a refinement phase, feasible-start recovery, and constraint back-off.
A local minimum can have a higher objective than a minimum in another basin.
For a DIRECT certificate, the Lipschitz constant must hold throughout the original box.
The solver checks the gap. The caller must justify the constant.

## Callbacks and evidence

- An objective is any `FnMut(ArrayView1<f64>) -> Result<f64>`. It can hold mutable state, such as a counter or a cache.
- An objective that returns true from `accepts_row_batches` receives whole batches (a population generation,
  a finite-difference stencil) in one `evaluate_rows` call. It can then vectorize the model or use its own threads.
- One `EvaluationBudget` limits objective and constraint rows together. Counts separate rows from callback batches.
- `retain_history` keeps iteration records. The `trajectory` module turns a result into the arrays that the
  `designopt-plotting` figures take.

The API documentation (`cargo doc -p designopt-point --open`, or [docs.rs](https://docs.rs/designopt-point))
holds the theory of each method in its module, and every option, default, status, and result field.

## Learn more

- [DesignOptRs examples](../../examples/README.md): `steepest_descent`, `point_gradient_search`,
  `point_population_search`, `point_constrained_search`, `bayesian_optimization`, `pareto_search`,
  `programming_solver_demos`, and `tutorial_06_point_optimization`.
- [CONTRIBUTING.md](../../CONTRIBUTING.md) explains the local tests.
