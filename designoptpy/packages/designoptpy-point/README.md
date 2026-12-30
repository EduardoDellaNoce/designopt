# designoptpy-point

designoptpy-point finds **one best design**: the variable values that minimize an objective under bounds and constraints.
This search is point optimization. Each solver shows its iterations in plain Python.
Every solver can keep a record of each iteration: the gradient, the search direction, the trial steps, the population, and the reason for each decision.
Plot functions replay these records, so you can see how a method reached its answer and why it stopped.

![Quasi-Newton on the Rosenbrock valley: gradients, search directions, and accepted steps](https://raw.githubusercontent.com/EduardoDellaNoce/designopt/main/designoptpy/media/quasi_newton.gif)

Import it as `designoptpy.point`.

## Install

```shell
python -m pip install designoptpy-point
python -m pip install "designoptpy-point[symbolic]"  # also SymPy, for exact coefficient extraction
```

`python -m pip install designoptpy` installs every DesignOptPy component.

## Solve a constrained problem

Minimize the squared distance to `[1, -2]` while `x0 + x1 >= 0`.
Constraints use residual form: an inequality residual `c(x) <= 0` satisfies its constraint, so write `-(x0 + x1) <= 0`.
Callbacks receive one design per row and return one value per row.

```python
import numpy as np

from designoptpy.point import Bounds, NonlinearConstraints, OptimizationProblem, solve

problem = OptimizationProblem(
    objective=lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] + 2.0) ** 2,
    initial_design=np.array([[0.0, 0.0]]),
    bounds=Bounds([-3.0, -3.0], [3.0, 3.0]),
    constraints=NonlinearConstraints(inequality=lambda x: -(x[:, 0] + x[:, 1])),
)
result = solve(problem)  # the default solver is "scipy-minimize" (SciPy SLSQP)
print(result.status, result.success, result.feasible)  # converged True True
print(np.round(result.point, 4), round(result.objective_value, 6))  # [ 1.5 -1.5] 0.5
```

The unconstrained minimum `[1, -2]` violates the constraint, so the optimum lies on the line `x0 + x1 = 0`.
The nearest point of that line is `[1.5, -1.5]`, with objective `0.5`.
Check `result.status`, `result.success`, and `result.feasible` before you use a design.
A solver that stops at its budget, or ends infeasible, still returns its best design.

## See how the solver got there

Each iteration record holds the quantities of one step.
`plot_point_gradient_progress` draws them on the objective contour, as one figure or as an animation.

```python
import numpy as np

from designoptpy.point import Bounds, OptimizationProblem, solve
from designoptpy.point.plotting import plot_point_gradient_progress

problem = OptimizationProblem(
    objective=lambda x: 100.0 * (x[:, 1] - x[:, 0] ** 2) ** 2 + (1.0 - x[:, 0]) ** 2,
    initial_design=np.array([[-1.5, 2.0]]),
    bounds=Bounds([-2.0, -1.0], [2.0, 3.0]),
)
result = solve(problem, "quasi-newton")
print(result.status, result.n_iterations, result.counts.objective)  # converged 20 306
first = result.history[0]
print(first.gradient, first.search_direction, first.step_size)

plot = plot_point_gradient_progress(result, optimization_method="Quasi-Newton (BFGS)")
plot.figure.savefig("quasi_newton.png")
plot_point_gradient_progress(result, animate=True).save("quasi_newton.gif")
```

Population methods record their decisions too.
`plot_population_progress(result, stage="differential_evolution", animate=True)` shows donor selection, donor vectors, recombination, and survivor selection:

![Differential evolution: donor selection, donor vectors, recombination, and survivor selection](https://raw.githubusercontent.com/EduardoDellaNoce/designopt/main/designoptpy/media/differential_evolution.gif)

The views of [`designoptpy.point.plotting`](src/designoptpy/point/plotting/__init__.py) also cover line searches, constraint violation, Bayesian surrogates, and Pareto fronts.
`history_stride`, `history_limit`, and the `retain_*` switches of each options record choose how much evidence a run keeps.
They do not change the designs, the counts, or the status.

## Choose a solver

Call `solve(problem, "<name>", options=...)`. Each name links to the module that explains its method: the principle, the assumptions, and the limits.

| Your problem | Solver names | Why this choice |
| --- | --- | --- |
| Smooth, any constraints, you want a reliable answer | `scipy-minimize` (default) | SciPy SLSQP, or another `scipy.optimize.minimize` method, with a first-order stationarity check after a SciPy success. |
| Smooth, bounds only, you want to learn the methods | [`steepest-descent`](src/designoptpy/point/methods/steepest_descent.py), [`conjugate-gradient`](src/designoptpy/point/methods/conjugate_gradient.py), [`quasi-newton`](src/designoptpy/point/methods/quasi_newton.py), [`modified-newton`](src/designoptpy/point/methods/modified_newton.py) | Compare gradient directions, conjugate-gradient formulas and inverse-Hessian updates on one problem. |
| Smooth, bounds only, many variables | [`limited-memory-bfgs`](src/designoptpy/point/methods/limited_memory_bfgs.py) | Stores a few curvature pairs instead of a dense matrix. |
| Smooth, many variables, Hessian-vector products available | [`truncated-newton`](src/designoptpy/point/methods/truncated_newton.py) | Solve the Newton equations approximately. Stop early if the curvature becomes nonpositive. |
| Smooth, bounds only, inexpensive projection | [`spectral-projected-gradient`](src/designoptpy/point/methods/spectral_projected_gradient.py) | Estimate a step length from successive gradients. The objective can rise briefly while remaining below a recent reference value. |
| Smooth, bounds only, poor curvature far from the minimum | [`trust-region`](src/designoptpy/point/methods/trust_region.py) | Use dogleg with a positive definite model. Moré–Sorensen checks the solution of a dense model even with negative curvature. Generalized Lanczos uses Hessian-vector products. It can miss negative curvature outside its subspace. |
| Smooth, nonlinear constraints | [`sqp`](src/designoptpy/point/methods/sequential_quadratic_programming.py), [`slp`](src/designoptpy/point/methods/sequential_linear_programming.py), [`augmented-lagrangian`](src/designoptpy/point/methods/augmented_lagrangian.py) | SQP converges fast near a solution. SLP moves through infeasible designs, so it recovers from an infeasible start. The augmented Lagrangian updates multipliers and checks all Karush-Kuhn-Tucker (KKT) conditions. |
| Feasible start, inequalities only | [`feasible-directions`](src/designoptpy/point/methods/feasible_directions.py) | Find a feasible descent direction by linear programming. Topkis–Veinott uses slack to include inactive constraints. |
| Smooth nonlinear constraints | [`interior-point`](src/designoptpy/point/methods/interior_point.py) | Follow a logarithmic barrier toward active constraints. Check primal feasibility, stationarity and complementarity. |
| Competing objective and feasibility goals | [`filter-sqp`](src/designoptpy/point/methods/filter_sqp.py) | Use a filter to accept a step that improves either measure. Restore feasibility if the local model fails. |
| Constraints with an invertible block of derivatives | [`generalized-reduced-gradient`](src/designoptpy/point/methods/generalized_reduced_gradient.py) | Move the independent variables, then solve for the dependent variables with Newton corrections. |
| Nonlinear constraints and uncertain curvature | [`trust-region-sqp`](src/designoptpy/point/methods/trust_region_sqp.py) | Split the trust-region step into a constraint correction and a tangential descent step. |
| Many active constraints | [`reduced-hessian-sqp`](src/designoptpy/point/methods/reduced_hessian_sqp.py) | Estimate curvature in the free directions of the working set. Dense basis solves limit the problem size. |
| Nonlinear constraints without derivatives | [`cobyqa`](src/designoptpy/point/methods/cobyqa.py) | Interpolate the objective and each constraint with quadratics. Respect the bounds at every evaluation. |
| Mainly linear constraints | [`gradient-projection`](src/designoptpy/point/methods/gradient_projection.py) | Project onto the active constraints. Check multipliers and verify that no feasible descent remains. |
| Many inequality constraints, finite box, structural sizing | [`mma`](src/designoptpy/point/methods/method_of_moving_asymptotes.py) | The method of moving asymptotes solves a separable convex model. Conservative iterations check each trial against a reciprocal or quadratic model. |
| Constraints through a merit function | [`penalty_barrier`](src/designoptpy/point/methods/penalty_barrier.py) (call it directly) | Penalty or barrier continuation around any base optimizer. |
| Smooth objective without derivatives | [`powell-conjugate-directions`](src/designoptpy/point/methods/powell_conjugate_directions.py) | Minimize along lines and update the directions from the net movement. |
| Smooth objective without bounds or derivatives | [`uobyqa`](src/designoptpy/point/methods/uobyqa.py), [`newuoa`](src/designoptpy/point/methods/newuoa.py) | UOBYQA fits a complete quadratic for small problems. NEWUOA uses fewer samples by default and keeps curvature that the new samples cannot determine. |
| Smooth objective with box bounds and no derivatives | [`bobyqa`](src/designoptpy/point/methods/bobyqa.py) | Keep all samples inside the box. Each free coordinate needs room for twice the initial radius. |
| General constraints without derivatives | [`cobyla`](src/designoptpy/point/methods/cobyla.py) | Fit linear models on a simplex. Reduce predicted violation first, then improve the objective without increasing that violation. |
| Linear constraints without derivatives | [`lincoa`](src/designoptpy/point/methods/lincoa.py) | Start at a feasible design. Trust steps stay feasible. The objective must also accept samples outside the linear constraints during initialization and geometry repair. |
| Variables that move on different scales | [`subplex`](src/designoptpy/point/methods/subplex.py) | Apply Nelder–Mead in smaller groups and regroup the variables after each cycle. |
| Small fluctuations hide the trend | [`implicit-filtering`](src/designoptpy/point/methods/implicit_filtering.py) | Start with a wide stencil and decrease its scale to resolve finer changes. |
| Nonsmooth or noisy objective, few variables | [`nelder-mead`](src/designoptpy/point/methods/nelder_mead.py), [`pattern-search`](src/designoptpy/point/methods/pattern_search.py), [`covariance-matrix-adaptation`](src/designoptpy/point/methods/covariance_matrix_adaptation.py) | No derivatives. Pattern search can vary the poll directions on a mesh and use a progressive barrier for constraints. The covariance matrix adaptation evolution strategy (CMA-ES) can restart with different population sizes. Diagonal adaptation reduces cost but cannot learn correlations. |
| Convex objectives and inequalities with integer decisions | [`nonlinear-branch-and-bound`](src/designoptpy/point/methods/nonlinear_branch_and_bound.py), [`outer-approximation`](src/designoptpy/point/methods/outer_approximation.py) | Branch on fractional values or refine a linear master with tangent cuts. Both methods need exact derivatives and an explicit convexity assumption to certify a gap. |
| Nonconvex problems on a finite box | [`spatial-branch-and-bound`](src/designoptpy/point/methods/spatial_branch_and_bound.py) | Enclose the curvature on each box with interval Hessians. Sampled curvature gives estimates only. |
| Several local minima, or integer variables | [`differential-evolution`](src/designoptpy/point/methods/differential_evolution.py), [`particle-swarm`](src/designoptpy/point/methods/particle_swarm.py), [`genetic-algorithm`](src/designoptpy/point/methods/genetic_algorithm.py), `scipy-differential-evolution` | Adapt the differential evolution strategy or combine Laplace crossover with power mutation for mixed-integer designs. |
| Several basins in a low-dimensional continuous box | [`simplicial-homology`](src/designoptpy/point/methods/simplicial_homology_global_optimization.py) | Refine a triangulated grid and search locally from vertices that beat every neighbor. A stable count can hide changes in location. |
| Finite box, possibly many minima | [`dividing-rectangles`](src/designoptpy/point/methods/dividing_rectangles.py) | DIRECT divides promising boxes. DIRECT-L favors local search. A verified global gap needs a valid Lipschitz constant. |
| Occasional uphill steps can escape a local minimum | [`simulated-annealing`](src/designoptpy/point/methods/simulated_annealing.py) | Cool the search, reheat it and optionally refine new best designs with a local solver. |
| Smooth cost with several minima in a continuous box | [`stogo`](src/designoptpy/point/methods/stogo.py) | Run local searches from random starts. Sampled gradients guide box splits but cannot certify a global minimum. |
| Several basins with accessible local minima | [`basin-hopping`](src/designoptpy/point/methods/basin_hopping.py) | Compare locally minimized endpoints. The acceptance test can move to a higher basin. |
| Several starting designs | [`multistart`](src/designoptpy/point/methods/multistart.py) | Run a local search from each sample or filter nearby starts with single linkage or scatter search. |
| Population search with occasional large changes | [`esch`](src/designoptpy/point/methods/esch.py) | Cross parents at one position. Replace selected coordinates with bounded Cauchy draws. Keep the best parents and offspring. |
| A simple population search with a small memory cost | [`controlled-random-search`](src/designoptpy/point/methods/controlled_random_search.py) | Reflect a simplex. If reflection fails, mutate the trial around the best design. |
| Constraints restrict a small part of a finite box | [`stochastic-ranking-evolution-strategy`](src/designoptpy/point/methods/stochastic_ranking_evolution_strategy.py) | Alternate objective and violation comparisons at random. The improved strategy adds differential steps. |
| Search with a Gaussian distribution | [`natural-evolution-strategy`](src/designoptpy/point/methods/natural_evolution_strategy.py) | Learn rotations with a full covariance matrix or update coordinate scales separately. |
| Coordinate moves and occasional fresh starts | [`artificial-bee-colony`](src/designoptpy/point/methods/artificial_bee_colony.py) | Allocate visits by fitness and replace exhausted sources with scouts. |
| Several promising regions in a continuous box | [`ant-colony`](src/designoptpy/point/methods/ant_colony.py) | Sample Gaussian distributions around ranked designs. Nearby archive members determine their widths. |
| Expensive model, few evaluations | [`bayesian`](src/designoptpy/point/methods/bayesian_optimization.py) | A Gaussian-process surrogate chooses each new design. Each design is evaluated once by default. |
| Expensive deterministic response | [`radial-basis`](src/designoptpy/point/methods/radial_basis_optimization.py) | Balance a low predicted value against distance from past observations. Inspect leave-one-out errors to judge the fit. |
| Low values cluster in regions of the box | [`tree-parzen`](src/designoptpy/point/methods/tree_parzen_estimator.py) | Fit separate densities to lower and higher merits. Sample where their ratio favors lower merits. |
| Expensive response with jumps | [`random-forest`](src/designoptpy/point/methods/random_forest_optimization.py) | Use disagreement between regression trees to estimate expected improvement. Periodic random trials explore beyond the model. |
| Cheaper approximations at lower resources | [`successive-halving`](src/designoptpy/point/methods/successive_halving.py) | Supply a [`MultiFidelityProblem`](src/designoptpy/point/multi_fidelity.py). Hyperband varies how many designs start at each resource. |
| Several expensive objectives | [`multiobjective-bayesian`](src/designoptpy/point/methods/multiobjective_bayesian_optimization.py) | Vary objective weights with ParEGO or maximize expected hypervolume improvement. The latter uses exact integration for two objectives. |
| Two or more objectives | [`pareto-search`](src/designoptpy/point/methods/pareto_search.py) | Use crowding, estimate the front geometry, spread survivors along reference directions or focus on aspiration points. The [multi-objective functions](src/designoptpy/point/methods/multiobjective.py) measure the volume each design contributes. |
| Keep a fixed mating archive | [`strength-pareto-evolution`](src/designoptpy/point/methods/strength_pareto_evolution.py) | Rank by dominance strength and density. Remove crowded designs one at a time. |
| Choose one survivor to remove per new child | [`hypervolume-evolution`](src/designoptpy/point/methods/hypervolume_evolution.py) | Compare the volume lost by removing each member of the worst front. Exact volume is the default. |
| Tradeoffs across a range of objective weights | [`decomposition-evolution`](src/designoptpy/point/methods/decomposition_evolution.py) | Solve neighboring weighted problems together. Compare a child with its neighbors using the updated ideal point. |
| Tradeoffs with local constrained solvers | [`scalarized-pareto-front`](src/designoptpy/point/methods/scalarized_pareto_front.py) | Estimate the range of each objective and vary limits, weights or boundary intersections. Inspect the evidence for each subproblem. |
| A sweep of generated or supplied designs | [`sampling`](src/designoptpy/point/methods/sampling_optimization.py) | Keeps the best feasible sample. Use it as a baseline, or to evaluate a fixed list of designs. |
| Solve a square system of equations | [`powell-hybrid`](src/designoptpy/point/methods/powell_hybrid.py), [`broyden`](src/designoptpy/point/methods/broyden.py) | Supply an [`EquationProblem`](src/designoptpy/point/equations.py). Only a small residual counts as a root. |
| Smooth cost plus a term with a known proximal operator | [`proximal-gradient`](src/designoptpy/point/methods/proximal_gradient.py) | Supply both terms in a [`CompositeProblem`](src/designoptpy/point/composite.py). Include any bounds in the proximal operator. |
| Average loss over many samples | [`stochastic-gradient`](src/designoptpy/point/methods/stochastic_gradient.py) | Provide per-sample losses and gradients in a [`StochasticProblem`](src/designoptpy/point/stochastic.py). The final check uses the full gradient by default. |
| Fit residuals inside bounds | [`trust-region-reflective`](src/designoptpy/point/methods/trust_region_reflective.py), [`dogbox`](src/designoptpy/point/methods/dogbox.py) | Reflective steps approach a bound from the interior. Dogbox uses a rectangular region and can land on the bound. Both support robust losses. |
| Fit residuals to data | [`gauss-newton`](src/designoptpy/point/methods/gauss_newton.py), [`levenberg-marquardt`](src/designoptpy/point/methods/levenberg_marquardt.py) | Supply the residual vector in a [`LeastSquaresProblem`](src/designoptpy/point/least_squares.py). A robust loss reduces the influence of outliers. Levenberg–Marquardt damps the step when Gauss–Newton overshoots. |

The population methods, `stogo`, `dividing-rectangles`, `simulated-annealing`, `multistart`, `powell-conjugate-directions`, `bobyqa`, `implicit-filtering`, `subplex`, `nelder-mead`, `covariance-matrix-adaptation`, `pattern-search`, `pareto-search`, `bayesian`, `simplicial-homology`, `radial-basis`, `tree-parzen`, `random-forest`, `successive-halving`, `multiobjective-bayesian`, `mma`, `spatial-branch-and-bound`, and `sampling` with generated designs need a finite box.
Only `differential-evolution`, `particle-swarm`, `genetic-algorithm`, `scipy-differential-evolution`, `sampling`, `esch`, `controlled-random-search`, `artificial-bee-colony`, `pareto-search`, `strength-pareto-evolution`, `hypervolume-evolution`, `decomposition-evolution`, `tree-parzen`, `random-forest`, `multiobjective-bayesian`, `branch-and-bound`, `nonlinear-branch-and-bound`, `outer-approximation`, and `spatial-branch-and-bound` accept `integer_variables`.
The nonlinear branching and outer approximation methods require finite integer bounds within ±2⁵³.

For a single tradeoff, [goal attainment and minimax](src/designoptpy/point/methods/goal_attainment.py) turn objective targets into smooth constraints when the objectives are smooth.
Use [normal boundary intersection](src/designoptpy/point/methods/normal_boundary_intersection.py) to explore lines from the individual minima. An intersection can be dominated by another observed design.

The SciPy adapters take their options records from the adapters module:

```python
from designoptpy.point.adapters import ScipyMinimizeOptions

result = solve(problem, "scipy-minimize", options=ScipyMinimizeOptions(method="Nelder-Mead"))
print(result.status, np.round(result.point, 4))  # converged [1. 1.]
```

`list_solvers()` and `describe_solver("mma")` show the bundled solvers without running one.
`solve` also accepts a custom `SolverSpec`, or any callable that takes the problem and returns a result.

## Read the result

Each scalar solver returns an [`OptimizationResult`](src/designoptpy/point/results.py) with the same signals: `status`, `success`, `feasible`, `constraint_violation`, `counts`, `elapsed_seconds`, and `history`.
`OptimizationResult` defines each field, and `OptimizationStatus` defines each status.
A stop rule, such as a small objective change, is kept apart from the convergence test.
A slow run therefore reports `STALLED`, not `CONVERGED`.

## Shape the run with `solve`

Each workflow option of `solve` adds a policy around a named solver. All are off by default.
The [`solve` docstring](src/designoptpy/point/workflow_dispatch.py) defines them.

| Option | Use it when |
| --- | --- |
| `log_evaluations=True` | You want every objective and constraint call, with its designs and values. |
| `feasible_start=FeasibleStartOptions()` | The start violates a constraint. A phase-one search first minimizes the violation. |
| `return_best_feasible=True` | The final design can be infeasible, or worse than an earlier feasible iterate. |
| `refinement="scipy-minimize"` | A global search should hand its best design to a local solver. |
| `return_constraint_tolerance=t` | The returned design must meet a stricter tolerance than the search used. |
| `constraint_backoff=d` | The design needs a margin inside each inequality and bound. |

`OptimizationProblem(..., evaluation_budget=EvaluationBudget(total=n))` caps the callback rows of a whole call.
The cap includes derivatives, start repair, and the final feasibility check.

When evaluation cost varies, [`MultiFidelityProblem`](src/designoptpy/point/multi_fidelity.py) accepts a separate `resource_budget`.
Each promotion charges the full resource requested for the new evaluation.

## More entry points

| Task | Entry point | When and why |
| --- | --- | --- |
| Linear programs | [`simplex`](src/designoptpy/point/methods/simplex.py), [`solve_linear_interior_point`](src/designoptpy/point/methods/linear_program.py), [`solve_linear_highs`](src/designoptpy/point/methods/linear_program.py) | The HiGHS adapter is Python only. Choose the native interior-point method for primal-dual steps or simplex for pivot tableaux. Pass the previous `basis` as `warm_start` after changing bounds. |
| Mixed-integer linear programs | [`branch_and_bound`](src/designoptpy/point/methods/branch_and_bound.py) | Declare `integer_variables` on a `LinearProgram`. Choose best-bound or depth-first search. Enable `cuts="gomory"` to tighten relaxations. |
| Conic constraints | [`solve_conic_program`](src/designoptpy/point/methods/conic_interior_point.py) | In a [`ConicProgram`](src/designoptpy/point/program_models.py), group slack rows into nonnegative, second-order or positive semidefinite cones. Supply equalities separately. |
| Linear least squares | [`nonnegative_least_squares` and `bounded_least_squares`](src/designoptpy/point/methods/linear_least_squares.py) | Fit a linear model with sign or interval restrictions. The solver checks the gradient signs at the bounds. |
| Convex quadratic programs | `solve_quadratic_program` | Use the default active set, [`interior-point`](src/designoptpy/point/methods/quadratic_interior_point.py) for predictor and corrector steps, or [`admm`](src/designoptpy/point/methods/admm.py) for repeated solves with the same factors. |
| Programs given as callbacks | `optimization_linear_programming`, `optimization_quadratic_programming`, [`designoptpy.point.coefficients`](src/designoptpy/point/coefficients.py) | Recover the coefficients by probing the callbacks, validate them, and solve. `extract_program_coefficients_symbolic` gives exact coefficients with SymPy. |
| Mapped workflows | `optimize_quantities_of_interest`, `optimize_performance_score`, `optimize_quantities_of_interest_pareto` | Optimize quantities derived from a bottom-up requirement mapping. Objectives and constraints share one cached model response. |
| Finite differences | `finite_difference_gradient`, `finite_difference_jacobian`, `finite_difference_hessian` | The bound-aware stencils of every gradient-based solver. [`differentiation.py`](src/designoptpy/point/differentiation.py) explains the step choice. |
| Matrix-free curvature | `hessian_vector_product` | Apply a Hessian to one direction with a callback or with gradient probes inside the bounds. |
| Curvature on a box | [`Interval` and `hessian_eigenvalue_bounds`](src/designoptpy/point/intervals.py) | Enclose the Hessian entries across the box to bound its eigenvalues. `estimate_hessian_bounds` samples only the center. |
| Symmetric linear systems | [`bunch_kaufman`](src/designoptpy/point/factorization.py) | Solve for several right-hand sides and count the positive, negative, and zero eigenvalues from one factorization. |
| Line searches | [`strong_wolfe_search`, `approximate_wolfe_search`](src/designoptpy/point/line_search.py) | Use the slope at each trial to decide when to stop. The result distinguishes Wolfe acceptance from sufficient decrease at a bound. |
| Constrained stationarity | `verify_constrained_stationarity` | Test first-order stationarity of any design, with its active constraints and bounds. |
| Benchmarks | [`designoptpy.point.benchmarks`](src/designoptpy/point/benchmarks.py) | Compare a solution with a published minimum, check active constraints, or measure how well an archive covers a known Pareto front. |

## Learn more

- [`plot_wolfe_conditions(search)`](src/designoptpy/point/plotting/gradient.py) compares each retained trial with the objective and slope limits.
- The [comparison lessons](../../examples/optimization_algorithms/comparisons/README.md) compare gradient, constrained, and population methods on problems with known minima.
- [`inspect_optimization_decisions.py`](../../examples/optimization_algorithms/comparisons/inspect_optimization_decisions.py) prints the decisions of nine methods.
- [`point_progress_views.py`](../../examples/optimization_algorithms/comparisons/point_progress_views.py) and [`population_progress_views.py`](../../examples/optimization_algorithms/comparisons/population_progress_views.py) replay searches in every progress view.
- [`programming_solver_demos.py`](../../examples/optimization_algorithms/comparisons/programming_solver_demos.py) solves linear, quadratic, SLP, SQP, and MMA problems with hand-derived solutions.
- [`tutorial_06_point_optimization.py`](../../examples/tutorials/tutorial_06_point_optimization.py) minimizes a distance, then a performance score, with one point solver.
- Each method module explains its theory. For example, `help(designoptpy.point.methods.quasi_newton)` shows the quasi-Newton method.

## License

MIT or Apache-2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
