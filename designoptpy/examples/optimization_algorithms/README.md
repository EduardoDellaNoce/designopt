# Optimization algorithms

Start with one question. If the slope tells you which way to move, why does it take so many steps to reach the bottom?

Run a lesson from `designoptpy`. Each file defines its own problem.

```shell
uv run python examples/optimization_algorithms/tier_01_first_steps/steepest_descent.py
```

Open `run()` to see the problem, options and solver call. Follow the explanation helpers to inspect a step.
For a recorded design path, open `matrix.png` or move the matrix slider. Each row keeps the same vertical variable.
The diagonal shows its history. Each other column pairs it with the variable on the horizontal axis.

Use `--no-gif` to skip replay files and keep sliders. Use `--static` for stills only.
In Python, pass `save_gifs=False` or `animate=False` to lessons with replay controls.

Choose a tier by the question you want to answer. Each lesson runs on its own.
To try several methods on one problem, open the [comparisons](comparisons/README.md).

| How do I take a step? | How do I handle constraints or limited information? | How do I choose among competing designs? |
| --- | --- | --- |
| [01 First steps](#tier-01-first-steps) | [06 Bounds and feasible directions](#tier-06-bounds-and-feasible-directions) | [11 Global search](#tier-11-global-search) |
| [02 Gradient methods](#tier-02-gradient-methods) | [07 Mathematical programs](#tier-07-mathematical-programs) | [12 Population methods](#tier-12-population-methods) |
| [03 Searching without derivatives](#tier-03-searching-without-derivatives) | [08 Nonlinear constraints](#tier-08-nonlinear-constraints) | [13 Multiple objectives](#tier-13-multiple-objectives) |
| [04 Controlling the step](#tier-04-controlling-the-step) | [09 Derivative-free models and meshes](#tier-09-derivative-free-models-and-meshes) | [14 Expensive evaluations](#tier-14-expensive-evaluations) |
| [05 Fitting and solving equations](#tier-05-fitting-and-solving-equations) | [10 Stochastic updates and proximal steps](#tier-10-stochastic-updates-and-proximal-steps) | [15 Integer and conic programs](#tier-15-integer-and-conic-programs) |

## Tier 01. First steps

[Steepest descent](tier_01_first_steps/steepest_descent.py) follows the negative gradient.
Look at the first turn in `progress.png`. Then open `line_search.png` to see why the solver stopped there.
Explore [five line searches](line_searches/README.md) to see how each chooses a step along this same direction.

## Tier 02. Gradient methods

Each method starts at the same place on the same bowl. Predict the second move before running the script.

| Lesson | Question to investigate |
| --- | --- |
| [Conjugate gradient](tier_02_gradient_methods/conjugate_gradient.py) | How does the previous direction change the second move? |
| [Modified Newton](tier_02_gradient_methods/modified_newton.py) | Why does one step solve the bowl? What changes when the valley bends? |
| [Quasi-Newton](tier_02_gradient_methods/quasi_newton.py) | What can two gradients tell us about the curvature between them? Review [the strong Wolfe test](line_searches/more_thuente.py). |

The Newton and quasi-Newton figures follow the complete run in the Rosenbrock valley.
In `directions.png`, the upper panel shows the last step. The lower panel shows the path.
In `gradient_norm.png`, compare the gradient at each step start with the accepted step length.

Companion exercises. Compare [two curvature updates](tier_02_gradient_methods/quasi_newton_updates.py)
after the same step. Then see how a [restart](tier_02_gradient_methods/conjugate_gradient_restarts.py)
changes a conjugate direction.

## Tier 03. Searching without derivatives

| Lesson | Question to investigate |
| --- | --- |
| [Pattern search](tier_03_direct_search/pattern_search.py) | Which neighbor wins the first poll? |
| [Nelder–Mead](tier_03_direct_search/nelder_mead.py) | When is it worth going beyond a reflection? |
| [Powell conjugate directions](tier_03_direct_search/powell_conjugate_directions.py) | How does a sweep give Powell a better direction? Revisit [Brent](line_searches/brent.py) for the step length. |
| [Subplex](tier_03_direct_search/subplex.py) | How does the last displacement reorder the variables? |

## Tier 04. Controlling the step

| Lesson | Question to investigate |
| --- | --- |
| [Limited-memory BFGS](tier_04_step_control/limited_memory_bfgs.py) | What can one saved step tell us about the next direction? Review [Armijo backtracking](line_searches/armijo.py). |
| [Truncated Newton](tier_04_step_control/truncated_newton.py) | What does negative curvature do to the inner solve? Review [Armijo backtracking](line_searches/armijo.py). |
| [Steihaug trust region](tier_04_step_control/trust_region.py) | How does the ratio of actual to predicted decrease change the radius? |
| [Dogleg](tier_04_step_control/trust_region_dogleg.py) | Where does the path to the Newton step meet the boundary? |
| [Symmetric rank-one update](tier_04_step_control/trust_region_sr1.py) | What can a rejected trial teach a symmetric rank-one update? |
| [Lanczos](tier_04_step_control/trust_region_lanczos.py) | What curvature can a reduced model miss? |

## Tier 05. Fitting and solving equations

| Lesson | Question to investigate |
| --- | --- |
| [Nonnegative least squares](tier_05_fitting_and_equations/nonnegative_least_squares.py) | Which coefficient should enter the fit first? |
| [Bounded least squares](tier_05_fitting_and_equations/bounded_least_squares.py) | Why does limiting one coefficient change another? |
| [Gauss–Newton](tier_05_fitting_and_equations/gauss_newton.py) | Why shorten a step from a linearized fit? |
| [Levenberg–Marquardt](tier_05_fitting_and_equations/levenberg_marquardt.py) | How does damping reduce an overambitious step? |
| [Dogbox](tier_05_fitting_and_equations/dogbox.py) | What can move after a variable reaches its bound? |
| [Reflective trust region](tier_05_fitting_and_equations/trust_region_reflective.py) | When does reflection help the fit? |
| [Powell hybrid](tier_05_fitting_and_equations/powell_hybrid.py) | Does a stationary residual imply a root? |
| [Broyden](tier_05_fitting_and_equations/broyden.py) | Why do two updates predict different roots? |

Companion exercise. See how [Huber loss](tier_05_fitting_and_equations/robust_fit.py)
limits the effect of one shifted observation on a fitted line.

## Tier 06. Bounds and feasible directions

| Lesson | Question to investigate |
| --- | --- |
| [Spectral projected gradient](tier_06_feasible_directions/spectral_projected_gradient.py) | Why accept a temporary increase in cost? |
| [Gradient projection](tier_06_feasible_directions/gradient_projection.py) | Which constraint limits the step? |
| [Feasible directions](tier_06_feasible_directions/feasible_directions.py) | How can a constraint with slack influence the direction? |

## Tier 07. Mathematical programs

| Lesson | Question to investigate |
| --- | --- |
| [Simplex](tier_07_mathematical_programs/simplex.py) | How does the dual simplex reassign hours after a bound changes? |
| [Active set](tier_07_mathematical_programs/active_set.py) | Which variables can still move after a step reaches a bound? |
| [Quadratic interior point](tier_07_mathematical_programs/quadratic_interior_point.py) | What does the corrector add to the first step? |
| [Alternating direction method of multipliers](tier_07_mathematical_programs/admm.py) | Why can polishing improve the answer while raising the cost? |

## Tier 08. Nonlinear constraints

| Lesson | Question to investigate |
| --- | --- |
| [Penalty](tier_08_nonlinear_constraints/penalty.py) | Why can the cheapest point violate the constraint? |
| [Log barrier](tier_08_nonlinear_constraints/barrier.py) | What keeps the solution away from an active bound? |
| [Augmented Lagrangian](tier_08_nonlinear_constraints/augmented_lagrangian.py) | How can the next solve use the previous constraint violation? |
| [Interior point](tier_08_nonlinear_constraints/interior_point.py) | Why do full steps stop short of the bound? |
| [Sequential linear programming](tier_08_nonlinear_constraints/sequential_linear_programming.py) | How reliable is a linear approximation to a disk? |
| [Method of moving asymptotes](tier_08_nonlinear_constraints/method_of_moving_asymptotes.py) | Why do the asymptotes move closer after a reversal? |
| [Conservative moving asymptotes](tier_08_nonlinear_constraints/conservative_mma.py) | When does the model need a second try? |
| [Generalized reduced gradient](tier_08_nonlinear_constraints/generalized_reduced_gradient.py) | How does a Newton correction restore feasibility? |
| [Sequential quadratic programming (SQP)](tier_08_nonlinear_constraints/sequential_quadratic_programming.py) | Why does the first quadratic step stop short? |
| [Reduced-Hessian SQP](tier_08_nonlinear_constraints/reduced_hessian_sqp.py) | How do two slopes reveal curvature along a feasible line? |
| [Trust-region SQP](tier_08_nonlinear_constraints/trust_region_sqp.py) | Which part of the step reduces the violation? |
| [Filter SQP](tier_08_nonlinear_constraints/filter_sqp.py) | When can the filter reject a cheaper trial? |

Companion exercise. Compare [reciprocal and quadratic models](tier_08_nonlinear_constraints/quadratic_approximation.py)
with the same initial slope. Why do the first steps differ?

## Tier 09. Derivative-free models and meshes

| Lesson | Question to investigate |
| --- | --- |
| [COBYLA](tier_09_derivative_free_models/cobyla.py) | How do linear approximations guide a trial? |
| [UOBYQA](tier_09_derivative_free_models/uobyqa.py) | Why does mixed curvature require a sixth sample? |
| [NEWUOA](tier_09_derivative_free_models/newuoa.py) | Which curvature survives when a sample leaves the model? |
| [BOBYQA](tier_09_derivative_free_models/bobyqa.py) | How can a step keep moving along a bound? |
| [LINCOA](tier_09_derivative_free_models/lincoa.py) | Why sample outside a linear constraint? |
| [COBYQA](tier_09_derivative_free_models/cobyqa.py) | How does a quadratic model correct a tangent step? |
| [Orthogonal mesh adaptive direct search](tier_09_derivative_free_models/mesh_adaptive_search.py) | How does a finer mesh change the poll directions? |
| [Lower triangular mesh adaptive direct search](tier_09_derivative_free_models/ltmads.py) | Can a random basis find a valley between the axes? |
| [Implicit filtering](tier_09_derivative_free_models/implicit_filtering.py) | When should the sample spacing shrink? |

## Tier 10. Stochastic updates and proximal steps

| Lesson | Question to investigate |
| --- | --- |
| [Stochastic gradient](tier_10_stochastic_and_proximal/stochastic_gradient.py) | Why does the average training loss differ from the final loss? |
| [Momentum](tier_10_stochastic_and_proximal/momentum.py) | How does a previous step carry the design past its target? |
| [Nesterov momentum](tier_10_stochastic_and_proximal/nesterov.py) | Where does the method sample the next gradient? |
| [AdaGrad](tier_10_stochastic_and_proximal/adagrad.py) | Why does the second update shrink? |
| [RMSProp](tier_10_stochastic_and_proximal/rmsprop.py) | How can a step exceed the learning rate? |
| [Adam](tier_10_stochastic_and_proximal/adam.py) | Why correct both averages for their initial zeros? |
| [AMSGrad](tier_10_stochastic_and_proximal/amsgrad.py) | What happens after a large squared gradient? |
| [Proximal gradient](tier_10_stochastic_and_proximal/proximal_gradient.py) | Why does one coordinate become exactly zero? |
| [Fast iterative shrinkage-thresholding (FISTA)](tier_10_stochastic_and_proximal/fista.py) | How does a restart change the step after an overshoot? |

## Tier 11. Global search

| Lesson | Question to investigate |
| --- | --- |
| [Direct sampling](tier_11_global_search/sampling_optimization.py) | How much does one batch of samples tell us? |
| [Multistart](tier_11_global_search/multistart.py) | Which samples launch a local search? |
| [Simulated annealing](tier_11_global_search/simulated_annealing.py) | How does reheating change the chance of moving uphill? |
| [Basin hopping](tier_11_global_search/basin_hopping.py) | Can the search accept a higher minimum and keep the lower one? |
| [Dividing rectangles (DIRECT)](tier_11_global_search/dividing_rectangles.py) | Which boxes deserve a closer look? |
| [Simplicial homology](tier_11_global_search/simplicial_homology_global_optimization.py) | How does a finer triangulation change the local starts? |
| [StoGO](tier_11_global_search/stogo.py) | Can one random start change which box splits next? |

## Tier 12. Population methods

| Lesson | Question to investigate |
| --- | --- |
| [Genetic algorithm](tier_12_population_methods/genetic_algorithm.py) | Why can the runner-up become the first parent? |
| [Differential evolution](tier_12_population_methods/differential_evolution.py) | When can the difference between two designs displace a third? |
| [Particle swarm](tier_12_population_methods/particle_swarm.py) | Why does a particle stop short of the leader? |
| [Controlled random search](tier_12_population_methods/controlled_random_search.py) | What can a rejected reflection teach the next trial? |
| [Ant colony](tier_12_population_methods/ant_colony.py) | How does an ant choose where to sample? |
| [Artificial bee colony](tier_12_population_methods/artificial_bee_colony.py) | Why abandon the best food source? |
| [Covariance matrix adaptation](tier_12_population_methods/covariance_matrix_adaptation.py) | How do covariance and restarts change the search? |
| [Natural evolution strategy](tier_12_population_methods/natural_evolution_strategy.py) | How can the same ranks change two distributions differently? |
| [Stochastic ranking evolution strategy](tier_12_population_methods/stochastic_ranking_evolution_strategy.py) | Why can an infeasible design become the first parent? |
| [ESCH](tier_12_population_methods/esch.py) | Can one Cauchy mutation beat both parents? |

Companion exercise. Trace [mixed-integer operators](tier_12_population_methods/mixed_integer_operators.py)
through crossover and mutation. When does the coordinate become an integer?

## Tier 13. Multiple objectives

| Lesson | Question to investigate |
| --- | --- |
| [Weighted sum](tier_13_multiple_objectives/scalarization.py) | Which compromise does a weighted sum select? |
| [Scalarized Pareto front](tier_13_multiple_objectives/scalarized_pareto_front.py) | How do three scalarizations choose different points? |
| [Goal attainment](tier_13_multiple_objectives/goal_attainment.py) | How does a goal change the minimax solution? |
| [Normal boundary intersection](tier_13_multiple_objectives/normal_boundary_intersection.py) | Can an intersection produce a dominated design? |
| [Nondominated sorting (NSGA-II)](tier_13_multiple_objectives/pareto_search.py) | How close is the archive to the known Pareto front? |
| [Reference directions (NSGA-III)](tier_13_multiple_objectives/pareto_survival.py) | How do three survival rules fill the last five places? |
| [Adaptive geometry](tier_13_multiple_objectives/adaptive_geometry.py) | How does a new neighbor change a survival score? |
| [Strength Pareto evolution](tier_13_multiple_objectives/strength_pareto_evolution.py) | Why update neighbor distances after removing a design? |
| [Hypervolume evolution](tier_13_multiple_objectives/hypervolume_evolution.py) | Why measure just one front at a time? |
| [Decomposition evolution](tier_13_multiple_objectives/decomposition_evolution.py) | Can one child win two subproblems? |

## Tier 14. Expensive evaluations

| Lesson | Question to investigate |
| --- | --- |
| [Radial basis search](tier_14_expensive_evaluations/radial_basis_optimization.py) | Why pass over the lowest predicted merit? |
| [Random forest search](tier_14_expensive_evaluations/random_forest_optimization.py) | Why can disagreement between trees favor a trial? |
| [Tree-structured Parzen estimator](tier_14_expensive_evaluations/tree_parzen_estimator.py) | What makes a probability ratio useful for ranking trials? |
| [Successive halving](tier_14_expensive_evaluations/successive_halving.py) | How can a small budget reverse the ranking? |
| [Bayesian optimization](tier_14_expensive_evaluations/bayesian_optimization.py) | Is the most likely improvement also the largest expected gain? |
| [Bayesian feasibility search](tier_14_expensive_evaluations/bayesian_feasibility_search.py) | How does predicted feasibility affect the next evaluation? |
| [ParEGO](tier_14_expensive_evaluations/parego.py) | How can one model search for several tradeoffs? |
| [Multi-objective Bayesian optimization](tier_14_expensive_evaluations/multiobjective_bayesian_optimization.py) | How does the measured gain compare with its prediction? |

## Tier 15. Integer and conic programs

| Lesson | Question to investigate |
| --- | --- |
| [Branch and bound](tier_15_integer_and_conic/branch_and_bound.py) | Can a single cut prove optimality at the root? |
| [Nonlinear branch and bound](tier_15_integer_and_conic/nonlinear_branch_and_bound.py) | Why check another branch after finding the best integer design? |
| [Outer approximation](tier_15_integer_and_conic/outer_approximation.py) | How does a tangent cut change the next integer choice? |
| [Spatial branch and bound](tier_15_integer_and_conic/spatial_branch_and_bound.py) | Why split another box after finding a low cost? |
| [Conic interior point](tier_15_integer_and_conic/conic_interior_point.py) | What proves that a circle covering three points is the smallest possible? |

## Experiment

Open a Python prompt in `designoptpy`. Check the first two designs without drawing any figures.

```python
from examples.optimization_algorithms.tier_01_first_steps import steepest_descent

result = steepest_descent.run(results_folder=None, show_figures=False)
for step in result.history[:2]:
    print(step.point, step.objective_value)
```

[Choose how to save and display results](../README.md#run-a-script).

## Compare methods

[Compare gradient directions](comparisons/point_gradient_search.py) in a Rosenbrock valley,
or [watch populations change](comparisons/population_progress_views.py) one stage at a time.
The [comparison index](comparisons/README.md) lists the problems and the decisions you can inspect.
The [point optimization tutorial](../tutorials/tutorial_06_point_optimization.py) also introduces the SciPy adapters.
