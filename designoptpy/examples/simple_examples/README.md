# Simple examples: learn with mathematical problems

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Physical applications](../application_examples/README.md)

These examples use spheres, ellipses, analytical functions, and generated data instead of a physical model.
Each one has a known answer or an exact check, so you can see whether a method worked and why it can fail.
Each script states its problem, method, and limits in its module docstring.
How to run a script, and what a run saves, is in the [examples README](../README.md#run-a-script).

## First steps

| Script | What it shows |
| --- | --- |
| [solution_space_sphere.py](solution_space_sphere.py) | The shortest complete box search, with an independent validation purity and its Wilson interval. Start here after tutorials 01 and 02. |
| [point_optimization.py](point_optimization.py) | Local, sequential (pattern search, then SLSQP), and mixed-integer genetic searches on formula-based problems. |
| [Optimization algorithms](../optimization_algorithms/README.md) | Start with steepest descent, then compare gradient directions on the same bowl. |
| [inspect_optimization_decisions.py](inspect_optimization_decisions.py) | The decisions inside nine methods: trust regions, curvature updates, simplex moves, population stages, and Bayesian acquisitions. |
| [geometric_models.py](geometric_models.py) | Ellipse scores and distances that the other lessons use as requirement measures. |

## Point-optimization lessons

These lessons compare methods on problems whose minima follow from a short derivation, and check every returned design again.
Read [steepest_descent.py](../optimization_algorithms/tier_01_first_steps/steepest_descent.py) first.

| Script | What it shows |
| --- | --- |
| [point_gradient_search.py](point_gradient_search.py) | Steepest descent, conjugate gradient, quasi-Newton, and modified Newton in the narrow Rosenbrock valley. |
| [quasi_newton_updates.py](quasi_newton_updates.py) | How two inverse Hessian estimates can reproduce the same step and predict different steps for another gradient change. |
| [conjugate_gradient_restarts.py](conjugate_gradient_restarts.py) | How a Powell restart changes the second conjugate-gradient direction. |
| [trust_region_sr1.py](trust_region_sr1.py) | How a rejected step gives a symmetric rank-one model the correct curvature on a quadratic. |
| [robust_fit.py](robust_fit.py) | How Huber loss limits the effect of one shifted observation on a fitted line. |
| [trust_region_dogleg.py](trust_region_dogleg.py) | Where the trust radius cuts the path from the Cauchy point to the Newton point. |
| [truncated_newton.py](truncated_newton.py) | Why negative curvature stops the inner solve and which direction the line search uses. |
| [spectral_projected_gradient.py](spectral_projected_gradient.py) | When a longer reference window permits a temporary increase in the objective. |
| [trust_region_lanczos.py](trust_region_lanczos.py) | Why a minimum in the Lanczos subspace can miss negative curvature in the full ball. |
| [trust_region_reflective.py](trust_region_reflective.py) | How reflecting a direction at a bound can reduce the cost of a fit. |
| [dogbox.py](dogbox.py) | How a step turns at a bound and continues to the edge of a rectangular trust region. |
| [linear_least_squares.py](linear_least_squares.py) | Why fitting the free coefficient improves on clipping an unconstrained fit. |
| [feasible_directions.py](feasible_directions.py) | Why an inactive inequality changes the Topkis–Veinott direction and shortens the Zoutendijk step. |
| [gradient_projection.py](gradient_projection.py) | How the first constraint sets the direction and the second limits the step. |
| [quadratic_approximation.py](quadratic_approximation.py) | Why reciprocal and quadratic models with the same initial slope lead to different steps. |
| [powell_conjugate_directions.py](powell_conjugate_directions.py) | How a coordinate sweep gives Powell a direction along a tilted valley. |
| [interior_point.py](interior_point.py) | How a smaller barrier weight moves the minimum toward the bound. |
| [trust_region_sqp.py](trust_region_sqp.py) | How two perpendicular steps share one trust radius. |
| [filter_sqp.py](filter_sqp.py) | Why a filter can reject a cheaper trial when the constraint violation is too large. |
| [generalized_reduced_gradient.py](generalized_reduced_gradient.py) | How a Newton correction returns a tangent step to a curved constraint. |
| [reduced_hessian_sqp.py](reduced_hessian_sqp.py) | How two slopes reveal the curvature along a feasible line. |
| [cobyqa.py](cobyqa.py) | How five samples determine a quadratic model and a correction before the first trial. |
| [cobyla.py](cobyla.py) | How reducing the constraint violation leaves room to lower the cost in one step. |
| [uobyqa.py](uobyqa.py) | Why a sixth sample away from both axes determines the mixed curvature. |
| [newuoa.py](newuoa.py) | How the previous fit supplies curvature that the current samples cannot determine. |
| [bobyqa.py](bobyqa.py) | How the search continues along a box face after a coordinate reaches its bound. |
| [lincoa.py](lincoa.py) | Why a model can use infeasible samples while the trust step follows the constraint boundary. |
| [mesh_adaptive_search.py](mesh_adaptive_search.py) | Why refining the mesh lets the orthogonal poll change direction. |
| [subplex.py](subplex.py) | How movement during one cycle selects the variable groups for the next. |
| [implicit_filtering.py](implicit_filtering.py) | How a narrower stencil finds an improving sample on a rippled objective. |
| [proximal_gradient.py](proximal_gradient.py) | How a restart changes the next step after an overshoot. |
| [stochastic_gradient.py](stochastic_gradient.py) | Why mean batch loss can rise as full loss falls. |
| [powell_hybrid.py](powell_hybrid.py) | How Powell’s hybrid method distinguishes a root from a stationary residual. |
| [broyden.py](broyden.py) | Why two updates that fit the same step predict different zeros. |
| [point_constrained_search.py](point_constrained_search.py) | SLP, SQP, penalty, augmented-Lagrangian, and barrier searches toward a constrained minimum, with its multiplier. |
| [point_population_search.py](point_population_search.py) | The genetic algorithm, differential evolution, and particle swarm on the four minima of the Himmelblau function. |
| [dividing_rectangles.py](dividing_rectangles.py) | Why the dividing rectangles method splits some small rectangles and keeps exploring large ones. |
| [simulated_annealing.py](simulated_annealing.py) | How a temperature reset changes the chance of accepting an uphill move. |
| [stogo.py](stogo.py) | See how sampled gradients guide the next box split. |
| [basin_hopping.py](basin_hopping.py) | Why basin hopping compares local minima after each perturbation. |
| [simplicial_homology_global_optimization.py](simplicial_homology_global_optimization.py) | Why refining a triangular grid changes which vertices start local searches. |
| [successive_halving.py](successive_halving.py) | How a cheap ranking can discard a promising design and why Hyperband starts fresh. |
| [radial_basis_optimization.py](radial_basis_optimization.py) | How prediction and distance together select a design that wins neither comparison alone. |
| [tree_parzen_estimator.py](tree_parzen_estimator.py) | Why the largest probability ratio can favor a less frequent design. |
| [random_forest_optimization.py](random_forest_optimization.py) | Why disagreement between trees gives a trial a positive expected gain. |
| [multiobjective_bayesian_optimization.py](multiobjective_bayesian_optimization.py) | How a predicted gain in dominated area compares with the measured gain. |
| [multistart.py](multistart.py) | How three policies select local starts from the same nine samples. |
| [esch.py](esch.py) | Follow one child from crossover through Cauchy mutation and selection. |
| [controlled_random_search.py](controlled_random_search.py) | How a rejected simplex reflection guides a second trial. |
| [stochastic_ranking_evolution_strategy.py](stochastic_ranking_evolution_strategy.py) | How an infeasible design can become the first parent in stochastic ranking. |
| [natural_evolution_strategy.py](natural_evolution_strategy.py) | How the same rank weights update full and diagonal covariance matrices. |
| [artificial_bee_colony.py](artificial_bee_colony.py) | Why a scout can replace the best food source. |
| [ant_colony.py](ant_colony.py) | How an ant selects a sampling center and draws a new design. |
| [mixed_integer_operators.py](mixed_integer_operators.py) | How Laplace crossover and power mutation keep fractional coordinates until the last integer choice. |
| [cma_restarts.py](cma_restarts.py) | How population sizes and evaluation counts change after each CMA-ES restart. |
| [cma_covariance.py](cma_covariance.py) | Why diagonal covariance cannot rotate a sampling ellipse along a tilted valley. |
| [conservative_mma.py](conservative_mma.py) | Why a constraint model needs more curvature before the solver accepts a trial. |
| [quadratic_interior_point.py](quadratic_interior_point.py) | Why a tangent prediction misses part of the slack and multiplier product. |
| [admm.py](admm.py) | Why polishing can raise the cost and still give a better solution. |
| [conic_interior_point.py](conic_interior_point.py) | How three cone constraints determine the smallest enclosing circle. |
| [simplex_warm_start.py](simplex_warm_start.py) | How a tighter limit changes the pivot path with and without the old basis. |
| [branch_and_bound.py](branch_and_bound.py) | Why one Gomory cut can replace ten branches in a linear program. |
| [nonlinear_branch_and_bound.py](nonlinear_branch_and_bound.py) | Why rounding a fractional optimum leaves room to improve the continuous variables. |
| [outer_approximation.py](outer_approximation.py) | How a new tangent changes the next integer choice. |
| [spatial_branch_and_bound.py](spatial_branch_and_bound.py) | How splitting a box tightens a convex lower bound. |
| [programming_solver_demos.py](programming_solver_demos.py) | The linear, quadratic, SLP, SQP, and moving-asymptotes solvers on hand-derived programs. |
| [pareto_survival.py](pareto_survival.py) | How three survival rules choose five designs from the same Pareto front. |
| [adaptive_geometry.py](adaptive_geometry.py) | How a new neighbor changes a Pareto survival score. |
| [strength_pareto_evolution.py](strength_pareto_evolution.py) | Why removing one design changes the nearest gaps before the next removal. |
| [hypervolume_evolution.py](hypervolume_evolution.py) | Why hypervolume contributions use only the worst front. |
| [decomposition_evolution.py](decomposition_evolution.py) | How an updated ideal point changes the scores that determine replacements. |
| [scalarized_pareto_front.py](scalarized_pareto_front.py) | How an objective limit and equal Chebyshev weights select different designs. |
| [normal_boundary_intersection.py](normal_boundary_intersection.py) | Why a point on the normal through the payoff segment can be dominated. |
| [goal_attainment.py](goal_attainment.py) | Why subtracting goals changes the minimax solution. |
| [pareto_search_demo.py](pareto_search_demo.py) | A Pareto archive against a known front and its exact hypervolume. |
| [bayesian_feasibility_search.py](bayesian_feasibility_search.py) | Bayesian optimization that models the probability of feasibility instead of querying the constraint. |
| [point_progress_views.py](point_progress_views.py) | Replays of a gradient search, its line search, and a constrained search. |
| [population_progress_views.py](population_progress_views.py) | How each population method builds its next population, stage by stage. |

[point_lessons.py](point_lessons.py) holds the shared checks and figures of these lessons. It does not run on its own.

## Numerical tool demos

Each demo teaches one numerical tool of `designoptpy-core` or `designoptpy-point` with fixed inputs and a known reference.

| Script | What it shows |
| --- | --- |
| [convex_hull_membership.py](convex_hull_membership.py) | The facet-normal and the linear-programming tests of convex-hull membership. |
| [ellipse_classification.py](ellipse_classification.py) | Samples classified against a rotated ellipse and ellipsoid, beside the exact area and volume ratios. |
| [bounding_box_samples.py](bounding_box_samples.py) | Strict and relaxed bounding boxes, boundary samples, and shape-definition samples. |
| [sampling_methods.py](sampling_methods.py) | Compare sampling methods on three regions. Double Halton and Sobol samples and compare the coverage of a square grid. |
| [runge_kutta_oscillator.py](runge_kutta_oscillator.py) | Explicit Runge-Kutta methods against the analytic mass-spring oscillator. |
| [signal_filtering.py](signal_filtering.py) | Spencer smoothing, a low-pass filter, and a derivative filter on a noisy signal. |
| [coefficient_extraction.py](coefficient_extraction.py) | Probe designs that recover the coefficients of affine and quadratic callbacks. |
| [color_gallery.py](color_gallery.py) | Every palette and colormap of DesignOptPy, with the usage rules of the figure style. |
| [performance_score_contour.py](performance_score_contour.py) | How two measures become deficits, good/bad labels, and ranking scores on a grid. |

## Inside the solution space searches

These lessons call the building blocks of a search one at a time, on small problems with known answers.
Read tutorials 02 and 09 first.

| Script | What it shows |
| --- | --- |
| [trimming_proposals.py](trimming_proposals.py) | Where a planar cut or a corner cut goes around one rejected sample. |
| [growth_and_measure_alternatives.py](growth_and_measure_alternatives.py) | How the growth-rate models and the box measure change a box search on an ellipse. |
| [candidate_region_growth_and_update.py](candidate_region_growth_and_update.py) | How planar-trimming and convex-hull regions fit, grow, and update. |
| [product_sampling_comparison.py](product_sampling_comparison.py) | Why component searches sample each component separately. |
| [two_ellipses_box_requirement_space.py](two_ellipses_box_requirement_space.py) | What each Omega rule accepts in a box search between a performance ellipse and a physical feasibility ellipse. Read tutorial 08 first. |
| [two_ellipses_component_requirement_space.py](two_ellipses_component_requirement_space.py) | How a two-variable planar component follows the accepted region more closely than a box. |
| [hollow_sphere_component_solution_spaces.py](hollow_sphere_component_solution_spaces.py) | Component regions of the xy plane and the z axis against one box inside a spherical shell. |
| [hollow_sphere_projection.py](hollow_sphere_projection.py) | Where good designs lie in each variable pair around a fixed box, with both violations marked apart. |

## Product families

A product family shares component designs between products. These lessons construct their data, so each result has an exact reference.

| Script | What it shows |
| --- | --- |
| [product_family_design.py](product_family_design.py) | When three products with good intervals can share a component value, and what sharing costs. Start here. |
| [product_family_shared_intervals.py](product_family_shared_intervals.py) | The fewest variants for six intervals, and which subsets can share a value at all. |
| [product_family_component_sharing.py](product_family_component_sharing.py) | Which products with circular solution spaces can share one design, with verified costs. |
| [product_family_box_optimization.py](product_family_box_optimization.py) | Shared designs of two components with box solution spaces, against the analytic minimum cost. |
| [product_family_clique_policies.py](product_family_clique_policies.py) | How many searches each clique policy needs, and whether it reaches the smallest group count. |
| [product_family_restricted_assignments.py](product_family_restricted_assignments.py) | That the pruned assignment search returns exactly the assignments of an exhaustive filter. |
| [product_family_commonality_frontier.py](product_family_commonality_frontier.py) | How level-wise validation grows commonality patterns and skips the supersets of a failed one. |

The research study [product_family_ellipses.py](../research_studies/product_family_ellipses.py) compares the family searches on ellipse solution spaces.

## Surrogate models

A surrogate model is a fast approximation of an expensive response, learned from evaluated designs.
Each lesson prints its reference beside its result. Read tutorial 03 first.

| Script | What it shows |
| --- | --- |
| [surrogate_workbook_layouts.py](surrogate_workbook_layouts.py) | How to read designs and measures from a one-sheet or a two-sheet workbook, and find rows with missing values. |
| [surrogate_linear_model.py](surrogate_linear_model.py) | Which coefficients of a linear model the data fix when the design variables move together. |
| [surrogate_formula_versus_network.py](surrogate_formula_versus_network.py) | When a fixed regression formula fails, and whether a neural network does better. |
| [surrogate_weighted_cross_validation.py](surrogate_weighted_cross_validation.py) | Whether observation weights help when the noise size changes along the data. |
| [surrogate_cross_validation_plots.py](surrogate_cross_validation_plots.py) | Figures of the data, the held-out predictions, and the fitted model. |
| [surrogate_line_search_samplers.py](surrogate_line_search_samplers.py) | How line-search samplers propose designs on and inside a predicted requirement region. |
| [surrogate_svm_classifier_views.py](surrogate_svm_classifier_views.py) | How a support vector machine (SVM) classifier separates a circle or a sphere. |
| [surrogate_mapping_equivalence.py](surrogate_mapping_equivalence.py) | That a fitted surrogate used as a mapping returns exactly the model's own predictions. |
| [surrogate_regression.py](surrogate_regression.py) | Polynomial and Gaussian-process regression of one oscillating response. |
| [hollow_sphere_surrogate_comparison.py](hollow_sphere_surrogate_comparison.py) | Four training methods for a surrogate of a spherical shell, at an equal training count. |
| [data_to_model_to_solution_space.py](data_to_model_to_solution_space.py) | The whole path from workbook data to a fitted model to a box solution space, or to the X-Ray window. Read tutorials 02 and 03 first. |

Each `run()` returns a record with the fitted models and data:

```python
from examples.simple_examples.surrogate_linear_model import run

result = run(results_folder=None)
print(result.model.coefficients, result.slope_sums)
```

## Benchmark studies

These studies run on the analytical benchmarks of `designoptpy.point.benchmarks.BENCHMARK_REGISTRY`.
Their default runs are the longest simple examples; start with `--fast-first-run`.

| Script | What it shows |
| --- | --- |
| [visualize_benchmark_functions.py](visualize_benchmark_functions.py) | Statistics and views of every benchmark, to inspect a test function before you compare algorithms. |
| [benchmarking_solution_compensation_spaces.py](benchmarking_solution_compensation_spaces.py) | Three start-reuse policies of the compensation search, checked by an independent witness search. Read tutorial 05 first. |
| [benchmarking_surrogate.py](benchmarking_surrogate.py) | Random sampling and three active-learning methods at an equal budget of new reference evaluations. Read tutorial 03 first. |

[benchmark_streams.py](benchmark_streams.py) gives each benchmark, run, and purpose its own random stream.
[benchmarking_surrogate_figures.py](benchmarking_surrogate_figures.py) redraws the figures of a saved surrogate record without training.
