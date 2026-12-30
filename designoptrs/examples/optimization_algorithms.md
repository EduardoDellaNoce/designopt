# Optimization algorithms in Rust

[All examples](README.md) | [Run options](README.md#run-a-lesson)

Start with `cargo run -p designopt-examples --bin steepest_descent` from `designoptrs`.
Open `progress.svg` to see the zigzag. Then check the first trial steps in `line_search.svg`.

Choose a tier by the question you want to answer. Each lesson runs on its own.

| How do I take a step? | How do I handle constraints or limited information? | How do I choose among competing designs? |
| --- | --- | --- |
| [01 First steps](#tier-01-first-steps) | [06 Bounds and feasible directions](#tier-06-bounds-and-feasible-directions) | [11 Global search](#tier-11-global-search) |
| [02 Gradient methods](#tier-02-gradient-methods) | [07 Mathematical programs](#tier-07-mathematical-programs) | [12 Population methods](#tier-12-population-methods) |
| [03 Searching without derivatives](#tier-03-searching-without-derivatives) | [08 Nonlinear constraints](#tier-08-nonlinear-constraints) | [13 Multiple objectives](#tier-13-multiple-objectives) |
| [04 Controlling the step](#tier-04-controlling-the-step) | [09 Derivative-free models and meshes](#tier-09-derivative-free-models-and-meshes) | [14 Expensive evaluations](#tier-14-expensive-evaluations) |
| [05 Fitting and solving equations](#tier-05-fitting-and-solving-equations) | [10 Stochastic updates and proximal steps](#tier-10-stochastic-updates-and-proximal-steps) | [15 Integer and conic programs](#tier-15-integer-and-conic-programs) |

## Tier 01. First steps

| Lesson | Question |
| --- | --- |
| [Steepest descent](src/bin/steepest_descent.rs) | Why does the path cross the valley repeatedly? |

## Line searches

After steepest descent, explore how each search selects a step along the same direction.
Compare the first trials in `trial_order.svg` with the minimum at 0.2 in `line_search.svg`.

| Search | Question |
| --- | --- |
| [Golden section](src/bin/golden_section.rs) | Which part of the interval can we discard? |
| [Brent](src/bin/brent.rs) | When is a parabolic step useful? |
| [Armijo](src/bin/armijo.rs) | Why reject a step that lowers the cost? |
| [Moré and Thuente](src/bin/more_thuente.rs) | When does the slope permit acceptance? |
| [Hager and Zhang](src/bin/hager_zhang.rs) | What happens when rounding hides a decrease? |

## Tier 02. Gradient methods

| Lesson | Question |
| --- | --- |
| [Conjugate gradient](src/bin/conjugate_gradient.rs) | How does the previous direction change the second move? |
| [Modified Newton](src/bin/modified_newton.rs) | When does a local quadratic need a shift? |
| [Quasi-Newton](src/bin/quasi_newton.rs) | What does the first curvature update learn? Review [the strong Wolfe test](src/bin/more_thuente.rs). |

The four gradient methods in tiers 01 and 02 start on the same bowl. The two Newton methods also solve the Rosenbrock problem.
Compare their full paths in `directions.svg` and the final costs in `dashboard.svg`.

## Tier 03. Searching without derivatives

| Lesson | Question |
| --- | --- |
| [Pattern search](src/bin/pattern_search.rs) | Which neighbor wins the poll? |
| [Nelder–Mead](src/bin/nelder_mead.rs) | When is expansion better than reflection? |
| [Powell conjugate directions](src/bin/powell_conjugate_directions.rs) | What does the extension probe tell us? Review [Brent’s method](src/bin/brent.rs). |
| [Subplex](src/bin/subplex.rs) | How does coordinate movement select the next groups? |

## Tier 04. Controlling the step

| Lesson | Question |
| --- | --- |
| [Limited-memory BFGS](src/bin/limited_memory_bfgs.rs) | What can we learn from one stored pair? Review [Armijo backtracking](src/bin/armijo.rs). |
| [Truncated Newton](src/bin/truncated_newton.rs) | Why stop at negative curvature? Review [Armijo backtracking](src/bin/armijo.rs). |
| [Steihaug trust region](src/bin/trust_region.rs) | When does the solver shrink the radius? |
| [Dogleg](src/bin/trust_region_dogleg.rs) | Where does the path to the Newton step meet the boundary? |
| [Symmetric rank-one update](src/bin/trust_region_sr1.rs) | What can a rejected trial teach the next model? |
| [Lanczos](src/bin/trust_region_lanczos.rs) | Which directions can the reduced model miss? |

## Tier 05. Fitting and solving equations

| Lesson | Question |
| --- | --- |
| [Nonnegative least squares](src/bin/nonnegative_least_squares.rs) | Which coefficient should enter the fit first? |
| [Bounded least squares](src/bin/bounded_least_squares.rs) | Why does limiting one coefficient change another? |
| [Gauss–Newton](src/bin/gauss_newton.rs) | Why shorten a step from a linearized fit? |
| [Levenberg–Marquardt](src/bin/levenberg_marquardt.rs) | How does damping reduce an overambitious step? |
| [Dogbox](src/bin/dogbox.rs) | What can move after a variable reaches its bound? |
| [Reflective trust region](src/bin/trust_region_reflective.rs) | When does reflection help the fit? |
| [Powell hybrid](src/bin/powell_hybrid.rs) | Does a stationary residual imply a root? |
| [Broyden](src/bin/broyden.rs) | Why do two updates predict different roots? |

## Tier 06. Bounds and feasible directions

| Lesson | Question |
| --- | --- |
| [Spectral projected gradient](src/bin/spectral_projected_gradient.rs) | Why accept a temporary increase in cost? |
| [Gradient projection](src/bin/gradient_projection.rs) | Which constraint limits the step? |
| [Feasible directions](src/bin/feasible_directions.rs) | How can a constraint with slack influence the direction? |

## Tier 07. Mathematical programs

| Lesson | Question |
| --- | --- |
| [Simplex](src/bin/simplex.rs) | How does the dual simplex reassign hours after a bound changes? |
| [Active set](src/bin/active_set.rs) | Which variables can still move after a step reaches a bound? |
| [Quadratic interior point](src/bin/quadratic_interior_point.rs) | What does the corrector add to the first step? |
| [Alternating direction method of multipliers](src/bin/admm.rs) | Why can polishing improve the answer while raising the cost? |

## Tier 08. Nonlinear constraints

| Lesson | Question |
| --- | --- |
| [Penalty](src/bin/penalty.rs) | Why can the cheapest point violate the constraint? |
| [Log barrier](src/bin/barrier.rs) | What keeps the solution away from an active bound? |
| [Augmented Lagrangian](src/bin/augmented_lagrangian.rs) | How can the next solve use the previous constraint violation? |
| [Interior point](src/bin/interior_point.rs) | Why do full steps stop short of the bound? |
| [Sequential linear programming](src/bin/sequential_linear_programming.rs) | How reliable is a linear approximation to a disk? |
| [Method of moving asymptotes](src/bin/method_of_moving_asymptotes.rs) | Why do the asymptotes move closer after a reversal? |
| [Conservative moving asymptotes](src/bin/conservative_mma.rs) | When does the model need a second try? |
| [Generalized reduced gradient](src/bin/generalized_reduced_gradient.rs) | How does a Newton correction restore feasibility? |
| [Sequential quadratic programming (SQP)](src/bin/sequential_quadratic_programming.rs) | Why does the first quadratic step stop short? |
| [Reduced-Hessian SQP](src/bin/reduced_hessian_sqp.rs) | How do two slopes reveal curvature along a feasible line? |
| [Trust-region SQP](src/bin/trust_region_sqp.rs) | Which part of the step reduces the violation? |
| [Filter SQP](src/bin/filter_sqp.rs) | When can the filter reject a cheaper trial? |

## Tier 09. Derivative-free models and meshes

| Lesson | Question |
| --- | --- |
| [COBYLA](src/bin/cobyla.rs) | How do linear approximations guide a trial? |
| [UOBYQA](src/bin/uobyqa.rs) | Why does mixed curvature require a sixth sample? |
| [NEWUOA](src/bin/newuoa.rs) | Which curvature survives when a sample leaves the model? |
| [BOBYQA](src/bin/bobyqa.rs) | How can a step keep moving along a bound? |
| [LINCOA](src/bin/lincoa.rs) | Why sample outside a linear constraint? |
| [COBYQA](src/bin/cobyqa.rs) | How does a quadratic model correct a tangent step? |
| [Orthogonal mesh adaptive direct search](src/bin/mesh_adaptive_search.rs) | How does a finer mesh change the poll directions? |
| [Lower triangular mesh adaptive direct search](src/bin/ltmads.rs) | Can a random basis find a valley between the axes? |
| [Implicit filtering](src/bin/implicit_filtering.rs) | When should the sample spacing shrink? |

## Tier 10. Stochastic updates and proximal steps

| Lesson | Question |
| --- | --- |
| [Stochastic gradient](src/bin/stochastic_gradient.rs) | Why does the average training loss differ from the final loss? |
| [Momentum](src/bin/momentum.rs) | How does a previous step carry the design past its target? |
| [Nesterov momentum](src/bin/nesterov.rs) | Where does the method sample the next gradient? |
| [AdaGrad](src/bin/adagrad.rs) | Why does the second update shrink? |
| [RMSProp](src/bin/rmsprop.rs) | How can a step exceed the learning rate? |
| [Adam](src/bin/adam.rs) | Why correct both averages for their initial zeros? |
| [AMSGrad](src/bin/amsgrad.rs) | What happens after a large squared gradient? |
| [Proximal gradient](src/bin/proximal_gradient.rs) | Why does one coordinate become exactly zero? |
| [Fast iterative shrinkage-thresholding (FISTA)](src/bin/fista.rs) | How does a restart change the step after an overshoot? |

## Tier 11. Global search

| Lesson | Question |
| --- | --- |
| [Direct sampling](src/bin/sampling_optimization.rs) | How much does one batch of samples tell us? |
| [Multistart](src/bin/multistart.rs) | Which samples launch a local search? |
| [Simulated annealing](src/bin/simulated_annealing.rs) | How does reheating change the chance of moving uphill? |
| [Basin hopping](src/bin/basin_hopping.rs) | Can the search accept a higher minimum and keep the lower one? |
| [Dividing rectangles (DIRECT)](src/bin/dividing_rectangles.rs) | Which boxes deserve a closer look? |
| [Simplicial homology](src/bin/simplicial_homology_global_optimization.rs) | How does a finer triangulation change the local starts? |
| [StoGO](src/bin/stogo.rs) | Can one random start change which box splits next? |

## Tier 12. Population methods

| Lesson | Question |
| --- | --- |
| [Genetic algorithm](src/bin/genetic_algorithm.rs) | Why can the runner-up become the first parent? |
| [Differential evolution](src/bin/differential_evolution.rs) | When can the difference between two designs displace a third? |
| [Particle swarm](src/bin/particle_swarm.rs) | Why does a particle stop short of the leader? |
| [Controlled random search](src/bin/controlled_random_search.rs) | What can a rejected reflection teach the next trial? |
| [Ant colony](src/bin/ant_colony.rs) | How does an ant choose where to sample? |
| [Artificial bee colony](src/bin/artificial_bee_colony.rs) | Why abandon the best food source? |
| [Covariance matrix adaptation](src/bin/covariance_matrix_adaptation.rs) | How do covariance and restarts change the search? |
| [Natural evolution strategy](src/bin/natural_evolution_strategy.rs) | How can the same ranks change two distributions differently? |
| [Stochastic ranking evolution strategy](src/bin/stochastic_ranking_evolution_strategy.rs) | Why can an infeasible design become the first parent? |
| [ESCH](src/bin/esch.rs) | Can one Cauchy mutation beat both parents? |

## Tier 13. Multiple objectives

| Lesson | Question |
| --- | --- |
| [Weighted sum](src/bin/scalarization.rs) | Which compromise does a weighted sum select? |
| [Scalarized Pareto front](src/bin/scalarized_pareto_front.rs) | How do three scalarizations choose different points? |
| [Goal attainment](src/bin/goal_attainment.rs) | How does a goal change the minimax solution? |
| [Normal boundary intersection](src/bin/normal_boundary_intersection.rs) | Can an intersection produce a dominated design? |
| [Nondominated sorting (NSGA-II)](src/bin/pareto_search.rs) | How close is the archive to the known Pareto front? |
| [Reference directions (NSGA-III)](src/bin/pareto_survival.rs) | How do three survival rules fill the last five places? |
| [Adaptive geometry](src/bin/adaptive_geometry.rs) | How does a new neighbor change a survival score? |
| [Strength Pareto evolution](src/bin/strength_pareto_evolution.rs) | Why update neighbor distances after removing a design? |
| [Hypervolume evolution](src/bin/hypervolume_evolution.rs) | Why measure just one front at a time? |
| [Decomposition evolution](src/bin/decomposition_evolution.rs) | Can one child win two subproblems? |

## Tier 14. Expensive evaluations

| Lesson | Question |
| --- | --- |
| [Radial basis search](src/bin/radial_basis_optimization.rs) | Why pass over the lowest predicted merit? |
| [Random forest search](src/bin/random_forest_optimization.rs) | Why can disagreement between trees favor a trial? |
| [Tree-structured Parzen estimator](src/bin/tree_parzen_estimator.rs) | What makes a probability ratio useful for ranking trials? |
| [Successive halving](src/bin/successive_halving.rs) | How can a small budget reverse the ranking? |
| [Bayesian optimization](src/bin/bayesian_optimization.rs) | Is the most likely improvement also the largest expected gain? |
| [Bayesian feasibility search](src/bin/bayesian_feasibility_search.rs) | How does predicted feasibility affect the next evaluation? |
| [ParEGO](src/bin/parego.rs) | How can one model search for several tradeoffs? |
| [Multi-objective Bayesian optimization](src/bin/multiobjective_bayesian_optimization.rs) | How does the measured gain compare with its prediction? |

## Tier 15. Integer and conic programs

| Lesson | Question |
| --- | --- |
| [Branch and bound](src/bin/branch_and_bound.rs) | Can a single cut prove optimality at the root? |
| [Nonlinear branch and bound](src/bin/nonlinear_branch_and_bound.rs) | Why check another branch after finding the best integer design? |
| [Outer approximation](src/bin/outer_approximation.rs) | How does a tangent cut change the next integer choice? |
| [Spatial branch and bound](src/bin/spatial_branch_and_bound.rs) | Why split another box after finding a low cost? |
| [Conic interior point](src/bin/conic_interior_point.rs) | What proves that a circle covering three points is the smallest possible? |

[Compare several methods on one problem](README.md#point-optimization).
