# DesignOptRs examples

Runnable native lessons and engineering applications for DesignOptRs.
Each binary shows one method on a small problem, usually with a known answer.
Most binaries check their result against that reference and fail when a check fails.
The lessons need no Python, network service, or display server. The workbooks and the quadrotor catalogue that they read
are packaged in [data](data/README.md).

Each lesson has a DesignOptPy counterpart, usually with the same name.
Native seeds do not reproduce NumPy random streams, so random results differ in their numbers, not in their lesson.

## Run a lesson

Prepare the compiler as [CONTRIBUTING.md](../CONTRIBUTING.md#prepare-the-installed-compiler) describes.
Then, from the repository root:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin tutorial_01_system_mapping
```

Select another binary with `--bin NAME`. Put lesson options after `--`.
`--help` prints the options of a binary and starts no run.

A plain run saves into a new run folder `RESULTS/NAME/YYYY-MM-DD_HH-MM-SS` below the current folder:
`Console Output.txt` with every console line, the SVG figures, and, for many lessons, `Results.json`.
It then opens `index.html`, the figure index of the run folder, in the default viewer.
The run folder time is UTC. [`RunOptions`](src/lib.rs) documents the run, and
[`run_results`](src/run_results.rs) documents the format of `Results.json`, which DesignOptPy writes too.

In an optimization lesson, start with `main` for the problem, solver and plots.
Open `explain_steps` to study a decision in detail.
For example, the [genetic algorithm](src/bin/genetic_algorithm.rs) shows how a random draw selects a parent.

For a recorded design path, open the matrix in the run index.
Each row keeps one variable on the vertical axis.
The shaded diagonal shows its value against iteration.
Use the slider to follow the path. Close points can overlap near convergence.
Population methods show the best design on the path and the population in separate plots.
A Pareto archive represents several tradeoffs, so it has no single best path.

Saving each frame and encoding GIFs can take longer than solving the problem.
Use a release build for long runs.

Every lesson accepts the common options that it uses:

| Option | Effect |
| --- | --- |
| `--diagnostics` | Retain optional algorithm evidence and print selected records. Retention increases memory use. |
| `--no-gif` | Keep sliders in lessons with replay and skip GIF encoding. |
| `--static` | Save still figures only in lessons with replay. |
| `--no-show` | Save the run folder and `index.html`, but do not open the viewer. |
| `--no-save` | Write no file. Without files, nothing opens. |
| `--output DIRECTORY` | Create the run folder below `DIRECTORY` instead of `RESULTS`. |
| `--figure-formats LIST` | Save each figure in the formats of LIST: `svg` (default), or `svg,png` with the Cargo feature `figure-export`. |
| `--embed-fonts` | Embed the used CMU Serif glyphs in each SVG, so every viewer shows the same font (about 20 to 40 kB more per figure). |
| `--help`, `-h` | Print the usage text and the accepted options, and start no run. |

An option that a lesson does not use is an input error, and so is an unknown word. Both stop the run before it
creates a folder.

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin tutorial_02_box_solution_space -- --diagnostics --no-show --output RESULTS/my-box
```

### Long default runs

A plain run uses the full budget of its lesson, so it shows the method working.
These binaries have long default runs, especially in the debug build that `cargo run` makes.
Start with `--fast-first-run`, or add `--release` after `cargo run`:

- tutorials 03, 04, 05, 07, 08, 09, and 10;
- `application_truss_movable_node_optimization`;
- `application_bead_slide_solution_spaces`, `application_continuous_area_stiffness`,
  `application_truss_movable_node_solution_spaces`, and `application_uav_product_family`.
  Their default runs take minutes to tens of minutes even in the release build.
  `application_uav_product_family -- --preview` evaluates the stored designs and runs no search.

### Cargo features

| Feature | Default | Adds |
| --- | --- | --- |
| `gif-export` | on | GIF animations, such as the camera turns of the spatial truss figures. |
| `figure-export` | off | PNG copies of the figures (`--figure-formats svg,png`). |
| `gui` | off | The native X-Ray desktop window. A binary opens it only with `--gui`. |

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --features gui --bin application_crash_workbook -- --gui
```

## Optimization algorithms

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

### Tier 01. First steps

| Lesson | Question |
| --- | --- |
| [Steepest descent](src/bin/steepest_descent.rs) | Why does the path cross the valley repeatedly? |

### Line searches

After steepest descent, explore how each search selects a step along the same direction.
Compare the first trials in `trial_order.svg` with the minimum at 0.2 in `line_search.svg`.

| Search | Question |
| --- | --- |
| [Golden section](src/bin/golden_section.rs) | Which part of the interval can we discard? |
| [Brent](src/bin/brent.rs) | When is a parabolic step useful? |
| [Armijo](src/bin/armijo.rs) | Why reject a step that lowers the cost? |
| [Moré and Thuente](src/bin/more_thuente.rs) | When does the slope permit acceptance? |
| [Hager and Zhang](src/bin/hager_zhang.rs) | What happens when rounding hides a decrease? |

### Tier 02. Gradient methods

| Lesson | Question |
| --- | --- |
| [Conjugate gradient](src/bin/conjugate_gradient.rs) | How does the previous direction change the second move? |
| [Modified Newton](src/bin/modified_newton.rs) | When does a local quadratic need a shift? |
| [Quasi-Newton](src/bin/quasi_newton.rs) | What does the first curvature update learn? Review [the strong Wolfe test](src/bin/more_thuente.rs). |

The four gradient methods in tiers 01 and 02 start on the same bowl. The two Newton methods also solve the Rosenbrock problem.
Compare their full paths in `directions.svg` and the final costs in `dashboard.svg`.

### Tier 03. Searching without derivatives

| Lesson | Question |
| --- | --- |
| [Pattern search](src/bin/pattern_search.rs) | Which neighbor wins the poll? |
| [Nelder–Mead](src/bin/nelder_mead.rs) | When is expansion better than reflection? |
| [Powell conjugate directions](src/bin/powell_conjugate_directions.rs) | What does the extension probe tell us? Review [Brent’s method](src/bin/brent.rs). |
| [Subplex](src/bin/subplex.rs) | How does coordinate movement select the next groups? |

### Tier 04. Controlling the step

| Lesson | Question |
| --- | --- |
| [Limited-memory BFGS](src/bin/limited_memory_bfgs.rs) | What can we learn from one stored pair? Review [Armijo backtracking](src/bin/armijo.rs). |
| [Truncated Newton](src/bin/truncated_newton.rs) | Why stop at negative curvature? Review [Armijo backtracking](src/bin/armijo.rs). |
| [Steihaug trust region](src/bin/trust_region.rs) | When does the solver shrink the radius? |
| [Dogleg](src/bin/trust_region_dogleg.rs) | Where does the path to the Newton step meet the boundary? |
| [Symmetric rank-one update](src/bin/trust_region_sr1.rs) | What can a rejected trial teach the next model? |
| [Lanczos](src/bin/trust_region_lanczos.rs) | Which directions can the reduced model miss? |

### Tier 05. Fitting and solving equations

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

### Tier 06. Bounds and feasible directions

| Lesson | Question |
| --- | --- |
| [Spectral projected gradient](src/bin/spectral_projected_gradient.rs) | Why accept a temporary increase in cost? |
| [Gradient projection](src/bin/gradient_projection.rs) | Which constraint limits the step? |
| [Feasible directions](src/bin/feasible_directions.rs) | How can a constraint with slack influence the direction? |

### Tier 07. Mathematical programs

| Lesson | Question |
| --- | --- |
| [Simplex](src/bin/simplex.rs) | How does the dual simplex reassign hours after a bound changes? |
| [Active set](src/bin/active_set.rs) | Which variables can still move after a step reaches a bound? |
| [Quadratic interior point](src/bin/quadratic_interior_point.rs) | What does the corrector add to the first step? |
| [Alternating direction method of multipliers](src/bin/admm.rs) | Why can polishing improve the answer while raising the cost? |

### Tier 08. Nonlinear constraints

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

### Tier 09. Derivative-free models and meshes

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

### Tier 10. Stochastic updates and proximal steps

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

### Tier 11. Global search

| Lesson | Question |
| --- | --- |
| [Direct sampling](src/bin/sampling_optimization.rs) | How much does one batch of samples tell us? |
| [Multistart](src/bin/multistart.rs) | Which samples launch a local search? |
| [Simulated annealing](src/bin/simulated_annealing.rs) | How does reheating change the chance of moving uphill? |
| [Basin hopping](src/bin/basin_hopping.rs) | Can the search accept a higher minimum and keep the lower one? |
| [Dividing rectangles (DIRECT)](src/bin/dividing_rectangles.rs) | Which boxes deserve a closer look? |
| [Simplicial homology](src/bin/simplicial_homology_global_optimization.rs) | How does a finer triangulation change the local starts? |
| [StoGO](src/bin/stogo.rs) | Can one random start change which box splits next? |

### Tier 12. Population methods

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

### Tier 13. Multiple objectives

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

### Tier 14. Expensive evaluations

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

### Tier 15. Integer and conic programs

| Lesson | Question |
| --- | --- |
| [Branch and bound](src/bin/branch_and_bound.rs) | Can a single cut prove optimality at the root? |
| [Nonlinear branch and bound](src/bin/nonlinear_branch_and_bound.rs) | Why check another branch after finding the best integer design? |
| [Outer approximation](src/bin/outer_approximation.rs) | How does a tangent cut change the next integer choice? |
| [Spatial branch and bound](src/bin/spatial_branch_and_bound.rs) | Why split another box after finding a low cost? |
| [Conic interior point](src/bin/conic_interior_point.rs) | What proves that a circle covering three points is the smallest possible? |

[Compare several methods on one problem](#point-optimization).

## Learning path

SSO is solution space optimization: the search for a region of good designs instead of one design.
Read the module documentation at the top of each source file before you change its inputs.
It states the problem, the reference, the checks, and the limits of the lesson.

| Order | Binary | What it teaches |
| --- | --- | --- |
| 01 | [tutorial_01_system_mapping](src/bin/tutorial_01_system_mapping.rs) | Map beam dimensions to responses and convert them to signed requirement deficits. |
| 02 | [tutorial_02_box_solution_space](src/bin/tutorial_02_box_solution_space.rs) | Grow and trim a box solution space in a disk and in a sphere, and compare it with the analytic box. |
| 02a | [surrogate_regression](src/bin/surrogate_regression.rs) | Fit polynomial and Gaussian-process models and validate them at held-out points. |
| 03 | [tutorial_03_surrogate_model](src/bin/tutorial_03_surrogate_model.rs) | Learn a surrogate in two active-learning stages and validate its labels. |
| 04 | [tutorial_04_multi_fidelity](src/bin/tutorial_04_multi_fidelity.rs) | Compare box searches with the true model, a surrogate, and both together. |
| 05 | [tutorial_05_compensation](src/bin/tutorial_05_compensation.rs) | Compare a compensation box in the A-space with a full-design box. |
| 06 | [tutorial_06_point_optimization](src/bin/tutorial_06_point_optimization.rs) | Minimize a distance, then a performance score, with one point solver, and check both. |
| 07 | [tutorial_07_batch_analysis](src/bin/tutorial_07_batch_analysis.rs) | Run a workbook of SSO option cases as one batch and compare them. |
| 08 | [tutorial_08_requirement_spaces](src/bin/tutorial_08_requirement_spaces.rs) | Compare labels and box searches under the four requirement-space rules. |
| 09 | [tutorial_09_component_solution_space](src/bin/tutorial_09_component_solution_space.rs) | Search coupled component regions and compare their product with the analytic product. |
| 10 | [tutorial_10_independent_replicates](src/bin/tutorial_10_independent_replicates.rs) | Repeat a paired SSO batch over independent seeds and summarize the outcomes. |

After the tutorials, continue with the topic that you need.

## Lessons by topic

### Point optimization

| Binary | What it shows |
| --- | --- |
| [starting_recipes](src/bin/starting_recipes.rs) | Solve a bounded constrained problem with SQP and check feasibility independently. |
| [point_gradient_search](src/bin/point_gradient_search.rs) | Compare four gradient searches in the Rosenbrock valley. |
| [robust_fit](src/bin/robust_fit.rs) | Compare how a shifted observation affects least squares and a Huber fit. |
| [quasi_newton_updates](src/bin/quasi_newton_updates.rs) | Compare the contours and steps predicted by two inverse Hessian updates. |
| [conjugate_gradient_restarts](src/bin/conjugate_gradient_restarts.rs) | See why Powell’s test discards the previous direction. |
| [mixed_integer_operators](src/bin/mixed_integer_operators.rs) | Follow two children through Laplace crossover, power mutation and randomized truncation. |
| [quadratic_approximation](src/bin/quadratic_approximation.rs) | Compare quadratic and moving-asymptote models with the same initial slope. |
| [point_constrained_search](src/bin/point_constrained_search.rs) | Compare SLP, SQP, penalty, augmented Lagrangian, and barrier searches. |
| [point_population_search](src/bin/point_population_search.rs) | Compare a genetic algorithm, differential evolution, and particle swarm on the Himmelblau function. |
| [programming_solver_demos](src/bin/programming_solver_demos.rs) | Solve LP, QP, SLP, SQP, and MMA programs with hand-derived solutions. |
| [point_progress_views](src/bin/point_progress_views.rs) | Replay point searches in the gradient, line-search, and constraint views. |
| [population_progress_views](src/bin/population_progress_views.rs) | Replay population searches stage by stage. |
| [inspect_optimization_decisions](src/bin/inspect_optimization_decisions.rs) | Read the retained decision records of four optimizers. |

### Solution spaces and requirement spaces

| Binary | What it shows |
| --- | --- |
| [two_ellipses_box_requirement_space](src/bin/two_ellipses_box_requirement_space.rs) | Search a box between a performance ellipse and a physical feasibility ellipse under a selectable rule. |
| [two_ellipses_component_requirement_space](src/bin/two_ellipses_component_requirement_space.rs) | Search the same problem with configurable component groups. |
| [trimming_proposals](src/bin/trimming_proposals.rs) | Place planar and corner cuts around one rejected sample. |
| [growth_and_measure_alternatives](src/bin/growth_and_measure_alternatives.rs) | Compare growth-rate models and box measures on an ellipse. |
| [candidate_region_growth_and_update](src/bin/candidate_region_growth_and_update.rs) | Fit, grow, and update candidate regions one step at a time. |
| [product_sampling_comparison](src/bin/product_sampling_comparison.rs) | Compare the individual and the all-feasible sampler of a product of component regions. |
| [global_compensation](src/bin/global_compensation.rs) | Find a compensation across disconnected physically feasible intervals with a global search. |

### Surrogate models and data

| Binary | What it shows |
| --- | --- |
| [learning_response_boundary](src/bin/learning_response_boundary.rs) | Add observations near an uncertain requirement boundary. |
| [surrogate_workbook_layouts](src/bin/surrogate_workbook_layouts.rs) | Read design and measure data from one-sheet and two-sheet workbooks. |
| [surrogate_linear_model](src/bin/surrogate_linear_model.rs) | Fit an affine model and read which coefficients the data fix. |
| [surrogate_formula_versus_network](src/bin/surrogate_formula_versus_network.rs) | Compare a fixed formula with a cascade-forward network. |
| [surrogate_weighted_cross_validation](src/bin/surrogate_weighted_cross_validation.rs) | Compare ordinary and weighted least squares under changing noise. |
| [surrogate_cross_validation_plots](src/bin/surrogate_cross_validation_plots.rs) | Cross-validate an affine model and draw the data, fold, and section views. |
| [surrogate_line_search_samplers](src/bin/surrogate_line_search_samplers.rs) | Propose designs with the two line-search samplers, also inside top-down learning. |
| [surrogate_svm_classifier_views](src/bin/surrogate_svm_classifier_views.rs) | Fit support vector machine classifiers and draw their boundaries. |
| [surrogate_mapping_equivalence](src/bin/surrogate_mapping_equivalence.rs) | Show that a surrogate used as a mapping returns exactly its own predictions. |
| [data_to_model_to_solution_space](src/bin/data_to_model_to_solution_space.rs) | Learn a model from workbook data, then find a box solution space or explore it with X-Ray. |

### Product families

| Binary | What it shows |
| --- | --- |
| [product_family_clique_policies](src/bin/product_family_clique_policies.rs) | Compare the four clique search policies on families with a known minimum group count. |
| [product_family_component_sharing](src/bin/product_family_component_sharing.rs) | Decide which products can share one component design, and at what cost. |
| [product_family_shared_intervals](src/bin/product_family_shared_intervals.rs) | Group products with overlapping one-dimensional good intervals. |
| [product_family_box_optimization](src/bin/product_family_box_optimization.rs) | Optimize shared component designs for box solution spaces. |
| [product_family_restricted_assignments](src/bin/product_family_restricted_assignments.rs) | Check the pruned assignment search against an exhaustive filter. |
| [product_family_commonality_frontier](src/bin/product_family_commonality_frontier.rs) | Grow commonality patterns and skip every superset of a failed pattern. |

### Numerical tools

| Binary | What it shows |
| --- | --- |
| [convex_hull_membership](src/bin/convex_hull_membership.rs) | Compare the facet-normal and the linear-programming membership tests of a convex hull. |
| [ellipse_classification](src/bin/ellipse_classification.rs) | Classify Latin-hypercube samples against a rotated ellipse and ellipsoid. |
| [bounding_box_samples](src/bin/bounding_box_samples.rs) | Fit strict and relaxed bounding boxes and mark the boundary samples. |
| [sampling_methods](src/bin/sampling_methods.rs) | Compare random, Latin-hypercube, hit-and-run, and full-factorial samples. Extend Halton and Sobol sequences and compare points per cell. |
| [runge_kutta_oscillator](src/bin/runge_kutta_oscillator.rs) | Integrate a mass-spring oscillator with Runge-Kutta methods. |
| [signal_filtering](src/bin/signal_filtering.rs) | Smooth, filter, and differentiate a noisy signal, also chunk by chunk. |
| [coefficient_extraction](src/bin/coefficient_extraction.rs) | Recover the coefficients of known polynomials from probes. |
| [color_gallery](src/bin/color_gallery.rs) | Show every color palette and both role colormaps. |
| [performance_score_contour](src/bin/performance_score_contour.rs) | Map two performance measures to deficits, labels, and scores on a grid. |

### Engineering applications

| Binary | What it shows |
| --- | --- |
| [application_beam_point](src/bin/application_beam_point.rs) | Minimize cantilever mass under deflection and stress limits with SQP. |
| [application_truss](src/bin/application_truss.rs) | Solve a two-bar truss and compare the axial forces with hand statics. |
| [application_truss_cases](src/bin/application_truss_cases.rs) | Analyze five planar and spatial trusses and draw deformation, strain, and stress. |
| [application_truss_movable_node_optimization](src/bin/application_truss_movable_node_optimization.rs) | Optimize the node positions of a truss for displacement, mass, or both. |
| [application_truss_movable_node_solution_spaces](src/bin/application_truss_movable_node_solution_spaces.rs) | Compare box and component solution spaces for the node positions of a truss. |
| [application_continuous_area_stiffness](src/bin/application_continuous_area_stiffness.rs) | Compare solution spaces for the varying cross-section areas of two bars. |
| [application_crash](src/bin/application_crash.rs) | Search a box solution space of a two-force car crash and compare it with the exact box. |
| [application_xray](src/bin/application_xray.rs) | Inspect two-variable X-Ray sections of a five-variable crash model. |
| [application_crash_workbook](src/bin/application_crash_workbook.rs) | Run the packaged crash workbook with its compiled evaluator. |
| [application_xray_stored_data](src/bin/application_xray_stored_data.rs) | Explore stored crash responses with X-Ray, without a model. |
| [application_bead_descent](src/bin/application_bead_descent.rs) | Optimize the heights of a bead track and compare with the cycloid. |
| [application_bead_slide_solution_spaces](src/bin/application_bead_slide_solution_spaces.rs) | Compare solution spaces of the heights around the minimum-time curve. |
| [application_product_family](src/bin/application_product_family.rs) | Find shared beam heights for three product variants. |
| [application_uav_seed_search](src/bin/application_uav_seed_search.rs) | Qualify and repair stored quadrotor starts. |
| [application_uav_product_family](src/bin/application_uav_product_family.rs) | Design a family of five quadrotor products with solution spaces, in seven steps. |
| [quadrotor_catalogue](examples/quadrotor_catalogue.rs) | Evaluate the reference quadrotor with a component catalogue. Run it with `--example`, not `--bin`. |

## Library modules

The crate library holds the code that the binaries share, so tests can reach it.
Build its documentation with `cargo doc --manifest-path designoptrs/Cargo.toml -p designopt-examples --open`.

| Module | Content |
| --- | --- |
| [lib.rs](src/lib.rs) | `RunOptions` and `RunOutput`: options, run folder, console record, figures, and figure index. Also the beam and crash models. |
| [run_results](src/run_results.rs) | The `Results.json` format and the helpers that build its values. |
| [sso_figures](src/sso_figures.rs), [batch_figures](src/batch_figures.rs) | Figures of SSO runs and SSO batches. |
| [point_lessons](src/point_lessons.rs), [progress_views](src/progress_views.rs) | Independent checks and progress views of the point-optimization lessons. |
| [gradient_views](src/gradient_views.rs), [population_views](src/population_views.rs) | Path, feasibility and population figures for complete runs. |
| [population_stages](src/population_stages.rs), [bayesian_progress](src/bayesian_progress.rs) | Stage views of population searches and frames of Bayesian runs. |
| [ellipses](src/ellipses.rs) | The two-ellipse requirement-space model. |
| [product_family_demos](src/product_family_demos.rs) | The constructed families of the product-family lessons. |
| [applications](src/applications/mod.rs) | The quadrotor model and its component catalogue. |

The studies keep their models and figures in modules of the same name, such as
[bead_slide_solution_spaces](src/bead_slide_solution_spaces.rs) and [truss_movable_nodes](src/truss_movable_nodes.rs).
