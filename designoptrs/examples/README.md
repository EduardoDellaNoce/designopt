# DesignOptRs examples

Choose your language. Each guide links to runnable lessons with a question to investigate.

[Rust](#learning-path) | [Python](../python/examples/README.md) |
[Julia](../julia/DesignOptRsWrapper/examples/README.md) | [C++](../cpp/examples/README.md)

## Choose a Rust lesson

| I want to | Start here | Continue with |
| --- | --- | --- |
| Find ranges of good designs | [One interval](../crates/designopt-sso/examples/box_interval.rs) | [Solution spaces and requirement spaces](#solution-spaces-and-requirement-spaces) |
| Optimize a single design | [Bounded quadratic](../crates/designopt-point/examples/bounded_quadratic.rs) | [Compare methods](#point-optimization) |
| Compare optimization architectures | [Sellar study](../crates/designopt-mdo/examples/sellar_study.rs) | [Local solvers and work budgets](../crates/designopt-mdo/README.md#coordinate-local-optimizers) |
| Compare ways to enforce feedback | [Coupled disciplines](../crates/designopt-mdo/examples/feedback.rs) | [Run the feedback lesson](../crates/designopt-mdo/README.md) |
| Understand a solver decision | [Why does steepest descent zigzag?](src/bin/steepest_descent.rs) | [Optimization algorithms by tier](optimization_algorithms.md) |
| Learn an expensive response | [Check predictions on held-out points](src/bin/surrogate_regression.rs) | [Surrogate models and data](#surrogate-models-and-data) |
| Share components across products | [Find overlapping intervals](src/bin/product_family_shared_intervals.rs) | [Product families](#product-families) |
| Check an engineering model | [Compare a truss with hand statics](src/bin/application_truss.rs) | [Engineering applications](#engineering-applications) |
| Try a numerical tool | [Compare sampling methods](src/bin/sampling_methods.rs) | [Numerical tools](#numerical-tools) |

The short crate examples or their guides give the Cargo commands.
For the other lessons, see [Run a lesson](#run-a-lesson).
The [data folder](data/README.md) includes the workbooks and the quadrotor catalogue.

## Learning path

Solution space optimization (SSO) searches for a region of designs that meet the requirements.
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

[Choose a topic](#lessons-by-topic) or [trace a solver decision](optimization_algorithms.md).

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
