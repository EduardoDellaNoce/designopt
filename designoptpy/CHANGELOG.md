# Changelog

This file covers every DesignOptPy distribution: `designoptpy`, its component packages, and the Box X-Ray application.

## Unreleased

- Interactive figures with a slider open paused on the first frame. Play, pause, or step one frame in either direction.

- Planar sampling keeps the computed bounds when a solver rounds an optimal point just outside the unit box.
- The behavior test runner uses up to four workers for full runs. Use `--workers 1` to run tests in sequence.
- Release checks run security early and reuse verified wheels across isolated Python and dependency checks.
- `--rerun-failed` now diagnoses only the failed pre-release stage on a fresh snapshot.
- The UAV product family lesson accepts `--no-figures` to save the study without rendering its figures.

## 0.2.0 - 2026-12-31

- Point requires NumPy 2.0 and SciPy 1.18 or later for volume calculations and constrained solves.
- Surrogate requires scikit-learn 1.7 or later for weighted neural network fits.
- Box X-Ray requires Matplotlib 3.11.1 or later for consistent export dimensions.
- OpenDocument imports require python-calamine below 0.11 to preserve error cells and parsing rules.

- XDSM figure export locates `pdflatex` before it enters the temporary diagram directory.

- `plot_point_gradient_progress` now shows the local step and the path side by side by default.
  Use `layout="vertical"` to stack the panels.

- Reduced analyses reject direct response functions that cannot verify bounded private states.

- The Sellar study gives each method a larger row budget and uses separate local and system solver settings.
- Collaborative optimization can tighten its consistency tolerance in stages.
- Quasiseparable decomposition now enforces fixed local response equations in the system problem.
- Enhanced collaborative optimization can include peer response equations in local models.
- Bi-level integrated system synthesis can check first-order stationarity at active local bounds.
- Penalty decomposition scales search steps with penalty curvature and guards against unresolved finite differences.
- Both penalty methods can give each discipline a local copy of its incoming targets.
- Collaborative and quasiseparable optimization recheck the system endpoint after a failed solver leaves a derivative probe last.

- Added `designoptpy-mdo` for coupled analysis, MDF and IDF optimization, with recorded runs, plots and lessons.
- Added state equations and local equation solves for simultaneous analysis and design and all-at-once optimization.
- Added distributed optimization with shared work limits, local decisions and independent system checks.
- Added direct, adjoint and optimal solution sensitivities and replaceable surrogate fitters.
- Added connection, equation and coordination plots and lessons.
- Added separate ownership assignments, architecture compatibility checks and saved comparison studies.
- Added accelerated feedback iterations and optional parallel evaluation of independent disciplines.
- Added dense and sparse Jacobians, objective gradients and per-function counts of actual derivative probes.
- Added per-subproblem solver choices, multilevel target cascading and surrogate validation policies.
- Added typed coordination decisions, execution and hierarchy replays, method plots and benchmark lessons.
- MDF now checks feedback at the requested optimization tolerance before reporting success.
- Reduced formulations check local equation residuals against the run tolerance.
- Distributed methods check the responses used for cost when they change a coupling input.
- Added per-component design scales for monolithic and distributed optimization.
- Retained first and best feasible observations even when a run stops without a returned design.
- Added separate coordination iteration and system evaluation limits and custom subproblem drivers.
- Added constraint Jacobians to Point and analytical derivatives to the monolithic formulations.
- Added optional MDF warm starts and cold retries and parallel IDF evaluations.
- Validated study settings before execution and added warnings for fixed local response targets.
- Saved solver controls, analysis attempts and case definitions. Monolithic archives now use version 3. Coordination and study archives use version 2.
- Added work-based progress replays, mixed-unit and solver lessons and extended design structure matrices with optional pyXDSM export.
- Reorganized mathematical examples by topic. The [examples index](examples/README.md) links to the new script and import locations.
- Bayesian progress plots use a shared exponent when acquisition scores need long tick labels.
- Comparison histories show very small normalized measures in scaled units to keep logarithmic axes readable.
- A corner span or truss mass outside the floating-point range raises its specific error even under strict NumPy overflow settings.
- Differential evolution stage plots identify the donor and the source of each displayed trial coordinate.
- Population stage plots explain the highlighted links and count separate groups of overlapping designs.
- The population search example separates the paths and marks their starts, directions and final designs.
- Box metrics show crowded phase endings in iteration order.
- Truss figures distinguish pinned and roller supports with hatched ground.
- Added `show_node_numbers` to truss plots. The twelve-bar example uses it to trace joints across the three panels.
- Large objective progress matrices give each panel more space. Variable histories can display opposite values near the floating-point limit.

- Quadratic certificates retain the stationarity residual when large curvature terms cancel. An unresolved gap cannot certify an optimum.
- Filter sequential quadratic programming bounds the restoration allowances using the cost of the zero step.
- Pattern search can reuse exact poll repeats with `reuse_poll_values=True`. The default evaluates each request.
- The Nelder–Mead option `defer_constraint_witness` now has the same name in DesignOptRs.
- Replaced `solve_linear_program` with `solve_linear_highs` and `solve_linear_interior_point`. The native method takes `QuadraticInteriorPointOptions`.
- Quadrotor seed repair keeps the evaluated design with the smallest maximum bridged deficit. It reports the solver's final point and status separately.

- Point progress plots now animate by default where supported. Pass `animate=False` for a still figure.
- The point dashboard now includes normalized histories, individual variables and coordinate pairs by default.
- Added `plot_design_matrix` for both orientations of every coordinate pair and one iteration history per row.
- Added `plot_session` to save and display a group of point plots together.
- Optimization lessons now call the solver in `run()`. Use `run(results_folder=None, show_figures=False)` for computation alone.
- Lessons with animated plots now save full-run GIFs. Use `--no-gif` to skip export or `--static` for still figures.

- Added integer and conic lessons on branching, cuts and optimality certificates.

- Added Pareto selection and model-based search lessons with separate predictions and measurements.

- Added global and population search lessons with seeded selection and independent cost checks.

- Added individual lessons on interpolation models, mesh searches, stochastic updates and proximal steps.

- Added individual lessons on linear and quadratic programs and nonlinear constraint methods.

- Added lessons on fitting, solving equations and choosing feasible directions, with residual and feasibility checks.

- Organized direct search and step control lessons around full runs and individual solver decisions.

- Added five line-search lessons that compare trial steps and run steepest descent to completion.

- Moved steepest descent into an ordered optimization course with conjugate gradient, modified Newton and BFGS lessons.

- StoGO and ESCH are also available in DesignOptRs.

- Added illustrated examples of StoGO box selection and ESCH mutation.

- Added `stogo` with two random local starts per box. Its sampled slopes do not certify optimality.
- Added `esch` with 40 parents, 60 offspring and bounded Cauchy mutation. Existing solver defaults are unchanged.

- Recheck affine constraints from their coefficients when cancellation can hide a violation in `solve`.

- Added six illustrated lessons on warm starts, conic constraints, integer cuts and relaxation bounds.

- Prevent constraint backoff from extending verified bounds to a wider domain in sequential workflows.

- Added dual simplex warm starts and reusable bases for changes to bounds and inequality rows.
- Added `branch_and_bound` for mixed-integer linear programs.
- Added optional Gomory cuts to `branch_and_bound`. Cuts are off by default.
- Added `nonlinear_branch_and_bound` with checked convex relaxation bounds.
- Added `outer_approximation` with a mixed-integer linear master and feasibility recovery.
- Added `spatial_branch_and_bound` with interval or estimated curvature bounds.
- Added `solve_conic_program` for linear, second-order cone and semidefinite constraints.

- Added `Interval` arithmetic and Hessian eigenvalue bounds. Finite differences give estimates only.

- Added `ConicProgram` with nonnegative, second-order and positive semidefinite cone blocks.
- Added optional `LinearProgram.integer_variables`. Continuous solvers reject integer restrictions. Existing continuous programs are unchanged.

- Preserved small expected improvements when a large prediction uncertainty offsets a tiny tail probability.
- Reported numerical failure when every sampled hypervolume gain rounds to zero despite a positive total.
- Aligned the six new search methods and resource accounting with DesignOptRs.
- Added six examples of grid refinement, model-based trial selection and Hyperband promotions.
- Added `simplicial_homology_global_optimization` with grid refinement and local Nelder–Mead searches by default.
- Added `radial_basis_optimization` with global and local candidates by default.
- Added `tree_parzen_estimator` with joint density kernels by default.
- Added `random_forest_optimization` with a uniform draw every fifth iteration by default.
- Added `successive_halving` with all Hyperband brackets by default.
- Added `multiobjective_bayesian_optimization` with ParEGO by default and optional expected hypervolume improvement.
- Added `MultiFidelityProblem` with an optional resource cap. Each promotion costs the full requested amount.
- Added `POOL_SIZE_STABLE` for a stable count of candidate minima without a convergence claim.

- Added eight examples that illustrate constrained steps, filter decisions, predictor corrections and polishing.
- Added `cobyqa` for derivative-free quadratic modeling of nonlinear constraints, with a default initial radius of one.
- Added `generalized_reduced_gradient` with Newton corrections and a default initial step of one.
- Added `reduced_hessian_sqp` with dense basis solves and limited-memory curvature updates.
- Added `interior_point` for nonlinear constraints with a monotone barrier update by default.
- Added `trust_region_sqp` with separate normal and tangential steps and a default initial radius of one.
- Added `filter_sqp` with a filter for objective and constraint improvements and a default initial radius of one.
- Added `DUAL_INFEASIBLE` for a verified improving direction without a verified feasible point.
- Added `interior-point` to `solve_quadratic_program` and `LPBackendOptions`. Active set and HiGHS remain the defaults.
- Added `method="admm"` to `solve_quadratic_program`, with adaptive penalties and polishing enabled by default.
- Added Hock–Schittkowski problems 71, 72, 76, 100 and 106 with reference designs and active constraints.

- Fixed Moré–Sorensen steps when nearby eigenvalues mask a solution at the singular shift.
- Added five examples that show how Powell’s derivative-free solvers use samples and respect constraints.
- Added `cobyla` for constrained search with linear interpolation and a default initial radius of one.
- Added `uobyqa` for unconstrained search with a full quadratic model.
- Added `newuoa` for unconstrained search with a minimum-change quadratic model and 2n + 1 samples by default.
- Added `bobyqa` for bounded quadratic interpolation with a default initial radius of one.
- Added `lincoa` for derivative-free search from a feasible start under linear constraints.
- Scalarized Pareto runs count interrupted transformed callbacks and flag incomplete local work.
- Fixed best-feasible selection to ignore unavailable merits and preserve stops without a finite candidate.
- Added `dividing_rectangles` with DIRECT by default, optional DIRECT-L and an optional Lipschitz gap certificate.
- Added `simulated_annealing` with Gaussian visits and geometric cooling by default. Local search is optional.
- Added `basin_hopping` with limited-memory BFGS by default and separate local results.
- Added `multistart` with all starts by default and optional single-linkage and scatter-search filters.
- Added `controlled_random_search` with simplex reflection and local mutation.
- Added `stochastic_ranking_evolution_strategy` with the improved variant by default.
- Added `natural_evolution_strategy` with full covariance by default and a separable option.
- Added `artificial_bee_colony` with feasible-first selection by default.
- Added `ant_colony` for continuous variables with rotated kernels by default.
- Added adaptive geometry survival and its scores to `pareto_search`. Crowding remains the default.
- Added `budget_exhausted` to multiobjective results.
- Added `strength_pareto_evolution` with a fixed mating archive.
- Added `hypervolume_evolution` with exact contributions by default.
- Added `decomposition_evolution` with Tchebycheff scalarization and crossover by default.
- Added `scalarized_pareto_front` with augmented Chebyshev subproblems by default, objective limits and achievement scalarization.
- Added normal boundary intersection with archive dominance checks.
- Added goal attainment, per-goal checks and smooth minimax transformations.
- Added `SolverSpec.local` to identify scalar solvers that can start a local search from one design.
- Extended `OPTIMAL` to verified global gap certificates within tolerance.
- Extended `EVALUATIONS_COMPLETED` to fixed schedules that finish before a budget limit.
- Solver budget messages now distinguish one denied row from a batch of several rows.

- Added examples of rectangle selection, annealing, basin hopping and multistart screening.
- Added examples of population updates in controlled random search, evolution strategies and colony methods.
- Added examples of Pareto survival, decomposition, scalarization, normal boundary intersection and goal attainment.
- Optimization examples now close unretained figures even when you interrupt the display.

- The Powell lesson distinguishes the direction test from the accepted line minimum.
- The mesh adaptive search lesson compares two consecutive orthogonal polls.
- The Subplex lesson shows how changes in the variables determine the next partition.
- The implicit filtering lesson shows which samples change the stencil size and the center.
- The proximal gradient lesson shows when a restart removes momentum.
- The stochastic gradient lesson compares batch losses with the full loss at each epoch endpoint.
- The Powell hybrid lesson compares the stopping evidence for a root and a stationary non-root.
- The Broyden lesson compares direct and inverse updates after the same first step.
- The truncated Newton lesson shows where negative curvature stops the inner iterations.
- The spectral projected gradient lesson compares two reference windows in the same line search.
- The Lanczos lesson compares the subspace solution with a full trust-region solution.
- The reflective least-squares lesson compares a bound hit with a reflected step.
- The Dogbox lesson follows both legs of a step through the intersection of two boxes.
- The linear least-squares lesson compares clipping a coefficient with refitting the free one.
- The feasible directions lesson compares the first steps of Topkis–Veinott and Zoutendijk.
- The gradient projection lesson separates projection onto a face from the step to a corner.
- The quadratic approximation lesson compares two conservative models at the same design.
- `powell_hybrid` and `broyden` solve square systems. A stationary residual above tolerance gives `RESIDUAL_STATIONARY` and `success=False`.
- `proximal_gradient` solves composite problems with optional acceleration and restarts.
- `stochastic_gradient` trains on sample batches. Its final stationarity check uses all samples by default.
- `solve` accepts named solvers for equation, composite and stochastic problems.
- `powell_conjugate_directions` searches a finite box with `brent_search`. The search reports step acceptance and interval convergence separately.
- `pattern_search` adds lower-triangular and orthogonal mesh-adaptive polls and an optional progressive barrier.
- `subplex` applies Nelder–Mead to groups of variables chosen from recent motion.
- `implicit_filtering` uses successively finer stencils to search a noisy objective.
- `feasible_directions` starts from a feasible design and uses Topkis–Veinott by default.
- `gradient_projection` projects onto active constraints and checks multipliers and feasible descent.
- Conservative MMA can use `approximation="quadratic"`. The reciprocal model remains the default.
- Constrained verification counts completed gradients when a later constraint probe exceeds the budget. It rejects infinite test thresholds.
- Best-feasible selection clears stationarity evidence when it returns another design.
- `TrustRegionOptions(subproblem="gltr")` uses Lanczos steps and reports convergence in the explored subspace.
- `trust_region_reflective` keeps free variables inside the bounds and solves the scaled model by singular value decomposition by default.
- `dogbox` fits residuals using a rectangular trust region. Both new nonlinear least-squares methods default to ordinary squared loss.
- `nonnegative_least_squares` and `bounded_least_squares` check the optimality conditions of a linear fit.
- `truncated_newton` uses Hessian-vector products and an Armijo line search by default.
- `spectral_projected_gradient` uses the first Barzilai–Borwein step and a ten-value reference window by default.
- `TrustRegionOptions(subproblem="more-sorensen")` solves the dense ball model and checks its optimality. Steihaug remains the default.
- `EquationProblem` distinguishes a root from a stationary nonzero residual. Only a root succeeds.
- `CompositeProblem` combines a smooth term with a proximal operator. Built-in operators cover the L1 norm, boxes, nonnegative coordinates and Euclidean balls.
- `StochasticProblem` averages batches and charges each objective and gradient sample to the same budget.
- Differential evolution plots show the selected SaDE strategy and how each trial uses its donor. Retained controls also show the strategy probability or the jDE control decision.
- The symmetric rank-one lesson shows how a rejected step changes a trust-region model.
- The robust fit lesson compares ordinary least squares and Huber loss on the same observations.
- The Pareto survival lesson compares crowding, reference directions and aspiration points.
- The mixed-integer lesson follows both children through crossover, mutation and randomized truncation.
- The CMA-ES restart lesson compares how increasing and bi-population restarts spend an evaluation budget.
- The covariance lesson compares full and diagonal CMA-ES sampling ellipses.
- The conservative MMA lesson compares a rejected trial with the accepted retry.
- The quasi-Newton lesson compares the contours and step predictions of DFP and BFGS.
- The conjugate-gradient lesson shows when Powell’s test drops the previous direction.
- The dogleg lesson shows the accepted step on the contours of a quadratic model.
- `TrustRegionOptions.subproblem` adds `"dogleg"` with a Cauchy fallback on Cholesky failure. The default `"steihaug-cg"` keeps existing results.
- `CovarianceMatrixAdaptationOptions.covariance` adds `"diagonal"` for separable problems. The default `"full"` keeps existing results.
- `ParetoSearchOptions.survival` adds `"reference-directions"` for many objectives. The default `"crowding"` keeps existing results.
- `ParetoSearchOptions.survival` adds `"reference-points"` to favor designs near aspiration points. Crowding remains the default.
- `reference_directions`, `normalize_by_intercepts` and `hypervolume_contributions` support Pareto analysis. Contributions are exact unless you request Monte Carlo sampling.
- `QuasiNewtonOptions.update` adds `"dfp"` and the public `dfp_inverse_update` function. The default `"bfgs"` keeps existing results.
- `TrustRegionOptions.hessian` adds `"sr1"` and `"bfgs"` models. The default `"exact"` keeps the existing Hessian source.
- `ConjugateGradientOptions` adds four coefficient formulas and optional Powell restarts. Fletcher–Reeves remains the default. Coefficient callbacks now receive the previous direction as a third argument.
- `MmaOptions.globalization` adds `"conservative"` with `max_inner_iterations` retries. The default `"none"` keeps existing results.
- `CovarianceMatrixAdaptationOptions.restarts` adds `"ipop"` and `"bipop"` with per-run summaries. The default `"none"` keeps the original single run.
- `DifferentialEvolutionOptions.control` adds `"jde"` and `"sade"` for adaptive search. The default `"fixed"` keeps existing results.
- `GeneticAlgorithmOptions` adds Laplace crossover and power mutation for mixed-integer designs. Heuristic crossover and uniform mutation remain the defaults.
- `gauss_newton` and `levenberg_marquardt` add robust losses and report inlier and outlier counts. The default `"linear"` keeps the half sum of squared residuals.
- `plot_wolfe_conditions` shows which trials meet the decrease and slope tests and which step the search accepts.
- The sampling lesson shows how cell counts change when Halton and Sobol samples double.
- `strong_wolfe_search` and `approximate_wolfe_search` add optional line searches. Custom smooth searches now receive a trial gradient callback and bounds.
- `trust_region` accepts analytic Hessian-vector products or differences of gradients. The default still forms the Hessian.
- `point.benchmarks` adds reference minima, active sets and Pareto fronts for solver tests.
- `halton_sample` and `sobol_sample` generate repeatable sequences in a box. Scrambling is off by default.
- `bunch_kaufman` factors symmetric matrices and reports inertia. Its solves and `trust_region_secular_equation` check for loss of small terms.
- `designoptpy-core` keeps font credits in `plotting/_fonts` and limits `NOTICE` to three lines.
- Tests and local checks must omit the subprocess `timeout` keyword or pass `None` directly.
- Static checks warn about parameter names that differ between signatures and docstrings.
- `run_all_tests.py --method-examples` runs point method docstring examples. Failed-test retries restore example collection and strict mode.
- `train_svm_classifier` and `svm_regression_surrogate` no longer advance the legacy global
  NumPy stream (`numpy.random`). `two_class_options` defaults to
  `random_state=SVC_RANDOM_STATE` (0); the one-class and the regression fits restore the
  stream. Classifiers and regressors do not change. `search_workers` above 1 no longer needs an
  explicit integer `random_state`.
- Tall figures: `nearest_shape_size` keeps the nearest shape up to sqrt(2) widths; a figure
  above that takes the golden portrait (1.618 widths), and only a `minimum_height` above the
  golden portrait makes it taller. It no longer picks the 1:2 double portrait. The staged stage
  views and their animations take their height from it; a full-width staged view is 6.4 by
  10.36 inches, and one up to 5 % taller tightens to it. New option `locked_aspect`: panels of
  a fixed aspect that the width limits cannot use added height, so such a figure keeps its
  natural height, or a shape at most 5 % lower. The cross-validation slice views, the ellipse
  family designs, the 3-D quadrotor family figures, and the 3-D boxes of tutorial 8 use it.
- `save_figure` and `save_print_figure` no longer cap the long side of a raster image
  (`RASTER_MAX_SIDE` and the option `max_raster_side` are removed). An explicit `dpi` or
  `resolution` is used exactly. The default resolution is the new `raster_dpi`: `RASTER_DPI`
  (200) when it gives an image whose shorter side is 600 to 1000 pixels (`RASTER_SHORT_SIDE`),
  otherwise the DPI that puts the shorter side at the nearest bound. A single-column figure
  therefore gets a sharper image, and a large figure a smaller file. `raster_dpi` accepts a
  shorter side of 0.01 to 400 inches and raises `ValueError` outside it. A cropped save
  checks each candidate resolution against its region measured at that resolution, with the
  pads of `pad_inches="layout"`, also in `save_print_figure(crop=True)`. If four
  corrections do not reach the range, it keeps the nearest candidate. A vector-only or
  pickle-only export outside that domain uses the figure DPI instead of raising.
- The truss-case figures of `truss_analysis_cases.py` have the full print width (6.4 inches
  square) and a one-column legend, so their text has the size of the style table. The 3-D
  panels take the tick step of their longest side, and every axis writes the fewest decimals.
  A 3-D colorbar starts at the panel top, so the y-axis name stays clear of it.
- The movable-node truss figures and the candidate-region figures of
  `candidate_region_growth_and_update.py` have the full print width (6.4 inches). The
  candidate-region tick labels share the fewest decimals (0, 0.5, 1).
- `set_omission_note` wraps a footer line wider than the figure, as it wraps the note.
- The surrogate views have the full print width: `plot_cross_validation_predictions`,
  `plot_data_scatter_full`, `plot_surrogate_sections`, the measure-variable scatter matrix,
  `plot_classifier_slices`, and `plot_top_down_learning_history`. More panels make a figure
  taller, up to sqrt(2) times its width; a cross-validation grid of many rows takes a tall
  shape, so its panels keep a readable height. A cross-validation grid drops the height that
  its square panels cannot use, so it has no blank band. The default `max_columns` of
  `plot_cross_validation_predictions` is 3 instead of 5. A panel under 2.5 inches breaks its
  title after the fold metrics, puts the fold or measure on its own line when the title is too
  wide, and can take ticks in steps of 4 instead of crowding six labels.
- A Box X-Ray combined export has at most the full print width (6.4 inches): its tiles are 2.0
  to 2.4 inches, and more tiles take more rows. The share table reaches below the last row when
  one tile is too short for it. A matrix export of more than three variables stays wider, with
  2.0-inch tiles. The export chooses the tick values again for its tile size. The combined
  export has the size of its content instead of the next figure shape, so it has no blank band
  between the tiles and the note.
- `XRayRenderPolicy.export_dpi` defaults to None: an export then uses `raster_dpi` of the
  combined figure (new `XRayRenderPolicy.export_resolution`). An explicit value is used exactly.
- The point-optimization dashboard and the population stage views have the full print width
  (6.4 inches) instead of 7.6 to 9.2 inches, so their text has the size of the style table.
  More panels make a figure taller, up to sqrt(2) times its width. A staged view (genetic
  algorithm, differential evolution) takes the tall-figure shape of its four legends and panels
  (the golden portrait at full width), so its panels stay about 2.5 inches wide; its animation
  also grows by its slider band.
  The stage legends break long entries to fit their panel width, and a row of four stage panels
  takes the short stage names. The surface panel of the dashboard has a smaller box, three tick
  intervals per axis, a three-line view note, and a vertical z-axis name.
- The selective design-space projection and the `"series"` layout of the component evolution
  have the full print width; their panels share 6.4 inches. A projection panel under 2.5
  inches gets four tick intervals, and a series of three or more columns breaks its panel
  titles into two lines. The tutorial 9 component figure is a 6.4 by 3.2 inch figure.
- The point progress, gradient norm, population, and multiobjective views have the full print width
  (6.4 inches) instead of 8.6 to 9.6 inches. The constrained progress view is square. The objective
  progress of three or more variables and the scalarized-objective view grow in height, up to
  sqrt(2) times the width.
- A run name in a batch figure has at least a 4.5:1 contrast on white: periwinkle `#8888EE`
  writes its names in `#6363AD`, and mauve `#BB88AA` in `#88637B`. The marks keep their color.
- A batch figure accepts a run style whose color is an RGB tuple; the run-name color no longer
  fails on it.
- The component evolution frames, the purity-normalized box metrics, the population scatter
  matrix, and the top-down learning progress have at most the full print width (6.4 inches).
  The box metrics take three panels per row instead of four. A scatter matrix of four or more
  variables and the slice panels of the component evolution take at most three tick intervals.
- The example figures wider than 6.4 inches have the full print width, and more panels make them
  taller, up to sqrt(2) times the width: `growth_and_measure_alternatives.py`,
  `product_sampling_comparison.py`, `benchmarking_surrogate_figures.py`,
  `visualize_benchmark_functions.py` (Hartman 3-D projection), `color_gallery.py`,
  `trimming_proposals.py`, `product_family_ellipses.py`, `truss_bar_property_solution_spaces.py`,
  and tutorials 3, 4, 6, and 8. Their tick labels share the fewest decimals. The trimming-method
  schematics write their legends at the base text size.
- The README animations `differential_evolution.gif` and `quasi_newton.gif` show the full-width
  figures at the default resolution (shorter side 600 to 1000 pixels), except
  `differential_evolution.gif`, which takes 94 DPI (600 pixels) to stay under 2 MB.
- `AnimationOptions.dpi` defaults to None: a saved animation or frame then uses `raster_dpi` of
  the figure size (new `AnimationController.resolution`). An explicit value is used exactly.
- An animation with a frame slider keeps its footer line above the slider in every frame.
- New `text_color` in `designoptpy.core.plotting`: a shade of a color with at least a 4.5:1
  contrast on white, for text that names a colored mark. The batch figures, the SSO views, and
  `product_family_ellipses.py` use it; the ellipse product numbers now meet 4.5:1.
- The logarithmic strip of a broken axis in a batch figure shows no minor tick labels, so they
  no longer overlap the major labels. The final-measure comparison draws very small or very
  large measures in units of their power of ten and writes it in the axis name, so measures
  from 5e-324 to 1e308 draw. The run names at the line ends keep
  more space between them, so superscripts do not overlap.
- The example legends have the base text size instead of `"small"`:
  `candidate_space_geometry.py`, `compensation_evaluation_order.py`,
  `growth_rate_update_factors.py`, `partial_commonality_score.py`, `trimming_slack.py`, and
  `point_lessons.py`. The trimming-order numbers of `candidate_space_geometry.py` move to the
  free side of a design near the left edge.
- `performance_score_contour.py` labels five contour levels with exact values in a dark shade of
  each line color. `truss_bar_property_solution_spaces.py` writes its axes in mm and GPa, so
  the tick labels are short. The 3-D panels of `bead_slide_solution_spaces.py` keep the axis
  names clear of the tick labels, and the 2-D panels write the fewest decimals.
- The quadrotor product-family figures (`uav_product_family_figures.py`) have the full print
  width (6.4 inches) and the base text size. Each component has one solution-space figure of
  all products (`solution-spaces-all-products`) and, with a save folder, one per product
  (`solution-spaces-product-<p>`), so a 3-D view has the full width. Only the
  all-products figure stays open; `product_views` of `draw_family_figures` and
  `redraw_figures` opens the views of chosen products, also without a save folder. The run
  distributions stack their panels
  and use whole-number count ticks. An assignment figure has its legend below the axes, with
  long group names on two lines, and a two-line title. The 3-D views take at most four ticks
  per axis.
- `plot_truss_element_response` draws compression bars hollow by default: an outline in the bar
  color around a white core. The option `compression_style` ("hollow", "dashed", or "solid")
  replaces `negative_linestyle`. The sign key reads "tension" and "compression", and the new
  `member_line_key` draws these line styles in a shared legend. The joint markers lie above the
  lines.
- The local check runners have no time limit. `run_all_tests.py` loses `--timeout-seconds` and
  exit status 124, and the pre-release stages lose their deadlines and the `timed_out` status.
  `--rerun-failed` repeats only what failed in the last run: the failed tests (and, in a strict
  run, the skipped tests) for `run_all_tests.py`, and the failed stage and the stages after it for
  `run_pre_release_checks.py`. A run that passes leaves nothing to repeat.
- The figure style draws the micro prefix of a unit upright, as in "μs", from the bundled
  font `DesignOpt Text Fallback`, a subset of CMU Serif Roman that follows `cmr10` in the font
  list. Before, the SSO time axes wrote it as the italic mathematics letter `$\mu$`.
- The Box X-Ray share table of a dense export, and the share list of a dense single-projection
  key, give each sample one performance class: good, or its shown violated requirement (or model
  rejected). These shares are rounded together (largest-remainder method), so they add up to
  exactly 100 %. The physically infeasible share has its own last column, because it overlaps
  them. Before, a bad and physically infeasible sample counted in two
  classes, so the shares of a box could add up to more than 100 %.
- A list in a Matplotlib keyword mapping, such as `ProgressStyleOptions(path={"markevery": [1]})`,
  stays a read-only list. Before, it became a tuple, which Matplotlib reads with another meaning:
  a tuple `markevery` is a start and a step, so the figure failed at draw time. A list and a
  tuple in such a mapping no longer compare equal.
- `ProgressStyleOptions.donor_vector` accepts a color as `c`. The faded donor of the
  differential-evolution recombination panel keeps the hue of a caller donor color.
- The largest-violation panel of the constrained progress view keeps its zero level 4 % of the
  drawn height above the axis line also on the symmetric logarithmic scale, so no marker cuts it.
- A static population stage view moves the ring names of a role into the legend entry of that
  role when one of them has no free position, such as "competing members 1, 2" or "candidates
  1, 2 of the highlighted couple", so no name covers a mark or a link. A stack count without a
  free position moves into the footnote, such as "stage 4: 1 kept, 2 discarded at the dark dot".
  The one-column stage panels now name every ring, also the candidates of the survivor panel and
  the donor members of the donor panel.
- The name and count placement of the stage views tests the leader that Matplotlib draws, from
  the text center. A leader no longer crosses a highlighted link, a name, or another leader.
- A zoomed stage panel with its own y limits names its y axis, also in the one-column figure.
- The zoom note of a population stage view is one statement, such as "each panel zoomed in x1, x2
  to the designs of its stage (not the bounds); the zoom of stages 3 and 4 does not use
  the candidates of other couples". The count of the markers outside the views comes first, the
  note "no contour line in the zoomed views: each lies inside one objective band" comes last, and
  the name leaders are dark gray. That note counts a level line that crosses a view between its
  vertices, so it no longer appears when two bands show.
- The design panel of the constrained progress view sits at the top of its cell, level with the
  objective legend.
- The stack note of the scalarized-objectives view takes the note color and size. The normalized
  panel note reads "each objective scaled to [0, 1] over its recorded range".
- Cross-validation figures with metrics define RMSE once, in a note line under the panels.
- The classifier key of the predicted accepted region has a thin gray edge, so it stays visible
  in a gray print.
- A combined Box X-Ray export with a dense projection adds a table of the class shares inside the
  box, one row per projection, in the tile after the last projection, and its note says so. A
  projection is dense above 1,500 marks on the plot of a single image (about 270 marks per
  square inch), so the smaller plots of a combined export are dense with fewer marks.
- The key of a dense X-Ray single-projection image starts the "Inside the solution box" block at
  the key column, half a line below the entries above it.
- The candidate-region trim, grow, and trim-again figure names the region of its triangles "the
  candidate region", not "the drawn region".
- The movable-node truss comparison draws the node movements in dark gray with a white casing,
  so a movement line no longer reads as a slender optimized bar. A line stops at the node markers
  at its ends, so no marker is cut. A label such as "3 node markers overlap" above the drawing,
  with a dotted leader, marks optimized nodes whose markers cover each other.
- A pinned support triangle is light gray (`PHASE_COLOR`) with a dark gray outline, so it stays
  apart from a dark gray deformed truss. A roller support stays white inside.
- `plot_truss_supports_and_loads` accepts one support-marker area per node in
  `support_options["s"]` and centers those triangles on their nodes. It raised `TypeError`.
- A deformed truss is dark gray (`NEUTRAL_COLOR`) by default in `plot_truss_deformation`, because
  blue means compression in the signed response panels. A truss without displacements stays blue.
- The legend of the truss cases is centered in the fourth cell of the figure. The planar cases
  are 9.6 inches square, as in DesignOptRs, and the three axes of a spatial case share one tick
  step.
- A dense X-Ray projection, and every projection of a combined export with the share table, draws
  the full solution-box stroke above the marks.
- `plot_selective_projection` adds a note that counts, per panel, the samples inside the box and
  the bad (not valid) samples among them.
- The 3D panel of the result dashboards draws the stubs of its floor axes toward their labels,
  with the length of the vertical stubs, and leaves out the gray box edges beside the floor axes.
- The SSO purity view adds a caption note when consolidation iterations share points, such as
  "consolidation: 20 iterations at 14 distinct points", because the markers of a shared point
  draw as one.
- The SSO item views (component measures, interval widths) draw an earlier item larger, around
  a later item whose center lies within 0.2 marker sizes (open markers) or 0.3 sizes (filled
  markers), in place of its normal marker. The enlarged marker contains the later marker with a
  clear gap of 1 point. Where its outline would come within 1 point of a marker of the previous
  or next iteration (at that marker's full size, enlarged or not), the earlier marker is drawn
  on top of the later one at its normal size instead. Where the open
  marker of the item already rings its filled marker, the markers stay as they are. Both forms
  take the marker settings of the line, so the caller `line_options` (such as `marker` and
  `alpha`) apply. Only markers that the line draws take part: `visible`, and `markevery` as
  Matplotlib reads it (negative starts, steps, and indices included). A note explains the
  enlarged marker ("enlarged marker: two components at about the same value").
- The SSO purity view draws the consolidation squares in two passes, white underlays first, so
  overlapping squares merge into one shape. The marker of each callout point lies on top with a
  white edge, so the ring shows which of two overlapping markers it names.
- The batch cost view writes "(non-dominated)" after the name of a ringed run when its ring
  encloses the marker center of a dominated run.
- The SSO purity view draws each callout on an opaque white box, so a gridline does not show
  between its glyphs.
- The non-dominated note of the batch cost view reads "no other run has at least its measure at
  no more cost and is strictly better in one".
- The callouts of the SSO purity view measure their text width, so a long callout finds a free
  place beside its point and no longer covers the path.
- The infeasible region of the point contour views draws its faint red fill under the hatch, as
  its legend key shows. The fill was not drawn.
- Design-variable histories draw a larger open marker of an earlier variable where a later
  variable has the same value, so a shared start value keeps both markers visible. Two values
  are the same when their positions on the value axis differ by at most 1e-9 of the panel span,
  so a large offset or a log axis gives no false ring. A ring appears only where both histories
  draw a marker, so a hidden history, marker "None", or a `markevery` selection without that
  iteration gives none. A `markevery` selection selects the rows that Matplotlib marks, also
  with negative indices or a negative step. The open marker takes the marker, size, resolved
  edge color, and opacity of its history, caller path options included. The legend names it
  "same value as the marker inside".
- History panels of the result views widen their value range after the layout, so no marker,
  such as a feasibility ring or the open marker around an equal marker, touches an axis. The
  contour panel of the result dashboards widens both ranges the same way, so a start ring or a
  final diamond on a bound stays clear of the axis lines.
- The 3D surface panel of the point dashboard shows the offset or factor of its vertical tick
  labels, such as "+10⁶", above the axis line. It was hidden with the replaced labels.
- Logarithmic axes of the point histories, the SSO measure views, and the batch views label
  decades at exponents that are multiples of 1, 2, or 5 times a power of ten (`DecadeLocator`),
  such as 10^0, 10^-5, 10^-10.
- `plot_point_optimization_results` defaults `show_surface` and `contour_levels` to None: a
  single-column dashboard leaves out the 3D surface and uses 5 contour levels, so its key labels
  every level. A full-width dashboard keeps the surface and 10 levels.
- The cross-validation and model-section views draw each point key as the plotted point, with
  its size and opacity.
- The steepest-descent example minimizes the elongated quadratic `(x1 - 1)^2 + 2 (x2 + 2)^2`, so
  its objective history shows linear convergence over several iterations.
- The 3D panel of the result dashboards draws its vertical axis above the wire box: a black line
  that ends at the box corners, with outward stubs of the 2D tick length. The gray box no longer
  covers the axis, and no black cap shows after the top label.
- The movable-node truss example joins each moved node of the initial truss to its optimized
  position with a line, keyed "node movement".
- The spatial truss cases use the camera azimuth -75 degrees (was -60), so the two compressed
  bars of the twelve-bar truss no longer share one projected path.
- The trim, grow, and trim-again figure of the candidate-region example outlines the region of the
  previous stage (dashed, "previous stage"), so the growth step is visible.
- Figure notes use one line spacing (`NOTE_LINE_SPACING`, 1.4 lines), so wrapped note lines
  no longer touch. The omission note and the SSO and batch notes use it.
- The batch sensitivity view counts the context runs hidden under each marker. A run is hidden
  when its marker lies inside the outline of the marker above it, also under the larger
  reference diamond; a partly visible marker is not counted. The count stands below left of its
  marker. It names the reference run ("+3 hidden under S001"), gives the range of hidden values
  that read differently from the covering value ("+4 hidden: 0.980 to 1.000"), and states how
  many hidden runs have the other fill ("+1 hidden (1 open)").
- The batch cost views draw a white halo around each run marker, so two runs at almost one point
  stay two marks.
- Batch final-value labels start past the reference line instead of on it.
- SSO figure notes break after a clause ("; ", then ", ") and take the narrowest width with the
  same line count, so no clause breaks across lines.
- The iteration axis of the SSO metric views leaves room for the last-iteration ring and the
  returned-box diamond, so they do not touch the right axis at one column.
- ComponentMeasures: the open "before trimming" marker keeps a white gap around the filled
  marker, and the keys read "before trimming (open markers)" and "after trimming (filled
  markers)".
- ComponentMeasures and IntervalSizeNormalized end the axis at the nice tick at or above the
  largest value (was 1.1 times the largest value), or just above a largest value on a tick.
- SSO callouts: a leader does not leave its ring through a marker centered outside the ring, and
  a callout avoids text on a horizontal gridline. A callout also tries four shallow directions
  beside its point. A callout of a point that several iterations share names them all, such as
  "last, k = 35 to 40".
- TotalTimeElapsed names the unattributed rows "time not attributed to a stage" and
  "n minor stages and time not attributed", and its time axes follow the AutoLocator tick count.
- The two-ellipse box lesson figure is 0.35 inch taller, so its plot keeps two thirds of the
  width above the three-line note.
- The timing views report time not attributed to a stage once it exceeds a millionth of the run
  time (was 0.1 %), so the stage shares add up to the run time.
- The contour panel of `plot_point_optimization_results` puts its legend in two columns: path
  symbols, then constraint symbols.
- The Bayesian optimization figure titles are centered over the axes, as their legends are.
- The genetic-algorithm and differential-evolution stage figures put one legend above each
  stage panel. At the single width, the four stages form a 2 x 2 grid that takes its content
  height, and long legend entries wrap inside their column.
- Markers outside a zoomed stage or population view are edge triangles in their marker color
  (filled or open), not gray. Each legend class then has a matching mark.
- The static 3D objective progress view puts its key under the title, centered over all panels,
  in a square figure, so the objective history keeps its whole corner cell. The pair panels draw
  the earlier populations in light gray, and the key names them and the design bounds.
- The objective progress view of a population method names its markers "best design of an
  iteration".
- The search-path lesson figure draws contour lines only, as DesignOptRs does. The analytical
  minima are plus signs above the paths, and an earlier run has larger markers, so runs that end
  at one design stay visible as nested shapes.
- A column legend that would pass the right figure edge ends at that edge.
- The search-path lesson figure draws a marker of a design on a bound whole, not clipped.
- The line-search view on a linear step axis leaves 8 % of the objective range below the curve and
  5 % above it, so the accepted-trial ring clears the axis.
- The objective progress key of a population method reads "best-design color: light early, dark
  late": the population points are gray, not colored by iteration.
- Differential-evolution recombination draws the donor stars with a faded fill and a full edge.
- Stage figures place the ring names and the stack count of a panel in one step. A label takes
  the nearest position whose text covers no marker, ring, highlighted link, arrow, other label,
  or axes edge, and whose leader crosses no marker, ring, label, or leader. The most constrained
  label chooses first. The scalarized-objective stack note uses the same step.
- The gradient arrow of `plot_point_optimization_results` starts at the start design. It shows
  the gradient when at least half of it fits in the domain, otherwise the negative gradient. The
  key names the drawn direction.
- A linear-program history without constraint records rings its feasible designs and crosses
  its infeasible ones, from one batch evaluation of the constraints.
- The 3D surface panel has a smooth edge and 1, 2, 2.5, or 5 tick steps. Its z tick labels are
  level with their ticks, left of the axis.
- A legend line marker, its edge included, is at most one text size high, so the markers of two
  rows do not touch.
- Stage figures: the marker inside a highlight square keeps the size of its class, and the
  single-width survivor stage keeps the name "4. survivor selection".
- The line-search view gives its trial markers a white halo, so two close trials stay apart. The
  gradient-progress local-view label has an opaque box, as in DesignOptRs.
- The new-design diamond of `plot_bayesian` is larger, lighter, and translucent, so an earlier
  design under it stays visible.
- The Box X-Ray projection note wraps into lines of balanced width, and a one-letter word or
  "the" stays with the next word.
- Examples: the candidate-region stage figures share one tick step on both axes, wrap long panel
  titles per column, and fit the figure height to the square panels, so no blank band remains.
  The growth figure counts, per panel, the rejected samples inside the drawn region that
  component 2 excludes (open triangles) and those that every component region holds (filled
  squares). All samples lie above the region outline. The hollow-sphere projections are in one row. The saved planar movable-node truss
  figures are cut to their drawing, without a blank band.
- New `column` option of `plot_point_optimization_results` and
  `plot_objective_value_progress_nd`. `column="single"` stacks the panels in one 3.4-inch
  column with the single-column text sizes, as DesignOptRs does. The default
  `subplot_structure` of the dashboard is now None: "grid" at the full width, "vertical" at the
  single width.
- New `designoptpy.core.plotting.figures.tick_locator` places ticks at 1, 2, 2.5, or 5 times a
  power of ten. The point, surrogate, SSO, and truss views use it, so no axis steps by 3, 4,
  0.4, or 1.5, also on the design-path panels and the scalarized views, as DesignOptRs does.
- The SSO figures write value labels and panel titles in the shared text ink (was #222 or #333
  beside black tick labels). The truss ranking measures its element numbers at their drawn size
  when it decides whether they fit horizontally. The box tutorial takes its note sizes from the
  size table.
- New `designoptpy.core.plotting.figures.wrap_note` breaks a note at its widest clause
  boundary that fits a measured width. Omission notes, stage titles, and stage footnotes use
  it, so no note runs past the figure edge.
- The genetic-algorithm and differential-evolution stage figures (`plot_population_progress`)
  place member names and counts again after the zoom and the final layout. Names no longer
  overlap markers or other names. A zoomed panel labels its own ticks. The one-column legend
  lists only the entries that the panels draw, and the footnote shows one sentence per line.
- Contour backgrounds of the point views state "(lighter = lower)" in their notes. The
  steepest-descent example evaluates its contours on 101 nodes per coordinate, so the grid holds
  the minimum and the color key starts at 0 (was 0.00255).
- Feasible records in the constraint views are green open rings, so feasibility does not
  depend on color alone. The evaluated initial design gets a ring too.
- The accepted step of the line-search view is an open green ring (dashed when the criterion
  is not met) with a small dot in its center, so the trials below it stay visible. The legend key
  shows the ring and the dot together.
- The scalarized-objectives figure draws the scalar history in its free projection cell, and a
  line that equals an earlier one is dashed with open markers.
- The search-paths figure of `point_lessons.py` is square, names its title "Best-design paths
  on objective contours", and puts its legend under the title. The legend title states that a
  marker is the best design of an iteration.
- The result dashboard (`plot_point_optimization_results`) gives the design-variable history at
  least three ticks and moves the 3D z label clear of its tick labels. The secondary headings
  and notes of the result views use the shared note color #444 instead of #555.
- The constraint-progress example names its method "Sequential quadratic programming (SQP)".
- The option sensitivity figures (`plot_batch_box_metrics`, `plot_batch_component_metrics`)
  write the equal total of the joined runs once, as "joined runs: N", ending at the last joined
  point. The reference marker is drawn whole. Open context markers have a darker, wider edge.
- The batch cost comparison names the non-dominated runs in its caption, and the final-value
  labels use a white halo instead of a white box, so grid lines stay visible. A caption note
  no longer ends with a line of one or two words.
- The box metric views mark the returned measure. TotalMeasure draws a diamond at the returned
  box measure beside the ring of the last iteration, names both in the legend, and explains why
  they differ: the returned V of a box run is the unweighted box measure, and that of a
  component run is the product of the returned region measures. With requirement spaces, a box
  run notes that the iteration V is weighted by the sampled useful fraction. The band between
  the two lines reads "decrease in V by trimming", not "trimmed away": it is not the removed
  volume. Only equal values read "returned V = ... (= last iteration)": unequal values that
  round alike are written with the digits that tell them apart, and a run without a returned
  measure states only the last value, with the note "returned V: not recorded". IntervalBounds
  writes "last iteration [a, b]" instead of "final [a, b]".
- The size-purity path (NormalizedMeasureSample) places the "last" callout first, so the
  "first" leader no longer crosses it, keeps a ring near zero inside the axes, and draws smaller
  points (DesignOptRs sizes), so the consolidation points stay apart.
- The component-measure views draw the dashed line of a light item (cyan) in its own hue on a
  darker outline, and the "before trimming" key holds three whole dashes. The TotalTimeElapsed
  lower-panel note wraps at the axes width and writes "< 2 %" with the spacing of the bar labels.
  Notes below the panels have the legend line spacing.
- The two-ellipses examples put the title above the centered legend, fit the figure height to
  the square axes, and use one tick step on both axes. The box example notes which designs the
  requirement-space rule accepts and counts as useful, and when the box can hold physically
  infeasible designs. The component example draws each component requirement space in its
  ComponentMeasures color (a bar inside the axis of a one-variable component) and the product
  of the component requirement spaces in purple.
- `plot_projection` has a `box_label` option ("solution box" by default). The hollow-sphere
  projection example names its fixed box "design box": the box holds bad designs.
  `plot_selective_projection` writes its sampling notes centered below the panels in the
  note style, and its legend reads row by row, sample classes before the box elements. A
  figure that it sizes itself is lowered to its square panels, without empty bands above and
  below.
- `plot_projection` draws the solution box in two layers: the full outline below the samples and
  a 0.6-point centerline above them. The box edge stays continuous and hides no sample. The Box
  X-Ray projections use the same outline. The interval guides lost their white halo.
- `plot_selective_projection` uses up to six tick intervals per axis (was four), so the
  hollow-sphere example shows ticks at -6, -4, ..., 6.
- The truss analysis example fills its legend by rows of two: one row each for undeformed and
  deformed, and for tension and compression.
- Truss legends draw an applied load as an arrow (new `load_legend_key` for shared keys) and
  center the support triangle on its text line; the drawn triangle still hangs below its node.
  The movable-node truss figures put the drawing directly below the legend; the margin that pads
  the saved image to its shape goes below the drawing.
- X-Ray projection titles state their scope: "Inside the solution box: 65 of 264 good (25 %)"
  (was "Solution box: ..."), and the note of a single-projection export says that the legend
  counts all shown samples. The note calls the key the legend, as the figure does. The band outside the design space has the gray outline of its key.
- A dense X-Ray single-projection export (more than 1,500 marks) lists the samples inside the
  box and the share of each class among them in its key, as DesignOptRs does, and its note says
  so. A physically infeasible sample that also violates a requirement counts once in the sample
  count and in each of its two classes, so the shares can add up to more than 100 %. The note
  pointed to the Class shares display of the window.
- The candidate-region stage figures write their notes below the panels in the note style
  (were the legend title). The growth note states the design-space bounds ("grown by 0.12: 1 %
  of the design-space width, from -6 to 6"), and the trim-grow-trim figure explains why a not
  acceptable sample can lie inside the drawn component region.
- The candidate-region stage figures (`candidate_region_growth_and_update.py`) break a panel
  title wider than its panel into two lines. The right-column title "planar-trimming: updated
  with the second batch" ran past the figure edge.
- The UAV product-family histogram example draws its "No finite results" note in the muted
  note color at the legend size, as DesignOptRs does.
- `plot_data_scatter_full` targets three tick intervals on each matrix axis and keeps the
  Matplotlib minimum of two ticks. A narrow range such as 250 to 290 gets the labels 260 and
  280, not five labels that run together.
- SSO callout leaders (`_label_iterations`) weigh each marker that they cross or graze,
  without the cap of 3, and coincident markers count once. A leader through a dense marker
  cluster now ranks below a leader past one marker. Leaders lie below the markers and the
  callout texts above them, so a leader never cuts a marker.
- An omission note below the panels names the source items that a figure leaves out, such as
  "records shown: 2; omitted from at least one panel as nonfinite: 1". It appears only when an
  item is omitted, once per figure, and counts each item once also when several panels draw
  it. Its lines break between clauses, and a clause wider than the figure breaks between words.
  Views: the point dashboard, design-variable summaries, Pareto archive, scalarized
  objectives, objective and constrained progress, the population summary (`plot_population`:
  nonfinite best-objective records, such as barrier merits of `+inf`, and population members
  with a nonfinite projected coordinate), and the line-search views (updated per
  animation frame); the surrogate scatter matrices and cross-validation plots; and the SSO
  batch comparison, sensitivity, cost, final-value, and box/component comparison figures, where
  the note ends the caption. New in `designoptpy.core.plotting.figures`: `ItemCount`,
  `omission_note`, and `set_omission_note`.
- `plot_point_optimization_contour_2d` draws an equal-scale map in the ISO landscape shape,
  not a square: the key beside the map took width, so the square figure left white bands above
  and below the map. The map now takes about 85 % of the figure height instead of 68 %.
- The seven figure shapes are documented as defaults that the views choose, not as the only
  allowed sizes; 2:1 is the widest advised shape for a row of panels. The movable-node truss
  example draws a planar truss wider than 3:1 (36-coordinate-planar) in a 4:1 band under its
  legend, instead of a strip of an ISO picture.
- `save_figure` caps the long side of a raster image at 1920 pixels (new
  `RASTER_MAX_SIDE`, option `max_raster_side`). A larger figure gets the largest whole DPI
  that fits, and one console line states the size and the DPI. Smaller figures keep 200 DPI.
- One size table for every DesignOptPy figure (#36): 10-point tick labels, general text,
  legends, and notes; 11-point axis labels and panel titles; 12-point figure titles;
  1.5-point data lines; 4.5-point markers; 0.8-point spines and 0.5-point grid lines. The
  previous base size was 12 points. New in `designoptpy.core.plotting`: `FONT_SIZE`,
  `TEXT_SIZE_FACTORS`, `TextCategory`, `text_size`, `LINE_WIDTH`, `MARKER_SIZE`,
  `SPINE_WIDTH`, and `GRID_WIDTH`. The figures name a text category instead of a literal size.
- The single-column layout scales text, data lines, and markers by one factor, 0.8, so its
  smallest text is 8 points (was 0.75 for text, 0.85 for lines, and 0.7 for markers).
  `ColumnLayout` has one `scale` field in place of `text_scale`, `line_scale`, and
  `mark_scale`.
- New `LEGEND_SPACING` in `designoptpy.core.plotting`: compact legend metrics of symbol
  length 1.6, symbol gap 0.5, column gap 1.2, and row gap 0.3 text sizes. `figure_style` sets
  them, and the point-view legends pass them directly, so a legend that an animation frame
  rebuilds keeps them. `style_axes` defaults to the new sizes.
- New `MINIMUM_TEXT_SIZE` (8 points) in `designoptpy.core.plotting`: no view shrinks text below
  it. The row names of the batch comparison dot chart keep the tick size, and the figure grows
  with the run count; only a batch too large for a 1:2 figure shrinks its names, to at least
  8 points (was 6 points from 50 runs on).
- `format_figure_text` gives figure titles (`suptitle`) the new `figure_title_font_size`
  (12 points), left and right axes titles the panel-title size, legend titles the legend size,
  and `supxlabel` and `supylabel` the axis-label size. They took `text_font_size`.
- A panel title is at least as large as the axis labels of its panel. The X-Ray projection
  titles, such as "Inside the solution box: 33 of 256 good", were smaller than the axis labels. A narrow
  X-Ray tile now wraps its titles onto two lines first, then shortens them, and shrinks them,
  to at least 8 points, only when no form fits, as in a dense matrix view. The Bayesian
  acquisition and history panel titles have the panel-title size (were the legend size).
- Notes are dark grey (`NEUTRAL_COLOR`) at the legend size and centered below or above the
  panels, line by line, and the legends above point panels are centered over their panel.
  Point-view notes were black and left-aligned; X-Ray export notes and SSO notes were
  left-aligned.
- `PlotOptions.axis_font_size` and `PlotOptions.title_font_size`, and the `axis_font_size` of
  `plot_point_optimization_contour_2d`, default to None, which keeps the sizes of the shared
  style (were 12, 14, and 14 points).
- Stage-figure titles and notes break after semicolons, then after commas, and a last line
  never holds one word alone.
- The cross-validation markers and the other sparse surrogate scatters have the shared marker
  size (4.5-point diameter); they stay translucent. The SSO interval-width markers also base
  on it (were 6 points), and their light-line underlays scale with the single-column layout.
- New `ExactDecimalFormatter` in `designoptpy.core.plotting`: a `ScalarFormatter` whose labels
  use the fewest decimals that write every tick exactly, with no decimals on a whole number, so
  an axis reads "0, 0.5, 1" and "1.75, 1.80", never "0.0" or "1.8" beside "1.75", and ticks 1
  and 1.0001 read "1" and "1.0001". The SSO time and thousands axes and the round ticks of the
  truss color keys use it. When more than 20 decimals would be needed, each label gets its own
  exact significant digits, so a nonzero tick never reads as zero. The offset, power of ten,
  math text, and locale stay those of `ScalarFormatter`.
- New `use_exact_decimal_ticks` in `designoptpy.core.plotting` gives every plain scalar axis of
  a figure an `ExactDecimalFormatter` with the same offset (also a forced numeric offset), math
  text, `usetex`, and locale settings. The point, surrogate, SSO, and SSO batch figures use it,
  and the X-ray projections and class-share profiles use the formatter, so the SSO purity axis
  reads "0, 0.5, 1". The fixed ticks of the SSO batch and box-bound views follow the same rule:
  "0.05, 0.10, 1" for tested option values and "0.90, 0.95, 1" on the purity detail panels. A
  layout call outside the style context keeps the math-text minus sign.
- Point-result coordinate ticks and colorbar labels write a whole number without decimals
  ("0, 0.25, 0.50, 0.75, 1"), also below a tick step of 0.001 ("1, 1.00025, 1.00050"); ticks below
  0.001 share one power of ten. The colorbar end labels are padded to the tick decimals, also
  for a negative range and in power form: "$-1.80$" beside "$-1.75$" (#34). The labeled level
  edges of a contour key share one decimal count, and a whole level has none ("1.50, 2, 2.25").
  A contour key adds digits when two levels would get the same label, up to 17 significant
  digits, so levels on a large offset read "1.0000002 × 10⁶, 1.0000004 × 10⁶" and not "1 × 10⁶"
  for each.
- Truss colorbar ticks share one decimal count, and the end labels have at least that count.
  When the round ticks are below 0.001 or at least 100000, all labels are mantissas of one
  common factor, shown once at the colorbar end: "1.50, 1.55, ..., 1.80" with "×10⁻⁵".
- The 3-D classifier views write their tick labels with `ExactDecimalFormatter`, as the 2-D
  views do.
- The end marker of a point design path is labeled "final design", not "final".
- `ITEM_COLORS` has eight colors: blue, cyan, yellow, purple, periwinkle `#8888EE`, dark brown
  `#664400`, ultramarine `#1100EE`, and mauve `#BB88AA`. Simulated protanopia, deuteranopia, and
  tritanopia keep every role pair at least CIEDE2000 11.5 apart, except blue and the good green
  (8.6 under tritanopia). `ITEM_LINESTYLES` has eight entries.
- New `ITEMS_PER_LINE_STYLE` (6): item lines change line style after every six items, so items 7
  and 8 are dashed and the first 24 items differ in color or line style.
- The batch views give up to eight runs their own item color, not a darker shade of a repeated
  color.
- `SIGNED_COLORMAP` runs from blue through grey to ochre instead of purple.
- New `INFEASIBLE_RING_COLOR` (`#77333C`, the bad red at half brightness) colors the rings of
  physically infeasible designs in the projections and in the Box X-Ray.
- The contour background of the point views runs from white to `#97A8BA`, with contour lines in
  `#6F7E8E`, so the bands stay visible on a light screen.
- The level key of a contour background labels every level when the labels fit, else every n-th
  level with the smallest n that fits. The top level is always labeled.
- The infeasible-region hatch of the point views is finer (`"////"`).
- The gradient arrow of the gradient progress view has a short-dashed shaft and a solid head, in
  the view and in its legend. The search direction stays solid. `gradient_arrow` options are now
  `FancyArrowPatch` properties. The head shrinks to the drawn length of a short arrow and is left
  out when its outline alone does not fit.
- Examples: the fifth UAV product takes the fifth item color (periwinkle), not the dark grey of
  reference lines.
- `figure_size` has seven shapes, named by side ratio and orientation: `"double_landscape"` (2:1),
  `"golden_landscape"` (the default), `"iso_landscape"` (the ISO 216 ratio, sqrt 2), `"square"`,
  `"iso_portrait"`, `"golden_portrait"`, and `"double_portrait"` (1:2). The names `"landscape"`
  and `"portrait"` are removed. At one column, `"double_landscape"` gives the golden size.
- New `nearest_shape_size(width, height, minimum_height=0.0)` returns the width and the height of
  the nearest figure shape. New constants `ISO_RATIO` and `SHAPE_RATIOS`.
- `set_figure_size(..., units="pixels")` and `save_print_figure` sizes in pixels are now the
  pixels of the saved PNG at `RASTER_DPI`. Before, they counted screen pixels, so a saved PNG
  was twice the requested size. A window position in pixels still counts screen pixels.
- Library figures whose height follows their content snap to the nearest figure shape at the
  full width: the SSO run views and batch views, the point-result grids, the surrogate grids, and
  the selective projections. A view that grew to fit its axes takes the lowest shape that holds
  it. The batch final-value views are 6.4 inches wide instead of 7.2. Smaller default cells keep
  most saved figures at most 9.6 inches (1920 pixels) long: the cross-validation grid, the
  scalarized-objective grid, and the 2 x 2 population stage grid. The constrained progress view
  is 9.6 by 6.79 inches, and the gradient progress view 9.6 by 4.8 inches.
- The Box X-Ray exports its images at `RASTER_DPI` (200 DPI) instead of 300 DPI, so the export
  text has the screen size of the other figures. A hidden window has 3.2-inch tiles instead of 3.6.
- The constrained progress view of two variables shows the design space on the left and the
  objective and violation histories stacked on the right, instead of three panels in one row.
  A population stage view of one variable pair uses a 2 x 2 grid.
- The examples save their figures in the seven shapes: side-by-side pairs are 2:1, rows of three
  panels wrap into two rows, and the tutorial 04 and 06 figures are ISO 216 landscapes. Smaller
  default panels keep most example figures at most 9.6 inches (1920 pixels) long.
- plot_box_metrics: TotalMeasure uses a logarithmic measure axis when all measures are positive and
  span more than a factor of 100 (at most 8 decades below a power-of-ten top tick), and always shows
  the cumulative-evaluation axis on top.
- plot_box_metrics: off-scale values get thin arrows or one bracket, a dashed connector, and one
  caption note that names the series.
- plot_box_metrics: a caption note names the iterations where a recorded value is not finite.
- plot_box_metrics: item views of 7 to 24 items split into stacked panels of at most six items,
  each with its own key; interval-width axes fit the data; interval bounds show the trimmed-away
  band.
- plot_box_metrics: NormalizedMeasureSample uses the 8-decade log range, marks smaller measures at
  the bottom edge, draws open direction heads, and explains the iteration colors in a caption note
  instead of a colorbar.
- plot_box_metrics: stage colors follow the stage identity; legends fill left-aligned rows in a
  centered block; iteration axes have no tick at 0; fraction ticks read 0, 0.5, 1.
- plot_box_metrics: sample-count bars are light grey with a thin edge, with nested markers; the
  legend lists acceptable and useful counts before their combined count.
- plot_box_metrics: full-width one-axes views take the golden landscape unless the axes would be
  lower than 0.234 times the width.
- plot_box_metrics, plot_component_metrics, and the Box X-Ray matrix legend do not fail when a
  Matplotlib release removes a private legend attribute that they use. They warn once with a
  `RuntimeWarning` that names the attribute and the Matplotlib version, and use plain Matplotlib
  legend columns.
- plot_projection draws bad marks above the valid dots, shrinks dense markers to 15 % of their area,
  and draws valid dots with a thin edge.
- plot_selective_projection places the legend and the panels as one block, spaces its legend title
  lines, keys a plain ring as 'physically infeasible and good', and adds the key 'physically
  infeasible and bad' when such designs are drawn.
- plot_component_evolution uses one tick rule on both axes, left-aligned panel titles, a dashed
  'region at the start' key, the series title '(panels span the design space)', acceptable dots
  without an edge, and a two-row series legend when it fits.
- plot_intervals (one box) adds a legend, the x label 'design variable', and the interval values
  beside the bar ends.
- Three-dimensional candidate slices shade planar facets flat and give crease triangles the nearest
  facet brightness, so creases are sharp lines.
- Examples: tutorial 02 names the sphere requirement and draws the 3-D box in the orthographic view
  of DesignOptRs; tutorial 09 shows component regions with row names and matches the DesignOptRs
  mark weights; the growth example states the growth distance as a share of the design-space width.
- Batch cost view: the purity-ignored front is a light underlay and the purity-1 front a dark
  dash-dot line on top.
- Batch cost view: names avoid lines and each other, overlapping points share a cluster letter, and
  a short cluster key with '(reference)' marks is written in the caption; the many-run view is
  square. A name keeps 2.5 points from the outer edge of the ring of each front run that it names.
- Batch and comparison views: open markers (last sample purity below 1) have a white face and a ring
  no heavier than the run line.
- End labels avoid drawn lines, carry leaders when moved, and use darker text for light run colors.
- History views: runs with equal values alternate their markers along shared points, and a caption
  line explains it.
- Comparison views: block titles take the axis-label size; the range band follows crossings, stops
  at run ends, and continues into the peak panel.
- Measure ratio view: two diagonal break strokes per axis end; the axis label is centered on the
  whole broken axis.
- Purity path view: four small panels per row, one y label per method row, and one arrowhead on the
  last long movement of each path.
- Final-value views write the last sample purity beside every dot and keep row ticks on the first
  panel.
- Legends: a marker-only key stands next to its text.
- Point progress views use one term per concept: 'design path', 'best-design path', 'final design',
  and 'accepted trial'. The accepted-trial entry names its recorded phase.
- plot_gradients and plot_line_search take optimization_method for the figure title. The trial-order
  view states the iteration and trial count, and labels the first and last trial.
- Line-search progress uses a symmetric-logarithmic step axis for wide step ranges and a logarithmic
  objective axis for wide positive ranges, starting at a power of ten. It adds 2 % step padding.
  Animations name the ringed trial in the legend title.
- Animation sliders show 'frame / count', and the faded-entries note sits below the slider. Faded
  labels keep readable contrast. SliderOptions.bottom defaults to 0.07.
- Gradient progress uses a golden 2-D figure. It draws the local-view window at its true size and
  marks the step end in the whole-space panel. With three variables it uses an ISO figure, an
  orthographic projection, closed pane outlines, and filled arrow heads.
- Constraint progress names the background 'merit' only when the evaluation options add a constraint
  term. An all-zero violation axis shows 0 and the tolerance with one shared power of ten. The
  tolerance and off-scale start entries state their values. Static legends list only the marker
  kinds they draw.
- Objective progress draws a wider cased path with the final population above it. It has equal
  pair-matrix gaps for five or six variables, solid negative contour levels, and the start ring
  below the recorded designs.
- Fix: 3-D animation legends fade the final-design entry before the last frame.
- Differential-evolution stage figures name the donor members r1, r2 and r3, and title the donor
  panel with x_r1 + F (x_r2 - x_r3). They draw the step and the difference apart. The footnote
  states the bound projection and the recombination rule.
- Population figures zoom a variable when its central designs span at most one third of the axis
  range (was 15 %). The central designs leave out the floor(0.01 n) smallest and largest values.
- Stage views zoom each stage after the zoom of the whole figure when there is one variable pair.
  With several pairs, they use one window per row. Genetic-algorithm stages 3 and 4 leave out the
  candidates of other couples. Zoomed DE and GA panels give up equal scaling.
- Stack counts on zoomed axes use the axis range. The footnote defines stack counts.
- Zoom, sample and count notes are footnotes. Titles hold the method and the decision.
- One-column stage figures use one shared legend, grouped by stage.
- Names avoid leader crossings, long leaders, velocity arrows and other names. Overlapping rings
  share one name. Leaders are thin and light grey, and step arrows end at the ring edge. A name or
  a leader does not cover the highlighted links, such as the link from a GA child to its parent.
- Particle-swarm stage views default to rows = ceil(sqrt(n)) and a two-column legend.
- New texts: 'child' in all GA texts, 'member paired with a child', 'step of the highlighted
  particle', 'links to its personal and global best positions', and 'parent 1'.
- plot_population for one variable spans the bounds and adds a title and member counts per row. The
  single-population progress view uses the square shape.
- Scalarized objectives view: each objective pair is drawn once, with one shared color key. The key
  handles a start value beyond the scale and uses a log scale for wide positive ranges. The bottom
  row states its normalization. When earlier records lie under the final marker, the note
  'final + n earlier records here' points to it.
- Optimization dashboard: one shared colorbar for the projections. The landscape legend is outside
  the layout. The 3-D surface is orthographic (azimuth 35 degrees, elevation 25 degrees), with box
  edges, angle shading and horizontal axis names. The dashboard shows one variable legend when the
  normalized row repeats the same variables.
- Infeasible designs in history panels are stroked red crosses with a white halo.
- Normalized panels use the range [-0.05, 1.05], so markers at zero stay whole.
- Pareto view: centered headings and the legend entry 'archive design'. The archive is joined by a
  line only for at most 40 designs. Final members are marked as archived (open circle) or not
  archived (open square), with counts. The magnification is measured on the drawn panel. The
  objective legend has two columns above the panel and fits in its width, so it does not make the
  panel narrower. Its entries read 'final, archived (n)', 'final, not archived (n)', and 'archive,
  in first-objective order'.
- Bayesian history: the incumbent line reads 'incumbent: best design so far', with open markers
  before the first feasible observation, the x label 'iteration (0: initial designs)', larger
  PF-alone squares, and a lower axis that starts below 0.
- Bayesian frame: saved at 1:1. A shorter zero-acquisition note stands beside the selected-design
  lines.
- plot_results uses 10 quantile levels, as the dashboard does. The quick summary has equal panel
  heights and a level key.
- Design-variable summary: 2:1 portrait with ticks on round bounds. Contour view: square figure with
  the grid under the fill.
- Legends of result and Bayesian figures are centered on their panel.
- plot_data_scatter_full draws the lower triangle with a histogram of each column on the diagonal,
  all on one count scale; full_grid replaces skip_lower_triangle.
- plot_cross_validation_predictions defaults to max_columns=5; per-fold figures add a footer with
  the pooled metrics, and pooled panel titles name the measure.
- Classifier and top-down progress figures place a two-column legend, titled with the figure title,
  above a square plot.
- Classifier views use the term 'outside the prediction range (training extrema)', a closed frame,
  opaque rejected crosses with a white outline, and hatch lines at least 0.1 inch apart.
- plot_classifier_decision_boundary_2d draws the boundary under the training markers by default
  (zorder=1.5).
- plot_classifier_decision_boundary_3d closes the accepted region at the training range with grey
  caps and writes tick labels without trailing zeros.
- plot_classifier_slices has a title parameter and is 8 inches wide.
- Top-down progress figures are titled 'Round k', name the region within the limits, and name the
  open marker 'observed within the <measure> limits'; the 3-D view no longer clips its box at the
  axes rectangle.
- plot_top_down_learning_history ends its share axis at the first power of ten above the largest
  share and labels the resolution tick.
- plot_truss_response_ranking labels the limit lines and hatches bars beyond a limit, with an 'over
  limit' legend entry. It adds sign counts (new option count_labels) and titles the bar-number
  legend 'labels: bar numbers'.
- plot_truss_element_response gets mark_zero (open rings at zero-response bars) and sign_key (a
  positive/negative line key). It draws wider bars by default and centers a flat truss with its
  colorbar above it. Colorbars label both ends of the scale (COLORBAR_END_GAP).
- Truss views draw every undeformed reference dotted and wider (REFERENCE_WIDTH_FACTOR 0.75), with
  light colors darkened. The optimized reference is blue, and the initial truss is thinner
  (INITIAL_MAXIMUM_LINEWIDTH).
- Truss figures on 2-D axes have no relative Matplotlib margins.
- A structure legend with one sample reads 'sampled truss'. A single truss reads 'undeformed' and
  'deformed'.
- Fixed: on 3-D axes, a later truss layer no longer replaces the axes limits of earlier layers.
  Magnified deformed nodes stay inside the axes box.
- Examples: truss case grids share one key cell, one set of limits, and one tick step. They use
  microstrain units and an orthographic 3-D camera, mark zero-force bars, and draw 3-D panels in a
  fixed order.
- Examples: movable-node figures put the legend above the drawing and use an orthographic camera.
  Spatial figures are saved square, cropped to the drawn content. The 38-bar figure has a legend.
- X-Ray: every export image has one of the seven figure shapes.
- X-Ray: a single-projection export has its own key with the mark count of each class. A note below
  the plot gives the samples, box bounds, evidence caveat and marker rule.
- X-Ray: a single stored-data export states the solution-box result in its title and the shown rows
  in its note.
- X-Ray: a one-projection export has the plot size of a single export and puts its legend at the
  right.
- X-Ray: matrix exports use a portrait shape with a legend band below the grid and larger tiles.
- X-Ray: legend entries of an export wrap at one measured width.
- X-Ray: a requirement with the default violation text is labeled by its name and limit.
- X-Ray: in a box without failures, failures that touch the box outline from outside are drawn above
  it.
- X-Ray: the enlarged-mark legend entry and the Class shares note use the defined terms.
- X-Ray: the key of a single-projection export always lists the good (or valid) design class,
  with its configured label and count 0 when the projection has no such sample.
- plot_selective_projection: the legend always names the valid (or good) designs, with their
  configured label, also when none is drawn.
- `simplex` keeps pivoting until its dual certificate passes. When no column is material but the
  certificate fails, it enters the column with the largest attainable gain, within the pivot budget.
  SLP and the simplex no longer report NUMERICAL_ERROR when several small LP gains add up past the
  certificate tolerance. Programs whose certificate passed keep the same pivots and results.
- The `reuse_unchanged_projections` and `batch_across_pairs` rows of an X-Ray workbook now also
  read in DesignOptRs, so `parse_xray_workbook` has no Not yet in DesignOptRs marker.
- `LocalOptions` keeps only the controls that all four local gradient methods read.
  `QuasiNewtonOptions` adds `curvature_tolerance` and `inverse_update_form`.
  `ModifiedNewtonOptions` adds `hessian_step`, `hessian_relative_points`,
  `two_probe_mixed_derivatives`, and `hessian_from_gradient`. `quasi_newton`,
  `modified_newton`, and `AugmentedLagrangianOptions.inner_options` take their own type;
  `steepest_descent` and `conjugate_gradient` take exactly `LocalOptions`. A wrong type raises
  TypeError. Results do not change.
- `quasi_newton` and `modified_newton` read `adaptive_initial_step`, as DesignOptRs does. With
  True, each golden-section search after the first starts at the adaptive first trial, capped at
  `line_search.initial_step`. The default False keeps the results.
- With `adaptive_initial_step=True`, a later search starts at `1.01 * 2 * (f_k - f_(k-1)) / slope`
  instead of `t_previous * slope_previous / slope`, as DesignOptRs does. Adaptive paths and counts
  change.
- Family workflows no longer trust an infeasibility claim of a caller `CommonDesignFinder`. A
  finder `CERTIFIED_INFEASIBLE` result becomes the new outcome `SearchOutcome.FINDER_INFEASIBLE`.
  It still stops an assignment whose group is exactly the claimed subset, but by default it no
  longer prunes supersets, removes a clique edge, or counts as a failed commonality pattern.
- New option `trust_finder_infeasibility` (default False) of `CliqueSearchOptions`,
  `validate_component_commonality`, and the three `optimize_component_product_family_*`
  functions restores superset pruning from finder claims. A superset pruned this way has the
  outcome `FINDER_INFEASIBLE` and the reason `"finder-infeasible-subset"`.
- `MetaheuristicFamilyResult.final_status` has the new value `"finder-infeasible"`, and an
  assignment stopped by a finder claim has the evidence reason `"finder-infeasible-group"`.

- `activate_graphics_object` is renamed `request_redraw`, which states what it does.
- `save_figure` returns each path once when a format repeats, as `save_print_figure` does.
- `plot_population_progress` raises ValueError for `animate=True` without retained generation
  records, instead of returning a static figure.
- `plot_population_progress` and `plot_constraint_optimization_progress` reject a
  `landscape_grid` for a problem of other than two variables. The constraint view also checks
  `arrow_scale` for such a problem.
- `plot_intervals` rejects the options of the single-box view, such as `variable_labels` or
  `plot_corridor`, for several boxes, instead of ignoring them.
- `plot_box` and `plot_component_boxes` default to `alpha=None`. A supplied `alpha` now sets the
  opacity of a one-coordinate line; None keeps the line opaque.
- `hartman3` uses the published weight 35 in row 4, column 3 (was 36). Its minimum is now -3.86278.
  Registered benchmark results that use Hartman (3D) change.
- `michalewicz` rejects a `steepness` that is not a finite real scalar, or whose double is not finite.
  `perm0db` and `permdb` reject a complex `beta`.
- `backtracking_search` raises TypeError for a bool `maximum_step` or `directional_derivative`,
  as `golden_section_search` does for `maximum_step`.
- `optimization_quadratic_programming` and `solve_quadratic_program` raise TypeError for an
  `options` value that is not `ActiveSetOptions` or None, before any callback runs.
- `mma_subproblem` rejects a NaN or infinite asymptote with ValueError.
- `simplex` returns NUMERICAL_ERROR when an artificial-basis cleanup pivot fails, instead of
  raising FloatingPointError.
- `solver_status` always keeps the termination of the solver loop. A fresh final Bayesian
  observation and the final Pareto archive check no longer copy FINAL_FEASIBILITY_FAILED,
  FINAL_OBJECTIVE_THRESHOLD_FAILED, OBJECTIVE_THRESHOLD, or INFEASIBLE into it.
- `StationarityOptions` has no `verify` field. Set `stationarity=None` in the solver options
  (SLP, SQP, MMA, penalty and barrier, `ScipyMinimizeOptions`, `FeasibleStartOptions`) to skip
  the final stationarity check.
- `SqpOptions` rejects `initial_inequality_multipliers` and `initial_equality_multipliers` with
  `use_bfgs=True` or `use_lagrangian_quadratic_formulation=False`, which never read them.
- `ActiveSetOptions.save_tableau` and `print_tableau` are renamed `retain_history` and
  `print_progress`.
- `BayesianIteration.acquisition_uncertainty_kind` is typed `Literal["latent"] | None`, the
  values that the solver reports.
- `BenchmarkDefinition.compensation_is_a_space` is renamed `a_space_mask`.
- `designoptpy.point` exports the callback types `LineSearch`, `GradientFunction`,
  `HessianFunction`, and `ConjugacyCoefficientFunction`.
- `solve` calls the solver of a `SolverSpec` without an options type as `function(problem)` when
  no options value is supplied, in direct, workflow, and refinement calls. Such a solver needs no
  `options` parameter.
- Changed selection of the SVM hyperparameter search (`train_svm_classifier`): every pair that ties the best search score (within `1e-12`) is refitted on all rows, and the refit with the best training balanced accuracy wins, then the larger `C`. Before, the first tied pair won, which could label every training row alike. The selected pair, `search_score`, and predictions can change. Tradeoff: one more SVC fit per tied pair.
- Added `SklearnSvmClassifier.training_score`: the balanced accuracy of a two-class fit on its training rows.
- Renamed `ClassificationPrediction.boundary_distance` to `decision_score`, without an alias.
- Changed the sign of the scores of `SklearnSvmClassifier.predict` for a one-class fit of False: the scores are now positive for True, as in `decision_function`.
- Removed the `"solution"` name of `measure_choice`; use `"performance"`. `find_uncertainty_score` now defaults to `measure_choice="performance"`, so its records store `"performance"`.
- Renamed the protocol `LimitAcquisition` of `designoptpy.surrogate.sampling` to `OptimalSamplingAcquisition`, because optimal sampling also calls it for exploration requests.
- `numdiff.hessian` accepts `step_size=None`. It infers the step from the second-derivative weights, `epsilon**(1/4)` for the default stencil. The inference previously used first-derivative weights and was undocumented.
- `ContinuousVariableMapping` is frozen. Its normalized node arrays are read-only copies, so a later edit of a caller array or a field assignment cannot change a validated mapping.
- Tightened validation: a wrong option type raises `TypeError` and a wrong value `ValueError`. This changes the error type for non-Boolean switches and non-integer counts of `HitAndRunOptions`, `full_factorial_sample(condensed=...)`, `LatinHypercubeBackendOptions(strength=...)`, the two switches of `integrate_runge_kutta`, `derivative_with_low_pass_filter(startup_polynomial_degree=...)`, and `ConsoleLogging(severity_log_level=...)`. A Boolean is rejected where these expect a number. `ConsoleLogging(True)` and `startup_polynomial_degree=True` were accepted before. NumPy integer scalars are now accepted for these integers.
- `as_integer_array` rejects `timedelta64` data, so `is_valid_component_index` reports a duration group instead of raising `TypeError`.
- Tightened validation: `score_good_options` or `score_bad_options` given with a built-in or default scorer raise `ValueError`. They were silently ignored before.
- `TrussResult.conditioning_estimate` is renamed `condition_number`, because the default exact method gives the condition number itself. `condition_method` still tells exact values from lower bounds.
- `TrussResult.condition_number` is None when the unscaled condition number leaves the float64 range; it was `inf`. The design is still accepted, and the RuntimeWarning then states that the value is unavailable instead of reporting high sensitivity.
- Tightened validation: `read_workbook_model_data` raises `ValueError` for a nonempty `quantity_columns` with a two-sheet workbook. The selection was silently ignored before.
- Importing `designoptpy.xray.__main__` no longer runs the X-Ray command line.
  `python -m designoptpy.xray` still runs it.
- A direct assignment to `XRayDomain.physical_lower` or `physical_upper` raises ValueError when
  the new limit crosses the other limit. `configure` checks only the complete new pair.
- An X-Ray quantity given as a mapping without a color takes the record default #EE6677 (was
  pure red), as `QuantityOfInterest` and the workbook reader do.
- The Box X-Ray workbook accepts the `reuse_unchanged_projections` and `batch_across_pairs` rows
  in Other Options. `source_workbook` stays reader-assigned.
- The X-Ray legend keeps one entry per requirement when two requirements share a violation text.
- `ComponentSsoOptions(use_padding=False)` draws no padding supplement up to `minimum_padding`.
- `CompensationEvaluator` raises ValueError when `a_space_distance_metric` returns a NaN,
  infinite, or negative distance.
- An `AnalyticalRegion` without a score function or a box check scores every row `-inf`.
- `ConvexHullRegion.expanded` keeps the subclass and `keep_only_defining_evidence`.
- `corner_cut_candidates` rejects a `slack` outside [0, 1] with ValueError.
- In the cut ranking of component trimming, `"NumberInsideNotExclude"` counts the rows inside the
  product, as in the pass chooser. The new `"NumberNotExclude"` counts them per component. The
  default ranking is unchanged.
- `estimate_solution_space_purity` renames `adaptive_batch_size` to `need_sized_proposals`.
- `StoredProjectionEvaluation` has no `performance_measure`, `physical_feasibility_measure`, or
  `samples_are_projected` properties.
- `restricted_assignment_schemes` returns the empty partition for zero variants.
- Box SSO computes `geometry_change` only for an exploration batch that can converge, unless
  `save_geometry_change` is True. The record field is None more often.
- `find_common_design` checks `known_designs` before it returns for disjoint region bounds.
- `random_compatible_groups` returns the accepted groups with the new stop reason
  `"sampling-exhausted"` when the sampler finds no new group, instead of raising RuntimeError.
- `CommonalityValidationResult.stop_reason` is typed `Literal["completed", "evaluation-budget"]`.
- `optimization_linear_programming` takes no `initial_design` argument. The simplex never used it; pass the bounds after the objective.
- Examples: the quadrotor cost fits (`motor_cost`, `frame_cost`, `esc_cost`, `battery_cost`, `propeller_cost`) take one vector of the property that sets the cost. `QuadrotorComponent.cost_column` names that property.
- Examples: `car_crash_good_geometry` reports a zero-area good region (limit force equal to `E/(d1 + d2)`) with its own message instead of calling the region empty.
- Examples: the disk figure of tutorial 2 states the disk validation count, not `validation_samples` of the sphere part.
- Tooling: a `StageResult` built without a status derives it from the exit status and error, so a nonzero exit is never recorded as `passed`.
- Tooling: the default security scan also covers the example sources.

## 0.1.0 - 2026-11-30

First release.
