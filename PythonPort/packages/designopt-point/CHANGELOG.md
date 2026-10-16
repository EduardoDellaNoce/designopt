# Changelog

## Unreleased

- Behavior change: `designopt-point` requires Matplotlib 3.11 or later (`matplotlib>=3.11,<4`) instead of 3.8.
  Matplotlib before 3.11 cannot draw a three-dimensional polygon collection, such as a surface, with
  `facecolor="none"`.
- Behavior change: `solve(..., return_best_feasible=True)` now gives the returned design a status that describes it.
  When selection returns an earlier design, `status` is the new `OptimizationStatus.BEST_FEASIBLE_SELECTED` and
  `success` is `False`. The solver did not stop at that design, so its termination is not a convergence
  certificate for it. The new result field `solver_status` keeps the termination of the solver run, after the final
  feasibility check. It equals `status` on every result without selection, including the phases of a refinement
  workflow. Before, a solver that converged to an infeasible design returned the selected feasible start with
  status `INFEASIBLE` and `feasible=True`, so the status and the design disagreed. A run whose converged feasible
  design had a better feasible earlier design returned that earlier design with `CONVERGED` and `success=True`.
- Behavior change: Numerical derivatives make fewer callback evaluations. Returned designs do not change.
  - SQP, MMA, SLP and the final stationarity check, which penalty also uses, estimate the inequality and equality
    Jacobians in one finite-difference sweep. Each probe design evaluates the constraints once, and the rows split
    into the two families. Before, each Jacobian evaluated the current design up to four times and ran one sweep for
    each family. Each sweep called both constraint callbacks at every probe.
  - `finite_difference_jacobian` and `finite_difference_gradient` no longer evaluate the callback a second time at
    the point. A one-sided stencil near a bound has a probe at the point, and it now reuses the value there.
    A central stencil whose solved center weight is a rounding residue instead of exactly zero also did this.
    That term multiplies a zero difference, so the derivatives do not change. The Hessian already skipped it.
  - `finite_difference_jacobian` takes `value_at_point`, a known callback value at the point. It then makes no
    callback at the point.
  With deterministic callbacks, 45 runs of SQP, MMA, SLP, augmented Lagrangian, penalty with differential evolution
  (seeded), quasi-Newton and steepest-descent bases, quasi-Newton, steepest descent, Gauss-Newton and
  Levenberg-Marquardt return bit-identical points, objectives, statuses, iteration counts and histories.
  Gradient, Hessian and subproblem counts are unchanged. Reported objective and constraint counts drop, so an
  `EvaluationBudget` runs out later, and a budget-limited run can stop at a later design.
  Reported constraint rows before and after with default options:
  module docstring examples SQP 39 and 33, MMA 31 and 21, SLP 20 and 14;
  `(x0 - 0.3)**2 + (x1 - 0.7)**2` with `x0 <= 0.8`, `x1 <= 0.9` and `x0 + x1 = 0.8` from `(0.5, 0.5)`
  SQP 166 and 124, MMA 288 and 134, SLP 116 and 56, penalty with quasi-Newton 1,902 and 1,888;
  constrained Rosenbrock (`make_problem("rosenbrock_constrained")` in
  `examples/simple_examples/point_optimization.py`) SQP 127 and 115, MMA 1,025 and 763, SLP 902 and 702.
  Objective rows on constrained Rosenbrock are SQP 127 and 125, MMA 770 and 762; quasi-Newton from a start at a
  bound uses 55 and 52, and the Gauss-Newton docstring example 13 and 12 residual evaluations.
- Point plotting has one module for each kind of view. `gradient` holds every derivative and line-search view,
  including `plot_gradients` and `plot_line_search`, which moved from `results`. `animation` holds `AnimationOptions`,
  `SliderOptions`, `AnimationController`, and `plot_create_gif_video_slider`, which moved from `base`.
  `plot_population_progress` builds its generic or stage panels and then shares one animate-or-draw step.
  Constraint boundaries, recorded-step arrows, and stage legends each have one drawing step instead of two or three
  copies. Unused private code is gone. The plotting modules have 5,229 lines instead of 5,943.
  A probe of 78 plotting routes compared the figures before and after this change. The routes cover every public
  function, static and animated, with saved images and animations. Plotted arrays, styles, labels, legends, axis
  limits, every animation frame, and saved file bytes are bit-identical. The only difference is the default filename
  given below for the former `plot_objective_value_progress_2d`.
- Behavior change: Point plotting has one function for each view.
  `plot_objective_value_progress_2d` is removed. `plot_objective_value_progress_nd` draws the same figure for a
  two-variable result. With a folder `save_path`, that figure is now saved as `objective_progress.png` instead of
  `objective_progress_2d.png`. The `default_filename` parameter of `plot_objective_value_progress_nd` is removed.
  `plot_differential_evolution_progress`, `plot_genetic_algorithm_progress`, and `plot_particle_swarm_progress` are
  removed. Call `plot_population_progress(result, stage="differential_evolution")`, `stage="genetic_algorithm"`, or
  `stage="particle_swarm"`; these calls draw identical figures and keep the default filenames.
  The four names are also gone from the `designopt.point` exports.
- Behavior change: `AnimationOptions` is the only channel for animation settings.
  `plot_create_gif_video_slider` no longer accepts `frames_per_second`, `interactive_slider`, `save_path`,
  `save_individual_frames`, `dpi`, `slider_options`, `selected_frames`, `frame_filename`, `frame_save_options`,
  `writer`, `writer_options`, or `pause_between_frames`. Set the matching `AnimationOptions` field instead:
  `interactive_slider=False` is `AnimationOptions(slider=SliderOptions(enabled=False))`, and
  `save_individual_frames` is `individual_frames_path`.
  The animated plots no longer accept `slider_options`; pass `AnimationOptions(slider=SliderOptions(...))`.
  `plot_population_progress` no longer accepts `frames_per_second` or `save_path`.
  `plot_point_line_search_progress` keeps `pause_between_frames` with its default `True`.
  An out-of-range `SliderOptions.initial_frame` still raises `IndexError`, now before the slider axes is added to the
  caller's figure.
- Behavior change: `plot_point_optimization_contour_2d` takes `ax=` instead of `figure=` and draws into that axes.
  Before, it searched the supplied figure for its first two-dimensional axes and created one if none existed.
  `plot_line_search`, `plot_point_line_search_progress`, and `plot_bayesian` now also accept `ax=`.
  With `ax=None`, each function creates the same figure as before.
- The README now holds the point method explanations from the removed `docs/point-optimization.md` and
  `docs/api/point.md`: the problem statement with a worked constrained example, the solver capability table, the
  custom-solver `call_style` contract, the collaborator call layouts, the workflow options, mapped-workflow infinity
  handling, LP and QP conventions, and the result signals. The README states that `INFEASIBLE` means that the run
  returned no feasible design; only the LP and QP solvers certify infeasibility. The `resource_policy` options that
  the removed pages described for plots, animations, and coefficient recovery no longer exist and are not documented.
- Behavior change: Point finite differences (`finite_difference_gradient`, `finite_difference_jacobian`,
  `finite_difference_hessian` and the native methods that use them) now have one stated numeric domain:
  ordinary engineering magnitudes in double precision. The point README section "Finite-difference derivatives"
  states the step rule and this domain. Outside the domain, a local check raises `ValueError`:
  - A step `h` whose square is not a normal float64 number raises `ValueError` that names `relative_step` and the
    design variable. With the default steps, this occurs for `|x|` above about 2e159 in Hessians and 9e161 in
    gradients and Jacobians, and for a bounded span below about 3e-154. Before, gradients and Jacobians returned
    values there. Large coordinates gave Hessian weights that were subnormal, with reduced precision, or zero, so
    the curvature was inaccurate or silently zero. Small bounded spans gave infinite Hessian weights.
    A subnormal number is smaller than about 2.2e-308 and has fewer significant bits.
  - A derivative that is not finite raises `ValueError` that names its entry. Before, it returned infinity or NaN.
  - A box narrower than the stencil, for example one floating-point spacing wide, still raises `ValueError`.
    The message now names `relative_step`, the design variable and its value. SLP and SQP raise it for such a box.
  In-domain results are unchanged. 45 runs of 13 native methods on docstring and analytic problems return
  bit-identical points, objectives, statuses and counts. Gradients, Jacobians and Hessians at 1,000 random points
  with `|x|` from 1e-6 to 1e6, with and without bounds, are bit-identical.
- Behavior change: Remove the wrappers `optimization_constrained_local_wrapper`, `optimization_genetic_algorithm_wrapper`,
  `optimization_pattern_search_wrapper`, `optimization_pattern_search_local_wrapper` and
  `optimization_pareto_search_wrapper` from `designopt.point.workflow_wrappers` and from the `designopt.point` exports.
  Their behavior is now in workflow options of `solve`: `log_evaluations` and `log_history_limit` record the callback
  calls, `feasible_start` recovers a feasible start, `return_best_feasible` selects the best retained feasible design,
  and `refinement` with `refinement_options` runs a second scalar solver from the returned design.
  Each option is off by default, so a `solve` call without them is unchanged.
  For example, `optimization_constrained_local_wrapper(problem, options=o)` is now
  `solve(problem, "scipy-minimize", options=o, feasible_start=FeasibleStartOptions(), return_best_feasible=True)`.
  `find_feasible_initial_point` is gone: `feasible_start=None` skips recovery.
  The wrapper keywords `inequality_matrix`, `inequality_rhs`, `equality_matrix`, `equality_rhs` and `integer_variables`
  are gone: put linear constraints and integer variables on `OptimizationProblem`.
  The workflow options apply to named scalar and Pareto solvers. Custom and residual solvers raise `ValueError`.
  With the former wrapper defaults passed explicitly, 14 recorded wrapper routes return bit-identical designs,
  objectives, statuses, counts, histories, logs and recovery results.
  With both recovery and best-feasible selection off, a run is now the plain solver call. It no longer spends one
  redundant final constraint row for each phase. Thus logging alone gives the same counts as a plain run.
  The design, objective and status are unchanged. On the constrained Rosenbrock example problem with `maxiter` 30,
  the constraint rows drop from 66 to 65. On a two-phase pattern-search and SLSQP run of a one-variable quadratic,
  they drop from 19 to 17.
- Behavior change: `solve` and `describe_solver` accept one name for each solver. The names
  `optimization-constrained-local-wrapper`, `optimization-genetic-algorithm-wrapper`, `optimization-pattern-search-wrapper` and
  `optimization-pareto-search-wrapper`, and the alias `cma-es` raise `ValueError` ("unknown solver"). Use
  `scipy-minimize`, `genetic-algorithm`, `pattern-search`, `pareto-search` and `covariance-matrix-adaptation`.
  `SolverSpec` no longer has the `aliases` field.
- Behavior change: Rename the population convergence criteria to what they compute.
  `convergence_criterion_max_population_variance` is now `population_objective_range`: it compares the largest and
  smallest current population objectives, not a variance. `convergence_criterion_optimum_candidate_variance` is now
  `best_objective_change`: it compares the best objectives of successive generations, not a design variance.
  Seeded differential evolution, genetic algorithm and particle swarm runs with either criterion are bit-identical.
- Behavior change: `GoldenSectionOptions` has one sectioning tolerance, `sectioning_relative_tolerance`, with the
  former effective default 0.1. The duplicate field `tolerance` and the property `effective_sectioning_tolerance`
  are gone. `sectioning_relative_tolerance` is now the second field, where `tolerance` was.
  Golden-section, SLP, SQP and steepest-descent results are bit-identical for the same tolerance.
- Behavior change: Point plot options have one spelling for each value. `line_type="plot"` (use `"line"`),
  `subplot_structure="separate"` (use `"grid"`) and `show_grid="on"` or `"off"` (use `True` or `False`) raise
  `ValueError`. `SliderOptions(initial_frame="first")` or `"last"` raises `TypeError`; use `0` or `-1`.
  The `initial_frame` default is now `-1`, the same last frame as the former `"last"`.
- Differential evolution, particle swarm, CMA-ES and Nelder-Mead evaluate merits without building per-row
  decomposition records that they discard. Results and counts are identical; differential evolution on a 10-D sphere
  spends about 60% less time.
- `mma_subproblem` now uses the subproblem solver of `method_of_moving_asymptotes`, so one function builds and solves
  the reciprocal subproblem for both. The method results are bit-identical. On three hand-derivable subproblems
  (one-dimensional without constraints, one-dimensional with an active reciprocal inequality, and two-dimensional
  with a linearized equality), the new path returns the same point and objective as the former `scipy_minimize` path.
- Behavior change: `mma_subproblem` takes `options` (`MmaOptions`; it reads `tolerance` and
  `subproblem_max_iterations`, by default 1e-6 and 200) and `subproblem_solver` (the callback of
  `method_of_moving_asymptotes`) instead of `optimization_function` and `optimization_options`.
  It returns the new `MmaSubproblemResult` (`point`, `objective_value`, `success`, `message`) instead of
  `OptimizationResult`. Before, SciPy defaults applied (`ftol` 1e-6, 100 iterations).
  A `subproblem_solver` that returns a non-finite design raises `ValueError`.
- Behavior change: Coefficient extraction (`extract_affine_coefficients`, `extract_quadratic_coefficients`, and
  `extract_program_coefficients`) and the callback probes of `optimization_linear_programming` and
  `optimization_quadratic_programming` read each callback output with the core output-group rule
  `designopt.core.arrays.as_output_group`, as constraint residuals already did. For one point, a vector is one
  output row and a scalar is one value. An empty vector is a group without columns. Before, coefficient
  extraction read every vector as one column, so these outputs raised `ValueError`, also when a probe batch held
  one point. Results for previously accepted outputs are unchanged.
- Invalid constraint residuals from `normalize_constraint_matrix` and constraint callbacks raise the `ValueError`
  messages of the core output-group rule. The accepted shapes and the results are unchanged.
- Behavior change: Population convergence criteria have one call, `criterion(state, **convergence_options)`.
  `state` is the new frozen record `PopulationState`, exported from `designopt.point`. It holds the one-based
  `iteration` and the eight states `optimum_candidate`, `optimum_candidate_previous`, `optimum_objective_value`,
  `optimum_objective_value_previous`, `population`, `population_previous`, `objective_value_population`,
  and `objective_value_population_previous`. Its arrays are read-only copies.
  `differential_evolution`, `genetic_algorithm`, and `particle_swarm` no longer inspect the criterion's parameter list.
  Before, a criterion with eight positional parameters or an `optimum_candidate` parameter received eight positional
  arguments, and any other criterion received `(values, tolerance, iteration, convergence_options)`.
  Rewrite a compact criterion to read `state.objective_value_population` and `state.iteration`.
  It no longer receives `population_tolerance`, which only the default criterion uses; bind a tolerance with
  `functools.partial` or pass it in `convergence_options`.
  The built-in criteria, now named `population_objective_range` and `best_objective_change`,
  take `state` and the keyword `tolerance`. Results of the default and built-in criteria are unchanged.
- Behavior change: `genetic_algorithm` always calls the crossover callback as
  `crossover_function(parent_one, parent_two, generator, fitness_one=..., fitness_two=..., **crossover_options)`.
  Before, it passed the fitness keywords only when parameter inspection found them.
  A callback that ignores parent fitness must accept the two keywords, for example with `**_`.
  `crossover_options` that contain `fitness_one` or `fitness_two` now raise `ValueError` before any model evaluation.
  Before, the error came at the first crossover. Results of the built-in crossover operators are unchanged.
- Behavior change: `penalty_barrier(..., barrier=True)` reads only `base_optimizer.supports_infinite_objective`.
  `differential_evolution` now sets this attribute to `True`. Before, the method also accepted
  `differential_evolution` and every `functools.partial` of it by identity after unwrapping the partial.
  A wrapper, such as `functools.partial(differential_evolution, ...)`, must now set the attribute itself:
  `solver.supports_infinite_objective = True`. Without it, barrier mode raises `ValueError` before model evaluation.
  Results of accepted barrier runs are unchanged.
- Behavior change: `solve` no longer accepts `call_style="auto"`, and `SolverCallStyle` no longer contains `"auto"`.
  Before, `"auto"` chose a custom-solver call style from the solver's parameter names and count.
  Pass `"problem"` (the default), `"unconstrained"`, `"constrained"`, or `"custom"` explicitly.
- Behavior change: Mapped workflows convert results with the core contract, `designopt.core.coerce_mapping_result`
  and `designopt.core.coerce_evaluation`. See the core README section "Evaluator and mapping results".
  `optimize_quantities_of_interest` now also accepts a bare performance array from `response`.
  A `response` result object other than `MappingResult` raises `TypeError`. Before, an object with `performance_measure`,
  `physical_feasibility_measure`, and `metadata` fields, or with deficit fields such as a `DesignEvaluation`, was accepted.
  `optimize_performance_score` keeps the rejection of measure results. The `TypeError` now names the accepted forms.
  Results for other accepted responses are unchanged.
- Behavior change: Remove the protocols `DeficitEvaluator` and `ResponseMapping` from `designopt.point.workflow_contracts`.
  Use `designopt.core.DesignEvaluator` and `designopt.core.BottomUpMapping`.
  Remove the unused `designopt.point.problem.as_float_array`. `designopt.core.arrays.as_float_array` converts values
  without the finite-value check.
- Behavior change: remove algorithm and plotting resource limits that had no documented need.
  `CoefficientProbeOptions`, `PlotOptions` and `AnimationOptions` no longer accept `resource_policy`.
  `plot_bayesian_progress_1d` no longer accepts `resource_policy`.
  Coefficient recovery no longer rejects more than 128 variables, although it needs only `n + 1` affine probe rows.
  It also no longer rejects callback rows or memory estimates before it calls the model.
  Plots no longer run the shared preflight that raised `OverflowError` for sample, query, pair, panel, figure or memory estimates.
  For progress plots it assumed 1800 x 1500 pixels per panel and rejected 11 variables. A panel has about 500 x 400 pixels.
  Animations and figure saving no longer estimate frame-buffer memory.
  Results for inputs that were accepted before are unchanged.
  Scientific budgets, such as iteration and evaluation budgets, `EvaluationBudget` and `panel_budget`, remain.

- Document the cost and precision of the default `penalty_barrier` subproblem solver, differential evolution,
  and recommend a gradient-based base optimizer for smooth problems. The default is unchanged.
- Fix crashes in linear programs, quadratic programs, SLP and SQP when HiGHS returns a point outside a variable bound by roundoff.
  Snap each coordinate whose violation is within the HiGHS primal feasibility tolerance onto its bound.
  Report the objective, slack and starting point at the snapped point. A larger violation still raises.
- Behavior change: `optimize_performance_score` raises TypeError when the evaluator returns only measure fields.
  Before, it scored those measures as deficits and ranked designs by the wrong quantity.
- Behavior change: steepest descent, conjugate gradient and modified Newton stop as converged after zero iterations
  when the projected descent direction is zero, as quasi-Newton does. Before, they took one zero step first.
  They report `NO_FEASIBLE_STEP` when the line search fails with a zero step. Before, they compared a gradient
  norm with `objective_tolerance`, which has different units. Gradient counts now include every computed gradient.
- Behavior change: `INFEASIBLE` now replaces only a converged status, for every point method.
  A run that stops at its iteration or evaluation budget with an infeasible design keeps that budget status and
  reports `feasible=False`. Before, Bayesian optimization, sampling, pattern search, the SciPy adapters and an
  empty Pareto archive reported `INFEASIBLE`. The accounting layer now makes this verdict once. The duplicate
  final checks in nine methods are gone, so most constrained runs report one constraint evaluation fewer.
- Behavior change: SQP, MMA and SLP evaluate only the objective where they discarded the constraint values.
  Objective-gradient probes, SLP line-search probes and SQP Hessian probes with all multipliers zero
  no longer call the constraint callbacks. The default evaluation options gave those constraint terms
  zero weight, and with zero multipliers the SQP Lagrangian equals the objective. Thus the values are unchanged.
  The SQP merit search and the Lagrangian Hessian with nonzero multipliers still use the residuals.
  Without an evaluation budget, iteration histories, returned points, objectives and statuses are unchanged.
  Reported constraint counts drop, and an `EvaluationBudget` with a constraint limit runs out later.
  Such a run therefore stops at a later design, and its budget incumbent can differ.
  With `EvaluationBudget(constraints=25)` on the module docstring example, SQP now stops with the incumbent
  `x = 0.5` instead of `x = 0.04`, and SLP converges instead of stopping.
  Measured on `(x0 - 0.3)**2 + (x1 - 0.7)**2` with `x0 <= 0.8`, `x1 <= 0.9` and `x0 + x1 = 0.8`
  from `(0.5, 0.5)`, each constraint callback received these design rows before and after:
  SQP 172 and 83, MMA 210 and 144, SLP 145 and 58.
  The reported constraint counts, with two callbacks per design, are 344 and 166, 420 and 288, 290 and 116.
  On the module docstring examples, the counts are SQP 77 and 39, MMA 51 and 31, SLP 49 and 20.
  The one-sweep constraint Jacobian at the top of this section lowers these counts further.
- Behavior change: `log_evaluations=True` no longer changes the result of best-feasible selection, now
  `solve(..., return_best_feasible=True)` and formerly part of the SciPy constrained local and pattern-search wrappers.
  Best-feasible selection compares the start, the retained history and the final design, with or without logs.
  Before, every logged objective sample was also a candidate, and its constraints were evaluated again.
  A finite-difference probe could then replace the result. On the constrained Rosenbrock example problem
  (`make_problem("rosenbrock_constrained")` in `examples/simple_examples/point_optimization.py`), the logged SciPy constrained local wrapper
  returned `x0 = 0.5000000149` instead of `0.5` and used 143 instead of 84 constraint rows.
  Selection now evaluates the candidate constraints in one batch. It reuses these residuals for the final-design
  check and for the residual record of a selected design. Unlogged runs use one constraint row fewer,
  or two when a retained design replaces the result. That problem now uses 83 rows with or without logs.

- Explain Gaussian-process scale, mapped bounds, solver starting points, merit contours, and reference-arrow geometry.
  Remove an ignored private convergence input. Preserve constraint-source feasibility tolerances.
- Apply caller population styles through sparse-history plots. Compare displayed populations without fixing scatter order or grouping.
  Name the genetic survivor regression after bounded populations and paired objective values.

- Document exact callback layouts, output-major coefficient shapes, derivative scales, search assumptions, and phase budgets.
  Correct Pareto dominance, mapper outputs, scalarization selection, and recovered-program result meanings.
- Show recorded line-search stages, including Armijo backtracking. Distinguish a failed no-motion fallback from criterion satisfaction.
  Preserve the returned zero-step contract. Use saved iteration identifiers in sparse teaching animations.
- Clarify controlled numerical test expectations and use stable validation tokens. Preserve public plot and history contracts.

- Show default line search and constraint-source tolerances directly in method decisions. Remove private forwarding layers.
  Clarify callbacks, validation, histories, and method theory. Compute plot merits without unused decomposition records.
  Replace incidental sampling and formatting expectations with numerical, feasibility, and ownership checks.

- Validate recovered objective variation independently of a large constant offset.
  Honor callback batch limits during recovery and validation.
- Normalize line interpolation coordinates without changing the physical search.
  Evaluate transformed batch merits without allocating decomposition records that callers discard.
- Preserve the best qualified pattern-search candidate and truthful partial-poll completion signals.
  Stabilize roulette selection, Pareto crowding, and Gaussian-process arithmetic on extreme finite values.
  Calculate exact Pareto ranks without retaining the quadratic dominance graph.
- Replace broadcast mapping-cache comparisons with row indexing. Preserve batch output order and avoid repeated model rows.
  Count completed sequence stages separately from caller-supplied identifiers.
- Expose read-only solver discovery.
  Preserve teaching panels, renderer layouts, and scientific defaults.

- Preserve explicit positive-infinity barrier rejection through nested objective evaluation and native differential evolution.
  Raw objective callbacks still require finite output.
- Add independent logger ownership and scaled quadratic-programming constraint regressions.
  Check objective and constraint plotting context for recovered linear and quadratic problems.
- Use response uncertainty by default for public point Gaussian process (GP) predictions.
  Name latent acquisition uncertainty explicitly.
  Latent uncertainty concerns the modeled function without added observation noise. Acquisition scores select the next evaluation.
  Retain Bayesian design of experiments (DOE) and pre-step evidence when histories omit iterations.
  DOE supplies initial trial designs. Pre-step evidence records the state used to choose a step.
  Validate genetic extension outputs and accepted line multipliers.
  Preserve penalty and Pareto stop reasons and structured quadratic program (QP) infeasibility.
- Keep numerical derivative providers and final stationarity settings consistent within each solve.
  Recover physical-domain coefficients in original coordinates using probe batches.
  Copy nested plotting configuration and preserve unavailable derivative evidence.
  Use literal public traces as controlled drawing test data and retain selected solver integration checks.

- Validate empty constraint matrices while preserving declared output groups.
  Preserve each combined source feasibility tolerance and reject missing objective columns.
  Keep real-valued callback validation in loggers.
  Retain inactive physical deficits in mapping records and supply finite satisfied residuals to the solver.
- Retain affine constraints in linear program (LP) and QP result problems.
  Affine constraints use linear terms plus a constant.
  Recover callback coefficients within declared bounds and preserve fixed coordinates.
  Count coefficient recovery and independent validation work.
  Keep HiGHS solver options separate from Python simplex options.
- Add optional callback row limits covering the full solve, with structured row-limit termination and captured best-design evidence.
  Add initial feasibility recovery from a supplied random seed and accurate SciPy derivative counts.
  Add read-only solver descriptions that import implementations only when selected.
  Importing only on request is lazy loading; the protected description fields are immutable.
  Reject unsupported SciPy differential evolution parallel-worker and combined-batch evaluation modes before model evaluation.
  Use explicit exact equality for value records that contain arrays.
- Require positive violation normalization divisors and ordered output targets.
  Explain inverse penalty factor scaling and scalarizer behavior for one objective column.
  A scalarizer combines objective columns into one minimization score.

- Add Python trust-region Newton and projected limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) methods.
  Add Nelder-Mead, covariance matrix adaptation evolution strategy (CMA-ES), and augmented Lagrangian methods.
  Add Gauss-Newton and Levenberg-Marquardt methods for residual least-squares problems.
  Each method has its own options, retained decisions, executable explanations, and numerical tests with formula-based references.
  Solver selection checks that the problem belongs to the required family. This selection is dispatch.

- Place each optimizer in its own `methods` module with options, iteration records, mathematical explanations, and executable examples.
  Remove old forwarding modules. Update workspace imports, examples, and application programming interface (API) references.
- Use descriptive result fields: `point`, `objective_value`, `initial_point`, and `initial_objective_value`.
  Require `starting_point` in gradient records.
  Name conjugate gradient coefficients and Armijo controls by their roles. Keep numerical defaults unchanged.
- Record starting coordinates, explicit conjugate gradient restarts, and BFGS update and reset decisions in gradient histories.
  Keep this evidence when histories omit intermediate steps.
- Explain history timing, objective meaning, and the implemented Newton, differential evolution, simplex, and active-set variants.

- Restore independent distribution with the current implementation and tests.

- Make `designopt.point` an independently installable point optimization package.
- Split `designopt.point.plotting` into modules for each plotting domain.
  Limit the package root to entry points, options, and results.
