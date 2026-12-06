# Changelog

This file covers every DesignOptPy distribution: `designoptpy`, its component packages, and the Box X-Ray application.

## Unreleased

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
