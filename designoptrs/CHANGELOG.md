# Changelog

This file covers every DesignOptRs product: the Rust crates, the `designoptrs` Python package, the Julia wrapper, and the C++ interface.

## Unreleased

- `FigureShape` has seven shapes, named by side ratio and orientation: `DoubleLandscape` (2:1),
  `GoldenLandscape` (the default), `IsoLandscape` (the ISO 216 ratio, sqrt 2), `Square`,
  `IsoPortrait`, `GoldenPortrait`, and `DoublePortrait` (1:2). `Landscape` and `Portrait` are
  removed. At one column, `DoubleLandscape` gives the golden size. New constant `ISO_RATIO`.
- New `nearest_shape_height(width, natural_height)` returns the height of the nearest figure
  shape.
- Views whose height follows their content snap to the nearest figure shape: the SSO run views
  with three or more rows, the sensitivity, comparison, and final-value views, and the composed
  progress views. The rows scale to fill the shape, down to their minimum heights.
- The constrained progress view of two variables shows the design space on the left and the
  objective and violation histories stacked on the right. A population stage view of one
  variable pair uses a 2 x 2 grid.
- X-Ray exports draw each projection SVG at 900 x 636 pixels (ISO 216) instead of 900 x 600.
- The examples save their figures in the seven shapes: `PANEL_SIZE` is 640 x 453 (ISO 216),
  side-by-side pairs are 2:1, and rows of three panels wrap into two rows.
- `DifferenceScheme` has `as_str`, `from_name`, and `ALL`.
- The UAV example `repair_seed` returns `InvalidInput` when `SeedRepairOptions::solver` has a
  changed `line_search_options`. The repair selects its steps with `line_search`.
- `GoldenSectionOptions`, `BacktrackingOptions`, and `LineSearchOptions` implement `PartialEq`.
- Modified Newton and trust region read their gradient from the Hessian samples only with the
  central `gradient_stencil`. A forward stencil now runs its own forward gradient sweep.
- The Python, C, C++, and Julia interfaces take a `hessian_differences` option for modified
  Newton and trust region: `"objective-four-probe"` (default), `"objective-two-probe"`, or
  `"gradient-differences"`. `HessianDifferences` has `as_str`, `from_name`, and `ALL`.
- `PlotOptions` is split into `FigureOptions` (title, size, item limit, text sizes, and markup)
  and `AxesOptions` (labels, limits, aspect, and scales). Views with one axes area take
  `figure, axes`. Views that lay out their own panels take only `figure`: the Bayesian, progress,
  population-stage, component-evolution, surrogate-calibration, box-history, and point-result
  views.
- `color_label` is a parameter of `heatmap_svg`, `truss_svg`, and `contour_svg` only.
- `box_history_svg` takes `coordinate_label` and `coordinate_limits` for the shared horizontal
  axis.
- `PointResultPlotOptions`, `ParetoArchivePlotOptions`, and `ScalarizedObjectivePlotOptions` have
  an `equal_aspect` field.
- The Python plot functions take `figure={...}` and, for views with one axes area, `axes={...}`
  in place of `options={...}`. `heatmap_svg` and `ContourData.svg` take `color_label=`, and
  `box_history_svg` takes `coordinate_label=` and `coordinate_limits=`. A key in the wrong dict
  raises `ValueError`.
- `box_history_svg` is `figure.height` tall: its panels share the height. Each data area keeps
  at least 60 pixels, so a figure with many variables can be taller.
- `candidate_slice_svg` applies `figure.max_points` to the drawn intervals or triangles and
  returns `InvalidInput` above it.
- `solve_linear_program` keeps pivoting in Phase II until its optimality certificate (the
  weak-duality gap and the multiplier residuals) passes. When no column is material but the
  certificate fails, it enters the column with the largest attainable gain, within the pivot budget.
  SLP and the simplex no longer report `NumericalError` when small LP gains add up past the
  certificate tolerance. Programs whose certificate passed keep the same pivots and results.
- New `XRayConfig::batch_across_pairs` option (default false), from DesignOptPy: a projection run
  draws every pair first and calls the model with batches of `batch_size` rows that span pairs, so
  the calls drop to `ceil(drawn pairs * samples_per_pair / batch_size)`. The samples and labels do
  not change, and the run is serial. The Python `XRayDomain` takes `batch_across_pairs`.
- New `XRayConfig::reuse_unchanged_projections` option (default false), from DesignOptPy. It
  replaces `XRayApp::set_reuse_unchanged_projections`: `reusable_pairs` and
  `compute_projections_reusing` copy no pair while it is false, and they copy only from a run with
  the same `batch_across_pairs`. The window sets both options in Settings.
- X-Ray workbooks read and write the `reuse_unchanged_projections` and `batch_across_pairs` rows
  of `Other Options`, which the reader rejected before.
- `LocalOptions` keeps only the controls that all four local gradient methods read.
  `QuasiNewtonOptions { local, curvature_tolerance }` and
  `ModifiedNewtonOptions { local, hessian_step, hessian_relative_points, hessian_differences }`
  hold the method-specific controls. `quasi_newton`, `modified_newton`, their
  `_with_line_search` forms, and `ConstrainedInnerSolver::QuasiNewton` take their own type.
  `gradient_method_with_constraints` takes a `GradientMethodOptions` in place of the method and
  options. Python `optimize_gradient` and `solve` raise ValueError, and the bridge returns
  `InvalidInput`, for `curvature_tolerance` without `method="quasi-newton"` and for
  `hessian_step` or `hessian_relative_points` without `method="modified-newton"`; the inner
  quasi-Newton options reject the Hessian keys. The `designoptrs.contracts` module adds the `QuasiNewtonOptions` and
  `ModifiedNewtonOptions` TypedDicts. Results do not change.
- `ConstrainedOptions` keeps only the controls that all five constrained methods read:
  `max_iterations`, `max_evaluations`, `gradient_step`, `jacobian_step`, `difference_scheme`,
  `retain_history`, `history_stride`, and `history_limit`. Each method options type holds its other
  controls. `PenaltyOptions`, `SlpOptions`, `SqpOptions`, and `MovingAsymptotesOptions` hold the
  final-check controls `objective_tolerance`, `objective_relative_tolerance`, `stationarity`,
  `typical_x`, `use_relative_step_size`, and `evaluation_batch_size`. `SlpOptions`, `SqpOptions`, and
  `MovingAsymptotesOptions` hold `gradient_relative_points`, `jacobian_relative_points`,
  `retain_derivative_records`, and `retain_derivatives`. `PenaltyOptions` and
  `AugmentedLagrangianOptions` hold `inner_solver` and `retain_inner_results`.
  `AugmentedLagrangianOptions` holds `stationarity_tolerance` and `complementarity_tolerance`. Its
  `objective_tolerance` is renamed `convergence_callback_tolerance`: the method has no
  objective-change stop, and the value only reaches a custom convergence callback. Defaults,
  validation, and results do not change.
- `SequentialOptions` is split into `SlpOptions` and `SqpOptions`. The SLP and SQP functions,
  `PointSolver::Slp`, `PointSolver::Sqp`, and `SequentialCompensationOptimizer` take their own type.
- New `SqpHessian` choice of `SqpOptions::hessian`. It replaces `use_bfgs`, `hessian_step`, and
  `hessian_relative_points`: `FiniteDifferences { step, relative_points }` (the default, with
  `DEFAULT_HESSIAN_STEP` and no offsets) or `DampedBfgs`.
- The constrained options of Python `optimize_constrained` and `solve`, and of the bridge, follow
  the new records. The `common` dict takes only `max_iterations`, `max_evaluations`, `gradient_step`,
  `jacobian_step`, `difference_scheme` (`"central"` or `"one-sided"`), `retain_history`,
  `history_stride`, and `history_limit`. The other controls are
  keys of the method dict. The SQP key `hessian` is one dict, `{"kind": "finite-differences",
  "step": ..., "relative_points": ...}` or `{"kind": "damped-bfgs"}`. A key that the selected method
  does not read raises `ValueError` (bridge: `InvalidInput`); before, SLP and SQP took each other's
  keys and every method took every common key. `designoptrs.contracts` replaces `ConstrainedOptions`
  and `SequentialOptions` with `PenaltyOptions`, `SlpOptions`, `SqpOptions`,
  `FiniteDifferenceHessianOptions`, and `DampedBfgsHessianOptions`.
- Family searches no longer trust an infeasibility claim of a caller `CommonDesignFinder`. A finder
  `CertifiedInfeasible` answer becomes the new `SearchOutcome::FinderInfeasible`. It still stops an
  assignment whose group is exactly the claimed subset, but by default it no longer prunes supersets,
  removes a clique edge, or counts as a failed commonality pattern.
- New option `trust_finder_infeasibility` (default `false`) of `GroupingOptions` and
  `FamilyOptimizationOptions` restores superset pruning from finder claims. A superset pruned this way
  has the outcome `FinderInfeasible` and the reason `CommonDesignReason::FinderInfeasibleSubset`. The
  Python, C++, and Julia interfaces take it as the `trust_finder_infeasibility` key of the grouping and
  family options, and a finder can also answer `"finder-infeasible"`.
- `RandomGroupingOptions` replaces its `work` record with `retain_history`, the one grouping control
  that random grouping reads. The `random_options` key `work` becomes `retain_history`.
- `FamilyFinalStatus` has the new value `FinderInfeasible` (`"finder-infeasible"`), and an assignment
  stopped by a finder claim has the evidence reason `SubproblemStopReason::FinderInfeasibleGroup`.
- `FigureShape::from_name` follows the choice-name rule, so `"Square"` selects `Square`, as
  `FigureColumn::from_name` does.
- `truss_diagnostic_svg` numbers every drawn member in 3D, also a member without a finite
  response, as in 2D.
- `truss_diagnostic_svg` checks the `deformed_options` line width only with displacements and the
  member-number font size only with `show_bar_numbers`, as `truss_structure_svg` does.
- `hartman3` uses the published weight 35 in row 4, column 3 (was 36). Its minimum is now -3.86278.
  Registered benchmark results that use Hartman (3D) change.
- `BayesianOptimizationResult::solver_status` always keeps the loop termination. A fresh final
  observation no longer copies `FinalFeasibilityFailed`, `FinalObjectiveThresholdFailed`, or
  `ObjectiveThreshold` into it.
- `StationarityOptions` has no `verify` field. The `stationarity` field of the method options is an
  `Option`; `None` skips the final stationarity check. The Python interface takes
  `"stationarity": None`.
- SQP rejects `initial_inequality_multipliers` and `initial_equality_multipliers` with
  `SqpHessian::DampedBfgs` or with `ConstrainedHessianModel::Objective`, which never read them.
- SQP rejects a `ConstrainedCallbacks::hessian` provider with `SqpHessian::DampedBfgs`, which never
  calls it.
- `BayesianIteration::acquisition_uncertainty_kind` has the new type
  `Option<AcquisitionUncertaintyKind>`, whose only value is `Latent`.
- `BenchmarkDefinition::compensation_is_a_space` is renamed `a_space_mask`.
- `ParetoSearchOptions::validate` checks the options without a box. `pareto_search` and
  `pareto_search_with_domain` call it first.
- `pareto_search_with_domain` returns `Evaluation` (was `InvalidInput`) for an objective vector
  with fewer than two entries or a changing length, as `pareto_search` does. Python
  `pareto_search_domain` raises RuntimeError (was ValueError) for it.
- Changed selection of the SVM hyperparameter search (`SvmClassifier`): every pair that ties the best search score (within `1e-12`) is refitted on all rows, and the refit with the best training balanced accuracy wins, then the larger `C`. The search no longer stops at the first perfect score. The selected pair, `search_score`, `search_trials`, `estimator_fits`, and predictions can change. Tradeoff: all trials run, and each tied pair costs one more fit.
- Added `SvmFitDiagnostics::training_score` (also in the Python binding and the bridge records): the balanced accuracy of a two-class fit on its training rows.
- Changed `SvmFitDiagnostics::kernel_scale` from `Option<f64>` to `f64`, because every fit sets it.
- Removed the `StepTolerance` and `IterationLimit` variants of `HyperparameterTermination` (and their `"step-tolerance"` and `"iteration-limit"` names in the Python binding and the bridge records). No fit reported them.
- Renamed the trait `LimitSamplingAcquisition` to `OptimalSamplingAcquisition`, because optimal sampling also calls it for exploration requests.
- Changed the error of `train_from_observations` for a NaN in the supplied initial responses from `Evaluation` to `InvalidInput` (a `ValueError` instead of a `RuntimeError` in the Python binding). Evaluator output keeps `Evaluation`.
- Moved the split and leaf settings of `RegressionTreeOptions` into the new `TreeGrowthOptions` (field `tree`), next to `seed`. `EnsembleTreeOptions::tree` is now a `TreeGrowthOptions`, so a forest has no unused per-tree seed. The `tree` option of an ensemble in the Python binding and the bridge rejects `seed`.
- `ModelSelectionOptions::validation` is now the new `ModelSelectionValidation`: the fields of `CrossValidationOptions` without `retain_folds` and `refit_all_rows`, which selection never used. In the Python binding and the bridge, these two keys of the selection `validation` option are now unknown-option errors. A `validation` option without `shuffle` now keeps the selection default `shuffle=False`; before, the binding parsed it with the cross-validation default `shuffle=True`, so the folds and the selection can change.
- An unknown `nonconvergence` option of optimal sampling and Bayesian learning, in the Python binding and the bridge, now names the canonical choices `'use-candidate', 'error'` in its error.
- The input errors of the lessons `surrogate_mapping_equivalence` and `product_family_*` now name the command-line flag, such as `--sample-count`, instead of the DesignOptPy keyword `sample_count`.
- `StencilStepSize::Automatic` infers a Hessian step from the second-derivative weights, `eps^(1/4)` for the default stencil, instead of the first-derivative weights. Automatic Hessian steps are larger and more accurate.
- `TrussResult::conditioning_estimate` is renamed `condition_number` (the Python key too), because the default exact method gives the condition number itself. `condition_method` still tells exact values from lower bounds.
- `TrussResult::condition_number` is an `Option<f64>`: `None` when the unscaled condition number leaves the `f64` range, where it was infinite. `conditioning_warning` stays true in that case.
- Tightened validation: `StencilDifferentiationPlan::from_group_values` requires a plan with `base_value`, because its group index selects a known base row. Without `base_value`, it returns `InvalidInput`; use `from_function_values`. Before, it ignored the group.
- `MappingResult::into_response` returns `(MappingResponse, Option<M>)` instead of a `Result`, because construction already excludes every failure.
- `CsvOptions` has no `rectangular` field. `read_csv` and `write_csv` take `rectangular` as an argument (a keyword in Python), because the numerical CSV functions always require a rectangular table. `read_numeric_csv` now reports a ragged table with its rectangular-table error, and the Python `options` of the numerical functions reject a `rectangular` key.
- Tightened validation: `workbook_model_data` and `read_workbook_model_data` return `InvalidInput` for a nonempty `quantity_columns` with a two-sheet workbook. The selection was checked only for duplicates and then ignored before.
- The fixed-coordinate bar-property evaluators report that every node coordinate must be finite for a definition with NaN movable coordinates, instead of a model message that suggested NaN placeholders were allowed.
- `QuantityOfInterest::new` gives the violation color `[238, 102, 119]` (#EE6677, was
  `[255, 0, 0]`), as DesignOptPy does. A workbook quantity without a color text or fill takes it.
- The Python `XRayDomain` constructor names the variables `x1`, `x2`, ... (was `x0`, `x1`, ...),
  as `XRayDomain.from_stored_data` does.
- `designopt_xray` exports `BundleEvidence`, the return type of `XRaySession::bundle_evidence`.
- `restricted_assignment_schemes` returns the empty partition for zero variants.
- Box SSO computes the geometry change only for an exploration batch that can converge, unless
  `save_geometry_change` is set. The record field is `None` more often.
- The common-design search checks the known designs before it returns for disjoint region bounds.
- Random grouping returns the accepted groups with the new `FamilyTermination::SamplingExhausted`
  and `FamilyStopReason::SamplingExhausted` (`"sampling-exhausted"`) when the sampler finds no new
  group, instead of an error.
- `BatchMetricSeries::run_status` is a required `BatchRunStatus` (box or component termination).
- `search_bounded` rejects sequential quadratic programming before it calls the evaluator.
- Python `box_sso_defaults` includes `trimming.workers`.
- Python `CandidateRegion.updated` and `region_trimming_candidates` have no `geometry_work`
  argument.
- `solve_linear_program_callbacks` takes no `initial` argument, and the Python function and bridge operation take no `initial_point`. The simplex never used it.
- Examples: the quadrotor cost fits (`motor_cost` and the others) take one `ArrayView1` of the property that sets the cost. `QuadrotorComponent::cost_column` names that property.
- Examples: `car_crash_good_geometry` reports a zero-area good region (limit force equal to `E/(d1 + d2)`) with its own message instead of calling the region empty.
- Python binding: choice errors list the canonical names (`backtracking-search`, `positive-infinity`, `whole-vector`, `ties-to-even`, `worst-case`, `line-search`, and others). `hessian_model` follows the choice-name rule, so `"Lagrangian"` is accepted. The direct-controls error names `method=sampling`.
- Python stub: removed `CandidateRegion.evidence_classification_rows` and `NativeEvaluator.evaluate`, which the binding does not provide.
- C++ example `lbfgs_callbacks` returns None at once when the evaluation ledger denies its probe.

## 0.1.0 - 2026-11-30

First release.
