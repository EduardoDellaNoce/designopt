# Native binding changes

## dev-del alignment

- Use strict supplied and pooled statistical distances. Remove the degenerate-policy keyword and schema fields.

## Unreleased

- **Breaking:** `bayesian_optimization` calls `model_trainer(points, values, options, context)`: the fourth argument is
  the fit context `{"response": {"kind", "column"}, "previous"}` of the native `BayesianFitContext`. `kind` is
  `"objective"`, `"inequality"`, or `"equality"`, `column` the zero-based constraint column (None for the objective),
  and `previous` the caller's own object of the previous fit of the same response when `warm_start_hyperparameters` is
  True (else None). A three-argument trainer now raises `TypeError` at its first fit. Result-signal change:
  `warm_start_hyperparameters` with a `model_trainer` is accepted; it raised `ValueError("warm_start_hyperparameters
  applies to the built-in model fit; a model_trainer owns its fitting policy")` before any callback.
- Add `fit_bayesian_model(points, values, options=None, *, previous=None) -> BayesianSurrogate`, the native built-in fit
  (`designopt_point::bayesian::fit_bayesian_model`). `previous` is None or the `BayesianSurrogate` of a native Gaussian
  process; another object raises `TypeError("previous must be a GaussianProcess or None.")`. A trainer that returns
  `fit_bayesian_model(points, values, options, previous=context["previous"])` reproduces the built-in warm-started run.
- `BayesianSurrogate` gains the read-only properties `length_scale`, `signal_variance`, `noise`, and
  `rational_quadratic_alpha` (None for a model that is not a native Gaussian process; the shape is also None for another
  kernel).
- A `BayesianSurrogate` that `model_trainer` returns now reaches the records, a callable acquisition, and the fit
  context as the caller's own object; before, each of them received a new `BayesianSurrogate` of the same native model.
  Its predictions still come from the native model without a Python call. Result signal: none. Runs without a trainer,
  and trainer runs without warm starts, keep their results; a same-seed comparison of six runs before and after the
  change found no bit difference.
- `write_gif` copies the frames of its list into native `SvgPlot` values before the export, because the native GIF
  writer now builds frames on several threads (`GifOptions::workers`, default every available thread), and those
  threads cannot read Python objects. The copy holds the SVG text of every frame once more during the export. The
  file does not change. `write_gif` takes the keyword `workers=None` and `azimuth_rotation_gif` the `gif_options` key
  `workers`, both into `GifOptions::workers`: None or an omitted key keeps the native default (every available thread),
  and a positive count sets the threads; 0 raises `ValueError("workers must be at least one")` through
  `distance::worker_count`, as `pairwise_distances` does. Result signal: none.
- `bayesian_optimization` installs its trainer callback only for a caller `model_trainer`. A callable
  `acquisition_function` without `model_trainer` now runs the native built-in fit: the native solver passes a shared
  model handle (`&Rc<dyn SurrogateModel>`), and the binding wraps it as a `BayesianSurrogate`, or gives the caller's
  object for a model of `model_trainer` (the weak registry holds the trainer models only). `warm_start_hyperparameters`
  with a callable acquisition and no `model_trainer` is accepted and warm-starts the native fits; it raised
  `ValueError` before. The error `the custom acquisition received a model that this call did not train` is gone,
  because every handle is a model of the run. Result signal: without a warm start, the former trainer fit was the
  same native fit (`GaussianProcess::fit` with `BayesianOptions::fit_options`), so records, statuses, flags, and
  `model_fits` do not change; a same-seed comparison of eleven runs before and after the change found no difference.
  With a warm start, fitted models, selected designs, and fit work can differ from a run without it.
- `SvgPlot` gains the read-only getter `hidden_back_faces` (`SvgPlot::hidden_back_faces`), and `CandidateSliceData`
  gains `closed_surface` (`CandidateSliceData::closed_surface`). The docstring of `SvgPlot.plotted` states that it
  counts every surface triangle, written or culled. `Scene3d` caller triangles set `Triangle3d::closed_surface` to
  false, so both of their sides are drawn.
### One matching rule for choice names

- Every argument and option value that names a choice matches under the choice-name rule of
  `designopt_core::choice_names`: a user-supplied name matches a valid name when both are equal after the ASCII
  letters `A` to `Z` are lowered and `_` is read as `-`; nothing else changes and reaches the native code as its
  canonical name. Before, the binding compared these names exactly. The SSO option errors for an unknown enumeration
  name list the canonical names. Error texts that named an underscore form of a hyphenated value, such as `latin_hypercube` or `corner_removal`, now
  name the canonical value. Option keys and dictionary keys keep their exact names. Result signal: none. Every
  name that was accepted before selects the same choice and gives the same result; the rule only accepts more
  spellings.
- The Gaussian-process `optimize_hyperparameters` selectors (`all`, `auto`, `none`, `off`, `length_scale`, `signal`,
  `noise`, `shape`) also match under the rule; before, they were compared exactly, so `LENGTH-SCALE` failed. Every error
  for an unknown choice name now lists the canonical names, in the form `<option> must be one of '<a>', '<b>'; got
  '<given>'`; for example the solver, kernel, basis, metric, method, status, workbook cell kind, and region option
  errors. The former texts such as `unknown solver: <name>` and `unknown native optimization status` change.
  `XRayDomain.from_json` and `XRayDomain.from_samples` read the choice values of the configuration JSON under the rule
  (`"MATRIX"` selects `matrix`). Result signal: none.

- `find_convex_hull_facet_normal_inside` passes the keyword `face_point_preference` (`"center"` default, `"vertex"`)
  through `FacePointPreference::from_name` to the native function, which replaced its fixed `FacePointPreference::Center`.
  `find_facet_reference_point_normal` shares the reader and its message `face_point_preference must be center or vertex`.
- The common-design options reader accepts `linear_inequalities` and `linear_equalities` (`{matrix, rhs}` or None), and
  the prepared family input reader accepts the same two keys (`PreparedFamilyAssignment::linear_inequalities` and
  `linear_equalities`). One reader `linear_rows` serves them and `physical_linear_inequalities`, with the message
  `<name> needs matrix` or `<name> needs rhs`. The rejection reasons and the `SubproblemCheck` residuals reach Python
  through `serde` without binding code.
- The classifier learning result sets `proposal_rounds`, and the acquisition search result sets `trials` through the
  `SamplingOptimizationTrial` copy of the optimal-sampling bindings.
- The Bayesian options reader and its echo accept `modeled_feasibility`, `max_model_fits`, `max_acquisition_rows`, and
  `warm_start_hyperparameters`; the iteration record sets `acquisition_kind`, `predicted_feasibility`, and
  `previous_feasibility_model`, and the result sets `model_fits` and `acquisition_rows`. New class `FeasibilityModel`
  (read-only, unsendable, no constructor) wraps the native `FeasibilityModel` with the Python form of each model and the
  exception channel of the call, so `probability` re-raises the original exception of a Python model.
- `optimization_status_from_python` accepts `max_model_fits` and `max_acquisition_rows`.
- The Bayesian plot readers parse `acquisition_kind` through `BayesianScoreKind::from_name` and replace the compile-only
  `BayesianScoreKind::Acquisition`. New function `bayesian_history_acquisition_series` returns
  `BayesianHistory::acquisition_series`.
- New function `select_boundary_band` (`bindings/boundary_band.rs`, the topic name of the bridge operation) calls
  `designopt_surrogate::select_boundary_band` and returns the `BoundaryBandSelection` record through the direct `serde`
  serializer, so `absolute_deficit` and `is_selected` arrive as NumPy arrays and `largest_deficit` as None or a float.
  Its argument readers check `band` (type, then value), then `minimum_count` (the DesignOptPy `validate_integer`
  texts; read through a built-in integer and then `usize`, so no `i64` limit applies), and then the NumPy data type and
  rank of `deficits` (Boolean arrays are rejected), all with the DesignOptPy texts and before the native call checks
  the columns and finiteness. A one-dimensional input is one requirement column.
- **Breaking.** `history_xy_svg(line=...)` reads its value through `HistoryLine::from_name`: `"line"` (default, was
  `"straight"`), `"stairs"` (was `"step"`), and `"stem"`. No alias; another name raises
  `ValueError("history line must be line, stairs, or stem")`.
- **Breaking.** `truss_diagnostic_svg` follows the renamed native `TrussData` and `TrussPlotOptions` fields: keywords
  `node_positions`, `connectivity`, `cross_section_areas`, `element_response`, `node_displacements`, and style keys
  `minimum_linewidth`, `maximum_linewidth`, `show_bar_numbers`. No alias.
- The truss `style` reader accepts `truss_options`, `undeformed_options`, `deformed_options` (`TrussLineStyle`, with
  `linestyle` through `LinePattern::from_name`) and `bar_number_options` (`TrussTextStyle`). Unknown nested keys raise
  `unknown truss line option: <name>` or `unknown truss label option: <name>`. `Scene3d` lines read and write their
  pattern through `LinePattern::from_name` and `as_str`, with the same message as before.
- `plot_options` reads `x_scale`, `y_scale`, `x_linear_threshold`, `y_linear_threshold` (`AxisScale`; `"symlog"` needs
  its threshold, and a threshold needs `"symlog"`), the five text sizes, `interpreter` (`TextInterpreter::from_name`;
  `"latex"` raises `interpreter must be tex or none`), and `figure_size` with `figure_size_units`
  (`PlotOptions::set_figure_size` with `LengthUnit::from_name`, after the other keys; it cannot be combined with `width`
  or `height`). Results do not change for omitted keys.
- `Scene3d` takes `axis_limits` and `title` and returns them in `definition`.
- `Scene3d.definition` converts each `[u8; 3]` color to `[u16; 3]`, so Python receives a list of integers. PyO3 turns a
  `[u8; 3]` into `bytes`, which JSON cannot hold.
- New `plotting_point_results.rs`: `point_optimization_results_svg`, `pareto_archive_svg`, `scalarized_objectives_svg`,
  and `design_variable_summaries_svg` with `style` readers of the native option records. `line_type` goes through
  `HistoryRenderer::from_name`. A `None` names value maps to the native empty list (default names); an explicit empty
  sequence raises the name-count error, because the native record would read it as the default.
- New `plotting_progress.rs`: `objective_progress_svg`, `gradient_progress_svg`, `line_search_progress_svg`,
  `line_search_curve_step_sizes`, `constraint_progress_svg`, `population_progress_svg` (with `initial_population` as the
  second argument), `objective_progress_pairs`, `population_matrix_pairs`, `design_limits`, and
  `POPULATION_MATRIX_VARIABLES`. Contour backgrounds are `ContourData` objects.
- New `plotting_landscape.rs`: `objective_landscape` with a Python batch callable (first exception kept by
  `callback_failure` and raised unchanged; returned values are flattened, as DesignOptPy does), the frozen class
  `LandscapeGrid`, and `check_landscape_budget`. `LandscapeGrid::data` has no binding (a borrowed view).
- New `plotting_animation.rs`: `write_frame_sequence`, `write_gif`, `FRAME_MANIFEST_FILE`, and `FRAME_SEQUENCE_SCHEMA`.
  The `python` feature enables `designopt-plotting/gif-export`, so the wheel builds `resvg` and `gif`.
- `read_box_batch_cases` and `read_component_batch_cases` take `delimiter` (one ASCII character mapped to
  `BatchTableOptions::delimiter`; another text raises the native `ValueError` message). The workbook readers document
  `.ods` input (`read_workbook` and its callers).
- `XRaySession` gains `results_workbook` and `export_results_workbook` over the native session methods.
- `XRayDomain.trim_stored_box` and `XRaySession.trim_stored_box` take `measure`, `ordering`, and `trimmer` through the
  new shared `xray::stored_trim` and `trim_stored_box_with`. The Python trimmer adapter `sso::PythonTrimmer` is now
  shared with the box SSO binding. A value that is not callable raises `TypeError` before any trim work.
- `plotting_scene.rs` binds `convex_hull_svg` and `convex_hull_scene` (facet rows copied into a native index matrix;
  ragged rows raise `ValueError`), `azimuth_rotation_frame_count`, `azimuth_rotation_frame`, and `azimuth_rotation_gif`
  (`AzimuthRotationOptions` keys; GIF keys `loop` -> `loop_count` and `duration` -> `frame_delay_milliseconds`), and
  `truss_structure_svg` (`TrussStructureData` keywords; `TrussStructureOptions` and `TrussDeformationOptions` style keys,
  with `truss_options` merged over the default shared style of each truss kind).
- New `plotting_palettes.rs`: `color_palette_ibm`, `color_palette_okabe_ito`, and `color_palette_tol` over the native
  `ColorChoice` requests and `TolPalette::from_name`. A Boolean is rejected before integer extraction.
- `plotting.rs` binds `component_boxes_svg` and `component_regions_svg` with the `ComponentPlotOptions` style keys.
- `truss_batches.rs` binds `movable_node_positions` (a float64 array of shape `(n_samples, n_nodes, n_dimensions)`).
  The GIF summary dictionary is shared by `write_gif` and `azimuth_rotation_gif` (`plotting_animation::gif_summary`).
- None of these changes alters an existing count, status, or default.
- New `plotting_sso.rs`: `sso_metric_views` and `sso_comparison_views` over a shared `SsoRunHistory` reader
  (`SsoRunKind`, `SsoPhase`, `SsoStage`, `FigureColumn`, and `MarkerShape` through their `from_name`; an absent or None
  optional series stays `None`), `component_evolution_svg` and `component_evolution_scene` (regions take
  `CandidateSliceData` objects; a region style starts from `RegionStyle::initial`, `grown`, or `trimmed` of its state),
  `box_scene` (`BoxSceneStyle`), and `projection_svg` with readers of `ProjectionStyle`, `MarkerOptions`, `LineOptions`,
  `TextOptions`, and `LegendOptions`, and the reverse conversion `projection_style_to_python`. Named views return as
  `{"name", "plot"}` dictionaries. `component_evolution_legend_height` has no binding (an adapter helper).
- `XRaySession` gains `projection_style` and `projection_svg_with_style` over `designopt_xray::projection_style` and
  `XRaySession::projection_svg_with_style`.
- New `plotting_batch.rs`: `batch_comparison_svgs`, `batch_sensitivity_svg`, `batch_measure_scale_relative`
  (`BatchMeasureScale::relative`), `export_component`, and `identifier` of `designopt_plotting::batch`. The runs reuse the
  `SsoRunHistory` reader.
- `PyCandidateSliceData` and `PyScene3d` are now visible in the `bindings` module, so the new files can read and
  return them. No existing function changes.
- New `plotting_population.rs`: `population_stage_svg` and `population_stage_data` over the native
  `PopulationStageHistory`. A record mapping names its `stage` (`PopulationStage::from_name`; another name raises
  `stage must be differential_evolution, genetic_algorithm, or particle_swarm`) and holds the fields of that native
  variant; a key of another stage raises `unknown plotting field: <name>`. The `style` keys are the
  `PopulationStageOptions` fields (`unknown population stage option: <name>`); `variable_names=None` maps to the native
  empty list, and an explicit empty sequence raises the name-count error. `population_stage_data` builds one dictionary
  key per native field, because the native geometry records do not serialize. The module adds `MAX_STAGE_PAIR_ROWS`,
  `MAX_SWARM_PANELS`, `MAX_CONNECTED_GROUPS`, and `STACK_TOLERANCE`.
- New `plotting_bayesian.rs`: `bayesian_frame_svg` and `bayesian_history_svg` with `include_legend` (the
  `BayesianFigureOptions` field), and `bayesian_history_objective_points`, `bayesian_history_acquisition_points`,
  `bayesian_history_segments`, and `bayesian_history_objective_axis_is_logarithmic` over the `BayesianHistory` methods.
  A history record reads only `iteration`, `objective_value`, and `predicted_improvement`, so the `BayesianIteration`
  records of a result pass unchanged; the history and frame mappings reject unknown keys.
- New `plotting_surrogate.rs`: `surrogate_sections_svg` and `top_down_iteration_progress_svg` with Python prediction
  callables. The first exception is kept by `callback_failure` and raised unchanged; a reply of another kind raises
  `TypeError`, and a reply array that is not two-dimensional raises `RuntimeError` with the native malformed-prediction
  text. A section reply may be a native `Prediction` (`UncertaintyKind::Response` gives
  `includes_observation_noise=true`). `cross_validation_svg` reads only `r_squared` and `rmse` of each metrics mapping,
  so `RegressionMetrics` records pass unchanged. `classifier_training_svg` and `classifier_training_scene` map Boolean,
  numeric, and text label arrays to the three `ClassLabels` variants with the DesignOptPy `TypeError` texts. The option
  readers use `PlotDomain::from_name` and `CrossValidationPanels::from_name`.
- `plotting_scene::PyScene3d` and its `inner` field are `pub(super)`, so other plotting files return scenes.
- None of these additions alters an existing count, status, or default.
- Result signal: `optimize_constrained` with `method="penalty"` or `"barrier"` starts the `common` controls from the native
  `PenaltyOptions::default().common`, so an omitted `max_iterations` keeps 100 outer iterations. Before, both methods started
  from the generic `ConstrainedOptions::default()` and stopped after 50 outer iterations, with or without a `common` record.
  A run that reached 50 outer iterations can now run up to 100 and report another point, status, and counts.
- Result signal: a supplied `simplex_options` record of `slp` and `sqp` starts from `SequentialOptions::default().simplex_options`
  (tolerances 1e-6), and a supplied `stationarity.simplex_options` record starts from the stationarity default (no pivot
  records). Before, both started from `SimplexOptions::default()` (tolerances 1e-10, `retain_history=True`), so a record that
  set one key also changed the others: SLP and SQP subproblems used the tighter tolerances and could take other pivots and
  give another status, and the stationarity program kept its pivot records.
- New `solve` (native `workflow::solve` with every `PointSolver` name, the `WorkflowOptions` keywords, and the
  `SolveResult` envelope with the evaluation logs, the phase results, `feasibility_result`, `constraint_violation`,
  and `details`), `optimize_quantities_of_interest` (with `combined` and the `evaluation` record with a Python
  `scalarizer`), `optimize_quantities_of_interest_pareto`, and `optimize_performance_score`. The options record of a
  solver mirrors its native variant. Errors: `unknown solver: <name>`, `unknown <name> solver option: <key>`, and
  `refinement_options needs a refinement solver`.
- New `bayesian_optimization` with the class `BayesianSurrogate` and the native records. Python sampler, acquisition,
  exploration, and stop callables use the existing callback forms. A `model_trainer` returns a Python model with
  `predict`, and a custom acquisition receives the object of the lent model through a weak model registry. A custom
  `acquisition_optimizer` is a request generator (design -> negative acquisition, `("constraints", design)` ->
  `ConstraintResiduals`), so no borrowed native object reaches Python. Unknown options raise
  `unknown bayesian option: <name>`.
- The option readers of `optimize_constrained` (sequential, multiplier, and moving-asymptotes keys),
  `find_feasible_start`, `pattern_search_with_constraints`, the direct sampling controls, and the Pareto-domain result
  conversion are shared functions. Their keys, errors, and results do not change.
- **Breaking.** Gradient and constrained convergence callbacks receive one `ConvergenceState` dictionary
  instead of positional scalars; `objective_base_terms` returns a dictionary with the four term matrices and
  the masks `has_nominal`, `has_lower`, and `has_upper` instead of a tuple.
- New `bfgs_inverse_update_with_record` and `objective_change_within_tolerance`. `optimize_gradient`,
  `limited_memory_bfgs`, and `trust_region` take `constraints`, `nonfinite_policy`,
  `inequality_tolerances`, and `equality_tolerances` and the options key `evaluation`, and then call the
  native `*_with_constraints` entry points. Unknown `evaluation` keys raise
  `ValueError("unknown evaluation option: <name>")`.
- Population bindings read `constraint_selection`, `evaluation`, and `retain_evaluations` and copy the
  native `merit`, `best_merit`, `evaluation`, `final_evaluation`, `trial_evaluations`,
  `constraint_violation`, `initial_rng_state`, `offspring`, and the new differential-evolution and genetic
  detail fields. The detail conversions name every native field. Constrained pattern search copies
  `constraint_violation`.
- `optimize_product_family` drives a Python generator as the native `AssignmentMetaheuristic` of
  `assignment_search="custom"` (`metaheuristic`, `metaheuristic_options`); the native objective stays in
  native code, and Python receives copied label bounds and costs.
- New `nonlinear_constraint_violation` and `verify_constrained_stationarity` (with the derivative controls
  of `StationarityCheck` and the `gradient` and `jacobian` providers). The standalone line searches call the
  native `*_with_evaluator` entry points when `constraints` or `evaluation` is supplied.
- **Breaking.** Option and result names follow the native renames, without aliases: stencil and
  differentiation options `relative_step` -> `use_relative_step_size`; sampling options
  `maximum_proposals` -> `maximum_evaluations` and `batch_size` -> `maximum_refill_batch_size`
  (hit-and-run keeps `maximum_proposals`); common-design option `physical_linear_rows` ->
  `physical_linear_inequalities`; linear-program evidence `number_rows` -> `row_count`,
  `program_status` -> `solver_status`, `certificate_regions` -> `core`; box iteration timings
  `adapt_growth` -> `adapt_growth_rate`. Result signal: the common-design reasons
  `disjoint-bounds`, `certified-infeasible-subset`, `linear-program`, and
  `linear-program-certificate` replace the four former values.
- Box iteration `timings` are the shared native record: fourteen stage names, None for a stage that
  did not run (before: nine keys, zero for a skipped stage). Box results add `effective_options`,
  `evaluator_snapshot`, `operation_summary`, `finalization_timings`, and `initial_rng_state`;
  iteration records add `evaluation_metadata`, and component records and results add
  `evaluation_metadata` and `evaluator_snapshot`. `DesignEvaluation(..., metadata=obj)` attaches a
  shared Python object. Box and component options accept `minimum_growth_exponent`,
  `save_evaluation_metadata`, and `leanness_order`; component trimming accepts
  `defer_leanness_updates` and `leanness_order`. `trim_box` takes `candidate=None` (the sample
  bounding box) and reports `residual_exclusion_indices` and `all_requested_exclusions_removed`.
- Family workflows: common and family options accept `variant_score_policy` and
  `variant_score_weights`; `find_common_design`, `group_regions`, `validate_component_commonality`,
  `optimize_product_family`, and `optimize_product_family_runs` accept the keyword callbacks
  `variant_good` and `variant_bad`. New `enumerate_assignment_schemes`. Family results convert
  `selected_assignment` to an `AssignmentScheme`.
- Regions and components: box and hull options accept `sampling_box_slack`; planar options
  `witness_source`; measure options `evaluation_batch_size`; geometry options
  `linear_program_tolerance` (this also repairs the round trip of dynamic-provider geometry
  options, which failed with "unknown geometry option"). `ComponentLayout(require_complete=...)`,
  `sample_individual_feasible(sample_design_space=..., maximum_evaluations_per_component=...,
  require_complete_component_partition=...)`, and the new joint sampler `sample_all_feasible`.
- Stencil plans accept `max_evaluations`, `evaluation_batch_size`, and `base_value`, expose
  `replaces_base_row` and `from_group_values`, and accept `FunctionEvaluation` replies whose
  metadata reaches `batch_metadata`.
- Point solvers: the derivative controls `gradient_relative_points`, `hessian_relative_points`,
  `jacobian_relative_points`, `use_relative_step_size`, `evaluation_batch_size`, and
  `retain_derivative_records` (with the derivative records of the iteration records);
  `objective_relative_tolerance`; `equality_penalty_function`; constrained `retain_derivatives` and
  `retain_inner_results`; simplex `retain_tableau` and `history_limit`; active-set
  `lagrange_tolerance`; Nelder-Mead `retain_evaluations`; probe `max_evaluations`; population
  `objective_threshold`; brute-force `lazy_sampling`; feasible-start `equality_residual_weight`. Results add
  `constraint_violation`, `final_damping`, `stationarity_evidence`, `infeasibility_candidates`,
  the line-search trial and merit records, the Nelder-Mead initial simplex, the constrained
  `linearization` and `augmented_lagrangian` records, the SQP `curvature_matrix`, and the probe
  `bounds`.
- Truss: `nonfinite_material_policy` on the tube evaluators; new
  `evaluate_truss_bar_properties_movable_nodes`, `tube_section_properties`, `truss_topology`,
  `bar_property_truss_study`, `movable_node_truss_study`, and the three name tuples;
  `truss_performance_names(..., local_buckling=...)`.
- `SurrogateMapping` accepts `performance_measure_index` and `feasibility_measure_index` and checks
  the model requirements of its ranges and indices at construction. Functional mapping options
  accept `free_interpolation_nodes`.

- `scatter_matrix_svg` accepts `good`, `box_lower`, and `box_upper`.

- Scene lines: `pattern` replaces `dashed`; legend symbol "dotted-line"; truss option
  `area_label`; `CandidateSliceData.svg(variable_names=...)`.

- Add `box_history_svg`, `surrogate_residual_svg`, and `surrogate_calibration_svg`.

- Plot options accept `color_label` and `equal_aspect`. `heatmap_svg` drops `scalar_label` and
  reads `color_label`. `scatter_svg_colored` accepts `categories` records (`color`, `label`).
  `history_xy_svg` accepts `line` (`"straight"` or `"step"`).

- `diagnostic_svg` series accept the optional key `dashed` (default `False`). A series without
  `color` takes the item color of its position (blue, cyan, yellow, purple). Bands default to blue,
  reference lines to dark grey, and scene primitives to blue, for the light figure theme.
- `Scene3d` accepts `legend` entries (`label`, optional `color`, optional `symbol`: `surface`,
  `point`, `line`, or `dashed-line`), and `definition` returns them under `legend`.

### Regions, samplers, evaluator metadata, and surrogate controls (wave-1 exposure, second part)

- `sample_hit_and_run` reads `thinning_distance_metric` as a region metric source record, so
  `{"source": "pooled", "metric": "seuclidean" | "mahalanobis"}` estimates the thinning statistics from
  the chain states. Supplied records keep their former meaning.
- The four selectors accept a Python distance function: a callable `distance["metric"]` in
  `closest_points_with_different_labels`, a callable `options["distance"]["metric"]` in
  `select_max_distance` and `sort_min_distance`, and callable entries of `options["metrics"]` in
  `boundary_samples`. They call the native `*_with` entry points; the native selector checks each
  returned block, and the first Python exception propagates unchanged.
- New `describe_geometry(region, *, geometry=None)`, `CandidateRegion.convex_hull_evidence(tolerance=1e-9,
  fixed_variables=None, *, maximum_candidates=1000000)`, and the point-hull functions
  `compute_convex_hull`, `find_facet_reference_point_normal`, `find_convex_hull_facet_normal_inside`,
  `is_in_convex_hull_with_facet_normal` (with the `variant_good` and `variant_bad` scorers), and
  `is_in_convex_hull_linear_programming` (new `bindings/point_hull.rs`).
- Evaluator metadata of the multi-fidelity and compensation evaluators reaches Python: a multi-fidelity
  evaluation reports `{is_uncertain, low_fidelity_evaluation_metadata, high_fidelity_evaluation_metadata}`,
  a compensation evaluation its diagnostics record, and each retained compensation base record its
  `evaluation_metadata` (before: None). `NativeEvaluator.compensation` takes `start_batch_row_metadata`.
- `sample_individual_feasible` and `sample_all_feasible` take a custom base sampler `sampler`
  (`(bounds, count, seed) -> rows`, the box SSO sampler form).
- Surrogates: Gaussian `kernel_candidates` and `basis_candidates` accept Python callables
  (`GaussianKernelCandidate::callback` and `GaussianBasisCandidate::callback`, named
  `python_covariance_<k>` and `python_trend_<k>`); nonlinear `initial_parameters` accepts one start per
  output (`NonlinearInitialParameters::PerOutput`); SVM classifier options accept `search_validation`
  (`SvmSearchValidation`); the native and the binding models forward `supports_sample_weights`.
- Learning: scheduled top-down strategy options accept `model_type` (`TopDownModelType`, installs
  `TopDownSelector` presets in `train_learning_workflow` and `train_mapping_workflow`);
  `train_learning_workflow` accepts the callback `training_weight_function` (`TrainingWeightFitter`).
- `find_uncertainty_score` calls the native `find_uncertainty_score_with`: options `measure_choice` and
  `deficit_weight`, `bounds=None`, `LearningEvaluation` replies, and the hooks `sampler`, `score_good`,
  and `score_bad`; the result copies the new native keys and the batch records their new fields.

### Wave-1 exposure review fixes

- `PythonEvaluator` implements `DesignEvaluator::snapshot` through the new `evaluator_snapshot` keyword of
  `optimize_box`, `optimize_components`, and `optimize_components_from_box`; the returned Python object is
  the run-record metadata, kept by identity.
- The component trim and iteration converters add `all_requested_exclusions_removed` from the native
  methods of `ComponentTrimResult` and `ComponentIterationRecord`, which `serde` does not serialize.
- `train_mapping_workflow` installs `TrainingWeightFitter` for `callbacks["training_weight_function"]`. The
  limits rule and the call protocol are shared with `train_learning_workflow`.
- `optimize_product_family` selects `FamilyAssignmentSearch::Custom` for a supplied metaheuristic when the
  options omit `assignment_search`, and checks the combination with the bridge texts.
- `convert_index_base` builds the query matrix with the NumPy shape, so an empty query keeps its columns
  (before: an empty vector panicked).
- `penalty_function`, `barrier_function`, and `equality_penalty_function` map None to the native default.
- The custom program-solver readers keep a supplied `ProgramIteration::tableau` and
  `ProgramResult::infeasibility_candidates`; both keys stay optional.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- crates/designopt-python/CHANGELOG.md: - `sample_box`, `score_deficits`, `measure_to_deficit`, `relax_lloyd_unit`, `trim_box`, and `evaluate_movable_node_truss` release the GIL while they compute, so other Python threads can run at the same time. Results do not change.
- crates/designopt-python/CHANGELOG.md: - The generic result serializer builds float64 and Boolean NumPy arrays from a typed buffer instead of one Python float per element. Values, dtypes, and shapes do not change.
- python/CHANGELOG.md: - `dynamic_region`, `analytical_region`, and `RegionRegistry.register` accept `immutable` (default False). True declares that the provider or score, and every provider it returns, never changes its own state. Native queries then share the Python object without a `clone_region_snapshot` or `snapshot` call. A provider that declares itself immutable but changes its state can change frozen geometry. `immutable=True` with a `snapshot` callback raises `ValueError`.
- crates/designopt-python/CHANGELOG.md: - Component SSO results, iteration records, and evaluator diagnostics serialize each field once. Keys, key order, and values do not change.
- crates/designopt-python/CHANGELOG.md: - Exact float64 and Boolean NumPy arrays of the requested dimension are copied without the generic conversion checks, and `DesignEvaluation(...)` keeps the extracted arrays without a second copy. Accepted inputs and errors do not change.
- crates/designopt-python/CHANGELOG.md: - Index lists from one-dimensional NumPy int64 or uint64 arrays, such as `numpy.argsort` output, are read in one typed pass. Accepted values and errors do not change.
- python/CHANGELOG.md: - Consecutive `cost` and `family_constraint` calls with the same assignment receive the same immutable `AssignmentScheme` object. A different assignment receives a new object. Result signal: object identity across callback calls. Values do not change. Membership-guidance calls still receive a new list.
- crates/designopt-python/CHANGELOG.md: - `DesignEvaluation(...)` keeps the extracted deficit arrays without a second copy. Values do not change.
- crates/designopt-python/CHANGELOG.md: - Callback surrogate prediction returns the owned prediction without a copy when no outputs are selected. Results do not change.
- crates/designopt-python/CHANGELOG.md: - `optimize_box` moves retained iteration arrays into Python instead of copying them at the end of a run. Records do not change.

- Follow the native audit remediation. Report native hyphenated names, remove the ledger, removed options, and removed entry points, and add `optimize_components_from_box`. See the workspace changelog.
- Use native scoring/SSO policy names, constrained callback applicability, and named evaluation counters.
  Preserve Python array coercion, metadata identity, generator probes, callback exceptions, and result fields.
- regression-factory option `search_interval` (default 1). Diagnostics field `reused_selection`. Native learning templates carry the selection between replacement fits.
- acquisition optimizer option `refined_starts` (default None). Termination name `not-refined`. Effective optimizer-control records now include `refined_starts`.
- cross-validation option `refit_all_rows` (default true). The result `model` is None when the option is false.
- `Surrogate.predict`, `CallbackSurrogate.predict` and `SelectedSurrogate.predict` take `uncertainty` (default true). With false they return means only. `SurrogateMapping` takes `mean_only` (default false): model predictors return means only, and the retained Prediction has no deviations. Callable predictors are rejected with it.
- Result signal: `predict(latent=True, outputs=...)` now conditions only the requested outputs. Native model templates now forward the selected-output, mean-only and `latent_mean_equals_mean` capabilities of their family. Selected values are unchanged. Failures and callback calls of omitted outputs no longer occur, and optimal sampling with a Gaussian-process template can make fewer predictor calls.
- Gaussian-process option `covariance_callback_rows` (default 1).
- Add `XRaySession.relabel_projections(*, scope='labels'|'labels-and-limits', seed=0, control=None, maximum_seconds=None)`, the `relabel` key of projection evidence (`XRayRelabelRecord`), and worker kind 'relabel'.
- `candidate_slice` gains the keyword `coarse_grid_stride=None`.
- The X-Ray projection dictionaries are unchanged; the binding copies from the shared arrays.
- Gaussian-process option `workers` (positive integer, default 1).
Python package (designoptrs/python): `GaussianProcessOptions` has the key `workers: int` (default 1).
- `CandidateRegion.box_region` and `CandidateRegion.fit_box` accept the keyword `options` (`BoxRegionOptions`: `keep_defining_rows_only`, default false). Hull options accept `keep_defining_rows_only` (default false). Python adds the `BoxRegionOptions` typed dictionary.
- The measure options of `estimate_region_measure` and of component trimming accept `maximum_membership_rows` (default None, no cap). Before, these options rejected the cap. The Python `MeasureOptions` typed dictionary lists `maximum_membership_rows` in place of `maximum_evaluations`.
- `CandidateRegion.contains` returns the labels of the score-free `inside_labels` path. Labels are unchanged. Result signal: errors that only the score arithmetic raises (for example a box projection overflow) no longer fail `contains`; `classify` still reports them.
- component options accept the key `maximum_reused_samples` (int or None).
- new `optimize_product_family_runs(cost, *, seeds, ...)`. It returns a list of family results.
- `optimize_product_family_runs` takes no `optimizer`, `optimizer_options` or `common_optimizer`: the Python optimizer adapters draw a seed from the generator on every call, so they can never be repeatable solves. The Python help and stub of `sample_exploration_line_search` state the default ray divisor 84. The box and component option records and the box `scorers` no longer accept the physical scoring keys; a removed key raises `ValueError`.
- designopt-python (DesignOptRs Python binding):
- `optimize_components`, `optimize_components_from_box`, `run_box_batch` and `run_component_batch` now call a `NativeEvaluator` natively, as `optimize_box` already did. This removes one Python call, two sample-matrix copies and one record copy per evaluator batch. Results, raised exceptions and their values equal those of a Python call of the evaluator. All five runners use one evaluator adapter.
- Python region providers and analytical scores keep their first exception behind a mutex and record their owner thread.
- A native query on another thread returns CallbackFailure ('Python region callback used outside its owner thread') without a Python call. Python-visible behavior is unchanged; CandidateRegion stays unsendable.
designopt-capi, C++ wrapper, Julia wrapper:
- Documented that dynamic-region callbacks stay on the creating thread: a native query on another thread fails without a host call. No code change.

### Numerical interfaces and evidence

- Expose fitted per-sample stencil layouts, independent surrogate trusted ranges, and complete membership metrics.
  Remove scalar-only layout getters and retired distance-policy fields without aliases.
- Add PointBounds, coordinate derivative controls, damped BFGS records, per-channel stencil admission and total-row counts,
  solver_status, and optional final feasibility through applicable native adapters.
- Document separate endpoint channel admission, corrected completed-infeasibility statuses, accepted residual witnesses,
  MMA probe/selection domains, and recovery restarts after inner limits.
  Require accepted-witness and fresh feasibility together as an explicit conservative stateful-callback extension from the target.
- Retain optional compensation feasibility with nominal stop/time evidence and membership_tolerance geometry tags.
- Replace GP variance/bound controls with per-output standard-deviation, family-selection, and optimizer records.
  Bind hierarchical stepwise terms, random-feature regression, explicit regression factories, and predicate-aware classifier resume.
- Remove obsolete learning caps/state updaters and expose productive updates, independent snapshots,
  dimension-derived regional counts, explicit classifier counts, and actual internal-fit diagnostics.
- Expose SSO stop facts, optional geometry/measure evidence, family verification, and resolved batch limits.
- Use schema-3 X-Ray sessions, dtype-preserving numeric channels, independent input limits, and candidate-region slices.

Shared exports, schemas, and native execution require coordinated qualification. These notes describe source changes.

- Reserve live callback-model and estimator identities across template clones and in-flight fits.
  Reject reuse before fitting can change a retained model; release failed and unretained claims through weak ownership.
- Bind component trimming strategies through owned generator requests, native query caps, and retained optional work evidence.
- Bind independent validation weights and full quadratic fitting matrices through native routes and explicit generalized-fit providers.
- Extend thin native interfaces across component SSO, model work, families, constrained policies, and population algorithms.
- Add safe generator protocols for callbacks that query borrowed counted numerical objectives.
- Bind native coefficient recovery, scalarization, residual methods, and checked physical result evidence.
- Extend surrogate families, custom estimator/model callbacks, acquisition, model selection, and learning workflows.
- Bind grouped derivative plans, sampling controls, mapping setup, grid metadata, and filter/integration evidence.
- Add optional native I/O and plotting dependencies under the Python feature only.
- Bind parametric structural batches and native scientific rendering without opening a GUI.
- Keep strict scalar validation, owned numerical arrays, original callback errors, and optional evidence across new interfaces.
- Mark live region providers unsendable and retain optional certified membership bounds.
- Expose native weighted box measures and finite solver residuals with independent raw rejection evidence.
- Add thin native region distance, point selection, ray probing, and radial growth interfaces.
- Expose safe Gaussian optimizer queries and native Bayesian, mapping, and classifier learning lifecycle controls.
- Bind checked XRay sessions and explicit worker factories with native producing stamps and final progress.

## 0.1.0 — 2026-10-22

- Add feature-gated PyO3 and NumPy bindings for shared native contracts.
- Copy input and output arrays across checked record boundaries.
- Keep the numerical dependency graph independent of Python.
- Bind native conversion, sampled box optimization, trimming, and projected limited-memory BFGS.
- Preserve unavailable values, diagnostic retention controls, and original Python callback exceptions.
- Reject nonreal input arrays and accept scalar or vector conversion controls.
- Bind native mapping adapters, alternative sampling, score policies, pattern search, numerical derivatives, and integration.
- Expose native local gradient methods, linear/quadratic program certificates, surrogate model lifecycles, and sparse structural analysis.
- Bind nonlinear constrained transformations without replacing physical feasibility with inner solver success.
- Bind seeded differential evolution, particle swarm, and genetic search with complete optional variation evidence.
- Add an optional headless X-Ray dependency and synchronous projection interface with native configuration round-trips.
- Bind native geometry, prepared distance calculations, and functional-variable curve reconstruction.
- Validate actual Boolean trimming labels before classification can change through numeric coercion.
- Centralize strict scalar extraction for callbacks, direct arguments, options, nested vectors, and count/seed controls.
- Preserve user-input prediction errors separately from model-generated numerical failures.
- Bind native SVM/logistic classifiers with rich numerical diagnostics and retain native callback ownership without Send/Sync requirements.
