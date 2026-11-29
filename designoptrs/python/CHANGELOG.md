# Python interface changes

## GIF frames on several threads

- `write_gif` and `azimuth_rotation_gif` render and quantize their frames on several threads and write them in frame
  order, so the same GIF file is written in a shorter time. The file is byte-identical to the file of one thread.
  Memory holds a small batch of frames per thread and does not grow with the frame count.
- New keyword `write_gif(..., workers=None)` and new `gif_options` key `workers` of `azimuth_rotation_gif`
  (`RotationGifOptions.workers`): the thread count, at least one. None (the default) uses every available thread, and 1
  renders one frame after the other. `workers=0` raises `ValueError("workers must be at least one")`, the message of
  `pairwise_distances`.

## Figure shapes

- `PlotOptions` defaults to 640 by 396 pixels (was 640 by 480): the landscape shape of the native figures, whose width /
  height is the golden ratio. The SSO metric, comparison, and batch views with one or two rows of panels are 640 by 396
  pixels at `column="full"` and 453 by 280 at `"single"`, with the legend and notes inside the frame.
- `top_down_iteration_progress_svg` draws its map and volume figures at 480 by 480 pixels by default (was 640 by 690),
  and its options accept `slice_width` (default 640), the width of a slice figure, which `width` set before.

## Smaller 3D region figures

- `SvgPlot.hidden_back_faces` (read-only) counts the back faces of closed translucent region surfaces that the SVG
  does not write (back-face culling); it is zero for other figures. `SvgPlot.plotted` still counts every surface
  triangle, written or culled. `CandidateSliceData.closed_surface` (read-only) is True when the returned 3D faces form
  a closed surface with outward winding; only such surfaces are culled. See `PLOTTING_INTERFACES.md`.

## Native figures, second pass

- `scatter_matrix_svg` accepts `good` (Boolean per sample) and `box_lower`/`box_upper`.

- Scene lines take `pattern` ("solid", "dashed", "dotted") instead of `dashed`; legend symbols
  accept "dotted-line". Truss plot options accept `area_label`. `CandidateSliceData.svg` accepts
  `variable_names`.

- `truss_diagnostic_svg` without `camera` draws a two-column (plane) truss on Cartesian axes named
  by the `x_label` and `y_label` plot options.

- `PlotOptions` defaults to 640 by 480 pixels (was 900 by 600).
- Add `box_history_svg(lower, upper, names, *, coordinates=None, options=None)` and
  `surrogate_residual_svg(observed, predicted, *, standard_deviation=None, options=None)`.
- Add `surrogate_calibration_svg(observed, predicted, standard_deviation, *, options=None)`: the
  share of observations inside their Gaussian central interval against the nominal coverage.

- `PlotOptions` accepts `color_label` (name and unit of the color key of `heatmap_svg` and
  `truss_svg`) and `equal_aspect` (`True`, `False`, or `None`).
- `heatmap_svg` no longer accepts `scalar_label`; use `options={"color_label": ...}`.
- `scatter_svg_colored` accepts `categories`, a list of `ColorCategory` records
  (`{"color": [r, g, b], "label": str}`), and then draws a legend with counts.
- `history_xy_svg` accepts `line="straight"` (default) or `line="step"` for best-so-far histories.

## Native figure appearance

- Native SVG figures are light (white background, serif text) and use the DesignOptPy color roles.
  `Series2d` gains the optional key `dashed`. `Scene3d` gains `legend` entries
  (`SceneLegendEntry`), which `isosurface_scene` fills. See `PLOTTING_INTERFACES.md`.

## dev-del alignment

- Remove the degenerate-distance policy from prepared, region, boundary, and compensation distance options.
  Reject singular or ill-conditioned geometry without replacing the selected metric.

## Performance continuation

- Use the faster native matrix and surrogate routes. Preserve public options, callback order, winning distance bits, and deterministic tie rules within the documented numerical assumptions.

## Unreleased

- **Breaking:** a `model_trainer` of `bayesian_optimization` takes a fourth argument, the fit context:
  `model_trainer(points, values, options, context)` with the `BayesianFitContext` record `{"response": BayesianResponse,
  "previous": model or None}`. `BayesianResponse` is `{"kind": "objective" | "inequality" | "equality", "column": int |
  None}` (the zero-based constraint column, None for the objective). A three-argument trainer now raises `TypeError` at
  its first fit. Result-signal change: `warm_start_hyperparameters=True` with a `model_trainer` is accepted (it raised
  `ValueError` before); `context["previous"]` is then the trainer's own object of the previous fit of the same response
  (None at the first fit of each response, and always None without the option).
- New `fit_bayesian_model(points, values, options=None, *, previous=None) -> BayesianSurrogate`: the native built-in
  fit. A trainer that returns `fit_bayesian_model(points, values, options, previous=context["previous"])` reproduces the
  built-in fit, with and without warm starts. A `previous` of another type raises `TypeError`.
- `BayesianSurrogate` has the read-only properties `length_scale`, `signal_variance`, `noise`, and
  `rational_quadratic_alpha` (fitted values in standardized units, or None for a model that is not a native Gaussian
  process). A `BayesianSurrogate` that a trainer returns reaches the records and the acquisition as that same object.
  Runs without a trainer, and trainer runs without warm starts, keep their results.
- `bayesian_optimization` accepts `warm_start_hyperparameters=True` with a callable `acquisition_function` and no
  `model_trainer`; it raised `ValueError` before. The callable then receives `BayesianSurrogate` objects of the native
  fit, and each refit starts at the fitted values of the previous fit of the same response. Result signal (behavior change of the binding): a callable acquisition without
  `model_trainer` now uses the native built-in fit instead of a binding trainer callback. Without a warm start both are
  the same native fit, so records, statuses, flags, and `model_fits` do not change; a same-seed comparison of eleven
  runs before and after the change found no difference.
### One matching rule for choice names

- Choice names follow one rule, described in the README section "Choice names": ASCII letter case and `_` against `-`
  do not count, and nothing else changes. Every function and option record that names a choice applies it. Result
  signal: none. Every name that was accepted before selects the same choice and gives the same result; the rule only
  accepts more spellings.
- The rule also covers the Gaussian-process `optimize_hyperparameters` selectors and the choice values of X-Ray
  configuration JSON (`XRayDomain.from_json`). Errors for an unknown choice name list the canonical names, for example
  `solver must be one of 'sqp', ...; got '<name>'` in place of `unknown solver: <name>`. Result signal: none.

- `find_convex_hull_facet_normal_inside` accepts `face_point_preference` (`"center"` default, `"vertex"`): the reference
  point of each facet in `facet_points`, the first indexed vertex with `"vertex"`. Another text raises
  `ValueError("face_point_preference must be center or vertex")` before any hull work. Normals, indices, and the measure
  do not change; results do not change by default.
- `CommonDesignOptions` accepts `linear_inequalities` (`LinearInequalities`, `{matrix, rhs}`: `matrix @ x <= rhs`) and
  `linear_equalities` (the new `LinearEqualities` record: `matrix @ x = rhs`), both default None: hard linear rows of every
  common-design witness within `feasibility_tolerance`, checked after the bounds and before membership, and given to the
  linear-program test before `physical_linear_inequalities`. Invalid rows raise the native `ValueError` texts. Result
  signal: `FamilyRejectionReason` gains `"nonfinite-linear-residual"`, `"linear-inequality"`, and `"linear-equality"`, and
  `SubproblemCheck` gains `linear_inequality` and `linear_equality` (residual lists or None). Results do not change without
  rows.
- `PreparedFamilyAssignment` accepts `linear_inequalities` and `linear_equalities` (`{matrix, rhs}` on the packed design of
  the assignment, default None) for `optimize_product_family` and `optimize_product_family_runs`. Rows that exclude every
  checked point give a search miss, never a certificate. The family searches reject linear rows in
  `options["common_design"]` with the native `ValueError`, so one family has one set of linear requirements.
- Result signal: `ClassifierActiveLearningResult` gains `proposal_rounds` (rounds that requested proposals, also a final
  round without a novel candidate), and `AcquisitionOptimizationResult` gains `trials` (one `SamplingOptimizationTrial`
  per start, in start order; their rows and iterations sum to `predictor_rows` and `optimizer_iterations`). The other
  fields do not change.
- `BayesianOptions` accepts `modeled_feasibility` (default False), `max_model_fits` and `max_acquisition_rows` (positive
  integers, default None), and `warm_start_hyperparameters` (default False); results do not change by default. Result
  signal: `OptimizationStatus` gains `"max_model_fits"` and `"max_acquisition_rows"` (also accepted from a custom inner
  solver), `BayesianOptimizationResult` gains `model_fits` and `acquisition_rows`, and `BayesianIteration` gains
  `acquisition_kind` (`BayesianAcquisitionKind`: `"acquisition"`, `"feasibility_weighted"`, `"feasibility"`),
  `predicted_feasibility`, and `previous_feasibility_model`. The new class `FeasibilityModel` (no constructor) holds the
  inequality models and tolerances of one iteration, and `probability(points)` gives the probability of feasibility.
- `bayesian_frame_svg` and `bayesian_history_svg` read the optional key `acquisition_kind` of the acquisition panel and of
  each history record (absent or None: `"acquisition"`; another text raises `ValueError("acquisition_kind must be
  acquisition, feasibility_weighted, or feasibility")`) and name a feasibility-weighted score truthfully. Add
  `bayesian_history_acquisition_series(history)`: the `(kind, points)` pairs of the score kinds present. Figures do not
  change for records of kind `"acquisition"`.
- Add `select_boundary_band(deficits, *, band=0.1, minimum_count=20)` and the `BoundaryBandSelection` record: the
  training designs whose absolute largest deficit is at most `band` (inclusive), widened to the
  `min(minimum_count, n_samples)` designs nearest to a limit when fewer lie in the band, for a boundary-band (local)
  refit. `deficits` has shape `(n_samples,)` or `(n_samples, n_requirements)` and must be finite. The record holds
  `band`, `minimum_count`, `absolute_deficit`, `is_selected`, `design_count`, `largest_deficit` (None without a
  selected design), and `is_widened`, the names of DesignOptPy `select_boundary_band`. Every check runs before any
  work, in the DesignOptPy order and with its exception types and texts: `band` (`TypeError("band must be a real
  number")`, `ValueError("band must be positive and finite")`), then `minimum_count` (the `validate_integer` texts
  `"minimum_count must be a positive integer; received <type name or value>"`), then the deficit data type and rank
  (`ValueError("deficits must be a real array of shape (n_samples,) or (n_samples, n_requirements)")`, also for
  Boolean arrays), columns, and finiteness. `minimum_count` takes every count up to `2**64 - 1` on 64-bit platforms
  (the native `usize`); a larger count raises `OverflowError`. No existing result changes.
- Family diagnostics (`FamilyDiagnostics`) gain `search_misses`: the common-design searches of a call that ended as a
  search miss, neither a verified witness nor a proof of infeasibility. A reused miss counts in `cache_hits` instead. The
  key comes from the native record; `contracts.py` and `SSO_INTERFACES.md` list it after `common_design_searches`.
- **Breaking.** `history_xy_svg(line=...)` takes the DesignOptPy names `"line"` (default, was `"straight"`) and
  `"stairs"` (was `"step"`), and the new `"stem"` (a stem from zero to each value). No alias; an old name raises
  `ValueError("history line must be line, stairs, or stem")`. Results do not change for the renamed values.
- **Breaking.** `truss_diagnostic_svg` keywords take the DesignOptPy names: `nodes` -> `node_positions`, `members` ->
  `connectivity`, `areas` -> `cross_section_areas`, `responses` -> `element_response`, `displacement` ->
  `node_displacements`. `TrussPlotOptions` keys: `min_line_width` -> `minimum_linewidth`, `max_line_width` ->
  `maximum_linewidth`, `member_numbers` -> `show_bar_numbers`. No alias; an old key raises
  `ValueError("unknown truss plot option: <name>")`.
- `TrussPlotOptions` accepts `truss_options`, `undeformed_options`, and `deformed_options` (`TrussLineStyle`:
  `color`, `linewidth`, `linestyle` `"solid"`/`"dashed"`/`"dotted"`; a layer field wins over `truss_options`, which wins
  over the layer default) and `bar_number_options` (`TrussTextStyle`: `fontsize`, `color`, `bbox`). Unknown nested keys
  raise `ValueError("unknown truss line option: <name>")` or `ValueError("unknown truss label option: <name>")`.
- `PlotOptions` accepts `x_scale` and `y_scale` (`"linear"` default, `"log"`, `"symlog"`) with `x_linear_threshold` and
  `y_linear_threshold`, required with `"symlog"` and an error otherwise. `history_svg`, `history_xy_svg`, and
  `diagnostic_svg` honor the scales; every other figure raises `ValueError` for a scale that is not linear. On a
  logarithmic axis a zero or negative value has no position: it is omitted and counted in `SvgPlot.skipped`.
- `PlotOptions` accepts the text sizes `text_font_size`, `axes_font_size`, `label_font_size`, `title_font_size`, and
  `legend_font_size` (pixels; defaults 12, 14, 16, 18, 14: no visible change) and `interpreter` (`"tex"` default, which
  draws powers such as `m^3` as superscripts, or `"none"`; `"latex"` raises `ValueError("interpreter must be tex or
  none")`, because an SVG writer has no TeX engine).
- `PlotOptions` accepts `figure_size` (`[width, height]`) and `figure_size_units` (`"px"` default, `"pt"`, `"in"`, `"cm"`,
  `"mm"`; 96 pixels per inch). `figure_size` with `width` or `height`, and `figure_size_units` without `figure_size`,
  raise `ValueError`.
- `Scene3d` accepts `axis_limits` (one `[low, high]` range per coordinate) and `title`; `definition` returns both.
- `Scene3d.definition` returns each color as a list of three integers from 0 to 255. It returned `bytes` before, so
  `json.dumps` of a definition failed.
- Visible change: `diagnostic_svg` honors `equal_aspect=True`/`False` (before, it kept independent scales). A
  `ColorCategory`, a `SceneLegendEntry`, or another legend entry with an empty label is no longer drawn.
- Add the point-optimization result views `point_optimization_results_svg(iterations, designs, objective_values,
  lower_bounds, upper_bounds, *, feasible=None, landscape=None, gradient=None, style=None, options=None)` (returns
  `PointResultFigure` with `figure` and the drawn `panels`), `pareto_archive_svg`, `scalarized_objectives_svg`, and
  `design_variable_summaries_svg` (one `SvgPlot` per variable). Their `style` keys are the native option fields;
  `line_type` takes `"line"`, `"stairs"`, `"stem"`, `"semilogx"`, `"semilogy"`, and `"loglog"`. A names key of `None`
  gives the default names, and an empty sequence raises the name-count `ValueError`.
- Add the progress views `objective_progress_svg`, `gradient_progress_svg`, `line_search_progress_svg`,
  `constraint_progress_svg`, and `population_progress_svg(frames, initial_population, lower, upper, *, ...)`, with
  `frame=None` (static view) or `frame=k`, and the helpers `objective_progress_pairs`, `population_matrix_pairs`,
  `POPULATION_MATRIX_VARIABLES`, `design_limits`, and `line_search_curve_step_sizes`.
- Add `objective_landscape(fixed_design, first, second, x_limits, y_limits, lower, upper, objective, *,
  resolution=100, max_evaluations=1000000, batch_size=None)` with a Python batch callable, the class `LandscapeGrid`
  (`x`, `y`, `values`, `unavailable_points`, `quantile_levels`, `contours`), and `check_landscape_budget`. The cap is
  checked before the first call; the first exception of the callable is raised unchanged.
- Add `write_frame_sequence(parent, name, plots, *, ...)` (numbered SVG frames and `frames.json`, published as one set)
  and `write_gif(path, plots, *, ...)`. The wheel now builds the native GIF writer (`designopt-plotting/gif-export`).
- The stub `__all__` lists `box_history_svg`, `surrogate_residual_svg`, and `surrogate_calibration_svg`.
- `read_box_batch_cases` and `read_component_batch_cases` accept `delimiter: str | None = None`. None keeps the suffix
  rule (comma for `.csv`, tab for `.tsv`, detection from the header line for `.txt` and `.dat`); one ASCII character
  replaces it for every delimited-text suffix. An invalid character raises `ValueError("delimiter must be one ASCII
  character other than a double quote, a line break, or NUL")`, and a delimiter with a workbook path raises `ValueError`.
  Results do not change without the keyword.
- `Workbook.read`, `read_workbook_model_data`, `read_box_batch_cases`, `read_component_batch_cases`, and
  `read_xray_workbook` read OpenDocument spreadsheets: a path with the suffix `.ods` in any letter case is read as ODS.
  The readers also accept the delimited-text suffixes `.tsv`, `.txt`, and `.dat` for batch tables (see `SSO_INTERFACES.md`).
- `XRaySession.results_workbook()` returns the XLSX bytes of the results workbook of the current projections (sheet
  `Results` and the column description sheet `Columns`), and `export_results_workbook(path)` writes it to a new file.
  Stale projections raise `RuntimeError`; an existing destination raises `OSError`.
- `XRayDomain.trim_stored_box` and `XRaySession.trim_stored_box` accept `measure`, `ordering`, and `trimmer` (default
  None, the built-in strategies) with the call protocols of `optimize_box`. A value that is not callable raises
  `TypeError`; the first exception of a strategy is raised unchanged. Results do not change without them.
- `XRAY_INTERFACES.md` documents the configuration fields `display`, `performance_deficit_options`,
  `physical_deficit_options`, `marker_criterion: null`, and `source_workbook`, which reach Python through
  `configuration_json` and `XRayDomain.from_json`.
- **Breaking.** The X-Ray workbook Other Options name `batch_size` is now `maximum_evaluation_batch_size`, the shared
  option name. `read_xray_workbook` rejects a `batch_size` row as an unknown name. No alias.
- Add `convex_hull_svg(points, facet_indices, *, options=None)` (one or two coordinates) and
  `convex_hull_scene(points, facet_indices)` (three coordinates, one translucent triangle per facet). Both draw supplied
  facets and never compute or repair a hull; `plotted` is the facet count.
- Add `color_palette_ibm(index=None)`, `color_palette_okabe_ito(index=None)`, and `color_palette_tol(index=None,
  palette_type="bright")`. They return float arrays of shape `(n, 3)` in [0, 1] in request order. A Boolean request
  raises `ValueError`. `palette_type` takes exact lowercase names (no case folding, unlike DesignOptPy).
- Add `azimuth_rotation_frame_count(rotation=None)`, `azimuth_rotation_frame(scene, camera, frame, *, rotation=None,
  options=None)` (returns `index`, `camera`, and `plot`; every frame of a turn has one size), and
  `azimuth_rotation_gif(scene, camera, path, *, rotation=None, options=None, gif_options=None)` with the GIF keys `loop`,
  `duration`, `comment`, `scale`, and `quantization_speed`.
- Add `truss_structure_svg(node_positions, connectivity, *, node_forces=None, prescribed_displacements=None,
  cross_section_areas=None, initial_design=None, initial_displacements=None, optimized_design=None,
  optimized_displacements=None, sample_designs=None, sample_displacements=None, style=None, options=None)` with the
  `TrussStructureOptions` and `TrussDeformationOptions` records, and `movable_node_positions(designs, definition)`.
- Add `component_boxes_svg(lower, upper, component_indices, *, variable_names=None, style=None, options=None)` and
  `component_regions_svg(slices, *, variable_names=None, style=None, options=None)` with the style keys `overlay`,
  `columns`, `titles`, and `camera` (`ComponentPlotOptions`).
- Add the SSO run-history views `sso_metric_views(history, *, options=None)` and `sso_comparison_views(box_runs,
  component_runs, *, options=None)`. They return lists of `NamedPlot` records (`name`, `plot`) in the native view order.
  A history is an `SsoRunHistory` mapping with the DesignOptPy run-metric names; `stage_times` maps a stage key to its
  seconds per iteration, and `growth_target` is `"unrecorded"` (default), `"not-adapted"`, or a target purity. The
  options take `column` (`"full"` default, 640 pixels, or `"single"`, 453 pixels) and `max_points`; comparison runs take
  the optional style keys `label`, `color`, `marker` (a `MarkerShapeName`, such as `"triangle-up"`), and `line_dash`.
- Add `component_evolution_svg(panel, *, legend=None, options=None)` (one or two coordinates) and
  `component_evolution_scene(panel, *, legend=None)` (three coordinates, a `Scene3d`). A panel holds the region states
  of one component in one iteration as `candidate_slice` results with optional `RegionStyle` overrides, and the
  classified samples. `legend=None` draws no legend, the native default.
- Add `box_scene(lower, upper, *, dimensions=None, style=None)`: the edges and, with `alpha > 0`, the faces of a
  three-dimensional box (`BoxSceneStyle`: `color`, `alpha`, `line_width`; defaults blue, 0, 2 pixels).
- Add `projection_svg(data, *, style=None, options=None)` with the records `ProjectionData`, `ProjectionStyle`,
  `MarkerOptions` (with `outline`), `LineOptions`, `TextOptions`, and `LegendOptions`. Every style size is in
  typographic points, drawn at 100/72 pixels: `LineOptions.width` 1.8 draws 2.5 pixels. The style text sizes replace the
  axis-label and legend sizes of `options`. Each override accepts None, the layer default.
- Add `XRaySession.projection_style()` (the `ProjectionStyle` of the configuration classes and display options, with
  every field; colors are `[r, g, b]` integer lists, so the record is valid JSON) and `XRaySession.projection_svg_with_style(projection_index, style, *, options=None)`. A set window-only
  display option, such as `patch_alpha`, raises `ValueError`.
- Add the batch figures `batch_comparison_svgs(runs, *, box_run=None, scale=None, options=None)` (records
  `BatchFigureRun` with `id`, `family`, `history`, and `is_reference`) and `batch_sensitivity_svg(view, *, scale=None,
  options=None)` (`SensitivityView` and `SensitivityPoint` records), the scale helper
  `batch_measure_scale_relative(normalization, source)` (`BatchMeasureScale`), `export_component(name)` (one portable
  folder name per case ID), and `identifier(text)` (the figure text of a case ID). These functions draw supplied records
  and run no batch. Results of existing functions do not change.
- Add the population stage views `population_stage_svg(history, *, frame=None, contour=None, style=None, options=None)`
  and `population_stage_data(history, *, frame=None, contour=None, style=None)` for differential evolution, the genetic
  algorithm, and particle swarm. `history` is a `PopulationStageHistory` with one `DifferentialEvolutionStageRecord`,
  `GeneticAlgorithmStageRecord`, or `ParticleSwarmStageRecord` per retained generation; each record names its `stage`
  (`"differential_evolution"`, `"genetic_algorithm"`, or `"particle_swarm"`). `contour` takes an `ObjectiveGrid`,
  `style` the `PopulationStageOptions` keys, and `frame=k` draws animation frame `k`; every frame of one history has
  one size. `population_stage_data` returns the drawn geometry (`PopulationStageData`, `StagePanel`, and its parts).
  New constants: `MAX_STAGE_PAIR_ROWS` (3), `MAX_SWARM_PANELS` (9), `MAX_CONNECTED_GROUPS` (12), `STACK_TOLERANCE`
  (0.005).
- Add `bayesian_frame_svg(frame, *, include_legend=True, options=None)` (a `BayesianFrame`: the prediction with its
  95 % band above and the acquisition of the previous model below) and `bayesian_history_svg(history, *,
  include_legend=True, options=None)` (a `BayesianHistory`; the `history` records of a `bayesian_optimization` result
  pass unchanged), with `bayesian_history_objective_points`, `bayesian_history_acquisition_points`,
  `bayesian_history_segments`, and `bayesian_history_objective_axis_is_logarithmic`, which return what the history
  view draws.
- Add `surrogate_sections_svg(training_designs, training_measures, predict, *, options=None)` (`predict` returns a
  `Prediction` or a `SectionPrediction` mapping and runs once per selected variable; `options` takes the
  `SectionPlotOptions` keys) and `top_down_iteration_progress_svg(history, *, options=None)` (a `ProgressHistory` of
  `ProgressRound` records, each with an optional `ProgressSnapshot` and its mean `predict` callable; returns a list of
  `ProgressFigure`; `options` takes the `ProgressPlotOptions` keys, `plot_domain` `"training"` or `"design_space"`).
  The first exception of a callable is raised unchanged; a reply of another kind raises `TypeError`, and a malformed
  prediction raises `RuntimeError`.
- Add `cross_validation_svg(true_measures, predictions, fold_index, metrics, fold_metrics, *, options=None)`
  (`CrossValidationPlotOptions`, `panels` `"pooled"` or `"per-fold"`; the fields of a `cross_validate` result pass
  unchanged), `classifier_training_svg(samples, labels, *, positive_class=None, support_vectors=None, options=None)`,
  and `classifier_training_scene(samples, labels, *, positive_class=None, support_vectors=None)`. Labels are Boolean,
  numeric, or text; a `positive_class` of another kind raises `TypeError`.

- Result signal: `optimize_constrained` with `method="penalty"` or `"barrier"` keeps the native 100 outer iterations when
  `common.max_iterations` is omitted. Before, both methods stopped after 50 outer iterations, with or without a `common`
  record. A run that reached 50 outer iterations can now run up to 100 and report another point, status, and counts.
- Result signal: a partial `simplex_options` record keeps the simplex default of the record that holds it: the tolerances
  1e-6 of `slp` and `sqp`, and `retain_history=False` of `common.stationarity`. Before, the omitted keys took the
  standalone simplex defaults (tolerances 1e-10, `retain_history=True`), so SLP and SQP subproblems could take other
  pivots and give another status, and the stationarity program kept its pivot records.
- Typed records: `ComponentIterationRecord` declares `number_good` and `number_physically_feasible`, which the runtime
  already returned. `ConstrainedCommonOptions.inner_solver` lists the four accepted inner solvers
  (`differential-evolution`, `quasi-newton`, `limited-memory-bfgs`, `pattern-search`) and None, and `inner_options`
  lists their option records, with the new `InnerDifferentialEvolutionOptions`. Before, the types named only the
  limited-memory BFGS and pattern-search solvers. Runtime behavior does not change.
- **Breaking.** The `convergence` callback of `optimize_gradient` and the `convergence` field of
  `ConstrainedCallbacks` receive one `ConvergenceState` record (`iteration`, `point`, `starting_point`,
  `objective_value`, `starting_objective_value`, `tolerance`, `constraints`) instead of the positional
  arguments `(previous, current, iteration)` and `(previous, current, residuals, iteration, tolerance)`.
  `ConvergenceCallback` is `Callable[[ConvergenceState], bool]`. Results do not change.
- **Breaking.** `objective_base_terms` returns an `ObjectiveBaseTerms` record with `raw`, `nominal`,
  `lower`, `upper`, and the target masks `has_nominal`, `has_lower`, and `has_upper` (before: a tuple of
  the four matrices). The matrices do not change.
- New functions `bfgs_inverse_update_with_record(inverse_hessian, step, gradient_change, *,
  curvature_tolerance=1e-12, include_terms=False)` (the record `BfgsInverseUpdateRecord` with
  `skip_reason` `"no-change"`, `"curvature"`, or `"nonfinite"`, and the optional update terms) and
  `objective_change_within_tolerance(previous_value, current_value, *, absolute_tolerance=1e-06,
  relative_tolerance=0.0)`, the shared objective-change stop rule.
- `optimize_gradient`, `limited_memory_bfgs`, and `trust_region` accept `constraints`, `nonfinite_policy`,
  `inequality_tolerances`, and `equality_tolerances`, and their options accept `evaluation` (an
  `EvaluationOptions` merit record). With constraints they minimize the merit and qualify the returned
  design with the residuals (`feasible`, `success`, `status`, `constraint_violation`); without constraints,
  tolerances or `evaluation` raise `ValueError`. Defaults keep the former behavior.
- Population: `PopulationFeasibilityOptions` accepts `constraint_selection` (`"feasible-first"` default or
  `"scalar-merit"`), `evaluation`, and `retain_evaluations` (default `False`). Domain candidates report
  `merit` and `evaluation`; domain records report `best_merit` and `evaluation`; domain results report
  `best_merit`, `constraint_violation`, `final_evaluation`, and `initial_rng_state`. Plain population and
  Pareto results report `initial_rng_state`, Pareto records report `offspring`, differential-evolution
  details report `base_vectors`, `difference_vectors`, `recombination_factors`, and `trial_evaluations`,
  and genetic details report `crossover_factors` and `mutation_factors`. Constrained pattern search reports
  `constraint_violation`. Defaults keep the former results.
- `optimize_product_family` accepts `metaheuristic` and `metaheuristic_options`, and family options accept
  `assignment_search="custom"`: a caller outer assignment search that yields integer label vectors,
  receives the native cost of each through `send`, and returns `{"assignment_values", "output"}`
  (`FamilyMetaheuristic`, `FamilyMetaheuristicReport`). An unknown `assignment_search` text raises
  `ValueError("assignment_search needs exhaustive, custom, or genetic")`.
- New `nonlinear_constraint_violation(residuals, *, equality_residual_weight=1.0)` and
  `verify_constrained_stationarity(objective, point, bounds, *, constraints=None, ...)` with the keywords
  `options`, `scale`, `objective_value`, `constraint_values`, `inequality_multipliers`, `gradient_step`,
  `jacobian_step`, `use_relative_step_size`, `typical_x`, `evaluation_batch_size`, `gradient`, and
  `jacobian`; it returns a `StationarityEvidence` record.
- `golden_section_search` and `backtracking_search` accept `constraints`, `nonfinite_policy`,
  `inequality_tolerances`, `equality_tolerances`, and `evaluation`; with either `constraints` or
  `evaluation` they search the merit of the native objective evaluator and report
  `accepted_evaluation`. Defaults keep the former behavior.
- New `solve(objective, initial_design, bounds, *, solver="sqp", options=None, ...)`: the native solver-selection
  workflow with every solver name (`sqp`, `slp`, `augmented-lagrangian`, `mma`, `pattern-search`, `nelder-mead`, the
  four population methods, `sampling`, `bayesian`, the four gradient methods, `limited-memory-bfgs`, `trust-region`)
  and the DesignOptPy workflow keywords `log_evaluations`, `log_history_limit`, `return_best_feasible`,
  `reuse_history_residuals`, `refinement`, `refinement_options`, `feasible_start`, `return_constraint_tolerance`,
  `constraint_backoff`, and `backoff_tolerance`. The options record mirrors the native variant (`PopulationSolverOptions`,
  `SamplingSolverOptions`, `BayesianSolverOptions`, `GradientSolverOptions`, or the standalone options). The result is a
  `SolveResult` with `ObjectiveLog` and `ConstraintLog` records, the phase results, `feasibility_result`,
  `constraint_violation`, and `details` (`{kind, result}` with the native record). The default solver is SQP, because
  the DesignOptPy SciPy default has no native analog.
- New mapped workflows `optimize_quantities_of_interest` (with the `combined` mapper and an `evaluation` record whose
  `scalarizer` reduces several objective columns), `optimize_quantities_of_interest_pareto`, and
  `optimize_performance_score`, with Python mappings, evaluators, mappers, and scorers. Results are
  `MappedOptimizationResult` and `MappedParetoResult` records.
- New `bayesian_optimization(objective, bounds, *, ...)` with `sampling_function`, `acquisition_function`,
  `acquisition_optimizer`, `exploration_update`, `model_trainer`, and `stop_callback`, the `BayesianOptions` keys, and the
  `BayesianOptimizationResult` and `BayesianIteration` records. Fitted native models are `BayesianSurrogate` objects with
  `predict(points, *, uncertainty_kind="response")`. A custom acquisition receives the caller's trainer model or a
  `BayesianSurrogate`. A custom `acquisition_optimizer` can be a generator that yields designs (and
  `("constraints", design)` requests) and receives the native values; each direct constraint request counts one row.
- Result signal (native wave 1, reaches Python unchanged): under `"feasible-first"`, a custom population
  convergence callback stops a run only through the feasibility gate of the default tests; with
  `convergence_options`, the spread flags and the qualification of a spread stop read that tolerance.
- **Breaking.** Renamed keys, without aliases: `StencilOptions` and `DifferentiationOptions`
  `relative_step` -> `use_relative_step_size`; `RegionSamplingOptions` `maximum_proposals` ->
  `maximum_evaluations` and `batch_size` -> `maximum_refill_batch_size` (`HitAndRunOptions` keeps
  `maximum_proposals`); `CommonDesignOptions` `physical_linear_rows` -> `physical_linear_inequalities`;
  `PolyhedralEvidence` `number_rows` -> `row_count`, `program_status` -> `solver_status` (typed
  `OptimizationStatus | None`), `certificate_regions` -> `core`; box `IterationTimings`
  `adapt_growth` -> `adapt_growth_rate`. `ComponentIterationTimings` is removed: box and component
  records share `IterationTimings`. The stub order literal of the assignment enumerators is
  `'restricted-growth'` (it named `'rgs'`, which the native code never accepted).
- Result signal: common-design `reason` values are `"disjoint-bounds"`, `"certified-infeasible-subset"`,
  `"linear-program"`, and `"linear-program-certificate"` (before `"empty-bound-intersection"`,
  `"contains-certified-infeasible-subset"`, `"linear-program-witness"`, `"certified-empty-linear-program"`).
  Box iteration `timings` hold fourteen stage names, and a stage that did not run is `None` (before nine
  keys, with zero for a skipped stage). With `adaptive_batch_size=True`, region and component rejection
  samplers size later batches by `ceil(missing * proposals / accepted)` without the former factor 1.25,
  so attempts, batch counts, and later generator draws change; samples and padding do not change.
- Result signal: `SurrogateMapping` raises `ValueError` at construction for a trusted range or a measure
  index without the model of its group (before, the error came at the first response).
- Result signals of the native wave-1 changes that reach Python unchanged: per-removal leanness updates
  by default and the trimmed box in box trimming records; corner-removal proposals in DesignOptPy
  orientation order; `None` stage times and NaN or `None` change ratios in batch metrics; component
  measure seeds; leanness counts after a combined-update fallback; the start replacement rule of
  scheduled learning (`used_start_fallback`); and population spread stops under `convergence_tolerance`
  that report success.
- New options: `variant_score_policy` and `variant_score_weights` (common and family options), the
  keyword callbacks `variant_good` and `variant_bad` of the five family workflows, `minimum_growth_exponent`,
  `save_evaluation_metadata`, and `leanness_order` (box and component options), `defer_leanness_updates`
  and `leanness_order` (component trimming), `sampling_box_slack` (box and hull regions), `witness_source`
  (planar regions), `evaluation_batch_size` (measure options), `linear_program_tolerance` (geometry options),
  stencil `max_evaluations`, `evaluation_batch_size`, and `base_value`, the point-solver derivative controls
  `gradient_relative_points`, `hessian_relative_points`, `jacobian_relative_points`, `use_relative_step_size`,
  `evaluation_batch_size`, and `retain_derivative_records`, `objective_relative_tolerance`,
  `equality_penalty_function`, `retain_derivatives` and `retain_inner_results` (constrained),
  `retain_tableau` and `history_limit` (simplex), `lagrange_tolerance` (active set), `retain_evaluations`
  (Nelder-Mead), probe `max_evaluations`, `objective_threshold` (differential evolution, particle swarm, genetic
  algorithm), brute-force `lazy_sampling`, feasible-start `equality_residual_weight`, truss `nonfinite_material_policy` and `local_buckling`,
  `SurrogateMapping` `performance_measure_index` and `feasibility_measure_index`, and functional-mapping
  `free_interpolation_nodes`. Defaults keep the former behavior.
- New functions: `enumerate_assignment_schemes`, `sample_all_feasible`, `tube_section_properties`,
  `evaluate_truss_bar_properties_movable_nodes`, `truss_topology`, `bar_property_truss_study`,
  `movable_node_truss_study`, and the tuples `TRUSS_TOPOLOGY_NAMES`, `BAR_PROPERTY_TRUSS_STUDY_NAMES`, and
  `MOVABLE_NODE_TRUSS_STUDY_NAMES`. `ComponentLayout` takes `require_complete`, `sample_individual_feasible`
  takes `sample_design_space`, `maximum_evaluations_per_component`, and
  `require_complete_component_partition`, `trim_box` takes `candidate=None`, `DesignEvaluation` takes
  `metadata`, and stencil plans expose `replaces_base_row` and `from_group_values`.
- New result keys: family `final_status`, `selected_assignment`, and `metaheuristic_output`, diagnostics
  `pooled_rows` and `pooled_member_rows`, linear-program evidence `equality_count`, `active_rows`,
  `program_solves`, `core`, and `minimax_point`; box and component `effective_options`, `evaluator_snapshot`,
  `operation_summary`, `finalization_timings`, `initial_rng_state`, and `evaluation_metadata`; trim
  `residual_exclusion_indices`, `all_requested_exclusions_removed`, and `stopped_at_pass_cap`; measure
  `evaluation_batch_size`; stencil `evaluations` and `batch_metadata`; point `constraint_violation`,
  derivative records, `final_damping`, `stationarity_evidence`, `infeasibility_candidates`, line-search
  `accepted_trial`, `last_rejected_trial`, and `accepted_evaluation`, Nelder-Mead initial simplex records,
  constrained `linearization` and `augmented_lagrangian`, SQP `curvature_matrix`, simplex `tableau`, and
  probe `bounds`. `contracts.py` describes every key.

### Regions, samplers, evaluator metadata, and surrogate controls (wave-1 exposure, second part)

- `CoreHitAndRunOptions.thinning_distance_metric` is a `RegionMetricSource` record (before: a flat
  `DistanceOptions` record). `{"source": "pooled", "metric": "seuclidean"}` or `"mahalanobis"` estimates
  the variance or covariance again at each max-distance selection from the chain states; a singular
  estimate raises `ValueError`. A flat supplied record keeps its former meaning, so results do not change.
- Distance functions (custom metrics): `closest_points_with_different_labels(distance={"metric": f})`,
  `select_max_distance` and `sort_min_distance` with `options={"distance": {"metric": f}}`, and callable
  entries of `boundary_samples(options={"metrics": [...]})`. `f(first, second)` returns the
  `(n_first, n_second)` matrix of finite nonnegative distances (`DistanceFunction`). A wrong shape raises
  `ValueError`, a NaN, infinite, or negative entry raises `RuntimeError`, and a function adds no effective
  metric. Named metrics keep their results.
- New `describe_geometry(region, *, geometry=None) -> GeometryDescription` and the planar method
  `CandidateRegion.convex_hull_evidence(tolerance=1e-9, fixed_variables=None, *, maximum_candidates=1000000)
  -> PlanarHullEvidence`. A work cap or unavailable arithmetic gives `complete=False` with a status, not an error.
- New point-hull functions `compute_convex_hull`, `find_facet_reference_point_normal`,
  `find_convex_hull_facet_normal_inside`, `is_in_convex_hull_with_facet_normal` (options `tolerance`,
  `facet_offset`, `coordinate_range`, `scoring`, `membership_batch_size`; scorers `variant_good`,
  `variant_bad`), and `is_in_convex_hull_linear_programming` (options `tolerance`, default `1e-9`, and
  `hull_vertices_only`, default `False`; the faster vertex-only programs can change labels within the
  tolerance of the boundary). New records `ConvexHullFacets`, `FacetReferences`, `InwardHullFacets`,
  `FacetMembershipOptions`, `LinearProgrammingMembershipOptions`, and `LinearProgrammingMembership`.
- Result signal: `DesignEvaluation.metadata` of a multi-fidelity evaluation is the
  `MultiFidelityEvaluationMetadata` record and that of a compensation evaluation its `CompensationDiagnostics`
  record (before: None). Retained `CompensationBaseEvaluationRecord` entries add `evaluation_metadata`.
  Python metadata objects keep their identity.
- `NativeEvaluator.compensation` accepts `start_batch_row_metadata(call_metadata, row)`, which gives each
  start of a batched base call its own metadata (`StartBatchRowMetadata`). Without it a batched start has
  no metadata, as before.
- `sample_individual_feasible` and `sample_all_feasible` accept `sampler(bounds, count, seed)`, a custom
  base sampler of the proposals (default None keeps the uniform proposals). Rows outside the proposal box
  raise `ValueError`.
- `GaussianProcessOptions.kernel_candidates` and `basis_candidates` accept Python callables of the
  `covariance` and `trend` forms beside built-in names; entry `k` is named `python_covariance_<k>` or
  `python_trend_<k>` in scores and provenance. A fixed `covariance` or `trend` with a callable list of its
  axis raises `ValueError`.
- `NonlinearOptions.initial_parameters` accepts a list of start vectors, one per output. A flat list keeps
  one shared start.
- `SvmClassifierOptions.search_validation` selects the hyperparameter-search validation:
  `SvmKFoldValidation` (default 5 folds, dealt once), `SvmHoldoutValidation` (cheaper; fewer rows per
  score), or `SvmPartitionValidation` (caller folds). Keys of another method raise `ValueError`.
- `LearningWorkflowStrategyOptions.model_type` (`"gaussian"` or `"point-prediction"`, scheduled top-down
  only) installs the matching default regional selector on each slot without a supplied selector. Without
  the key the selection does not change.
- `LearningWorkflowCallbacks.training_weight_function(measures, lower_limits, upper_limits)` recomputes the
  observation weights before every fit of `train_learning_workflow` (scheduled top-down, with `limits`).
  A model without weight support raises `ValueError` before any evaluation; a custom `fitter` with it
  raises `ValueError`. Python callback models report weight support.
- `find_uncertainty_score` accepts `bounds=None` (the relaxed box of the training designs labeled good),
  a `LearningEvaluation` reply of `evaluate`, `sampler`, `score_good`, and `score_bad`, and the options
  `measure_choice` (default `"performance"`), `deficit_weight`, and `evaluation_budget=None`. The result adds
  `nearest_error_score`, `checked_indices`, `score_strata`, `scoring_policy`, `deficit_weight`,
  `custom_score_good`, `custom_score_bad`, `candidate_count`, `evaluation_budget`, `evaluation_batch_size`,
  and `initial_rng_state`; batch records add `iteration`, `performance`, `physical_feasibility`, and
  `predicted_deficit`. Defaults keep the former results.

### Wave-1 exposure review fixes

- `optimize_box`, `optimize_components`, and `optimize_components_from_box` accept
  `evaluator_snapshot(evaluator)`. It runs once after the input checks and before the first batch, and the
  result key `evaluator_snapshot` is the returned object itself (before: always None). An exception of the
  callable propagates unchanged; a value that is not callable raises `TypeError`.
- Result signal: component trim results (also inside `ComponentStrategyOutcome`) and component iteration
  records report `all_requested_exclusions_removed` (before: missing). It is True when
  `residual_exclusion_indices` is empty, False when a requested exclusion remains, and None in an iteration
  record without a trim. `ComponentIterationRecord` now declares `evaluation_metadata` and
  `ComponentOptimizationResult` declares `evaluator_snapshot`, the keys that the runtime already returned.
- `train_mapping_workflow` accepts `callbacks["training_weight_function"]` with the rules of
  `train_learning_workflow`: scheduled top-down with `limits`, a model with weight support, and no `fitter`
  (before: `ValueError("unknown lifecycle callback: training_weight_function")`).
- `optimize_product_family(metaheuristic=...)` selects `assignment_search="custom"` when the options omit
  `assignment_search` (before: `ValueError`). A metaheuristic with another explicit search raises
  `ValueError("metaheuristic needs assignment_search custom")`, and the custom search without a metaheuristic
  raises `ValueError("assignment_search custom needs a metaheuristic")`. These are the bridge texts.
- `convert_index_base` keeps the column count of an empty position query: a `(0, p)` query gives `(0, p)`
  positions and a mask with `p` columns, and an empty vector gives empty positions and an all-False mask vector of
  the destination length (before: a `(0, 0)` result or a `PanicException`).
- `penalty_function`, `barrier_function`, and `equality_penalty_function` accept None, which keeps the native
  formula of that term, as an omitted key does (before: `ValueError`).
- A custom `linear_solver` or `quadratic_solver` reply keeps a supplied iteration `tableau` and its
  `infeasibility_candidates` in the retained program results (before: both were dropped). Replies without them
  stay valid.
- Typing only: `ConstrainedCommonOptions` declares `objective_relative_tolerance`, `gradient_relative_points`,
  `jacobian_relative_points`, `typical_x`, `use_relative_step_size`, `evaluation_batch_size`,
  `retain_derivative_records`, `retain_derivatives`, and `retain_inner_results`, which `ConstrainedOptions`
  declared at its top level, where the runtime rejects them. The Gaussian provenance records
  `GaussianBuiltinCovarianceProvenance`, `GaussianBuiltinTrendProvenance`, `GaussianCallbackComponentProvenance`,
  and `GaussianCallbackOptimizerProvenance` declare the runtime keys `builtin-covariance`, `builtin-trend`, and
  `native-callback` (before: `BuiltinCovariance`, `BuiltinTrend`, and `NativeCallback`), and the covariance
  value is a `GaussianKernel` name such as `squared_exponential` (before: `squared-exponential`). Runtime values
  do not change.

### Constrained solver evidence and retention

- `contracts.py` types `MovingAsymptotesDiagnostics` `positive_coefficients` and `negative_coefficients` as
  `FloatArray | None`. A method-of-moving-asymptotes record with every coordinate fixed now holds None there, as the
  native record does, instead of empty arrays with zero rows. `constant` stays an array, empty in that record.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- python/CHANGELOG.md: - `pyproject.toml` sets `profile = "release"`, so `maturin develop` and `maturin build` build the optimized extension by default. Pass `--profile dev` for a faster, unoptimized build while you change the bindings.
- python/CHANGELOG.md: - The build guide documents an optional local build with `RUSTFLAGS="-C target-cpu=native"`. That wheel runs only on the building processor, and its rounding can differ from the portable build.

- Common-design options accept `check_with_linear_program` (default true) and `physical_linear_rows`
  (`{"matrix": ..., "rhs": ...}`). Results report `linear_program`, and family diagnostics report `linear_program_tests`.
  Result signal: a common-design search miss over planar and box regions can now be feasible or certified infeasible.
- Leanness results report `combined_updates`, `per_removal_updates`, and `combined_update_fallbacks`; iteration records
  and component results report the matching `leanness_*` counts.
- Planar region options accept `redundancy_rule`: `"exact"` (default, no change) or `"witness"`, an opt-in rule that
  removes older cuts without a witness with no proof. It can remove a cut that still bounds the region.
- Result signal, superseding the earlier `stalled` entry of this release: `pareto_search` and `pareto_search_domain` report an
  archive stall, the convergence test of the search, as `status` `converged` with success for a nonempty feasible archive, as before.
  `solver_status` stays `archive_stall`. The stall proves neither a complete front nor Pareto stationarity.
- `pareto_search` and `pareto_search_domain` accept `options["hypervolume_target"] = {"reference_point": ..., "target": ...}`.
  A reached target reports `objective_threshold` and success. Records hold `hypervolume`; results hold `final_hypervolume` and `hypervolume_target`.
  `pareto_search` now reports `status` from the same public status rule as `pareto_search_domain`.
- **Breaking.** The distribution and the import package are `designoptrs`, and the native module is `designoptrs._native`.
  No alias keeps the earlier names. Install the `designoptrs` wheel and write `import designoptrs`.
- **Breaking.** `read_box_batch_cases`, `read_component_batch_cases`, and `write_batch_cases` use the batch-table schema of
  `designopt-sso`: the headers `id` and `reference_id` and the option names of DesignOptPy as columns, with one Boolean column per
  `save_*` array. The earlier column names fail as unknown columns. See `crates/designopt-sso/batch.md`.
- **Breaking.** `read_box_batch_cases`, `read_component_batch_cases`, `read_xray_workbook`, and `XRaySession.write_workbook`
  follow the native cell rules that DesignOptPy shares: a `number_samples` schedule vector, finite `maximum_batches`,
  `physical_feasibility_columns` and `optimization_options` as spreadsheet literals instead of JSON, and the shared number,
  Boolean, and color rules of the X-Ray sheets. Invalid cells raise `ValueError`. See the `designopt-sso` and
  `designopt-xray` changelogs.
- `ComponentTrimResult` and `ComponentLeannessResult` add `rank_deficient_trials`. `ComponentIterationRecord` adds
  `trimming_rank_deficient_trials` and `leanness_rank_deficient_trials`. They count hull trials rejected because their
  inside rows cannot span a full-dimensional hull (a point or a segment in 2D). Before, those trials were unavailable
  trials, so `search_complete` was False and a seeded run could end with `geometry-unavailable`. Now the search stays complete.
- `HullRegionOptions` accepts `fast_trial_membership` (default false). With it, component trimming takes hull trial
  memberships from a guarded or a single-fit shortcut. Without it, every hull trial runs the exact full update.
  Before, the single-fit shortcut was always on, and an unavailable preliminary fit could leave the search reported complete.
- `ComponentTrimResult` and `ComponentLeannessResult` add `shortcut_trials`. `ComponentIterationRecord` adds
  `trimming_shortcut_trials` and `leanness_shortcut_trials`.
- `train_active` defaults `exploration_factor` to 0, as Python `train_active` and `gaussian_straddle_acquisition` do. It was 1.
  Limit and top-down runs without this option now rank boundary proximity alone.
- `train_active(strategy="bayesian-uncertainty")` evaluates the novel maximum of each output in each round, and rejects `batch_size`.
  Before, it ranked the per-output maxima across outputs and evaluated only `batch_size` of them (default 1).
- Add `common_bounds(regions)`: the box that contains every admissible shared design of native regions, or None when no shared design exists.
  A nonempty box is an outer envelope for nonconvex regions, not a witness of a shared design.
- `Surrogate("support-vector-regression")` takes `tolerance` (the maximal violating pair gap, default 1e-6) instead of `objective_tolerance`.
  Its diagnostics report `maximum_violation` and `violation_history` instead of `maximum_pair_improvement` and `improvement_history`.
  The native solver is now LIBSVM's second-order SMO. `initial_weight_scale` of the neural network now multiplies the Glorot uniform bound (default 1).
- Follow the agreement with DesignOptPy: `barrier` with `barrier_function`, `nonfinite_policy`, `jacobian_step`, `hessian_step`, `options.initial_designs`, `generations`, `crossover_fraction`, `Omega0` to `Omega3`, one batch-table schema, the metric fields, and the names of `designoptrs/CHANGELOG.md`. Population `status` has the Python names, and `solver_status` keeps the detail. `violation_measure`, `violation_scale`, and `scaled_violation` are removed.
- `optimize_constrained` applies the documented `1e-6` to every residual row when both tolerance families are omitted. Before, this call failed.
- Follow the native audit remediation. Option values and native result names are hyphenated. `model_work`, the strategy limits, and `cross_validate_with_weights`, `select_model_with_weights`, and `select_model_with_policy` are gone. See the workspace changelog.
- Expose row-wise `box_volumes` with checked real arrays and native scalar-kernel rounding.
  Validate factors before empty-batch broadcasting. Keep the native positive-dimension requirement.
- Expose box order/leanness/measure clocks, optional component trimming times, and applied box-component metadata.
  Preserve missing timing as `None` instead of fabricating zero work.

- Keep X-Ray evaluator and factory metadata parameters usable in evaluated runtime annotations.
  Expose concrete numerical defaults through native Ackley, Branin, and candidate-slice signatures.
- Added `vectorized=False` to `optimize_population`, `covariance_matrix_adaptation`, `brute_force_sampling`, `pareto_search`, `optimize_population_domain`, and `pareto_search_domain`; with True the callable receives one 2-D array per batch. Added the contracts alias `VectorizedObjective`.
- Added `vectorized=False` to `optimize_gradient` and `limited_memory_bfgs`.
- Added `vectorized=False` to `optimize_constrained`; a vectorized constraints callable returns a sequence with one `ConstraintResiduals` per row.
- Added `vectorized=False` to `pattern_search` and `pattern_search_with_constraints`.
- `ConstrainedPatternSearchOptions.skip_ruled_out_constraints` (default False); `ConstrainedPollEvaluation` fields `constraints`, `violation`, and `feasible` can be None.
- `sample_box_region` accepts the option `adaptive_batch_size` (default false) in its `options` record. The Python `BoxRegionSamplingOptions` and `RegionSamplingOptions` typed dictionaries list `adaptive_batch_size`.
- The `RegionSamplingOptions` typed dictionary lists `adaptive_batch_size`, which the binding already accepted.
- `NativeEvaluator.compensation` options accept `batch_start_evaluation` (default false).
- `NativeEvaluator.compensation` accepts `distance_batch(query, candidates)` (default None), a one-to-many custom distance called once per native distance request. It returns one real per candidate row and gives the same results as `distance` with far fewer Python calls. Supplying both raises ValueError.
- result signal: `integrate_ode_runge_kutta_with_outputs` reports `output_evaluations` 1 instead of n for the built-in methods, for the same reason.
- the same `material_feasibility_estimator_batch` keyword on both tube evaluators. Supplying both forms raises ValueError.
- Add `workers=1` to `pairwise_distances` and `PreparedDistanceMetric.pairwise`. Zero raises ValueError.
- Add `workers=1` to the same three truss batch functions. Zero raises ValueError; material callbacks stay on the calling thread.
- Python package (python/CHANGELOG.md): Add stack_population_candidates(candidates), a pure-Python helper. It copies a list of population candidate dictionaries (FeasiblePopulationCandidate or FeasibleParetoCandidate) into stacked arrays, typed by StackedCandidateEvidence, StackedPopulationCandidates and StackedParetoCandidates. An unavailable objective becomes NaN, and objective_available is the reliable flag. Records and callbacks keep the dictionary form.
- `stack_population_candidates` also stacks `objective_skipped`. `BoxSsoOptions` and `ComponentSsoOptions` no longer have `physical_scoring` or `physical_weights`; `box_sso_defaults()`, `component_sso_defaults()` and result `options` no longer list them, and `optimize_box(scorers=...)` takes the new `PerformanceScorerCallbacks`. A removed key raises `ValueError`. `ScorerCallbacks` keeps the physical keys for `NativeEvaluator.compensation`.
- Projection evidence dictionaries gain the key `reused` (None unless the result copies pairs). Add the TypedDicts `XRayReuseRecord` and `XRayReuseSource`.
- Portable session JSON uses schema 5. `XRayProjection` dictionaries keep their keys and arrays; the binding copies the rows of a stored panel.
- `run_box_batch` and `run_component_batch` prepare the case limits once and warn from the native stream's limit diagnostics. Result signal: the `CaseLimitsWarning` now comes after the initial-box check (box batch) and after the region conversion (component batch). An invalid initial box or region list raises its error without the warning. With both an invalid box and invalid limits, the box error wins.
- `Surrogate("stepwise-linear", options={"screening": "projection"})` selects projection screening (default `"refit"`). `StepwiseOutputDiagnostics` and `StepwiseFitDiagnostics` have the new key `screening_projections`. An unknown screening name raises ValueError.

### Shared guide migration

- Refresh bounds, fitted stencils, callback counts, optional result evidence, current model/learning defaults,
  typed family option payloads, candidate slices, and schema-3 X-Ray input/metadata contracts.
- Separate raw geometry measures from finite DesignBox.measure results and document final geometry/family decisions.

### Numerical interfaces and evidence

- Expose fitted per-sample stencil layouts, independent surrogate trusted ranges, and complete membership metrics.
  Remove scalar-only layout getters and retired distance-policy fields without aliases.
- Add PointBounds, coordinate derivative controls, damped BFGS records, per-channel stencil admission and total-row counts,
  solver_status, and optional final feasibility through applicable native adapters.
- Document objective-then-constraint endpoint admission, late residual denial, corrected infeasible convergence statuses,
  MMA probe/selection domains, recovery restarts, and accepted final residual witnesses.
  Require accepted-witness and fresh feasibility together as an explicit conservative stateful-callback extension from the target.
- Replace GP variance/bound controls with per-output standard-deviation, family-selection, and optimizer records.
  Bind hierarchical stepwise terms, random-feature regression, explicit regression factories, and predicate-aware classifier resume.
- Document strict GP likelihood decrease, full-step/last-gradient decisions, response-unit variance checks, mean-only family scoring,
  observed-start reuse, truthful zero likelihood counts, and the disabled amplitude-aware extension.
  Retain optional compensation feasibility, solver stop/time evidence, and membership_tolerance geometry status in shared schemas.
- Remove obsolete learning caps/state updaters and expose productive updates, independent snapshots,
  dimension-derived regional counts, explicit classifier counts, and actual internal-fit diagnostics.
- Expose SSO stop facts, optional geometry/measure evidence, family verification, and resolved batch limits.
- Use schema-3 X-Ray sessions, dtype-preserving numeric channels, independent input limits, and candidate-region slices.

Shared exports, schemas, and native execution require coordinated qualification. These notes describe source changes.

- Keep native wrapper storage compact and simplify internal conversions while preserving public callbacks and diagnostics.
- Declare existing generic class-subscription methods and expose actual defaults in public native function signatures.
- Include all maintained Markdown guides in source distributions and exclude generated Python-package build and debug files.
- Reject accepted or in-flight callback models and estimators reused through clones of one template.
  Keep failed and released identities reusable without retaining discarded models or changing callback APIs.
- Add native component cut, component, and pass ranking hooks plus whole-trimmer delegation with lazy controlled queries and immutable caps.
- Distinguish checked effective distance records from input options and include accepted NumPy ellipsoid geometry in type contracts.
- Add independent validation fitting and diagnostic weights, intact quadratic matrices, and explicit transactional generalized-fit providers.
- Bind component regions, optional certified bounds, component SSO, composite model work, and product-family workflows.
- Add native callback coefficient recovery, scalarization, custom counted line searches, and constrained policy hooks.
- Add covariance adaptation, brute-force and Pareto methods, integer physical domains, and standalone genetic operators.
- Add native residual, trust-region, simplex, and constrained pattern workflows with method-specific result evidence.
- Extend native surrogate families, custom Gaussian/nonlinear callbacks, explicit estimator factories, selection, acquisition, and learning.
- Add grouped stencil plans, stored-response reuse, conditioning evidence, filter continuation, and auxiliary integration outputs.
- Bind sample evaluation, structured grids, mapping setup, full sampling controls, and supplied or pooled distances.
- Add parametric truss batches with copied material callbacks and row-specific rejection evidence.
- Add bounded archives, workbook tables, numeric CSV input, literals, and transactional staged output.
- Add native scientific SVG plots, sampled contours and isosurfaces, spatial scenes, and structural overlays.
- Preserve opaque typed metadata identity while copying numerical inputs and outputs.
- Keep dynamic native region holders thread-affine and preserve unavailable bounds as None.
- Add native weighted box-measure policies and explicit finite solver residual conversion without changing raw rejection evidence.
- Bind fixed-metric boundary selection, point ordering, bounded region rays, and radial growth with actual work evidence.
- Add native Gaussian optimizer, Bayesian, physical mapping, and classifier lifecycle adapters with explicit collaborator protocols.
- Add headless XRay sessions, captured-input factories, checked commits, persistence, diagnostics, and cooperative background jobs.
- Preserve generic staged-output callback results by identity in the public type contract.

## 0.1.0 — 2026-10-22

- Add an optional PyO3 0.30 and NumPy 0.30 native extension.
- Add checked box and evaluation records with copied array properties.
- Expose native uniform box sampling and signed deficit scoring.
- Add maturin wheel packaging and an independent `designoptrs` package.
- Add native requirement conversion with scalar or vector controls and returned normalization factors.
- Add box optimization and trimming with explicit termination and optional sampled diagnostics.
- Add projected limited-memory BFGS with analytic or numerical gradients and bounded objective budgets.
- Preserve original Python exceptions across model, derivative, measure, and progress callbacks.
- Add structured typed result dictionaries, default-control queries, and owned callback arrays.
- Reject complex, string, and object arrays before float64 conversion.
- Expose native fixed-coordinate mappings and callable response-to-deficit evaluators with optional diagnostics.
- Add native score-policy selection, Latin hypercube, factorial, and budgeted rejection sampling.
- Add derivative-free pattern search with geometric convergence and optional poll history.
- Add native finite-difference coefficients, signal derivatives, Jacobians, and Hessians.
- Add fixed-grid coupled-state integration with optional custom explicit tableaux and stage history.
- Add four native local gradient directions with explicit line policies, callbacks, and stationarity evidence.
- Add native linear/simplex and convex quadratic/active-set interfaces with optional numerical certificates.
- Add native penalty, log-barrier, and augmented-Lagrangian interfaces with independent physical endpoint evidence and exact callback counts.
- Add seeded native differential evolution, particle swarm, and genetic search with optional variation histories and explicit invalid observations.
- Add four native surrogate families with transactional fitting, updates, and explicit uncertainty conventions.
- Add sparse truss analysis with reusable geometry, conditioning diagnostics, and distinct physical rejection errors.
- Add checked headless X-Ray domains and synchronous native projections with full numerical channels, producing inputs, and cooperative limits.
- Expose native box coordinates, ellipsoid geometry, fixed-parameter distances, interpolation curves, and functional-node reconstruction.
- Reject numeric and NaN trimming labels instead of silently converting them into Boolean feasibility evidence.
- Check scalar kind and dimensions before numeric protocols; reject complex/Boolean scalar observations and Boolean integer controls.
- Validate nested scalar options and fixed coordinates through the same checked conversion boundary.
- Classify malformed user prediction records as ValueError while retaining RuntimeError for generated numerical failures.
- Keep surrogate instances thread-affine after native Gaussian models added mutable callback ownership.
- Add native SVM and logistic classifiers with strict Boolean labels, optional weights, one-class evidence, copied predictions, and transactional fitting.

- Accelerate guarded native pairwise norms, radial kernel ridge, and larger squared-exponential Gaussian prediction batches.
  Permit validated numerical rounding differences while retaining stable selection/scalar paths and explicit numerical fallbacks.
