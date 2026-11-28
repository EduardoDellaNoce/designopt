# Change log

## Unreleased

### Shared model handle of a custom acquisition

- point: the custom acquisition of `bayesian_optimization` follows the new native callback signature, a shared model
  handle (`&Rc<dyn SurrogateModel>`), and borrows the model to answer `point.surrogate_prediction` during the call.
  Results do not change.

### One matching rule for choice names

- Every argument and option value that names a choice matches under the choice-name rule of
  `designopt_core::choice_names`: a user-supplied name matches a valid name when both are equal after the ASCII
  letters `A` to `Z` are lowered and `_` is read as `-`; nothing else changes and reaches the native code as its
  canonical name. Before, the bridge compared these names exactly. The errors for an unknown trimming `passes`,
  `order`, and score policy list the canonical names. Error texts that named an underscore form of a hyphenated value, such as `latin_hypercube` or `corner_removal`, now
  name the canonical value. Option keys and record keys keep their exact names. Result
  signal: none. Every name that was accepted before selects the same choice and gives the same result; the rule only
  accepts more spellings.
- The Gaussian-process `optimize_hyperparameters` selectors (`all`, `auto`, `none`, `off`, `length_scale`, `signal`,
  `noise`, `shape`) and the population enumerations (`invalid_objective_policy`, crossover, sampling, coefficient,
  projection, and repair names) also match under the rule; before, they were compared exactly, so `LENGTH-SCALE` failed.
  Every error for an unknown choice name now lists the canonical names, in the form `<option> must be one of '<a>',
  '<b>'; got '<given>'`; for example the solver, kernel, basis, metric, method, status, and region option errors. The
  former texts such as `unknown solver: <name>` and `unknown native optimization status` change. Result signal: none.

### Exposure of the third and fourth parity waves

These entries expose native additions of the third and fourth parity waves. Results of existing calls do not
change; the result records gain the named keys.

- sso_regions: `find_convex_hull_facet_normal_inside` takes `face_point_preference` (text, default `center`):
  `center` keeps the facet centers, `vertex` takes the first indexed vertex of each facet, the row
  `points[facet_indices[f, 0]]`, as `facet_points`. The normals, facets, and measure do not change; the offsets and the
  automatic membership tolerance use the reference points, so labels can differ only within the rounding allowance of
  a facet plane. Another name fails with `face_point_preference must be center or vertex`.
- sso_regions family: the common-design options of `find_common_design`, `group_regions`, and
  `validate_component_commonality` take `linear_inequalities` and `linear_equalities` (records `{matrix, rhs}`,
  default None): hard rows `A x <= b` and `E x = e` of every witness within `feasibility_tolerance`. They qualify the
  known designs and retained rows, reach the score solver, decide each check after the bounds (the rejection reasons
  `nonfinite-linear-residual`, `linear-inequality`, and `linear-equality`, with the residuals in `linear_inequality`
  and `linear_equality` of each check record), and enter the linear program before `physical_linear_inequalities`. A
  record without a field fails with `linear_inequalities needs matrix` (or `rhs`); the native checks reject other
  widths and nonfinite rows. Through the serde route, the family diagnostics also report the native `search_misses`
  of the third wave.
- sso_regions family: each `prepared_assignments` entry of `optimize_product_family` and
  `optimize_product_family_runs` takes `linear_inequalities` and `linear_equalities` (records `{matrix, rhs}`, default
  None) on the packed design of its assignment. The assignment solver receives them, and the start and proposal checks
  apply them with the family `feasibility_tolerance`; rows that exclude every checked point give a search miss with
  cost `+inf`. Linear rows in `options.common_design` of a family search are an input error.
- surrogate: the result of `train_classifier_active` reports `proposal_rounds`: the rounds that passed the budget check
  and drew a candidate pool, 0 or 1 more than `completed_rounds`.
- surrogate: the result of `optimize_acquisition`, and every `optimizer_result` of a candidate selection, reports
  `trials`: one record per start in start order (`design`, `objective`, `converged`, `termination`,
  `reported_query_rows`, `iterations`, `status_codes`, `history`), the record form of the Bayesian workflow route.
  The record rows sum to `predictor_rows`, and the record iterations sum to `optimizer_iterations`.
- surrogate: new operation `select_boundary_band(deficits, *, band=0.1, minimum_count=20)`. It selects the designs
  whose absolute deficit is at most `band` and widens the selection to the `minimum_count` designs nearest to a limit,
  and returns `{band, minimum_count, absolute_deficit, is_selected, design_count, largest_deficit, is_widened}`
  (`largest_deficit` None without a selected design). `deficits` is a matrix with one row per design, or a vector as
  one requirement column, as in DesignOptPy; another rank fails with `deficits must be a real array of shape
  (n_samples,) or (n_samples, n_requirements)`. Invalid inputs fail with the native texts: a kind error of any argument first,
  then the values of the controls before the deficits.
- point: `bayesian_optimization` options take `modeled_feasibility` (Boolean, default false), `max_model_fits` and
  `max_acquisition_rows` (positive integer or None, default None), and `warm_start_hyperparameters` (Boolean, default
  false). The two budgets stop a run with the new statuses `max_model_fits` and `max_acquisition_rows`, which are
  neither successes nor useful completions. Iteration records report `acquisition_kind` (`acquisition`,
  `feasibility_weighted`, or `feasibility`), `predicted_feasibility`, and `previous_feasibility_model`, a factory-only
  `FeasibilityModel` object with the method `probability(points)` and the getters `inequality_models` and
  `tolerances`; results report `model_fits` and `acquisition_rows`. The `solve` workflow passes the same options.
- point: host solver records (the `inner_optimizer` result of the penalty, barrier, augmented-Lagrangian, and
  feasible-start methods) accept the statuses `max_model_fits` and `max_acquisition_rows`.

### Follow-up fixes of the parity waves (result signal)

- Result signal: `optimize_constrained` with `method="penalty"` or `"barrier"` starts the `common` record from the native
  `PenaltyOptions::default().common`, so an omitted `max_iterations` keeps 100 outer iterations. Before, both methods started
  from the generic `ConstrainedOptions::default()` and stopped after 50 outer iterations, with or without a `common` record.
  A run that reached 50 outer iterations can now run up to 100 and report another point, status, and counts. C, C++, and
  Julia callers see the same change. The other methods keep their native common defaults.
- Result signal: a supplied `simplex_options` record of `slp` and `sqp` (in `optimize_constrained` and `solve`) starts from
  `SequentialOptions::default().simplex_options`, so an omitted key keeps the sequential tolerances 1e-6. Before, it started
  from `SimplexOptions::default()`, so a record that set only `retain_history` also tightened both tolerances to 1e-10, and
  the subproblem programs could take other pivots and give another status. A supplied `stationarity.simplex_options`
  record starts from the stationarity default record, as before (no pivot records unless it sets `retain_history`).

### Host protocols of the first parity wave

These entries complete the exposure of the first parity wave. Results of existing calls do not change.

- sso_regions family: `optimize_product_family` takes `metaheuristic` (host callback, default None) and
  `metaheuristic_options` (record, default None), and `options.assignment_search` accepts `custom`. The callback
  replaces the outer assignment search: it is called once as `metaheuristic(lower_bounds, upper_bounds[, options])`
  (index arrays of `n - 1` zeros and `[1, ..., n - 1]`), asks the cost of one label vector with the new scope service
  `sso_regions.assignment_cost(labels) -> real`, and returns `{assignment_values, output}`. A metaheuristic selects
  `custom`; with another explicit search the call fails with `metaheuristic needs assignment_search custom`, and
  `custom` without one fails with `assignment_search custom needs a metaheuristic`. The result reports
  `selected_assignment` as an `AssignmentScheme` object.
- sso_regions family: `sample_individual_feasible` and `sample_all_feasible` take `sampler` (host callback, default
  None: uniform proposals). It uses the base-sampler protocol of `optimize_box`: `[box, count, seed] -> (count, box
  width)` real matrix. It draws every proposal (and every padding filler of the individual sampler) in the proposal
  box. Native code rejects another shape or nonfinite rows (`sampler must return finite samples with the requested
  shape`) and rows outside the box (`sampler samples must lie within the proposal box`). Rejection keeps the sampler
  distribution restricted to the regions, so only a uniform sampler gives uniform samples.
- Evaluator metadata: the `DesignEvaluation` constructor takes `metadata` (default None), a plain value tree without
  objects or callbacks, and the class has the getter `metadata`. The bridge stores the tree as plain data and returns
  it unchanged: in `evaluation_metadata` of the box and component iteration records (with
  `save_evaluation_metadata` or evaluation retention), and of the compensation base records, and in the `metadata`
  getter of retained evaluations. Multi-fidelity evaluations report `{is_uncertain,
  low_fidelity_evaluation_metadata, high_fidelity_evaluation_metadata}`; compensation evaluations report their
  diagnostics record. `optimize_box`, `optimize_components`, and `optimize_components_from_box` take
  `evaluator_snapshot` (host callback, default None), called once as `evaluator_snapshot(evaluator)` before the first
  batch; the result key `evaluator_snapshot` holds its plain value, or None. `NativeEvaluator.compensation` takes
  `start_batch_row_metadata` (host callback, default None): with `batch_start_evaluation`, it maps `[call metadata,
  row]` to the metadata of one start. Without metadata nothing changes.
- Point family: new operation `bayesian_optimization(objective, bounds, *, initial_design=None, options=None,
  seed=0, vectorized=False, constraints=None, inequality_tolerances=None, equality_tolerances=None,
  nonfinite_policy="error", sampling_function=None, acquisition_function="expected_improvement",
  exploration_update=None, stop_callback=None)` on a finite `DesignBox`. `options` holds the `BayesianOptions`
  fields without `evaluation_ledger` (unknown keys fail as `unknown bayesian option: <name>`). The native
  Gaussian-process trainer and the native SQP acquisition search always run; host model trainers and acquisition
  optimizers are not exposed. `acquisition_function` is `expected_improvement`, `probability_of_improvement`, or a
  host callback `(designs, current_best, exploration) -> scores` that queries the current model through the new scope
  service `point.surrogate_prediction`. The result and the iteration records keep the native fields; fitted models
  are objects of the new factory-only class `BayesianSurrogate` with `predict(points, *,
  uncertainty_kind="response")`.
- Point family: new operation `solve(objective, initial_design, bounds, *, solver="sqp", options=None, ...)` with every
  native solver name (`sqp`, `slp`, `augmented-lagrangian`, `mma`, `pattern-search`, `nelder-mead`,
  `differential-evolution`, `particle-swarm`, `genetic-algorithm`, `covariance-matrix-adaptation`, `sampling`,
  `bayesian`, `steepest-descent`, `conjugate-gradient`, `quasi-newton`, `modified-newton`, `limited-memory-bfgs`,
  `trust-region`) and the workflow keywords `log_evaluations`, `log_history_limit`, `return_best_feasible`,
  `reuse_history_residuals`, `refinement`, `refinement_options`, `feasible_start`, `return_constraint_tolerance`,
  `constraint_backoff`, and `backoff_tolerance` with the DesignOptPy defaults, plus `constraints`, the tolerances,
  `integer_variables`, `evaluation_budget`, and `vectorized`. `options` mirrors the native solver variant: the
  options record itself for the first six names, `{options, feasibility, seed}` for the population methods,
  `{options, direct, feasibility, points, seed}` for `sampling`, `{options, seed}` for `bayesian`, and `{options,
  evaluation}` for the gradient methods. A `common` record of `sqp`, `slp`, `augmented-lagrangian`, and `mma` starts
  from the common defaults of that method, as in `optimize_constrained`: an omitted key keeps 100 outer iterations
  for SQP and SLP, 1000 for MMA, and the 1e-6 derivative steps of the augmented Lagrangian method.
  The default `sqp` is the native analog of the DesignOptPy SciPy default.
  The result is the native `SolveResult` record (`constraint_violation`, `feasibility_result`, the phase results, the
  logs) with `details: {kind, result}`. Unknown names fail as `unknown solver: <name>`.
- Point family: new operations `optimize_quantities_of_interest`, `optimize_performance_score`, and
  `optimize_quantities_of_interest_pareto` with host mappings (`MappingResponse` replies), host evaluators
  (`DesignEvaluation` replies), and host mappers, including `combined` (one call for `[inequality, equality]`;
  together with a separate constraint mapper it is an input error). Keywords and results have the native names.
- Point family: `golden_section_search` and `backtracking_search` take `constraints`, `inequality_tolerances`,
  `equality_tolerances`, `nonfinite_policy`, and `evaluation`. With constraints or a merit record they run the
  evaluator form of the native searches and report `accepted_evaluation`; the plain form does not change.

### Native options, records, and operations of the first parity wave

The operation `doc` strings of `Registry::describe()` give the domain and the default of each new keyword.

- **Breaking.** Renamed keys, without aliases: the stencil and `differentiate` options take `use_relative_step_size`
  instead of `relative_step`; the region sampling options take `maximum_evaluations` and `maximum_refill_batch_size`
  instead of `maximum_proposals` and `batch_size`; the common-design options take `physical_linear_inequalities`
  instead of `physical_linear_rows` (its errors name the new key). An old key fails as an unknown option.
- **Breaking.** Common-design results serialize the native records, so the DesignOptPy spellings of the native
  renames reach hosts without bridge code: the reasons `disjoint-bounds`, `certified-infeasible-subset`,
  `linear-program`, and `linear-program-certificate` (before `empty-bound-intersection`,
  `contains-certified-infeasible-subset`, `linear-program-witness`, and `certified-empty-linear-program`), and the
  linear-program evidence keys `row_count`, `solver_status` (the status name of the last program, or None), and `core`
  (before `number_rows`, `program_status`, and `certificate_regions`).
- **Breaking.** `objective_base_terms` returns the record `{raw, nominal, lower, upper, has_nominal, has_lower,
  has_upper}` instead of the list of four matrices. The masks are true where a target is defined.
- **Breaking.** A `convergence` callback of `optimize_gradient` and of the constrained methods (`callbacks.convergence`)
  receives one state record `{iteration, point, starting_point, objective_value, starting_objective_value, tolerance,
  constraints}` instead of separate scalars. `constraints` is None for the gradient methods.
- Core family: stencil options `max_evaluations` (None or a row cap), `evaluation_batch_size` (None or a positive row
  count per call), and `base_value` (known rows, one per output group); the plan getter `replaces_base_row` and the
  method `from_group_values(group, values)`. A stencil model or adapter may return a `FunctionEvaluation`, whose
  `metadata` reaches `batch_metadata`. New operations `compute_affine_rank` (None when unavailable),
  `convert_index_base` (None for an unavailable position), `bfgs_inverse_update_with_record`, and
  `objective_change_within_tolerance` (keyword defaults `absolute_tolerance=1e-6`, `relative_tolerance=0.0`, as
  DesignOptPy). `distance.metric` of `closest_points_with_different_labels`, `options.distance.metric` of
  `select_max_distance` and `sort_min_distance`, and an entry of `boundary_samples` `metrics` may be a host callback
  `[first, second] -> distance matrix`. `thinning_distance_metric` of hit-and-run accepts `source: pooled`.
  `SurrogateMapping` takes `performance_measure_index` and `feasibility_measure_index` and checks the group
  requirements after its models attach; a range or an index without its model fails at construction. The functional
  setup takes `free_interpolation_nodes`.
- Point family: the derivative controls `gradient_relative_points`, `hessian_relative_points`,
  `jacobian_relative_points`, `use_relative_step_size`, `typical_x`, `evaluation_batch_size`, and
  `retain_derivative_records` of the local, L-BFGS, trust-region, least-squares, SQP, and constrained options, with the
  records `gradient_record`, `hessian_record`, `jacobian_record`, and `constraint_jacobian_record`;
  `objective_relative_tolerance`; `retain_derivatives` and `retain_inner_results`; `lagrange_tolerance`;
  `retain_tableau`, `history_limit`, and the iteration `tableau` of the simplex method; `infeasibility_candidates` of
  program results; the coefficient probe cap `max_evaluations` and the evidence `bounds`; `equality_penalty_function`
  of penalty and barrier; `equality_residual_weight` of `find_feasible_start`; `final_damping`; the line-search fields
  `accepted_trial`, `last_rejected_trial`, and `accepted_evaluation`; and `constraint_violation` of every
  constrained and gradient-family result. New operations `verify_constrained_stationarity`,
  `nonlinear_constraint_violation`, and `backed_off_bounds`. `optimize_gradient`, `limited_memory_bfgs`, and
  `trust_region` take `constraints`, `inequality_tolerances`, `equality_tolerances`, `nonfinite_policy`, and the
  options key `evaluation` (an `EvaluationOptions` record whose scalarizer, penalties, and barrier are host
  callbacks); a policy or tolerances without `constraints` fail. Population options take `objective_threshold`;
  domain feasibility options take `constraint_selection` (`feasible-first` or `scalar-merit`), `evaluation`, and
  `retain_evaluations`; direct sampling takes `lazy_sampling`; Nelder-Mead takes `retain_evaluations`. Records add
  `merit`, `best_merit`, `evaluation`, `final_evaluation`, `offspring`, the DE vectors and factors, the GA factors, the
  initial simplex, and `initial_rng_state` (`{seed, stream, word_pos}`) of the population and Pareto results.
- Point family: the quasi-Newton `inner_options` of the constrained methods, `find_feasible_start`, and the `solve`
  workflow take the derivative controls of the `optimize_gradient` options (`objective_relative_tolerance`,
  `gradient_relative_points`, `hessian_relative_points`, `use_relative_step_size`, `evaluation_batch_size`, and
  `retain_derivative_records`) over the inner defaults; before, they failed as unknown inner quasi-Newton options.
  An explicit None for `penalty_function`, `barrier_function`, or `equality_penalty_function` of penalty and barrier
  keeps the native formula (squared penalty, natural-log barrier, or squared equality penalty), as an omitted key
  does; before, it failed with `expected a callback`. A retained quasi-Newton inner result has one `method` key
  (`quasi-newton`); before, the record had two, so `optimize_constrained` with the default `augmented-lagrangian`
  options, with penalty or barrier and `inner_solver` `quasi-newton`, and `solve` with `augmented-lagrangian` failed
  with `duplicate record key: method`. A reply of a host `linear_solver` or
  `quadratic_solver` keeps a supplied pivot `tableau` (a real matrix or None) and supplied `infeasibility_candidates`
  (a list of `InfeasibilityCandidate` records); both keys stay optional. Before, the bridge replaced them with None
  and an empty list.
- Result signal: a supplied `stationarity.simplex_options` record now starts from the stationarity default, which keeps
  no pivot records, so `retain_history` is false unless the record sets it. Before, it started from the simplex default.
- sso_regions family: region option keys `linear_program_tolerance` (geometry), `evaluation_batch_size` (measure),
  `witness_source` (planar), and `sampling_box_slack` (box and hull); box options `minimum_growth_exponent`,
  `save_evaluation_metadata`, and `leanness_order`; component options `minimum_growth_exponent` and
  `save_evaluation_metadata`; component trimming options `leanness_order` and `defer_leanness_updates`; common and
  family options `variant_score_policy` and `variant_score_weights`, with the host scorers `variant_good` and
  `variant_bad` (`[deficits, weights] -> scores`) of `find_common_design`, `group_regions`,
  `validate_component_commonality`, `optimize_product_family`, and `optimize_product_family_runs`. `trim_box` takes
  `candidate=None` (the bounding box of the samples). `ComponentLayout` takes `require_complete` (default true) and
  has the getter `require_complete`; `sample_individual_feasible` takes `sample_design_space`,
  `maximum_evaluations_per_component`, and `require_complete_component_partition`. New operations
  `sample_all_feasible`, `describe_geometry`, `enumerate_assignment_schemes`, `compute_convex_hull`,
  `find_facet_reference_point_normal`, `find_convex_hull_facet_normal_inside`, `is_in_convex_hull_with_facet_normal`,
  and `is_in_convex_hull_linear_programming`, and the planar region method `convex_hull_evidence`. The new result
  fields of the box, component, common-design, and family records (for example `effective_options`,
  `operation_summary`, `finalization_timings`, `initial_rng_state`, `equality_count`, `minimax_point`,
  `pooled_rows`, `final_status`, and `selected_assignment`) reach hosts through serde.
- sso_regions family: the box and component trim results and the component iteration records have the key
  `all_requested_exclusions_removed` of the native method: true when `residual_exclusion_indices` is empty, and None
  in a component record without a trim. A host box `trimmer` may return a `trim_box` result unchanged: the keys
  `residual_exclusion_indices` and `all_requested_exclusions_removed` are accepted and ignored, because the run
  recounts the residual rows for every trimmer. Before, the reply failed as `unknown trim result field`.
- Surrogate family: strategy option `model_type` (`gaussian` or `point-prediction`) of `scheduled_top_down`; callbacks
  key `training_weight_function` (`[measures, lower_limits, upper_limits] -> weights`, needs `limits`, excludes
  `fitter`); SVM option `search_validation` (`{method: k-fold | holdout | partition, ...}`); neural options
  `validation_fraction` and `validation_patience`; a per-output list of lists for nonlinear `initial_parameters`;
  host callbacks in `kernel_candidates` and `basis_candidates` (named `python_covariance_<k>` and
  `python_trend_<k>`); uncertainty-search options `measure_choice` and `deficit_weight` with the new result and
  history fields. Native and callback models report their sample-weight capability; a host-callback model reports
  true, and its `fit` callback must apply the weights.
- Truss family: `tube_section_properties`, `evaluate_truss_bar_properties_movable_nodes` (host modulus functions for
  the material properties), `nonfinite_material_policy` (`raise` or `reject`) of the three bar-property
  evaluations, `local_buckling` of `truss_performance_names`, and `truss_topology`, `bar_property_truss_study`,
  `movable_node_truss_study` with their name lists `truss_topology_names`, `bar_property_truss_study_names`, and
  `movable_node_truss_study_names`.
- Result signal: native result signals of this wave reach bridge hosts unchanged: corner proposals come in the
  DesignOptPy order (`designopt-regions`); component leanness applies one update per removal by default, box records
  keep the trimmed box in `trimming`, component measure seeds are `seed + i`, leanness counts every update after a
  fallback, stage times that did not run are None, and batch change ratios after a zero, NaN, or infinite predecessor
  are undefined (`designopt-sso`); a feasible population-spread stop reports success, and a true custom convergence
  decision does not stop a population that has an infeasible incumbent (`designopt-point`); and the optimal-acquisition
  samplers follow the DesignOptPy start replacement rule (`designopt-surrogate`).

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- designopt-bridge: Constraint callbacks may return `[inequality, equality]` or a record with the keys `inequality` and `equality` instead of a `ConstraintResiduals` object. The plain forms pass the same constructor checks and save one nested constructor call per constraint evaluation.
- designopt-bridge: Native callable objects dispatch through one shared registry (`Registry::shared`) instead of building the registry on every call. The callable check uses a direct method lookup (`Registry::has_method`).
- designopt-bridge: `dynamic_region` accepts `stateless=true` (default false). A stateless provider promises that its callbacks keep no mutable state; working copies then share the callbacks without the snapshot host call. A wrong promise lets one query change another, and a provider that counts its own calls sees fewer calls.
- designopt-bridge: sso_regions and truss callbacks pass arrays as typed arrays built in one pass, instead of one serialized value per element.
- designopt-bridge: Component and box SSO results serialize each result field once instead of serializing and then replacing nested fields.
- designopt-bridge: `Args` borrows the input tree (`Args<'a>`); argument binding no longer copies argument arrays.
- designopt-bridge: Product-family callbacks reuse one assignment object per assignment and skip a repeated validation of their options record.
- designopt-bridge: `analyze_truss` and `prepare_truss_geometry` borrow model and geometry state instead of copying it.
- designopt-bridge: Surrogate results move nested records, lists, and values into their parents instead of copying them at every nesting level.
- designopt-bridge: Mapping callbacks copy their samples once, and surrogate evaluator, covariance, and trend replies move into native arrays.
- designopt-bridge: Learning workflow histories move retained model snapshots into their result objects instead of copying them again.
- designopt-bridge: `integrate_ode_runge_kutta_with_outputs` callbacks may return a record `{derivative, output}` instead of an `OdeEvaluation` object. Both forms pass the same checks.
- designopt-bridge: Serialized evidence records and registry call inputs are validated once instead of at every nesting level and field read.
- designopt-bridge: `HostCallback::call` and `CallbackCell::call` take the positional argument list by value. designopt-capi: Host callbacks store their arguments without copying them.

- Common-design options accept `check_with_linear_program` and `physical_linear_rows` (a record with `matrix` and `rhs`).
- Pareto options accept `hypervolume_target` as a record with `reference_point` and `target`. Pareto records report
  `hypervolume`, and Pareto results report `final_hypervolume` and `hypervolume_target`. An archive stall reports `converged`
  with success for a nonempty feasible archive (result signal; supersedes the earlier `stalled` entry of this release).
- Planar options accept `redundancy_rule` (`exact` or `witness`).
- Component trimming, leanness, and iteration records report `rank_deficient_trials`, `trimming_rank_deficient_trials`, and
  `leanness_rank_deficient_trials`: hull trials rejected because their inside rows cannot span a full-dimensional hull.
  They are not unavailable trials, so they keep `search_complete` true.
- The hull options accept `fast_trial_membership` (default false). Component trimming, leanness, and iteration records report `shortcut_trials`, `trimming_shortcut_trials`, and `leanness_shortcut_trials`.
- `train_active` defaults `exploration_factor` to 0, as the Python binding and Python `train_active` do. It was 1.
- `train_active` with `strategy="bayesian-uncertainty"` rejects `batch_size`, because each round evaluates one proposal per output.
- Add the `common_bounds` operation: the box that contains every admissible shared design of native regions, or None.

- Follow the native audit remediation. Report native hyphenated names, remove the ledger and removed options, and add the `truss` family and default constraint tolerances. See the workspace changelog.
- Use native workflow policy names, constrained callback applicability, and named evaluation counters.
  Keep typed host conversion, errors, and optional evidence unchanged. Python retains its separate PyO3 path.

- Add typed calls into native core, point, region, SSO, and surrogate workflows.
- Preserve native defaults, numerical signals, optional diagnostics, and counted callback probes.
- Add owner-thread object/callback state, qualified factories, and runtime operation descriptions.
- Keep the first host failure and publish checked plain error evidence without JSON conversion.
- Retain later native panic evidence and sanitize malformed details before foreign publication.
- Added keyword `vectorized` (default False) to `optimize_population`, `covariance_matrix_adaptation`, `sampling`, `pareto_search`, `optimize_population_domain`, and `pareto_search_domain`. With True the objective receives one real matrix with one design per row and returns one value per row (Pareto: one objective row per design); constraints return a list with one residual reply per row. Result signal: `objective_batches` and `constraint_batches` count host calls.
- Added keyword `vectorized` (default False) to `optimize_gradient` and `limited_memory_bfgs`.
- Added keyword `vectorized` (default False) to `optimize_constrained` for the objective and the constraints.
- Added keyword `vectorized` (default False) to `pattern_search` and `pattern_search_with_constraints`.
- `pattern_search_with_constraints` options accept `skip_ruled_out_constraints` (default False); skipped poll records carry None constraints, violation, and feasible.
- `sample_box_region` accepts the option `adaptive_batch_size` (default false) in its `options` record. The Python `BoxRegionSamplingOptions` and `RegionSamplingOptions` typed dictionaries list `adaptive_batch_size`.
- regression-factory option `search_interval` (default 1). Diagnostics field `reused_selection`. Native learning templates carry the selection between replacement fits.
- acquisition optimizer option `refined_starts` (default None). Termination name `not-refined`. Effective optimizer-control records now include `refined_starts`.
- cross-validation option `refit_all_rows` (default true). The result `model` is None when the option is false.
- `Surrogate.predict`, `CallbackSurrogate.predict` and `SelectedSurrogate.predict` take `uncertainty` (default true). With false they return means only. `SurrogateMapping` takes `mean_only` (default false): model predictors return means only, and the retained Prediction has no deviations. Callable predictors are rejected with it.
- Result signal: `NativeEvaluator.prediction` with a native model template now predicts means only. For a Gaussian process it no longer raises posterior-variance errors, and a custom covariance callback receives no prior calls. The means are unchanged.
- Result signal: `predict(latent=True, outputs=...)` now conditions only the requested outputs. Native model templates now forward the selected-output, mean-only and `latent_mean_equals_mean` capabilities of their family. Selected values are unchanged. Failures and callback calls of omitted outputs no longer occur, and optimal sampling with a Gaussian-process template can make fewer predictor calls.
- Gaussian-process option `covariance_callback_rows` (default 1).
- `NativeEvaluator.compensation` options accept `batch_start_evaluation` (default false).
- `NativeEvaluator.compensation` accepts `distance_batch` (default None): a host callback `(query, candidates) -> one real per candidate row`, called once per native distance request. It gives the same paths and starts as `distance`. Supplying both is an input error.
- `evaluate_truss_bar_properties` and `evaluate_truss_bar_properties_fixed_material` accept `material_feasibility_estimator_batch` (default None). It is a host callback `(modulus_matrix, density_matrix) -> deficit_matrix` with shape (samples, elements), called once per nonempty batch. Supplying both material forms is an input error.
- Add the keyword `workers` (default 1) to the `pairwise_distances` operation and to `PreparedDistanceMetric.pairwise`. Zero is an input error.
- Add the keyword `workers` (default 1) to `evaluate_truss_bar_properties`, `evaluate_truss_bar_properties_fixed_material`, and `evaluate_movable_node_truss`. Zero is an input error; callbacks stay on the calling thread.
- Gaussian-process option `workers` (positive integer, default 1).
- Bridge and Python: population feasibility options accept `infeasible_objective` (`evaluate`, the default, or `skip`); domain candidates report `objective_skipped`.
- Bridge and Python: population feasibility options accept `reuse_equal_designs` (default `false`); domain population and Pareto results report `reused_evaluations`.
- `CandidateRegion.box_region` and `CandidateRegion.fit_box` accept the keyword `options` (`BoxRegionOptions`: `keep_defining_rows_only`, default false). Hull options accept `keep_defining_rows_only` (default false). Python adds the `BoxRegionOptions` typed dictionary.
- The measure options of `estimate_region_measure` and of component trimming accept `maximum_membership_rows` (default None, no cap). Before, these options rejected the cap. The Python `MeasureOptions` typed dictionary lists `maximum_membership_rows` in place of `maximum_evaluations`.
- `CandidateRegion.contains` returns the labels of the score-free `inside_labels` path. Labels are unchanged. Result signal: errors that only the score arithmetic raises (for example a box projection overflow) no longer fail `contains`; `classify` still reports them.
- component options accept the key `maximum_reused_samples` (int or None).
- new operation `optimize_product_family_runs(cost, seeds, ...)`. It returns one family result per seed.
- `optimize_product_family_runs` takes no optimizer keywords, because the bridge optimizer adapters draw from the generator. The box and component option records no longer accept `physical_scoring` or `physical_weights`, and the `scorers` record of `optimize_box` accepts only `performance_good` and `performance_bad`; a removed key is an input error. Compensation `scorers` keep the physical keys.
- `analyze_truss`, `evaluate_truss_bar_properties`, `evaluate_truss_bar_properties_fixed_material` and `evaluate_movable_node_truss` accept `condition_method` (text, default `exact`; `hager-higham-estimate`). Another name is an InvalidInput error. Analysis result records have the new field `condition_method`.
Python (designoptrs):
- `analyze_truss` and the three truss batch evaluators accept `condition_method='exact'|'hager-higham-estimate'` (default `'exact'`); other text raises ValueError. `TrussResult` has the new key `condition_method`; `designoptrs.contracts.TrussConditionMethod` types it.
- Learning-workflow and mapping-learning trace records and the Bayesian output-selection list move into the host call or result instead of being copied. Results do not change.
- Core handlers borrow real and Boolean array arguments as views when the native routine takes a view, instead of copying them first. Results and error messages do not change.
- `family_options` accepts `reuse_evaluated_costs` (Boolean, default true), for `FamilyOptimizationOptions::reuse_evaluated_costs`.
designopt-python (DesignOptRs Python binding):
- `family_options["reuse_evaluated_costs"]` (default `True`): the family start and proposal checks reuse the cost that the solve already evaluated at the same design. Result signal: `diagnostics["objective_evaluations"]` and the calls of `cost` drop by up to two per assignment solve. Pass `False` for a cost that can change between calls.
- `CandidateRegion.geometry_change` and `CandidateRegion.is_subset` borrow the other region instead of copying it when both handles are different native regions without a provider. A planar or corner counterpart now keeps the exact vertices or faces of the comparison for later calls. Dynamic regions and one handle passed on both sides keep the copy, so provider callbacks can still use the other handle and no Busy error appears. Results, counters and argument errors are unchanged. A native panic during a borrowed comparison now also poisons the other region handle (ObjectCell rule).
- `box_batch` and `component_batch` prepare the case limits once and warn from the stream diagnostics. Result signal: an invalid evaluator or initial box now fails without the `CaseLimitsWarning`. With an invalid box and invalid limits, the box error wins.
- stepwise-linear options accept `screening` (`"refit"` default, `"projection"`); other values are an input error. Stepwise diagnostics carry `screening_projections` per output and in total.
- Host-callback region providers (dynamic_region, analytical_region, RegionRegistry.register) keep their callback record, callbacks and error latch in a crate-private owner-thread cell, which is thread-local storage of the creating thread. The frozen region can therefore cross threads, and no unsafe code is involved.
- Host callbacks still run only on the owner thread. A query on another thread returns a region callback failure whose message is 'host callback state used outside its owner thread' and runs no host code.
- A region dropped on another thread releases its host state on the owner thread at the next region construction there. State left at thread exit is leaked.
- Owner-thread behavior is unchanged.
