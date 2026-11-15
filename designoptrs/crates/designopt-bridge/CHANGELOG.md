# Change log

## Unreleased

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
