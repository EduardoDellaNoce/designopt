# Changelog

## Unreleased

### One matching rule for choice names

- The `from_name` functions of SSO (`RequirementSpace`, `TrimmingPasses`, `TrimmingOrderMode`, `LeannessPolicy`,
  `GrowthAdaptation`, `AssignmentOrder`, `CliqueSelectionMethod`, `FamilyFinalStatus`, `BatchPlotFamily`,
  `BatchSeriesStatus`, `BoxMeasureStage`, and `OptionValueSource`) match under the choice-name rule of
  `designopt_core::choice_names`: a user-supplied name matches a valid name when both are equal after the ASCII
  letters `A` to `Z` are lowered and `_` is read as `-`; nothing else changes, so a batch table that writes `omega1`
  or `End_Only` selects `Omega1` or `end-only`. Before, they compared exactly. The `growth_adaptation` error of a
  batch table lists the canonical names. Result signal: none. Every name that was accepted before selects the same
  choice and gives the same result; the rule only accepts more spellings.
- `RequirementSpace`, `TrimmingPasses`, `TrimmingOrderMode`, `LeannessPolicy`, and `GrowthAdaptation` gain `ALL` and read
  serde input (`BoxSsoOptions`, `TrimOptions`, and the records that hold them) under the same rule, so a configuration
  file may write `"omega1"` or `"End_Only"`. Serialization stays canonical, and an unknown name fails with the canonical
  names listed. Result signal: none. The other enumerations of saved native records keep exact serde names.

### Hard linear rows of the common-design search and the family cost searches (P60)

- Add `CommonDesignOptions::linear_inequalities: Option<LinearInequalities>` and
  `CommonDesignOptions::linear_equalities: Option<LinearEqualities>` (default `None`, no change): hard linear rows
  `A x <= b` and `E x = e` of every witness, within `feasibility_tolerance`; a nonfinite residual rejects the design.
  They qualify the known designs and retained rows (`FamilyDiagnostics::pooled_member_rows` counts the rows that also
  pass them), reach the score-search solver as residual columns after the raw ones (a nonfinite linear column reaches it
  as `+1`), decide the checks of the start and the proposal after the bounds and before membership, and enter the
  linear-program test (inequality rows before `physical_linear_inequalities`, equality rows as its caller equality rows),
  whose point must pass them too. A finder witness that fails them is the error
  `"common_design finder witness violates the linear rows"`. `validate` rejects nonfinite rows or another right-hand
  side count than rows (`"linear rows need finite coefficients and one right-hand side per row"`); the search rejects
  another column count than the region width (`"linear rows need one column per design coordinate"`) before the common
  bounds; `clique_compatible_groups` and `validate_component_commonality` reject it before any search, also with a
  caller finder, whose witness check uses the rows. DesignOptPy has the same fields.
- Add `RejectionReason::NonfiniteLinearResidual`, `LinearInequality`, and `LinearEquality` (serialized
  `"nonfinite-linear-residual"`, `"linear-inequality"`, `"linear-equality"`), checked after `Bounds` and before
  `Membership`, and `SubproblemCheck::linear_inequality` and `SubproblemCheck::linear_equality` (`Option<Vec<f64>>`), the
  linear residuals without placeholders of a check that reached the linear step. **Breaking:** an exhaustive `match` on
  `RejectionReason` needs the three new arms, and a `SubproblemCheck` literal needs the two fields. The raw `inequality`
  and `equality` fields hold no linear column. The `FamilyTrial` channels of a solver observation hold the linear
  columns after the raw ones.
- Add `PreparedFamilyAssignment::linear_inequalities` and `PreparedFamilyAssignment::linear_equalities` (default `None`,
  no change): hard linear rows of the packed design of one canonical assignment, one column per packed coordinate. Every
  family cost search (exhaustive, genetic, custom, repeated runs, and the parallel box route) passes them to the solver
  and the checks with the family `feasibility_tolerance`. Rows that exclude every checked point give a search miss,
  never a certificate. Prepared rows with a nonfinite entry, another right-hand side count, or another column count than
  the packed width are `InvalidInput` before any solve (an empty family skips the column check).
  `FamilyOptimizationOptions::validate` rejects `common_design.linear_inequalities` and `linear_equalities` for both
  geometries, so one family has one set of linear requirements. **Breaking:** a `PreparedFamilyAssignment` literal needs
  the two fields or `..Default::default()`. DesignOptPy takes the same rows as mappings keyed by assignment.
- The tests read the DesignOptPy reference vectors `G342-common-design-linear-rows.json` and
  `G349-family-linear-rows.json`. Result signal: none with the defaults; every result is unchanged without linear rows.

### Product-family lessons: search-miss counter, clique method names, and the cardinality rule (P34; result signal)

- Add `FamilyDiagnostics::search_misses` (`#[serde(default)]`, after `common_design_searches`): the common-design
  searches of a call that ended as a search miss, neither a verified witness nor a proof of infeasibility. It is counted
  with `common_design_searches`, so `common_design_searches - search_misses` is the number of conclusive searches. A
  reused miss (`GroupingOptions::reuse_search_misses`) is a cache hit and does not count again; a search that a
  cancellation stopped without a witness counts. `merge_diagnostics` adds it, so the clique, commonality, and family
  optimizer calls report it, and a single `find_common_design` call reports 0 or 1. Before, the number of unresolved
  searches was not reported, and no other field gives it: pruned supersets and stored certificate cores enter the memo
  without a search. DesignOptPy `SearchDiagnostics.search_misses` has the same meaning. Result signal: none; no other
  count, result, or stop reason changes.
- Add `CliqueSelectionMethod::as_str` and `CliqueSelectionMethod::from_name` with the four DesignOptPy names `auto`,
  `repeat-search`, `depth-level`, and `pure-backtracking` (exact names, no aliases or case folding). They equal the
  serde names. The clique-policy lesson of `designopt-examples` writes them into its shared CSV file.
- `increase_binary_cardinality` rejects rows of different cardinality (number of `true` entries) with
  `InvalidInput("binary vectors must have one common cardinality")`, after the width check. Rows of two levels would mix
  two frontier levels in the output. DesignOptPy already rejects them. Result signal: an input with mixed cardinalities
  that returned rows now returns `InvalidInput`. No caller changes: `validate_component_commonality` grows the rows of
  one level only.
### Replicate statistics: covariance condition and reference vector

- Correct the documentation of `paired_difference_statistics` (rustdoc and `batch.md`): pairing reduces the
  variance of a difference, `var(a) + var(b) - 2 cov(a, b)`, only when the paired outcomes have positive covariance,
  and a shared random state does not guarantee this. The earlier text claimed the reduction without this condition.
  `batch.md` also names tutorial 10 of `designopt-examples` as the pattern for one seed per replicate, `seed + i`.
  Result signal: none (documentation only).
- Add the test data `tests/data/reference-vectors/G205-replicate-statistics.json`, written from the DesignOptPy
  `descriptive_statistics` and `paired_difference_statistics`, and the test
  `descriptive_statistics_match_the_python_reference_vectors`, which compares every field (relative `1e-12`,
  absolute `1e-15`; counts, unavailable fields, and messages exact). Result signal: none.

### Common-design, linear-program evidence, and sampler names agree with DesignOptPy (breaking; result signal)

- **Breaking:** `CommonDesignOptions::physical_linear_rows` is now `physical_linear_inequalities`.
- **Breaking:** `PolyhedralEvidence` renames three fields to the DesignOptPy names of `PolyhedralIntersection`:
  `number_rows` is now `row_count`, `program_status` is now `solver_status`, and `certificate_regions` is now `core`.
  The values do not change. `solver_status` holds the status name of the last linear program solve (`"optimal"`,
  `"max_iterations"`, `"infeasible"`, `"unbounded"`, or `"numerical_error"`), or `None` when no program ran.
  DesignOptPy now stores the same names.
- **Breaking; result signal:** four `CommonDesignReason` variants take the DesignOptPy spelling, and so do their
  serialized values: `EmptyBoundIntersection` is now `DisjointBounds` (`"disjoint-bounds"`),
  `ContainsCertifiedInfeasibleSubset` is now `CertifiedInfeasibleSubset` (`"certified-infeasible-subset"`),
  `LinearProgramWitness` is now `LinearProgram` (`"linear-program"`), and `CertifiedEmptyLinearProgram` is now
  `LinearProgramCertificate` (`"linear-program-certificate"`). Outcomes, designs, and evidence do not change.
- **Breaking:** the component samplers and the batch tables follow the `RegionSamplingOptions` renames of
  `designopt-regions` (`maximum_evaluations`, `maximum_refill_batch_size`). The batch-table field paths are now
  `sampling.maximum_evaluations` and `sampling.maximum_refill_batch_size`; the table column names do not change.
  Result signal (opt-in only): with `adaptive_batch_size = true`, the independent and joint component samplers follow
  the new need-sized rule of `designopt_core::need_sized_batch`.

### Comparison data for batch figures

- Add `batch_box_metric_series` and `batch_component_metric_series`, which return the measure before trimming, the
  sample purity, and the cumulative evaluations of every retained iteration of the selected cases (`case_ids`, exact IDs,
  case order) as `BatchMetricSeries`, with `MetricAvailability` finite-value masks, a `BatchSeriesStatus` (`available`,
  `processed-unavailable`, `unavailable`), and the hyphenated termination reason in `run_status`. A run without retained
  history is `unavailable` with empty vectors, never zeros. DesignOptPy has the same functions and statuses.
- Add `BoxMeasureStage` (`last_sampled_before_trim`, default; `final_returned`) and `BoxMeasureNormalization`
  (`stage`, `comparison`), the box measure that divides the measures of a component batch, with the DesignOptPy errors.
- Add `BatchPlotFamily` (`individual`, `comparison`, `sensitivity`), the figure families of the batch figure workflow.
- Add `sensitivity_selections(cases, values)` with `OptionValues` (`Declared`, `ExecutedBox`, `ExecutedComponent`),
  `SensitivitySelection`, and `OptionValueSource` (`executed`, `declared`): the one-option-at-a-time selections of
  DesignOptPy. With executed options, a name that the column table holds reads its executed value
  (`maximum_iterations` is the sum of the phase limits that ran), so the case limits that equalize two cases remove the
  false option effect; `value_source` names the source. Reference IDs match case IDs exactly. `batch.md` lists five
  known differences from DesignOptPy. Result signal: none; no existing function changes.

### Batch tables in more text and template formats (breaking)

- `read_batch_cases` selects its reader by suffix, without letter case: `.csv` (comma), `.tsv` (tab), and `.txt` and
  `.dat` (delimiter detected from the header line) as delimited text; `.xlsx`, `.xlsm`, `.xltx`, and `.xltm` as Office
  Open XML workbooks; `.ods` as an OpenDocument workbook. Detection skips a UTF-8 byte order mark and counts tab,
  semicolon, comma, and vertical bar outside double quotes in the header line; the largest count wins, and ties select
  the earlier one. DesignOptPy reads the same suffixes with the same rule and the same messages. Result signal: none for
  `.csv`, `.xlsx`, and `.xlsm` tables.
- Add `BatchTableOptions::delimiter: Option<u8>` (default `None`, the suffix rule). `Some` replaces the suffix rule for
  every delimited-text suffix, and with a workbook suffix it is an input error. `validate` rejects a byte that is not
  ASCII or is a double quote, a line break, or NUL, with the DesignOptPy message.
- **Breaking:** `BatchTableOptions::validate` rejects a `csv.delimiter` other than the comma, so the reader and
  `write_batch_cases` never ignore it silently. Use `delimiter` to read a semicolon table. `write_batch_cases` always
  writes comma-separated `.csv` tables and rejects `delimiter: Some`; before, it wrote with `csv.delimiter`.
- An unsupported suffix gives `batch tables must be delimited text (.csv, .tsv, .txt, .dat) or workbooks (.xlsx,
  .xlsm, .xltx, .xltm, .ods); save a .xls or .xlsb workbook as .xlsx` instead of `batch tables require CSV, XLSX, or
  XLSM input`.
- Add the tests `text_batch_tables_follow_the_python_reference_vectors` (with `G044-delimited-batch-tables.json`),
  `explicit_delimiter_is_checked_and_csv_delimiter_must_stay_comma`, `unsupported_batch_formats_name_the_conversion`,
  and `workbook_template_suffixes_read_as_workbooks`.
- `read_batch_cases` reads OpenDocument batch tables (`.ods`) through `designopt_io::workbook::read_workbook_sheet`,
  after the bounded OpenDocument preflight: `BatchTableOptions::sheet` or the first sheet in document order. The batch
  rules after the cell values are those of XLSX; an error result (`calcext:value-type="error"`) is an error cell and
  fails. Add the test `opendocument_batch_tables_follow_the_python_reference_vector` with the file
  `G332-opendocument-readers.json`, and the dev-dependency `zip` 9 (no new crate in `Cargo.lock`) for the test archives.

### Run records, timings, and growth options (breaking)

- Add `BoxSsoOptions::minimum_growth_exponent` and `ComponentSsoOptions::minimum_growth_exponent` (default `1.0`, no
  change). The two volume growth policies use the exponent `n - (n - m) * f`; before, `m` was fixed at 1. A value of `n`
  fixes the exponent at the design dimension. `Linear` and a custom growth callback ignore it. `validate()` rejects a value
  that is not finite and positive. Saved box option records without the field read back with the default.
- **Breaking:** `growth_rate_multiplier` takes `minimum_growth_exponent` as its last argument and rejects a value that is
  not finite and positive, also for `Linear`.
- Batch tables accept the shared cell `growth_adaptation_options` with the one key `minimum_growth_exponent`, as DesignOptPy
  does. Another key and the `linear` policy fail before the first case runs; DesignOptPy finds them at the first growth update.
- **Breaking; result signal:** one `IterationTimings` with the DesignOptPy stage names replaces the box `IterationTimings`
  and `ComponentIterationTimings`, without an alias. The stages are `adapt_growth_rate` (was `adapt_growth`), `grow`,
  `generate` (was component `sample`), `evaluate`, `label`, `count`, `shape`, `prepare`, `trimming_order`, `trim`,
  `leanness`, `measure`, `convergence`, and `total`. `BoxIterationRecord`, `ComponentIterationRecord`, and both batch
  iteration metrics use it, and the type derives `PartialEq`. Reason: the two languages report the same stages.
- Result signal: the box workflow now times `grow`, `count`, and `convergence`, and `label` no longer includes counting.
  The component workflow times `count`; `grow` includes the measurement of the grown regions; `shape` is separate from
  `prepare`, and `trimming_order` from `trim`; `generate` includes the padding supplement, and `evaluate` the row check;
  `measure` holds the consolidation pre-trim measure and the measures of trimmed and lean regions, which `leanness` no
  longer includes. Serialized component records carry the new timing keys at once. The hand-written box dictionary of the
  Python binding keeps its `adapt_growth` key until the binding package renames it.
- Add `trimming_bounding_box(samples)` and `leanness_bounding_box(samples, keep)`. They return the start boxes that
  DesignOptPy `trim_box` and `make_box_lean` use without `candidate_box`: the strict box of all rows, and the relaxed box
  of the kept rows. Pass them as the `candidate` of the trimming functions. Every trimming signature is unchanged.
- Add `BoxOptimizationResult::initial_rng_state` and `ComponentOptimizationResult::initial_rng_state`
  (`Option<ChaCha8Rng>`). Each run copies a `ChaCha8Rng` generator after its input checks and before its first draw, also a
  generator that the caller advanced. A clone of the copy replays the run. Another generator type gives `None`.
  The seeded entry points record `ChaCha8Rng::seed_from_u64(seed)`. `RandomProvenance` is unchanged.
- **Breaking:** the generator type must be `'static` in `optimize_box`, `optimize_box_with`, `optimize_components`,
  `optimize_components_with`, `optimize_components_with_callbacks`, and `optimize_components_from_box`, and the `R` of
  `batch::iter_batch_box`, `batch::run_batch_box_parallel`, `batch::iter_batch_components`, and
  `batch::run_batch_components_parallel` gains `'static`. The run needs it to find a `ChaCha8Rng` by type. Every
  generator that owns its state, such as `ChaCha8Rng`, satisfies it. The generic `iter_batch`, `run_batch`, and
  `run_batch_parallel` keep their bounds.
- Add `BoxSsoOptions::save_evaluation_metadata` and `ComponentSsoOptions::save_evaluation_metadata` (default false, no
  change), and `evaluation_metadata: Option<EvaluationMetadata>` in `BoxIterationRecord` and `ComponentIterationRecord`.
  A record keeps the metadata that the evaluator attached to its batch when the option is true, and also with
  `save_evaluation` (box) or `retain_evaluations` (component). The value is shared, not copied, and not serialized.
  Saved box option records without the field read back with false.
- The batch column `save_evaluation_metadata` now sets the option in box and component tables, and a true cell is
  accepted. This replaces the entry of the section "Batch tables use the option names", which accepted only false or
  blank because Rust results held no evaluator metadata. `save_sampling_box_before_trim` and
  `save_sampling_box_after_trim` still accept only false or blank.
- Add `evaluation::MultiFidelityEvaluationMetadata` (`is_uncertain`, `low_fidelity_evaluation_metadata`,
  `high_fidelity_evaluation_metadata`). `MultiFidelityEvaluator` attaches it to every returned evaluation, also to an
  empty batch and a batch without a high call. Deficits, counts, and diagnostics do not change.
- `CompensationBaseEvaluationRecord` gains `evaluation_metadata`, the metadata of the verified base evaluation. The
  record documentation no longer states that the record holds no metadata. `selected_evaluation` keeps the base
  metadata of the selected candidate with `retention.evaluations`.
- **Breaking:** `CompensationCallbacks` gains `start_batch_row_metadata`, a callback (type `StartBatchRowMetadata`)
  that derives the metadata of each batched start from the call metadata and its zero-based row. Without it, a batched
  start has no metadata. A struct literal without `..Default::default()` needs the new field.
- `CompensationEvaluator` and `CompensationCallbackEvaluator` attach the call's `CompensationDiagnostics` as the
  metadata of the returned evaluation. The stored diagnostics and the metadata share one record, so no retained array
  is copied. Deficits, counts, and `diagnostics()` do not change.
- Add `ComponentTrimmingOptions::defer_leanness_updates` (default `false`) and the component batch column
  `defer_leanness_updates`. Result signal: the default leanness of planar and corner components now applies one update
  per exclusion, the DesignOptPy default. Reason: both implementations share one default. By default
  `combined_updates` becomes 0, and `per_removal_updates`, `candidates_evaluated`, and the run total
  `leanness_candidates` grow, and leanness takes longer. Regions, labels, measures, and statuses do not change while
  every per-exclusion update is available. `defer_leanness_updates = true` restores the earlier behavior. This changes
  the default of the section "Leanness applies exact-mask cuts in one combined update" below.
- Result signal: `BoxIterationRecord::trimming` keeps the box, the measure, and the residual count of the trimmer.
  Iteration leanness no longer overwrites them. Before, the record held the lean box, its measure, and the requested
  exclusions inside the lean box. Reason: the trimming evidence measures the trim, as in DesignOptPy, and the after-trim
  fields (`measure_after`, `interval_size_after_trim`, `candidate_box_after_trim`) already describe the accepted lean box.
  This reverses the entry "Keep retained and live trimming geometry, measures, and residual evidence consistent after
  leanness" of the "Fixed" section below. Boxes, statuses, and the after-trim fields do not change.
- Add `BoxSsoOptions::effective_options()` and `ComponentSsoOptions::effective_options()`, and the result fields
  `effective_options` and `evaluator_snapshot` of `BoxOptimizationResult` and `ComponentOptimizationResult`.
  The effective options state what ran: the allocated phase limits, their sum in `maximum_iterations`, the executed
  phase sample schedules, one constant count restated in `number_samples` (component runs then clear
  `sample_schedule`), and the clipped initial growth rate under adaptive growth. They are idempotent and match
  DesignOptPy `CommonSsoOptions.effective_options`. `options` keeps the requested options. `evaluator_snapshot` holds
  the value of the new `DesignEvaluator::snapshot` of `designopt-core`, called once before the first batch, also when
  no batch runs; closures give `None`, and the value is not serialized. This corrects the README, which said that the
  result recorded the effective options while it held only the requested ones. No run behavior changes.
- Add `SsoOperationSummary` and the field `operation_summary` of `BoxOptimizationResult` and
  `ComponentOptimizationResult`, filled also without history, with the DesignOptPy field names: evaluated rows and
  batches of the run and of each phase, `total_budget_exhausted`, `exploration_budget_exhausted`,
  `consolidation_budget_exhausted` (a cap reached or refusing a batch), `exploration_iterations_exhausted` and
  `consolidation_iterations_exhausted` (a zero limit counts), `purity_satisfied`, `converged_exploration`,
  `converged_consolidation`, `last_batch_invalid`, and `trimming_search_incomplete`. A batch counts when it reaches the
  evaluator, also when a later work limit stops its iteration. A component search counts as incomplete at a work limit
  only for a pass-cap stop or a geometry work limit, not for unavailable geometry alone.
- Result signal: component runs test the phase cap and the total cap of a scheduled batch independently, as box runs
  and DesignOptPy do. When both caps refuse the same batch, `termination_reasons` include `EvaluationLimit`, and
  `operation_summary.total_budget_exhausted` is true. Before, the loop stopped at the phase-cap refusal and did not test
  the total cap. So when no later batch tested the total cap (for example, without a consolidation phase), the reasons
  omitted `EvaluationLimit`, and the status changes in that case from `ExplorationEvaluationLimit` or
  `ConsolidationEvaluationLimit` to `EvaluationLimit` when no higher-priority fact applies. Reason: the box and component
  workflows and both implementations report the same caps. Evaluated rows, batches, and regions do not change.
- Result signal: box runs record the convergence of an iteration before the progress-callback stop check, as component
  runs do. A stop in the iteration that met a convergence criterion now keeps `converged_exploration` or
  `converged_consolidation` true, and without a consolidation phase `termination_reasons` gain `ExplorationConverged`
  after `Stopped`. The status stays `Stopped`. Before, the stop ended the run before convergence was recorded, so the
  flag was false. Reason: the flags state that the criterion was met, in both workflows. DesignOptPy box runs have no
  progress callback.
- Add `ComponentTrimResult::stopped_at_pass_cap` (`Option<bool>`): `Some(true)` when the pass cap refused a further
  requested pass of the built-in search, `Some(false)` otherwise, and `None` for a whole trimmer. It has the meaning of
  the DesignOptPy field of the same name. A struct literal of `ComponentTrimResult` needs the new field.
- The box workflow records exploration convergence and consolidation convergence as two facts, so a consolidation stop
  keeps the exploration fact. Before, it cleared it. `termination_reasons` do not change, because the classification
  reads exploration convergence only without a consolidation phase.
- Add `FinalizationTimings { leanness, total }` and the field `finalization_timings` of both results: the seconds from
  the end of the phase loops until the result is built, and the seconds of the final leanness within them (`None` when
  final leanness did not run). Before, the final box leanness was untimed, and the component final leanness time existed
  only inside `final_leanness` with `retain_trimming`. The component final leanness time now covers the whole call,
  also the measure of the lean regions, as in DesignOptPy. `elapsed_seconds` is unchanged.
- **Breaking:** add `TrimResult::residual_exclusion_indices` and `ComponentTrimResult::residual_exclusion_indices`
  (`Vec<usize>`), the zero-based, ascending rows that `residual_exclusions` counts, with the method
  `all_requested_exclusions_removed()`. `ComponentIterationRecord` gains `residual_exclusion_indices`
  (`Option<Vec<usize>>`, `None` without a trim) and the method `all_requested_exclusions_removed()`
  (`Option<bool>`). The box workflow recounts the rows with the count for every trimmer, so a custom `BoxTrimmer` may
  return an empty vector. Like the count, the rows describe the trim before iteration leanness. A struct literal of
  `TrimResult` needs the new field. The counts do not change.
- **Breaking; result signal:** every stage field of `IterationTimings` is `Option<f64>`; `total` stays `f64`. A stage
  that did not run in an iteration is `None`, and a recorded `Some(0.0)` is a measured duration. Before, such a stage
  was `0.0`, which reads as a measured zero. Reason: an unavailable value is never zero, as in DesignOptPy, which uses
  the same availability rules (listed in the `IterationTimings` rustdoc). The convergence test no longer runs its
  (empty) block for a rolled-back or invalid batch, so `convergence` is `None` there. A component `shape` is `Some`
  whenever the shape sampler ran, also without returned rows. Batch metrics copy the timings unchanged, and
  `cumulative_seconds` still sums `total`. Serialized records write `null` for such a stage.
- Result signal: a change ratio of the batch metrics is undefined when its predecessor is zero, NaN, or infinite, or
  when the quotient is not finite. Box metrics then hold NaN, and component metrics `None`. So the first ratio of every
  series is undefined. Before, a positive value after a zero predecessor (the first iteration) gave `+inf` (component:
  `Some(inf)`), which reads as a measured, unbounded growth. Reason: DesignOptPy uses the same rule.
- Add `BoxSsoOptions::leanness_order` and `ComponentTrimmingOptions::leanness_order` (`TrimmingOrderMode`, default
  `ScoreAscending`, no change), and the batch column `leanness_order` of box and component tables. Iteration and final
  leanness visit the rows that are not useful in this order. `ScoreDescending` visits high scores first, and `Random`
  draws a permutation from the run generator, so the later draws of the run change. `validate()` and
  `make_components_lean_with_ordering` reject `ScoreAscendingThenDescending` with
  `leanness_order must give one order: score-ascending, score-descending, or random`. A `leanness_ordering` callback
  still takes precedence. Saved box option records without the field read back with the default.
- Result signal: component `i` (zero-based) of a component run estimates its Monte Carlo measure with the seed
  `trimming.measure.seed + i` (wrapping addition), in the region measures of the run and inside the trimming search;
  `MeasureEstimate::seed` records it. Before, every component used the same seed, so the estimates were correlated and
  their product was biased. Reason: independent component estimates give an unbiased product, as in DesignOptPy. The
  estimates of every component after the first change, and with them the growth updates, trimming decisions, regions,
  and seeded results of component runs that estimate two or more components. Component 0 keeps its seed, so a run with
  one component keeps its results.
- Result signal: leanness counts every update that ran. A per-removal update counts right after its combination call,
  also when the update is unavailable or fails its check, and the application of the first safe proposal after that
  adds nothing. After a combined-update fallback, `combined_updates` and `per_removal_updates` include the discarded
  pass, as `candidates_evaluated` already did. Before, a per-removal update counted only when an update was applied, and
  the counts held only the repeated pass. Reason: the counts state the work of the whole call, as in DesignOptPy. The
  record fields and run totals follow. Regions, labels, measures, statuses, and the other counts do not change.

### Progress records

- Box and component runs write progress records through the `log` crate facade (new dependency `log` 0.4).
  Per iteration: a `Debug` record with the label counts, a `Warn` record when the batch rolls back or is invalid,
  and an `Info` record with the purity and the kept measure. Once at the end: a `Warn` record when the run stops
  with `NoValidSample` and no iteration had an acceptable row. Component runs also write a `Warn` record when a
  sampler stops at its proposal or batch cap. The texts equal the DesignOptPy records; the targets are
  `designopt_sso::workflow` and `designopt_sso::components`. The crate installs no logger, so the application selects the records.
  No options or callbacks field is added. Results, counts, and seeded draws do not change.
- Add `OptimizationPhase::as_str`, which returns `exploration` or `consolidation`.
- A `logging_level` batch-table column still fails, now with the reason: native runs write records through the
  `log` facade, and the application selects them.

### Family assignment utilities and the caller outer search agree with DesignOptPy (breaking)

- Add `canonicalize_assignment_with_arrays(labels, arrays)`. It relabels group labels by first appearance, as `AssignmentScheme::canonicalize` does, and moves the equal-width column blocks of each companion matrix with their groups, so each group keeps its own values. The blocks follow the ascending distinct labels (label rank), so gapped labels such as `[9, 5, 9]` are valid and need no large array. The function and its errors are those of DesignOptPy.
- Breaking: `vectors_for_assignment_scheme` returns the packed vector (`Array1<f64>`: the value rows of the groups, concatenated in group-label order) instead of one row per group, as DesignOptPy does. It takes the DesignOptPy pattern rules and messages: a repeated pattern row is an input error ("patterns must be unique") also when no group matches it, and an all-false row is valid and matches no group. `AssignmentIter::restricted`, `box_commonality`, and grouping keep their own pattern rules.
- Add `vectors_for_assignment_schemes` and `AssignmentVectorization`. They pack several value inputs (for example bounds and starts) for several component types. A component without supplied assignments gets every assignment whose groups are pattern rows, from the complete restricted enumeration in by-groups order, without a work budget.
- Add `compute_bell_number` and `BellNumberResult`: the Bell number, the final Stirling row `S(n, 1), ..., S(n, n)`, and the complete Stirling table with zeros above the diagonal, as DesignOptPy returns them. Counts stay exact `u128` integers; above `n = 42` the Bell number is a `Numerical` error.
- Breaking: `stirling_numbers(n)` returns `S(n, 1), ..., S(n, n)` (`[1]` for `n = 0`) without the leading `S(n, 0) = 0`, as DesignOptPy does. `bell_number` returns the number of `compute_bell_number`.
- Add `CommonalityPatternIter::with_order` and `all_commonality_patterns_with_order` with `sort_by_shared_count`. `false` gives the unsorted Boolean-product order of DesignOptPy (the last position changes fastest). `new` and `all_commonality_patterns` keep the sorted order.
- Add the caller outer assignment search: `FamilyAssignmentSearch::Custom` (`"custom"`), the trait `AssignmentMetaheuristic` (also implemented by closures), `AssignmentMetaheuristicResult { assignment_values, output }`, and `FamilyExecution::metaheuristic` (default `None`). The metaheuristic receives the reduced label bounds of DesignOptPy and an objective that decodes reduced or full labels, canonicalizes them, and requests the assignment with the budget, cancellation, memo, and candidate rules of the genetic search. The first objective error is the result of the call, also when the metaheuristic ignores it. `FamilyOptimizationResult` gains `selected_assignment` and `metaheuristic_output`, both `None` for the built-in searches. A metaheuristic with another search, and the custom search without one, are input errors in `optimize_product_family_with_execution`, `optimize_product_family_runs`, and `optimize_box_product_family_exhaustive`. The built-in searches and their results do not change.

### Candidate-space options and samplers (result signal)

- Add the joint product sampler `components::sample_all_feasible` and `sample_all_feasible_with` (with `JointSamplingOptions::sample_design_space`, default false, and an optional `BoxSampler`), the port of DesignOptPy `sample_all_feasible`. It draws complete designs in the assembled proposal box and keeps a design only when every component region accepts it, so its designs are joint uniform draws in the product, at the cost of the product of the component acceptance rates. Each proposed design counts one membership test per component. `RegionSamplingOptions::batch_size` caps each refill. Limits are `BatchLimit` or `ProposalLimit` with no partial rows. A dynamic component region without the `rejection_sampling` capability is refused before any proposal. Unlike DesignOptPy, a request with `count * components > maximum_proposals` returns `ProposalLimit` at once with zero work, as `sample_individual_feasible` does.
- Add `components::sample_individual_feasible_with` and `IndividualSamplingOptions`: `sample_design_space` (default false) proposes in the component domains instead of the sampling boxes; `maximum_evaluations_per_component` (default `None`) caps the membership rows of one component and stops it with `ProposalLimit`; `require_complete_component_partition` (default true) can accept a partial layout, whose uncovered columns stay NaN. A `base_sampler` replaces the uniform proposals; its output must be finite, of the requested shape, and inside the proposal box. `sample_individual_feasible` delegates with the defaults, and its results are bit-identical.
- Add `ComponentLayout::new_partial` and `ComponentLayout::require_complete`. Only `sample_individual_feasible_with` accepts a partial layout. Region initialization, shape sampling, trimming (also `component_strategies::trim_components_with_strategies`), leanness, optimization, batches, and purity (`estimate_solution_space_purity_with_sampling`) return `InvalidInput("component layout must cover every design variable")` for one. Serialized layouts, also the `component_layout` of `ComponentOptimizationResult`, gain the field `require_complete`.
- Result signal: corner proposals of `designopt-regions` with the complete orientation search now come in the DesignOptPy order (last coordinate fastest). Component trimming keeps the first of exactly tied proposals, so with corner regions it can select another corner among tied proposals than before. The trimmed regions, their measures, later iterations, and statuses of seeded component runs can change. No code of `designopt-sso` changed for this entry, and no existing test changed its expected result.
- Component runs pass `MeasureOptions::evaluation_batch_size` of `ComponentTrimmingOptions::measure` (new in `designopt-regions`) to every component estimate, as every other measure field. `ComponentSsoOptions::validate` and the component trimming strategies reject `Some(0)` before any model call, beside the zero sample count, as DesignOptPy rejects it when it builds `MeasureOptions`. The batch size bounds only the rows of each Monte Carlo batch, so measures, estimates, and seeded runs do not change. Result signal: none.

### Family variant scores, budgeted enumeration, and linear-program evidence agree with DesignOptPy (breaking)

- Add the variant-score inputs of the family layer: `CommonDesignOptions::variant_score_policy` and `variant_score_weights`, the same two fields of `FamilyOptimizationOptions`, and `VariantScorers { variant_good, variant_bad }` in the new field `CommonDesignExecution::variant_scorers` (defaults: geometric mean, Euclidean norm, unit weights, no callbacks; no change). Add `component_cumulative_score_with_policy` and `component_product_family_constraints_with_policy`; the plain functions keep their signatures. The policy reaches the solver objective, the membership inequality, the `Cumulative` retained-row ranking, the refinement comparison, the finder witness check, and the group coverage columns. A grouping or family call takes one weight per product variant, and each subset search, witness check, and coverage column uses the weights of its members, in member order. Membership alone still decides feasibility. A rule other than the default, weights, or a scorer with `use_variant_score` false, with a custom common-design score, or in a box-geometry family call is an input error before model work, as is a nested setting in `FamilyOptimizationOptions::common_design`. **Breaking:** a `CommonDesignExecution` literal without `..Default::default()` needs the new field.
- Add `enumerate_assignment_schemes(n_variants, order, evaluation_budget)` and `AssignmentEnumeration { schemes, complete, stop_reason, visited_states }`: every set partition with an optional budget of entered search states, the unit of `restricted_assignment_schemes`. A stopped run keeps the prefix of the `AssignmentIter` order and reports `EvaluationBudget`; `None` means no limit. Add `AssignmentOrder::as_str` and `from_name` with the exact names `by-groups` and `restricted-growth`.
- Add `LinearEqualities { matrix, rhs }` and `polyhedral_intersection_with_equalities(regions, bounds, rows, equalities, feasibility_tolerance)`; `polyhedral_intersection` keeps its signature and passes no equality rows. The equality rows hold exactly in every program and enter the certificate with unrestricted multipliers and the allowance `feasibility_tolerance` plus a rounding term, as the caller inequality rows. A program that the equality rows make infeasible gives `Undecided` without a point, and a constant equality row is dropped at an offset of exactly zero and gives `Undecided` otherwise. `PolyhedralEvidence` gains `equality_count`. The common-design search passes no equality rows, so its results do not change.
- Add `PolyhedralEvidence::minimax_point`: the point of the last solved program, mapped and clamped as the interior point, for every decision (equal to `point` for `Interior`; `None` without a program optimum). `point` keeps its meaning. **Breaking:** a `PolyhedralEvidence` literal needs the two new fields.
- Add `FamilyDiagnostics::pooled_rows` and `pooled_member_rows` (serde default 0): the rows that the retained-sample step of the common-design search scores, and those inside the exact bounds with a score at most zero, counted before the physical check. Grouping and family totals add the counts of each new search. Other counts do not change.
- Add `FamilyFinalStatus` (`feasible`, `certified-infeasible`, `search-miss`, `empty-family`, with `as_str` and `from_name`) and `FamilyOptimizationResult::final_status`: `Some` for the `Genetic` and `Custom` searches, `None` for the exhaustive search. The custom search reports the outcome of its selected assignment, as DesignOptPy does. The genetic search reports `feasible` when `best` is verified, `certified-infeasible` when every processed entry was certified infeasible, and `search-miss` otherwise; without a feasible assignment, DesignOptPy reports its selected assignment instead and can say `certified-infeasible` where this rule says `search-miss`. **Breaking:** a `FamilyOptimizationResult` literal needs the new field.
- Result signal: `optimize_product_family_with_execution` and `optimize_product_family_runs` with a `Genetic` or `Custom` search on component geometry with zero regions return an empty-family result (no candidate, no work, complete traversal, `empty-family`) instead of the input error "at least one component region is required". They check every input that needs no region first and run no model callback; the runs function still reports each run. The exhaustive search and box geometry keep the error.
- Result signal: the common-design search also checks the minimax point of an undecided linear-program test as a witness candidate, with the check of every witness (membership-signed score at most zero, exact bounds, physical residuals at most `feasibility_tolerance`), in both placements. A subset whose test is undecided and whose point passes becomes feasible (`LinearProgramWitness`) instead of a search miss, for example regions that touch along a plane, or caller rows that the physical check meets only within the tolerance. Grouping, commonality, and family results can change. A point that fails the check keeps the miss and the evidence; interior, empty, and inapplicable tests behave as before. The check costs at most one scored row and one physical call per undecided test.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Component trimming finds a repeated box or hull removal mask with a hash set instead of comparing it with every earlier mask. Selections and counts do not change.
- Box trimming counts the rows of all face moves of one target in two passes over the inside rows, and builds a row mask only for the selected face. Boxes, measures, measure calls, ties, pass counts and errors do not change. On 1500 rows in 8 dimensions with the default Full passes, one trim took 3.5 s instead of 7.2 s (median of 5 runs, release build).
- Result signal: with `ComponentCutRanking::ViableThenMeasure`, no custom rankers and no dynamic regions, the proposals of one target step share the pass geometry and the peer-component measures. Measures and selections do not change. `trial_regions`, `measure_requests`, `trial_measure_requests`, `candidates_evaluated` and `trimming_candidates` become smaller. In one measured case, trial regions fell from 9757 to 3570 and the trim took 7.7 s instead of 10.1 s.
- Result signal: component leanness skips a box or hull proposal whose removal mask repeats an earlier mask of the same target and component. Regions do not change. Leanness `candidates_evaluated`, `cuts_applied`, `shortcut_trials`, `rank_deficient_trials` and `unavailable_trials`, and the run totals `leanness_candidates` and `leanness_cuts`, can become smaller.
- Component trimming with exact proposal masks and the default count ranking derives the counts of each proposal from its mask. It builds the row masks only for a proposal that can become the selected one. Selections and counts do not change.
- Leanness selects the component columns once per call and copies no starting regions into its result template. Results do not change.
- Combined leanness decides exact-mask proposals on their masks: a safe proposal removes an unprotected member and no protected member. Results and counts do not change.
- Add `estimate_solution_space_purity_with_sampling`, which takes the `RegionSamplingOptions` of the component sampler. `estimate_solution_space_purity` keeps the default options and its results. A lower proposal cap stops an unsampleable component earlier. Another cap or batch size changes the seeded draws.
- Result signal: single-pass component trimming stores no exact-mask proposal lists, also with several orders. `proposals_generated` can grow when a later order reached an equal state by coincidence. Regions and statuses do not change.
- Component SSO moves the evaluated rows of an iteration into the last trimming data instead of copying them twice. Results do not change.
- Shape sampling builds only the shape row groups that the shape type reads, in one pass, and finds repeated rows with a set of row keys. Shape rows do not change.
- Result signal: an accepted hull cut whose membership came from its trial region keeps that region as its final update, because a hull update ignores the trial flag. `final_regions`, `candidates_evaluated` and `trimming_candidates` fall by one per such cut. Regions do not change.
- Box leanness tests one coordinate per trial bound when the bound stays inside the current interval, and tests every row otherwise. Lean boxes do not change.
- Hull trials and hull final updates in component trimming classify only the current component members. Labels do not change. With enabled region scoring, a scoring error that only a non-member row would raise no longer stops the trial.
- The exact-mask proposal store shares each proposal list and packs its keys with one bit per row. A lookup copies no list, and a stored list needs no member rows. Results and counts do not change.
- Replayed component passes store cut and record counts instead of copies, build no state that the replay replaces, share unchanged exact-mask regions, and count an anchor that the unanchored pass keeps to the end without rebuilding that pass. Results and counts do not change.
- Box SSO moves the last valid batch instead of copying it every iteration. Results do not change.
- Add `CommonDesignOptions::linear_program_placement` (`LinearProgramPlacement`). `BeforeScoreSearch` runs the linear-program intersection test before the score search, so a certified-empty subset skips the score search, its callbacks, and its random draws; a checked interior point becomes the witness and the solver start. The default `AfterScoreSearch` keeps the previous order. Result signal with the option: `scored_rows`, `classification_cells`, and `constraint_evaluations` fall for certified-empty subsets, whose `search`, `adapter_output`, and `evidence` become `None`; subsets without a pooled witness run one more linear program.
- Grouping, commonality validation, and family optimization store the empty core of a linear-program certificate: when the rows that carry the certificate come from fewer regions, that smaller subset is tested with its own common bounds and, when certified, stored as certified infeasible, so its supersets are pruned without a search. `PolyhedralEvidence::certificate_regions` lists these regions. Result signal: `subset_results` and `cache_entries` gain core subsets, `failed_superset_prunes` rises, `common_design_searches` and `linear_program_tests` change, and a pruned superset reports `ContainsCertifiedInfeasibleSubset`; a superset whose own search would have ended as a miss becomes certified infeasible.
- The Chebyshev program of `polyhedral_intersection` is solved by constraint generation above `max(2 f, 8)` rows: it starts from the box-face rows and adds the most violated rows until the point meets every row or a certificate of the solved rows passes. The decision is that of the full program. `PolyhedralEvidence` gains `active_rows` and `program_solves`; `program_status` is the status of the last solve. Result signal: the interior point (witness design) can differ when several points are optimal, and an `Undecided` result can become decided.
- The Chebyshev program uses `t = -s` and minimizes `-t`, so the simplex starts at a feasible point and skips its feasibility phase. Result signal: pivot order and rounding change, so the interior point (witness design) can differ.
- `random_compatible_groups` calls the physical filter by member-count level, from the highest down, and stops at the first level with a passing row. Groups, witnesses, and scores are unchanged for a deterministic filter. Result signal: `constraint_evaluations` decreases, and the filter no longer sees rows of lower member counts.
- Add `GroupingOptions::reuse_search_misses` and `FamilyOptimizationOptions::reuse_search_misses` (default false). When enabled, a repeated subset or assignment that ended as a search miss reuses its first answer as a cache hit. This removes retries that can succeed with random methods, a caller optimizer or finder, or stateful callbacks, so it reduces search thoroughness.
- Family assignment solves reuse the coverage score, membership, and physical residuals of each group block when the solver asks again for the same block values; `FamilyOptimizationOptions::reuse_group_evaluations` (default true) turns this off for a physical callback whose repeated calls differ. Group memberships and region lists are built once per assignment. Result signal: `classification_cells` and `constraint_evaluations` decrease, and a stateful physical callback sees fewer calls. The start and proposal checks drop the memo first, so they observe the regions and the physical callback again.
- The common-design search tests the physical constraint on pooled witnesses in ascending rank order and stops at the first passing row; the selected witness is unchanged for a deterministic callback. Result signal: `constraint_evaluations` decreases, and errors of unvisited rows do not surface.
- The common-design search classifies each solver point once and reuses the classification and the signed score for the objective, residual, and membership requests at the same point (the latest `2 d + 2` points). Result signal: `classification_cells` and `scored_rows` decrease, and a custom score runs once per solver point. The start and proposal checks clear the memo first, so they classify and score again.
- Compensation removes duplicate starts and duplicate stored designs with a hash set instead of a quadratic scan, and a finite `maximum_closest` selects its nearest stored designs without sorting every distance. Outputs are unchanged.
- Compensation looks up the evaluated B-space points of an A-space row with a hash map instead of a linear scan. Outputs are unchanged.
- Grouping and family calls keep the classification of each block of retained rows and known designs in each native region, and every subset search reuses it; searches with a dynamic region classify again. Subset searches no longer copy `CommonDesignOptions`, and family preparation copies it once per assignment. Result signal: `classification_cells` decreases.
- The native sequential quadratic programming path of family subproblems reuses its width-probe residuals for the solver's first residual request at the start; the request is still counted. Result signal: one residual callback fewer per solve (`constraint_evaluations`, `classification_cells`).
- A repeated search of a subset that ended as a search miss reuses its stored linear-program evidence inside one grouping or family call; the new `FamilyDiagnostics::linear_program_reuses` counts it. Result signal: `linear_program_tests` decreases for repeated missed subsets.
- Add `LinearProgramPlacement::WitnessBeforeScoreSearch`: a checked Chebyshev-center witness ends the common-design search without the score search; the score search remains the fallback for undecided tests and failed checks. It reduces search thoroughness: witness designs, scores, reasons, and later solver starts change.
- The Chebyshev program has variables only for free coordinates. Result signal: pivot order and rounding can change the interior point.
- A nearest-neighbor compensation path with several starts and a built-in metric computes each pair distance once and reuses it for every start (table of at most 2^22 cells). Paths are unchanged; a custom distance callback is still called for every request.
- Equalized-case detection of batch case limits groups the cases by executed options before comparing declared options. Diagnostics are unchanged.
- Restricted assignment enumeration and `AssignmentIter::restricted` test partial groups with a prefix tree of the allowed patterns, and the iterator tests each prefix once per search state. Assignments and `visited_states` are unchanged.
- Lazy exhaustive family traversal keeps only the summary of each answer instead of a second copy of the candidate, and moves each candidate into `candidates`. Outputs are unchanged.
- `box_commonality` projects each product box once per component and intersects the stored projections for each pattern. Outputs are unchanged.
- Component trimming and leanness build one `PreparedTrimmingTrials` value per target and component, so the hull trials of a target share their label-independent work. No result signal changes. Measured on the component_hull_4d settings (5 seeds): 4 to 7 percent less time.
- Box trimming keeps the face moves of each trimming state and the statistics of each examined face when anchored passes can run. The key is the inside flags, the bit patterns of the box bounds, and the target. A repeated state, which is about half of the states in Full mode (49 to 64 percent measured), needs no pass over its inside rows, and each face is measured at most once per state. The store keeps states up to an estimated 32 MiB and then computes new states without keeping them. No result signal changes. A custom measure receives fewer calls, still an ordered subsequence of the calls without the store. Measured with box SSO, 300 samples, Full mode: 2.3 s to 1.1 s in six coordinates and 1.3 s to 0.7 s in four coordinates; about 11 percent less in Reduced mode.
- Add `CompensationOptions::batch_start_evaluation` (default `false`). With `do_not_optimize_if_initial_is_valid = false` it evaluates all starts of one A-space row in one base-evaluator call. This requires a row-independent base evaluator. Selected designs and `number_of_evaluations` stay the same. A failing call charges all its rows.
- The compensation path and nearby-start searches request distances in batches (one query against a matrix of candidate rows). Paths, starts, and results are bit-identical.
- Add the provided method `CompensationDistance::distance_batch(query, candidates)`. Its default calls `distance` once per candidate row, in row order, so existing pair metrics see the same calls. Override it to answer one distance request in one call.
- Result signal: `read_batch_cases` decodes only the selected workbook sheet. An unused sheet that fails only in the decode stage (per-sheet dimensions, total decoded cells, retained text, or a parse error) no longer blocks the read. The file-level preflight still checks every entry.
- Add `ComponentTrimmingOptions::workers` (default `WorkerCount::ONE`, the serial search; not serialized). More than one worker runs the hull trials of one target on scoped threads, in component trimming and in leanness: the refit of each distinct proposal mask and the membership of the rows. It applies to convex hulls without a custom cut ranker and without `fast_trial_membership`. The serial loop still counts, ranks and selects in proposal order, so regions, memberships, counts, statuses and records are the same for every worker count. Only `TrimmingTimings.rank` and the leanness time change. designopt-bridge and the Python binding: `trimming_options` accepts `workers`.
- Add `TrimOptions::workers` (default `WorkerCount::ONE`, the serial search; not serialized), `trim_box_with_sync_measure`, the `SyncBoxMeasure` type (`Fn + Sync`), and the constant `PARALLEL_BOX_WORK`. With `TrimmingPasses::Full` and more than one worker, the anchored passes run on scoped threads after the unanchored passes. The box, its measure, `passes_completed`, `search_complete`, `residual_exclusions` and the first error are the same for every worker count. The passes share the state store behind a lock, so the number of measure calls can differ. `trim_box` and the box workflow with the built-in measure use this path. `trim_box_with_measure` and a custom `BoxSsoCallbacks.measure` stay on the calling thread and return an input error for more than one worker. Single and Reduced modes stay serial. designopt-bridge and the Python binding: box `trim_options` accepts `workers`.
- Add `batch::run_batch_parallel`, `batch::run_batch_box_parallel`, and `batch::run_batch_components_parallel`. These collecting runners run independent batch cases on up to `workers: WorkerCount` threads. Use `WorkerCount::ONE` for the serial loop on the calling thread. They take an `Fn + Sync` runner or an evaluator factory `Fn() -> E + Sync`, which gives one new evaluator per case. They return the runs in case order or the first case failure in case order. The SSO runners return the new record `CollectedBatchRuns`, with the same `limit_diagnostics` as `BatchRuns`.
- `run_batch_components_parallel` needs native initial regions: a dynamic region is an input error. Every run is metrics-only (`optimization_result` is `None`), because complete component results hold regions that cannot move between threads.
- The streaming runners `iter_batch`, `run_batch`, `iter_batch_box`, and `iter_batch_components` keep their behavior.
- Add `family::optimize_box_product_family_parallel`. It solves the assignments of an exhaustive box-family traversal on up to `FamilyOptimizationOptions::workers` threads. It takes thread-safe models: `ParallelFamilyCost`, `ParallelVariantConstraint`, and a `ParallelFamilyExecution` with prepared assignments, a `FamilyOptimizerFactory` (one new optimizer per solve), and a `ParallelFamilyConstraint`. For deterministic models, the result equals that of `optimize_product_family_with_execution` with box geometry, for any worker count, and the error is the first failure in traversal order. After a failure, the other solves of the same chunk of up to 1024 entries still run and their results are dropped, so a thread-safe model can see more calls on an error path. Component geometry, the genetic search, and cancellation are not supported.
- Add `FamilyOptimizationOptions::workers` (default `WorkerCount::ONE`). The family functions with mutable callbacks reject a value above one with an input error.
- Add `FamilyOptimizationOptions::assignment_streams` (default `AssignmentStreams::Shared`, the present behavior). `AssignmentStreams::PerAssignment { seed }` gives requested entry k its own ChaCha8 stream `item_stream(seed, k)`. Each solve then depends on its position only. This is a random-stream option: seeded results of differential evolution, of custom optimizers, and of component group searches differ from those of the shared stream. Sequential quadratic programming and coordinate polling draw nothing, so their results stay the same.
- The parallel function needs `PerAssignment` when a solve can draw (differential evolution, or a custom optimizer), because it has no shared generator.
- Added `ComponentSsoOptions::maximum_reused_samples` (default `None`, no cap). With `Some(k)` and `reuse_previous_samples`, consolidation keeps only the newest `k` reused rows before it appends each batch. Tradeoff (solution quality): fewer reused rows give each cut less evidence, so the regions, `reused_samples` and other record counts, and the final status can differ from an uncapped run. The random stream does not change.
- With `apply_leanness = Always`, the built-in trimmer, and `retain_trimming = false`, a component iteration no longer measures the trimmed regions before leanness. It measures them only when the lean regions have no available measure. Default settings give the same regions, measures, and statuses. Result signal: the trim's measure request disappears, so `ComponentStrategyWork::measure_requests` in `trimming_strategy_work` (recorded with custom rankers) drops by one per component and trim, and dynamic providers receive fewer measure calls.
- Result signal: when only the trimmed regions exceed a membership-row cap (`MeasureOptions::maximum_membership_rows`) or a dynamic region of the trim has no available measure, the iteration now accepts the measurable lean regions where it rejected the trim before. The trimming status, `geometry_status`, and the regions can then differ. A retained trim record (`retain_trimming = true`) keeps its measure and the earlier order.
- `label_evaluation_with_policy` no longer takes the `physical` policy and `physical_weights`. `label_evaluation_with_callbacks` takes the performance scorers `performance_good` and `performance_bad` instead of `LabelScorers`. Physical labels come from `label_deficits`, and labels do not change.
- Result signal: labeling no longer raises an error for an invalid physical weight, an unrepresentable physical score (an overflowing violation norm or an unrepresentable geometric margin), or a failing or invalid custom physical scorer. Compensation scoring keeps its full scorer set.
- Remove `BoxSsoOptions::physical_scoring`, `BoxSsoOptions::physical_weights`, `ComponentSsoOptions::physical_scoring`, and `ComponentSsoOptions::physical_weights`, without an alias. A box or component run labels physical rows by deficit signs only, so these fields changed no output. `validate` checks only the performance weights. `BoxSsoCallbacks.scorers` and `ComponentSsoCallbacks.scorers` are the new `PerformanceScorers` (`performance_good`, `performance_bad`); `LabelScorers` keeps its four callbacks for compensation scoring and `ScoreThresholdDecision::select_with_scorers`. Run results do not change. Result signal: an invalid physical weight no longer raises an input error in these options, and serialized options (for example `BoxOptimizationResult::options`) no longer hold the two fields. Deserialization of `BoxSsoOptions` rejects unknown fields, so a serialized record that still names a removed field, such as the native configuration JSON of an X-Ray workbook, is an input error.
- Added `FamilyContinuousOptimizer::is_repeatable` (provided, default false): true declares that the optimizer draws nothing from its generator and keeps no state between calls.
- Added `family::optimize_product_family_runs`. It requires repeatable solves: differential evolution and a custom optimizer that does not declare `is_repeatable` are input errors, in the assignment solve and, with component geometry and `check_score_optimization`, in the group score search, because a reused answer of a drawing solve would change later GA decisions. It runs several genetic family searches of one component in one call and shares a call-local memo of solved assignments. Each run keeps its own generator, budget, subset memo, and result, and lists every conclusive assignment it requested in `assignment_results`. The single-run functions are unchanged. Result signal (against separate calls): later runs report fewer `assignment_evaluations`, more `cache_hits`, fewer `subset_results`, and a smaller `elapsed_seconds`. With deterministic, draw-free solves, the decisions and costs are those of separate calls.
- Consolidation reuses the exact native measures of the accepted regions as `measures_before` instead of measuring the same regions again. Monte Carlo and dynamic measures are still requested. Outputs are bit-identical.
- Added `FamilyOptimizationOptions::reuse_evaluated_costs` (default `true`). The start and proposal checks of each family assignment solve now take the cost of their design from the costs that the same solve already evaluated at the same design bits. They no longer call the cost function again for these designs. The feasibility test of each check (bounds, membership and physical residuals) still evaluates its callbacks again. Each check request still counts in `maximum_evaluations`, so checked designs, costs, evidence, statuses, evaluations and terminations do not change for a deterministic cost. Result signal: `FamilyDiagnostics::objective_evaluations` and the cost callback calls drop by up to two per assignment solve. Set `false` for a cost that can change between calls; the checks are then fully independent of the solver observations, as before. The memo holds d + 1 numbers per cost request of a solve. The common-design search keeps fully independent checks.
- Add `trim_box_until(samples, viable, orders, candidate, options, stop)`. It runs the search of `trim_box` and calls the `Fn() -> bool + Sync` predicate `stop` at the start of every logical pass. It returns `Ok(None)`, with no box, when `stop` returns true. With several workers, the first stop or error in pass order wins, as in the serial search. A never-true predicate gives the result of `trim_box`. Existing trim functions are unchanged.
- Docs only: run_batch_components_parallel documents the owner-thread reason for rejecting dynamic regions. Behavior and messages are unchanged.

### Family searches keep a checked design at their evaluation allowance (result signal)

- A family subproblem with `ContinuousSearchOptions::maximum_evaluations` stops its search two evaluations early. The native
  SQP and bounded searches receive that smaller allowance, so they return their own best design. The checks of the start and
  the proposal use the two reserved evaluations, also after the search reached its share. Before, a search that used the
  whole allowance skipped both checks and returned no design, even when it had found a valid one. Assignment costs, common
  designs, outcomes (`Feasible` instead of `SearchMiss`), and reasons can change at a finite allowance. The termination stays
  `EvaluationLimit`. An allowance of one now checks the start instead of starting a search.

### Linear-program commonality test (result signal)

- `find_common_design` runs a linear-program intersection test as the last step when no witness was found and every
  region is planar or a box (`CommonDesignOptions::check_with_linear_program`, default true). It returns the Chebyshev center,
  which is checked like every other witness (`CommonDesignReason::LinearProgramWitness`), or a Farkas certificate checked in
  original units with rounding allowances, which gives `CertifiedInfeasible` (`CertifiedEmptyLinearProgram`).
  Grouping and family searches treat that outcome as certified emptiness: they cache it and prune supersets.
- Add `polyhedral_intersection`, `LinearInequalities`, `PolyhedralOutcome`, and `PolyhedralEvidence`, the option
  `physical_linear_rows` (an outer linear description of the physical constraint), `CommonDesignResult::linear_program`,
  and `FamilyDiagnostics::linear_program_tests`.
- Theory: thin overlaps hold no retained sample and a local score search can stall on them; disjoint regions with
  overlapping boxes were never proved empty, because only empty common bounds proved failure.
- Result signal: groups that ended as a search miss can now be feasible or certified infeasible. Groups that the numerical
  search already decided keep their witnesses. `check_with_linear_program = false` gives the earlier search.

### Leanness applies exact-mask cuts in one combined update

- Leanness takes the membership of planar components, and of corner components with zero detach tolerance, from their proposal
  masks during the exclusions. After the last exclusion, one update applies all accepted cuts of such a component to its starting region.
  A check requires that the update is available and that the starting members inside it are exactly the rows that the masks keep.
  If a check fails, leanness repeats the exclusions with one update per exclusion and returns that result. Boxes, hulls,
  and runs with retained cut diagnostics keep one update per exclusion.
- Theory: the region of a cut set is the envelope intersected with the side that each cut keeps, so one combined update gives
  the region of the last per-exclusion update. The proposals of these classes do not depend on the region's current cuts.
- New diagnostics: `combined_updates`, `per_removal_updates`, and `combined_update_fallbacks` in `ComponentLeannessResult`;
  `leanness_combined_updates`, `leanness_per_removal_updates`, and `leanness_combined_update_fallbacks` (None when leanness
  did not run) in `ComponentIterationRecord` and, as run totals, in `ComponentOptimizationResult`.
- Regions, labels, measures, and statuses do not change. `candidates_evaluated` and `leanness_candidates` count fewer
  constructions, because each exact-mask component needs one update. No speed ratio was measured.

### Exact-mask proposal store keeps only reusable entries

- Component trimming stores an exact-mask proposal only during the unanchored pass of each order, so the store holds at most
  one entry per order, target, and component. Every pass still looks entries up. Before, every pass stored every proposal.
- Measurement (counters added only for the measurement): in the `designopt-sso` tests and the tutorial 09 lesson, 25 proposals
  were reused, and each came from an entry of an unanchored pass. Most came from the second order's unanchored pass.
  No anchored-pass entry was reused. Results do not change. `proposals_generated` changes only if an anchored-pass entry would have been reused.

### Purity validation draws inside each region (breaking; result signal)

- `estimate_solution_space_purity(evaluator, region, sample_count, rng)` draws every row inside the region and evaluates every draw.
  A box draws directly. A component product draws inside each component region with `sample_region` and the default sampler
  options, one component at a time, and assembles full designs through the layout. The `sampling_box` parameter is removed.
- `SolutionSpacePurityEstimate` loses `in_region_count` and gains `proposal_count` and `sampling_termination`.
  A component region that the sampler cannot fill gives `draw_count = 0`, no evaluation, and no purity or interval.
  The interval comes from `designopt_regions::wilson_interval`, so a full acceptance has the upper bound exactly 1.
- Theory: draws from a box around a planar or corner region put only a share of the rows inside, and that share falls with the
  dimension and differs between methods. Draws inside the region give every method all its draws.
  Limits: purity is a volume fraction, so a thin bad boundary layer gets few draws, and the interval assumes independent uniform draws.
- Result signal: validation records, counts, and printed purities change.
- Label-only membership calls (`inside_labels`) replace `classify(...).is_inside` in component trimming, leanness, and
  membership. Labels do not change.

### Batch-table cells mean the same in DesignOptPy and DesignOptRs

- `number_samples` accepts a schedule vector, such as `[2 4]` or `{2,4}`, with the DesignOptPy meaning. A phase without its
  own `exploration_samples` or `consolidation_samples` uses the vector, indexed by the phase iteration, and repeats its last
  entry. Box cases copy the vector into each empty phase schedule and set `number_samples` to its first entry. Component cases
  store it in `sample_schedule`. Before, a vector was an error. A scalar `number_samples` now also clears a `sample_schedule`
  of the fixed component options, so the scalar applies as in DesignOptPy. Before, the fixed schedule silently kept precedence.
- `growth_adaptation` `[]` selects the default `volume` policy, as `None` does in DesignOptPy. Before, `[]` was an error.
  The column now has the same meaning in both readers.
- **Breaking:** Inside `candidate_sampler_options`, `maximum_batches` must be a finite positive integer, as in DesignOptPy.
  `Inf` and `[]` now fail; before, they removed the batch cap. `0` now fails before model work; before, the run stopped with
  `work-limit` at the first sampler call. `maximum_refill_batch_size` keeps `Inf` and `[]` as no cap.
- `maximum_sampler_evaluations` `0` in a table now fails before model work, as in DesignOptPy. Before, the run stopped with
  `work-limit` at the first sampler call.
- **Breaking:** When the fixed options remove the shape rows of a phase, a shape type column without
  `use_shape_samples_<phase>` no longer turns the rows back on. A type applies only while the rows are on, as in DesignOptPy.
  Before, a type column alone turned removed shape rows on.
- Component `minimum_padding` and `maximum_padding` `[]` mean no padding limit, as in DesignOptPy. They now also set the
  scalar `minimum_padding` field to 0 and `maximum_padding` to `None`. Before, `[]` fell back to a scalar limit of the fixed
  options. Tables read with default fixed options do not change.
- A box phase schedule, such as `exploration_samples`, rejects the empty cell `{}`, as DesignOptPy does. `[]` stays the
  form for no schedule. Before, `{}` silently cleared the schedule.
- Add `batch::prepare_box_options`, which applies one configuration over fixed box options, and
  `batch::name_value_configuration`, which turns a name-value cell into a configuration. `prepare_box_batch_cases` and the
  X-Ray `optimization_options` cell use them, so a box column means the same in both.

### Batch tables use the option names (breaking)

- Batch-table columns are the option names of DesignOptPy, such as `number_samples`, `maximum_function_evaluations`, and
  `requirement_space`, compared exactly. The identifier headers are `id` and `reference_id`, and `write_batch_cases` writes them.
  The earlier names, such as `NumberSamplesPerIteration` and `ID`, are unknown columns now. No alias keeps them.
- `SaveIterationData` is removed. One Boolean `save_*` column requests each array, and there is no `all` shortcut.
  Several columns can set one Rust field (`save_labels`, `retain_evaluations`, `retain_regions`). The field is true when at least
  one nonblank column of its group is true, false when every nonblank one is false, and inherited when all are blank.
  `save_evaluation_metadata`, `save_sampling_box_before_trim`, and `save_sampling_box_after_trim` accept only false or blank,
  because Rust results do not hold those arrays. Before, the reader dropped such requests silently.
- `TrimmingOperationOptions`, `TrimmingOrderOptions`, and `CandidateSpaceSamplingOptions` are removed. The direct columns
  `trimming_passes`, `trimming_slack` (box), `maximum_trimming_passes`, `trimming_order`, and `maximum_sampler_evaluations`
  (component) replace them. The component cell `candidate_sampler_options` takes only `maximum_batches` and `maximum_refill_batch_size`.
- The new component column `save_trimming_diagnostics` sets `trimming.retain_diagnostics`.
- A name-value cell also accepts rows of two entries, `{'a',1;'b',2}`. A later repeated name replaces the earlier one.
- The reader checks every column name before it reads a value. An unknown column with only blank cells now fails. Before, it passed.
- `shape_type` overrides `shape_type_exploration` and `shape_type_consolidation` in every column order, and `[]` in `shape_type`
  means no override. Before, a phase column won because it sorted later. Only cases that set both kinds of column change.

### Rank-deficient hull trials are rejected

- Trimming and leanness reject a hull proposal trial whose inside rows cannot span a full-dimensional hull, and count it in
  `rank_deficient_trials` (`ComponentTrimResult`, `ComponentLeannessResult`) and in `trimming_rank_deficient_trials` and
  `leanness_rank_deficient_trials` (`ComponentIterationRecord`). Such a trial records no unavailable status, so the search
  stays complete. Before, it added to `unavailable_trials`, made the search incomplete, and gave `GeometryUnavailable`.
- The rule applies to trials that rank a proposal. Proposal generation, evidence refresh, and the update of a selected
  proposal keep their failures. A `Degenerate` failure on full-rank rows, such as a construction tolerance, stays unavailable.
- The counts count executed trial attempts, as `shortcut_trials` does. Trimming skips a repeated retained mask before its trial, so the repeat adds to no count; a custom cut ranker turns that skip off. Leanness does not skip repeated masks, so each repeated leanness trial counts.
- Five seeds of the `component_hull_4d` settings (release, median of four runs): the 7, 6, 3, 3, and 3 unavailable trials of
  seeds 0 to 4 are all rank-deficient. All trims are now complete. Seed 1 ends with `IterationLimit` instead of
  `GeometryUnavailable`. Final measures and `trimming_candidates` are bit-identical. The five-seed time changed by a factor of 0.96, within noise.

### Hull trial shortcuts become one option

- Component trimming and leanness use hull trial shortcuts only with `HullRegionOptions::fast_trial_membership`, which is
  false by default. Without it, an unavailable preliminary fit drops its proposal and makes the search incomplete.
- Add `shortcut_trials` to `ComponentTrimResult` and `ComponentLeannessResult`, and `trimming_shortcut_trials` and
  `leanness_shortcut_trials` to `ComponentIterationRecord`. They count trials whose hull membership came from a shortcut.
  A complete search with a positive count relies on the shortcuts.
- `trial_regions` and leanness `candidates_evaluated` count a single-fit shortcut as one construction and a guarded
  shortcut as none. With the exact default, a failed hull trial now counts as an attempted construction, so
  `trimming_candidates` can be a few higher than before on the same run (807 to 812 on one benchmark iteration).
  The seeded `component_hull_4d` regions, measures, and statuses are unchanged.

### Component trimming performance

- Box and hull trimming skips a proposal whose retained rows equal those of an earlier proposal for the same target and component.
  Such a trial refits the same rows, so it has the same membership and built-in rank, and an exact tie keeps the earlier proposal.
  The selected cuts, regions, and evaluated rows do not change. `candidates_evaluated`, `trimming_candidates`, and `trial_regions` count fewer trials, because fewer trials run.
  A custom cut ranker still ranks every proposal. On the `component_hull_4d` benchmark, about 60 percent of the hull trials were such repeats.
- Sample counts of a proposal use one pass over the rows, and a proposal counts its rows once instead of twice.
- With the planar proposal change of `designopt-regions`, the benchmark medians fell to 0.38 times (`component_hull_4d`), 0.25 times (`component_planar_8d`), and 0.19 times (`component_box_4d_large`) their former values. The seeded regions and evaluated rows are the same.

### Agreement with DesignOptPy

- An exhausted region sampler stops the run with `work-limit`, charges the attempted work, keeps the last accepted regions, and runs final leanness. Before, the run ended with an error. `sample_individual_feasible` reports the limit in `termination`.
- The sampler batch cap counts per component, and it does not apply to fresh padding or shape fillers.
- A dropped proposal sets `search_complete=false`, blocks convergence, and appears in the run status. Iteration leanness still runs, because the regions and the evidence stay valid. `ComponentTrimStatus::GeometryUnavailable` now also covers this case.
- A trimmed or leaner region without an available measure keeps the last accepted regions, and the run continues with an incomplete trim. An unavailable final product measure is `None`. Before, each ended the run with an error.
- `BoxMeasure` takes `Option<f64>`. A lean box without rows has `None`, the default measure is then unweighted, and a custom measure receives `None`.
- An invalid consolidation batch records its own measure before the trim, and the accepted measure after the rollback.
- Genetic assignment search: mutation `1 / variants` by default, `crossover_fraction` 0.8, two children per parent pair, field `generations`, and the stall rule of Python. The stall test runs after each generation, and any improvement updates the best cost. Seeded genetic results change.
- `increase_binary_cardinality` returns patterns in descending order, so a budget stop tests the same patterns as DesignOptPy.
- Batch case identifiers compare exactly.
- A batch table has one schema, compared exactly, and an unknown column is an error. Rust dotted paths no longer work as columns. The section "Batch tables use the option names" describes the current names.
- `Inf` on a cap means no limit. The text `none` no longer clears a field; `[]` does.
- Requirement spaces are exactly `Omega0` to `Omega3` in every serialized and parsed form. The lowercase names no longer parse.
- Batch metrics hold the per-iteration series of DesignOptPy, normalized by the configured domain measure, and component metrics keep their per-component uncertainty. `BoxOptimizationResult` adds `domain_measure`. Iteration records add `number_good` and `number_physically_feasible`, and box records add the interval sizes.
- A non-finite box or domain measure in postprocessing keeps the completed run, and the metric is `None`. `final_box_volume` is now optional.
- A callback stop stays a stop when final leanness is incomplete.

- Convert `CommonDesignResult.reason`, `SubproblemEvidence.reason`, `FamilyDiagnostics.requested_method`, `.selected_method`, and compensation `status` and `solver_status` to enums. A family without regions now has no selected method.
- Serialize every option and result enum with `kebab-case`. Batch tables take the same names, for example `never`.

- Remove the model-work ledger: `model_work`, `ModelWorkContext`, `ModelWorkPolicy`, `WorkEvaluator`, `LeafEvaluator`, `evaluate_with_work`, and `optimize_box_with_work`.
  Evaluators are plain `DesignEvaluator` values. Budgets of designs are the only caps. Evaluators report row counts as metadata.
- Remove `ComponentStrategyLimits`, the membership admission records, `ComponentTrimmingOptions::maximum_candidates`, and the classification-row fields of `ComponentTrimResult`.
- Component trimming defaults to `Reduced`, as DesignOptPy does. This can select other regions than `Full`.
- One search serves `trim_components` and the custom strategies. Planar and corner proposals rank from masks when detachment is zero.
  Accepted cuts of the selected pass apply once with `trial=false`, with a membership check. One trim adds one to the redundancy counter, so detailed proofs now run. Results can change.
- Refresh regions before the search with an update that keeps evidence. Corner anchors and earlier extrema now reach the next shape rows.
- A cut that removes the last viable row stays usable: the ranking decides, and the workflow reports `no-valid-sample`.
- An unavailable trial drops only its proposal. The trim stays in use. `unavailable_trials` and `geometry_status` record the event.
- Remove `ComponentTrimStatus::NoViableEvidence`.
- The default sampler limit is 1000 batches per component and no proposal cap.
- Add independent `leanness_ordering` callbacks with ascending scores by default. It takes one order. `ordering` now controls trimming only.
- Add `geometry_change` to `ComponentSsoCallbacks`, and `optimize_components_from_box` for a numeric seed. A numeric seed cannot converge in its first accepted batch.
- Component leanness receives evaluated rows only. `reuse_previous_samples` starts from the last accepted exploration rows.
- Remove `ComponentPhasePolicy`, `ComponentGrowthPolicy`, `ComponentSsoOptions::native`, and `stop_on_pure_consolidation`.
- Multi-fidelity defaults to `TrustLowFidelity`, as DesignOptPy does. Fewer rows reach high fidelity, and physical labels of unselected rows can change.
- A compensation incumbent changes only for a start or a verified refinement. A solver trial point can no longer be selected.
  Noisy mode evaluates each refinement again before it competes, and it adds no final evaluation.
- Remove `CompensationSearchOptions`, `CoordinateCompensationOptimizer`, and the `options` argument of `CompensationOptimizer::optimize`.
- Rename `CompensationCandidate::satisfying` to `valid`. Add `termination`, `attempted_starts`, `attempted_refinements`, `skipped_starts`, and `skipped_refinements` to each row.
  Remove `number_initial_evaluations`, `final_evaluation_source`, `search_policy`, `optimizer`, and the options text of solver evidence.
- `iter_batch_box` and `iter_batch_components` return `BatchRuns`, which holds the limit diagnostics.
  Component batch tables accept ranking weights and scoring policies.
- Genetic assignment search defaults to population 10 and tournaments of 2. Add `elite_count`, `stall_generations`, and `function_tolerance`.
- Remove `maximum_classification_cells`, `maximum_objective_evaluations`, and `FamilyTermination::ClassificationLimit`, which have no reference. `ContinuousSearchOptions::maximum_evaluations` stays: it is a budget of designs.
- Remove `CommonDesignResult::certificate`, which repeated `reason`.
- Option checks accept equal purity bounds, and the target and upper purity limits apply only under adaptive growth.
- Geometry-incomplete is appended to the reasons, and the status is computed separately.
- Box workflow: a batch without a rejected row calls no custom trimmer, and scores may be negative infinity.

- Correct component-local exclusion ranking. A cut receives credit only for rejected rows inside that component before the cut.
  Previously outside rows no longer improve its rank. Seeded component searches can select different geometry.
- Use only `score-ascending`, `score-descending`, `score-ascending-then-descending`, and `random` for trimming orders.
  The Rust variants and serialized names use the same terms. Retired spellings have no aliases.
- Report `geometry-incomplete` when the last attempted nonfixed exploration convergence comparison was unavailable.
  Stronger reasons retain priority. Fixed-iteration diagnostics alone do not add this reason.
- Replay safe native anchored component passes from the unanchored prefix. Reuse exact planar/corner proposals with equal state and masks.
  Custom providers, custom rankers, and capped strategy schedules retain their complete calls. Logical pass counts remain unchanged.
  Physical constructions and membership work count only operations that actually ran. Prefixes share unchanged regions within the call.
- Separate exact-membership helper requests, successfully returned rows, and confirmed scored-classification calls from construction counts.
  These coordinator counters remain available without detailed diagnostics. Opaque callback-internal work remains unobserved.
- Pool advanced shape complements for uncapped built-in native sampling. Only needed complement components receive draws.
  Custom, dynamic-provider, and capped routes retain their calls. This changes random draws and can change later seeded geometry.
- Rank eligible convex-hull trials with the region's guarded exact-membership helper under the same geometry policy.
  Admit its construction and classification cost before execution. Every selected helper result receives a complete final update.
- Rename compensation controls to `do_not_optimize_if_initial_is_valid` and `include_invalid_in_closest`.
  Add optional `retention.base_evaluations` and verified `base_evaluation_records_optimization` without extra model calls.
- Retain the native explicit model-work API and the `Full` component-search default. DesignOptPy now omits its ledger and defaults to `Reduced`.
  These native capabilities remain deliberate differences. No speedup is claimed without runtime measurements.

- Add exact `as_str` and `from_name` workflow names for requirement spaces, trimming passes/order, leanness, and growth adaptation.
  Share their mappings across adapters without changing search defaults or archive formats.

- Resume anchored box passes at their first divergence from the unanchored search.
  Retain full search, first-tie order, logical pass caps, completeness, and residual evidence.
  Deterministic custom measures receive an ordered subsequence of previous calls.
- Rank concrete box proposals with exact membership and build full selected updates with merged evidence.
  Retain applied-component metadata independently of cut history. Count actual constructions and membership work.
  A fixed construction cap can admit more search after this change.
- Add independent component propose/rank/apply timing summaries and separate box order/trim/leanness/measure stages.
  Preserve unavailable custom timing as `None` and provide native summaries with detailed history disabled.
- Reuse checked deficit-conversion settings in prediction groups without weakening native arithmetic checks.

### Final family result decisions

- Support default box-only family cost solves with genuinely empty nonlinear channels.
  Keep native SQP, physical bounds, and independent qualification without adding a dummy residual.
- Apply declared product domains and authoritative membership signs. Independently verify starts and final proposals.
- Retain call-local conclusive memo summaries, requested assignment/state counts, corrected clique/frontier traversal,
  and physical random coverage without persistent public caches or collector item caps.
- Preserve executed batch options and optional SSO measures with metrics-only retention.

### Termination and measured evidence

- Separate primary termination from all applicable stop facts and retained useful evidence.
  Replace generic convergence and invalid-consolidation variants without aliases.
- Report NotRun before WorkLimit when preflight refusal prevents every evaluated row.
- Route unavailable capped component leanness measures through incomplete geometry results with measure=None.
- Retain optional compensation feasibility, qualified and nominal solver stops, and elapsed time.
- Retain growth rollback/adaptation/skip reasons and optional geometry change.
  Make expensive geometry-change retention explicit and preserve unavailable measures.
- Add independent conditional purity estimates with actual draw/evaluation counts and Wilson intervals.
  Add reference-box weighted-volume measurement.
- Screen independent prediction ranges and retain skipped-row validity.
  Default compensation witness normalization on and retained-design count uncapped.

### Family and batch decisions

- Use one physical feasibility tolerance and native SQP refinement for common designs.
  Qualify returned designs against exact bounds/membership and original residual evidence.
- Add whole-family callbacks, restricted enumeration, and explicit search completion.
  Remove the family solve cache and score-grouping interface without aliases.
- Add common batch case limits, resolved executed options, and changed/equalized-case diagnostics.

### Added

- Independent component whole-trimmer and cut/component/pass ranking callbacks with lazy per-trial measure observations.
- Counted mandatory strategy-output validation, separate optional opaque work, and explicit unknown/incomplete completion evidence.
- Component strategy work retained without iteration history, plus reuse of qualified unchanged-output measurements.

- Explicit empty, bounded, and unbounded certified family intersections with optional grouping bounds and proposal-support evidence.
- Frozen component batch metadata exports retain registry dependencies without exporting executable callbacks or claiming portable restoration.
- Explicit weighted volume and minimum-length box measures with positive scalar or per-axis weights.
  Apply volume exponents and interval divisors before aggregation.
- Prepare per-assignment family bounds and starts, with controlled caller continuous optimizers and independently verified final evidence.
- Native CSV/XLSX batch configuration input/output with shared bounded literals, fixed-option inheritance, and typed box/component preparation.
- Supplied, pooled, and mutable callback compensation distances with strict statistical preparation and retained effective geometry.
- Full-component projection into A coordinates, plus preserved A bounds and full-initial-design A values.
- Mutable shared-core ranking callbacks for compensation and uncertainty decisions without changing deficit-owned satisfaction.
- Native sequential quadratic compensation with original physical constraints, rich callback failure propagation, and optional solver evidence.

- Native box growth, seeded sampling, deficit labels, full greedy trimming, and leanness.
- Stable score orders and deterministic measure/residual/viable tie-breaking.
- Phase schedules, whole-batch budgets, growth adaptation, and explicit stopping evidence.
- Optional retained arrays, timing, custom measures, and live progress callbacks.
- Checked native sampler, trimmer, and growth-adaptation hooks, plus independent ranking policies and weights.
- Contextual box evaluation with nested actual-model work caps, typed work-limit termination, and partial composite evidence.
- Mutable good/bad ranking callbacks for both deficit groups and checked custom exclusion permutations.
- Native multi-fidelity and compensation evaluators with physical verification and explicit actual-model accounting.
- Component-region optimization, product-family search, and streaming batch studies with retained numerical evidence.
- Explicit compensation selection policies with unchanged performance ranking by default and optional physical-violation priority.

### Changed

- Ignore the useful fraction in native minimum-length measures, including NaN and out-of-range values, matching Python.
  The existing unweighted minimum-length function previously validated this unused argument.
- Default compensation now uses native sequential quadratic programming, matching the Python default's constrained algorithm family.
  Coordinate polling remains an explicit strategy. Search paths, model work, and selected compensation can change.

### Fixed

- Skip uncertified region bounds during family intersection pruning. Proposal boxes no longer act as membership certificates.
- Disable dynamic family answer reuse without complete native dependency keys or an explicit complete geometry revision.
- Reject lost positive box measures after zero underflow. Preserve true zero from fixed coordinates.
  Recover weighted minimum lengths from overflowing endpoint differences and retain smaller finite intervals.
- Keep unresolved family searches and cancelled common-design witnesses retryable across persistent cache invocations.
- Validate prediction response widths against training-range evidence, including explicitly empty trusted subsets.
- Reject malformed compensation optimizer observations before trusting their scores, labels, or response dimensions.
  Retain completed compensation rows when a later warm-start distance callback fails.
  Treat signed zero distances as equal during stable warm-start ranking.

- Preserve unavailable final component measures as `None` in batch metrics, including initial measurement work limits.
  Keep original termination, geometry status, measurement evidence, and actual model counts.
- Preserve finite endpoint differences before scaling when the domain width overflows.
  Nonzero growth can no longer produce a false exploration convergence signal.
- Skip the retained final-leanness sample copy when leanness is disabled.
- Keep retained and live trimming geometry, measures, and residual evidence consistent after leanness.
