# Changelog

## Unreleased

- `trim_box` no longer reruns an anchored pass that exactly duplicates the unanchored pass with the same removal order.
  A pass is an exact duplicate when that unanchored pass kept the anchor inside its final box.
  The anchored pass would then select the same cuts and box. The skipped pass counts as completed in `passes_completed`
  and toward `maximum_passes`. The selected box, its measure, `search_complete`, `residual_exclusions`, and every
  pass count are identical. A custom `measure` function is called fewer times. In the sphere example, 5,596 of the
  6,798 trimming passes are exact duplicates. The example takes about 5 s instead of about 22 s
  (medians of four paired runs, with identical results).
- Corner `geometry_key` and `geometry_change` build the exposed corner faces with array operations and merge them
  with one sort-and-sweep pass per in-plane coordinate. Before, a pairwise merge restarted after each join and cost
  O(F^3) for F face rows. `geometry_is_subset` builds its corner partition points with array operations.
  Keys, faces, changes, and subset results are identical. For a three-dimensional region with 6, 8, and 10 cuts,
  `geometry_key` takes 7, 10, and 19 ms instead of 17.6, 39.1, and 81.2 s.
- Component trimming keeps the region keys of the current geometry-tie winner and reuses them in the next tie
  comparison. Tie decisions are identical. Only the winner's regions are kept.
- `find_common_design` stores the verified feasibility of its best design so far. Before, each scored row
  classified that design again and called the constraint function for it. Results are identical.
  The constraint function is called fewer times.
- Behavior change: sso uses the core evaluator contract. `designopt.sso.DesignEvaluator` is now the same object as
  `designopt.core.DesignEvaluator`. Its `evaluate` method takes the batch by position and is annotated to return `DesignEvaluation`.
  Remove `designopt.sso.evaluation.coerce_evaluation`. Use `designopt.core.coerce_evaluation`.
  An evaluator result object must expose `performance_deficit`, `physical_feasibility_deficit`, and `metadata`.
  The alias names `performance_deficits`, `physical_feasibility_deficits`, `feasibility_deficit`, `output`, and
  `evaluation_output` are no longer read. Such a result raises `TypeError` that names the accepted forms.
  An object without `metadata` also raises `TypeError`. Before, its metadata was `None`.
  `DesignEvaluation` records, tuples, and objects with the three attribute names give unchanged results.
- Behavior change: `MappingEvaluator` converts the result of a `response` method with `designopt.core.coerce_mapping_result`,
  as `CallableMapping` does for a function. A tuple or a bare performance array from `response` now works.
  Before, it raised `AttributeError`. Another result type, such as `DesignEvaluation`, raises `TypeError`.
  An output group returned as an empty vector gives zero columns, as the core rule states.
- Behavior change: Remove the modules `designopt.sso.family.common`, `designopt.sso.family.components`, and
  `designopt.sso.family.search`. They only re-exported names. Import these names from `designopt.sso.family`.
  Import names that the package root does not export, such as `OrderMode`, `ScoreFunction`, `PatternKey`,
  `FamilyCostFunction`, `VariantConstraint`, `ScalarObjective`, and `InequalityConstraint`, from their owning modules.
  Import `BoolArray`, `FloatArray`, and `IntArray` from `designopt.core.arrays`.
- Behavior change: Objects that `designopt.sso.component` and `designopt.sso.xray` re-export keep the module name
  of their owning private module. Before, these modules changed `__module__` to their own name.
  Class representations, `help`, tracebacks, configuration descriptors, and new pickles now show names such as
  `designopt.sso._component_trimming.ComponentTrimResult` and `designopt.sso._xray_types.DesignVariable`.
  `inspect.getsource` now finds the source of these objects. Before, it raised `OSError`.
  Pickles saved before this change still load, because both public modules still export the names.
- Behavior change: `designopt.sso.xray` no longer exports the private helpers `_theme_colors` and `_worksheet_rows`.
- Behavior change: `planar_cut_candidates` and `planar_trimming_candidates` move to `designopt.sso.regions.planar`.
  `corner_cut_candidates` and `corner_removal_candidates` move to `designopt.sso.regions.corner`.
  `designopt.sso.regions.trimming` keeps only `PlanarTrimmingOptions`, `CornerTrimmingOptions`, and their shared helpers,
  so the four names are no longer importable from it. `designopt.sso` and `designopt.sso.component` still export them.
  This removes the import cycle between the trimming module and the corner and planar modules, and the deferred
  imports inside the proposal functions that the cycle required. Proposal results are unchanged.
- Behavior change: `read_batch_cases(limits=...)`, `batch_sso_stochastic_analysis(input_limits=...)`, and
  `iter_batch_sso_stochastic_analysis(input_limits=...)` accept only `designopt.core.InputLimits` or `None`.
  `InputLimits` replaces `WorkbookReadLimits` and `ResourceBudgetPolicy`.
  Batch literal parsing now always applies the literal depth and element limits of the supplied `InputLimits`.
  Before, it applied them only for a `ResourceBudgetPolicy` and otherwise used the parser defaults.
  The defaults are equal (depth 32, 100,000 elements). Default limits and results are unchanged.
  Text-length limits use `maximum_string_length`, which replaces `maximum_cell_text_length`.
- Behavior change: Remove resource governance from the SSO optimizers, samplers, trimming, family grouping, and plotting.
  These functions do not read untrusted input. Batch file readers and X-Ray keep their limits.
  Remove `SsoResourcePolicy` and the `resources` field of `BoxSsoOptions` and `ComponentSsoOptions`.
  It capped sample, proposal, trimming, and reused rows, trimming candidates, and retained cut diagnostics.
  It also capped a 512 MiB memory estimate. Its default row and candidate caps were 2,000,000.
  Remove the `resources` parameter of `trim_components` and `component_trimming_leanness`.
  Remove the `resource_policy` parameter of `sample_all_feasible`, `sample_individual_feasible`, and `sample_set_hit_and_run`.
  Remove the 256 MiB padding retention limits, `SamplingWorkPlan`, and `SamplingResult.work_plan`.
  Remove `maximum_work_bytes` from `PlanarTrimmingOptions`, `CornerTrimmingOptions`, `planar_trimming_candidates`,
  `corner_removal_candidates`, `GeometryWorkPolicy`, `CliqueSearchOptions`, and `RandomGroupingOptions`.
  The corner default was 256 MiB. Remove `TrimmingWorkPlan`, `GroupingWorkPlan`, and `CliqueGroupingResult.work_plan`.
  Remove `SlicePlotPolicy`, the `allocation_policy` parameter of the slice plotters, and the step-size grid cap.
  Slice plotters classify the grid in fixed batches of 10,000 rows. The batch size does not change membership.
  Remove `maximum_total_samples`, `maximum_evidence_bytes`, and `maximum_axes` from `evaluate_selective_projection`
  and `plot_selective_projection`. Remove the unused `XRayResourceLimits.from_policy` adapter.
  These functions no longer raise `OverflowError`, `RuntimeError`, or `ValueError` for the removed caps.
  The trimming-candidate cap no longer makes a trimming search incomplete. This cause of `work-limit` no longer occurs.
  The operation-total proposal cap no longer stops a component run with `work-limit`.
  A bound sampler `maximum_evaluations` still stops a component run with `work-limit` before sampling.
  A region measure estimate that exceeds its sample budget still stops a component run with `work-limit`.
  Scientific budgets stay: iteration and evaluation budgets, `model_work`, `maximum_trimming_passes`, region `maximum_candidates`,
  sampler `maximum_evaluations` and `maximum_batches`, geometry `maximum_cells` and `maximum_linear_programs`, and family enumeration caps.
  Results of runs that no removed limit stopped are unchanged.
- Box and component runs that end with `invalid-consolidation-sample` without any acceptable sampled design now log
  a warning to check the initial design. An infeasible initial design typically causes this. The status is unchanged.
- Behavior change (approved result change): corner and planar region updates, and corner growth, keep only the coordinate
  extrema of earlier evidence. They add the new samples, moved copies, and cut anchors.
  Before, every earlier row stayed, so evidence and measure cost grew each iteration and runs stopped early with `work-limit`.
  On the separable two-component test, default runs now complete 40 iterations with region lengths near the exact 2 and 1.
  Region shapes differ from earlier releases from about iteration 4. Measure estimates use fewer samples, so they are less precise.
- Behavior change: `optimize_components` ends with `work-limit` when a region measure estimate exceeds its sample budget.
  Before, the error escaped and the run crashed.
  The run keeps the last regions that have a measure. Region estimates now raise `GeometryUnavailableError`
  with status `work-limit` for this case; it is still a `ValueError`.
- Behavior change: an incomplete trim no longer stops a component run; the search continues, as box runs already did.
  When a box or component run then reaches its iteration limit, it reports `work-limit` (or `geometry-unavailable`)
  instead of `iteration-limit`. Before, box runs reported `iteration-limit` once a later trim completed.

- Correct corner geometry and vectorization help. Explain stable trimming ties, family array layouts, solver-option precedence, and growth clipping.
- Label gray projection points as physically infeasible or model rejected. Model rejection does not establish physical infeasibility.
- Use real workbook fixtures and controlled reader-close checks. Explain partition, deficit, search-miss, and retained-buffer expectations.
  Match floating-point evidence with explicit tolerances.

- Explain fixed-phase convergence switches, growth adaptation and rollback, shape sampling, trimming breadth, and retained learning data.
  Document normalization, compensation warm starts and early satisfactory completion, and candidate-wise trimming callbacks.
  State adjusted region-score meanings, tolerance scopes, trimming endpoints, finite-walk limits, and local family-search guarantees.
- Keep common-design result budgets in iteration units when model-row limits stop a search.
  Count actual multi-variant singleton fallback queries. Preserve the existing selection and caching policies.
- Report the current component measure during iteration progress. Clarify projection diagnostic colors and matched batch-start conditions.
  Preserve rendering, requirement-space definitions, phase defaults, and random-generator precedence.

- Construct default X-Ray solution bounds through stable quarter-point interpolation on wide finite domains.
  Preserve the central-half default and explicitly supplied bounds.
- Keep admission, callback binding, and trimming decisions visible. Remove unused private forwarding layers and arguments.
  Explain region refitting, family certificates, work limits, and unavailable evidence. Keep tests independent of sampling details.

- Qualify family membership independently of engineering constraints. Apply equality and inequality tolerances once.
  Keep the public constraint columns and positive engineering rejection signals unchanged.
- Add an optional assignment-state cap and prune impossible required-member branches.
  Reuse prepared assignment inputs independently of per-search geometry caches. Validate custom sampler rows before conversion.
- Stabilize region measures, growth, sampling, and trimming on extreme finite coordinates.
  Distinguish empty regions and unavailable tolerance-expanded geometry. Admit configured exact geometry work before allocation.
- Attribute shared physical model work once across composite evaluators. Pass bound sampler limits through native sampling routes.
  Preserve partial-scoring policy.
- Add batch iterators with explicit metrics-only retention. Keep aggregate batches and complete traces as the defaults.
  Preserve matched random starts, complete option preflight, and live progress. Attach case identifiers to failures.
- Load public SSO symbols when requested. Preserve the existing distribution and public entry points.
  Reject stale X-Ray selections and validate paired projection outputs before committing them.

- Resolve equal finite box measures with retained exclusion and viability evidence.
  Fixed coordinates can make different boxes have the same zero volume.
- Mask fixed coordinates in set sampling. Preserve proposal budgets and remove redundant output clipping.
- Validate prediction and training column correspondence and compensation base schemas.
- Prioritize witnessed family edges while retaining unresolved edges for later search.
- Normalize planar reconstruction and preserve small domains and extreme finite coordinates.
  Remove box-redundant cuts before counting intersections.
  Keep unavailable geometry separate from a completed empty region and from convergence evidence.
- Preserve explicit model rejection through inactive projection masks and family solver adapters.
  Retain separate rejection flags and ordinary requirement categories.
- Detect changes in declared X-Ray model configuration through producing-input snapshots.
  Report verified, unverifiable, changed, and missing input evidence separately.
- Preserve declared multifidelity requirement widths before row selection, including high-only validity roles and empty batches.
  Keep neutral `-Inf` padding and combined raw deficits separate from model-validity requirements.
  Treat unavailable calibration thresholds through explicit conservative or empirical policies.
- Let blank batch cells inherit the fixed policy. Preserve literal limits and reject missing identifiers.
  Read comma-separated values (CSV) and Excel workbook (XLSX) data under one row-and-cell limit, including headers.
  Check workbooks through their public programming interfaces before reading their contents.
- Preserve configured functions' parameter lists. Apply the smaller of configured function limits and caller limits.
  Retain diagnostic history only when requested. Copy generic batch records into read-only values.
- Compute projection margins from active requirements and give inactive requirements neutral values.
  Share scoring checks. Classify slice rows in bounded batches.
  If figure processing fails, close the full metric figure set created by the operation.
- Reject contradictory padding schedules before work starts. Enforce their maximum values.
  Use Python integer arithmetic for maximum evaluation counts for each phase and preserve consistent stopping reasons.
- Share read-only deficit-scoring settings across solution space optimization (SSO) workflows and threshold decisions.
  Keep deficit-derived labels independent of ranking scores.
- Preserve trimming limits for configured built-in Python functions. Rank component results by final population counts.
  Keep compact work summaries when history is omitted.
- Limit actual model rows in composite evaluators independently of logical design-row limits.
  Copy FastForward numeric configuration. Preserve compensation domain and requirement column-layout rules.
  Reuse repeatable model evaluations within the operation that owns them.
- Store projection records independently of plotting.
  Box X-Ray copies option and scalar state and checks numeric memory plans for each named output array before work starts.
  Expose raw conversion and physical limits.
  Record whether each result array still matches its producing inputs, optimizer options, outcomes, random number generator (RNG) state, and work plans.
- Restore independent distribution with the current implementation and tests.
- Establish `designopt.sso`, including product-family design and the reusable X-Ray engine.
- Split `designopt.sso.regions` into modules for individual region types.
  Keep public functions, options, and results at the package root.
