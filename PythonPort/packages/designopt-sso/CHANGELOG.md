# Changelog

## Unreleased

- One update per trim: planar and corner passes rank from masks and only record their accepted cuts. The selected pass applies them once per region with `trial=False`, so one trim adds one to the redundancy count, and no redundancy program runs for a discarded pass. An update that disagrees with the masks raises `ValueError`, and an unavailable update keeps its region and sets the search incomplete. Retained diagnostics and custom pass choosers read temporary copies. Seeded component runs change, and the default cadence of 5 now means every fifth trim.
- `sample_individual_feasible` batches hold `number_samples` proposals, limited by the new `maximum_refill_batch_size` and the budgets. Tradeoff: more membership tests per filled sample at high acceptance, and tolerance of acceptance near `1/1000` instead of `ln(N)/1000`.
- Padding is a prefix of the proposal stream: every rejected row of earlier batches stays, and the final batch stops at its last needed accepted row. The padding count no longer depends on the batch size. Seeded runs that refill change.
- A dropped proposal still blocks convergence, but iteration leanness now runs. Only a trim that kept its regions skips leanness.
- Corner measure is exact when the anchor-coordinate cells fit the new `measure_maximum_cells`, default 100000, and their arithmetic is representable. Otherwise it stays the Monte Carlo estimate. Tradeoff: reported measures and growth inputs shift slightly, with no sampling error for small cell counts.
- A stored planar optimum stays when it satisfies the cuts added since its solve, so an optimum on an earlier plane solves no new program. Sampling boxes can change by rounding.
- A lean box without rows has fraction `None`. The default measure is then unweighted, where it was zero. A custom measure receives `None`.
- A numeric seed cannot converge in its first accepted batch. Only runs with `fixed_exploration_iterations=False` change.
- Add `leanness_orderer`, independent of `trimming_orderer`, with the default ascending order. A custom trimming order no longer changes leanness.
- Growth moves the cuts of a region without evidence, and its anchors become evidence.
- Cheap planar pruning has only the equal-normal rule, and the stronger cut keeps its own position. A cut that retains or excludes the domain gets no special rule. Membership does not change.
- Corner growth uses the domain width and a scaled unit vector, without an absolute floor on a width or a norm. A zero vector stays zero.
- `PlanarCut` rejects a normalization entry at or below zero.
- A box batch without a rejected row makes no trimmer call and reports zero passes.
- `trimming_order` accepts a score of negative infinity. NaN stays an error.
- `make_box_lean` returns early when every inside row is kept.
- Remove `maximum_candidates` from `PlanarTrimmingOptions`, `CornerTrimmingOptions`, and the proposal functions. The `convex_hull` combination cap stays.
- `LeannessPolicy.END_ONLY` has the value `end-only`.
- `geometry-incomplete` is appended to `termination_reasons`, and it replaces only a lone `iteration-limit` as `termination_reason`.
- Compensation metadata reports `termination`, `attempted_starts`, `attempted_refinements`, `skipped_starts`, and `skipped_refinements` per row.
- Add `ComponentSsoOptions.geometry_change`, as in box mode.
- A family proposal that is not finite records `invalid-design` and keeps the verified start.
- A cancelled inner common-design search ends `clique_compatible_groups` with `stop_reason="cancelled"`. It is not evidence about a subset.
- Every family classification checks a declared `membership_box`, and a contradiction raises `ValueError`.
- A workbook batch table without a named sheet uses its first sheet, not the saved active sheet.
- SSO batch tables and `sso_stochastic_options` have one schema: the public CamelCase option names, compared exactly. The snake-case and earlier table names are removed, including `TrimmingOrder`, `PassesCriterion`, `MaxFunctionEvaluations`, and `SaveIteration...Data`. Use `SaveIterationData`. An unknown column is an error. Python code keeps the option field names.
- A non-finite final or design-space measure in postprocessing keeps the completed run. `final_measure` and the matching normalized series are `None`.
- Planar growth moves every cut before the deletion test, and an analytical region without a score function reports the box score, or NaN without a box.
- Component leanness uses evaluated rows only, so padding and shape rows cannot change a cut. Seeded component runs can change.
- `trial_membership` shortcuts are checked against the applied membership, and box-volume factors are validated before broadcasting.
- Enum options accept the member or its exact value only, so `trimming_order` takes `"score-ascending"` but not `"SCORE_ASCENDING"`.
- `XRayOptimizationWorkPlan.hard_deadline_enforced` is removed. It was always false. The in-process worker cannot stop a running evaluator.
- The local exclusion count of a component cut holds only the rows that the cut removes from that component. The default
  ranking gave credit for excluded rows already outside the component, so a seeded component run can trim differently.

First-release summary. No version of `designopt-sso` has been released yet.
This distribution provides Solution Space Optimization (SSO), product-family design, and the Box X-Ray engine.
SSO searches for regions of acceptable designs instead of one optimum. Import it through `designopt.sso`.

- Box SSO: `optimize_box` grows and trims a box of designs that the sampled evidence labels acceptable.
  The `rng` keyword is the only source of randomness, and the result records the initial generator state.
- Component SSO: `optimize_components` returns one region per component of a `ComponentLayout`.
  The candidate regions are bounding boxes, convex hulls, corner-removal regions, planar regions, and analytical regions.
- Evaluator adapters: `MappingEvaluator`, `MultiFidelityEvaluator`,
  `FastForwardEvaluator`, and `CompensationEvaluator` implement the core `DesignEvaluator` protocol.
  Per-design evaluation metadata retains compensation costs and multifidelity decisions.
- Result signals: `termination_reasons` keeps every triggered reason in priority order.
  `estimate_solution_space_purity` checks a returned region with fresh samples and reports a Wilson interval.
- Batch studies: `run_batch`, `designopt.sso.batch.batch_sso_stochastic_analysis`, and `iter_batch_sso_stochastic_analysis`
  give every case the same starting random state. `read_batch_cases` reads cases from CSV, XLSX, or XLSM tables.
- Product families (`designopt.sso.family`): assignment enumeration with work controls, shared boxes, and witness search
  for a common design. A bounded search miss does not certify that no shared design exists.
- Projections and plots: `evaluate_selective_projection` evaluates two-variable projections.
  `designopt.sso.plotting` and `designopt.sso.batch_plotting` draw them.
- Box X-Ray engine (`designopt.sso.xray`): domain configuration, a workbook reader with optional stored observations, sessions with
  result-freshness checks, and CSV and NPZ exports. It runs without a display.
- Optional extras: `io` (workbook reading through `designopt-core[io]`) and `all`.
- Requirements: Python 3.12 to 3.14, `designopt-core`, NumPy, SciPy 1.12 or later, and Matplotlib 3.11 or later.
- Limits: sampled evidence does not prove that every unsampled design is acceptable.
  A model-based X-Ray projection request admits at most 2,000,000 total samples.
  The supported numeric domain is ordinary engineering magnitudes in double precision.

The [README](README.md) states the method, the options, the result signals, and the resource limits.

### Evaluation records, styles, and names

- Remove the shared model-work ledger, its public policy/summary/error classes, and `model_work` options and result fields.
  Evaluated-design budgets remain. `save_evaluation_metadata` retains per-design compensation costs and multifidelity decisions.
- Name evaluation records `*EvaluationMetadata` and retained fields `evaluation_metadata`.
  Compensation records now keep full designs, deficits, and the base evaluation metadata.
  Compensation options name valid initial designs, invalid closest starts, A-space order starts, and deficit weights directly.
- Rename projection styles to `valid_options` and X-Ray styles to `plot_options_valid`.
  Projection legends say "Valid design" when physical feasibility requirements exist, and "Good design" otherwise.
  Compact projections retain the requirement-layout flag, so their legend does not depend on retained raw arrays.
  CSV classifications now distinguish `Valid`, `Bad`, `PhysicallyInfeasible`, and `Rejected`; `is_valid` records the full valid-design rule.
- Rename `XRayWorkPlan.numeric_channel_layout` to `numeric_array_layout`.
- Explain the different fractions used for optimizer box measures, trimming candidates, and final leanness.

### Runtime and stored-data follow-up

- Add `XRaySampleData` and `XRayDomain.from_sample_data` for named stored observations.
  Panels filter the supplied rows without sampling or model evaluation. Quantity and variable reorders preserve column identity.
  A domain accepts one source, and an existing session keeps its source mode.
- Read an optional Stored Samples workbook sheet. An explicit `sample_data` replaces that sheet and its physical-column declaration.
  Blank physical-column declarations mean none; malformed declarations raise an error.
- Stored-data optimization trims the valid-row extent without growth. `XRayStoredBoxResult` retains actual row counts and search completion.
  NPZ archives retain all source rows and panel source indices. Unsampled designs remain untested.
- Add `design_samples` to `evaluate_selective_projection` to evaluate supplied designs once and filter them per pair.
- Add planar and corner `shape_definition` choices. Planar defaults to `none`; corner keeps `extremes-and-anchors`.
  Change planar detailed-check cadence from 1 to 5. Both choices can change seeded searches and region quality.
  Set the earlier options explicitly for the earlier policy.
- Reuse feasible planar coordinate optima, derive shifted-plane masks from one deficit pass, and defer rank tests until vertex feasibility.
  Tighten corner sampling bounds with a bounded face search while retaining the membership envelope.
  Add `sampling_box_maximum_points=100000` and `redundancy_neighbor_count=24`; an incomplete proof keeps safe geometry.
  Detailed-check cadence advances only when an update adds cuts.
  Hull trials skip a redundant fit only when their final inside coordinates are provably identical.
- Replay anchored component trimming from its unanchored prefix under built-in selectors.
  Reuse exact-mask proposals for equal inputs. Custom selectors retain complete passes.
  Pool independent shape contexts for the uncapped built-in sampler; custom and capped samplers retain their per-component calls.
- Add `geometry-incomplete` when an attempted final convergence comparison is unavailable.
  Stronger termination reasons retain priority, and `termination_reason` remains the first recorded reason.
- Remove the constant compensation base-record `status` field. Retained records already describe checked evaluations.
  Translate the current score-order names in batch settings; Python's typed order enum stays unchanged.
