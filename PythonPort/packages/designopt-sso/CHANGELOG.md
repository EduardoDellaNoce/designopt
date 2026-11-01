# Changelog

## Unreleased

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
