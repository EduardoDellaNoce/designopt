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
