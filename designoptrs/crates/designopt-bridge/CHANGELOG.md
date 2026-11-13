# Change log

## Unreleased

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
