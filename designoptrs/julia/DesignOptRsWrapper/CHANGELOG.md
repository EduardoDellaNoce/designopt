# Change log

## Unreleased

### One matching rule for choice names

- Choice names in bridge calls follow the choice-name rule of `designopt_core::choice_names`: a user-supplied name
  matches a valid name when both are equal after the ASCII letters `A` to `Z` are lowered and `_` is read as `-`;
  nothing else changes. The rule reaches Julia through the bridge; no Julia code changes. Result signal: none. Every
  name that was accepted before selects the same choice and gives the same result; the rule only accepts more
  spellings.
- The rule also covers the Gaussian-process `optimize_hyperparameters` selectors and the population enumerations of the
  bridge, and every bridge error for an unknown choice name lists the canonical names (`<option> must be one of '<a>',
  '<b>'; got '<given>'`). The former texts such as `unknown solver: <name>` change for Julia. Result signal: none.

- The native names and options of the third and fourth parity waves (`designoptrs/crates/designopt-bridge/CHANGELOG.md`)
  reach Julia through the runtime operation metadata: the `face_point_preference` keyword of
  `find_convex_hull_facet_normal_inside`, the hard linear rows of the common-design options and of the prepared family
  assignments, `proposal_rounds` and the per-start `trials` of the surrogate results, the new operation
  `select_boundary_band`, and the Bayesian study options, statuses, and records with the factory-only
  `FeasibilityModel` class. No Julia source changes.
- The native names, options, and operations of the first parity wave (`designoptrs/crates/designopt-bridge/CHANGELOG.md`) reach Julia
  through the runtime operation metadata, including the breaking key renames, the record form of `objective_base_terms`, and
  the state record of convergence callbacks.
- The host protocols that complete the first parity wave reach Julia through the runtime operation metadata and the
  existing scoped callbacks (`Callback(f; scoped=true)` and `request`): the `solve` workflow with every native solver,
  the three mapped workflows, `bayesian_optimization` with the `BayesianSurrogate` class and the
  `point.surrogate_prediction` service, the evaluator form of the line searches, the family `metaheuristic` with the
  `sso_regions.assignment_cost` service, host base samplers of the component feasible samplers, and plain evaluator
  metadata. No Julia source changes.
- Error messages name DesignOptRs instead of DesignOpt, for example `DesignOptRs C library is missing: ...`,
  `expected DesignOptRs C interface 1.0; ...`, and `DesignOptRs C interface returned status N`.
  Only the message text changes. The exception types stay the same.
- **Breaking.** The package and its module are `DesignOptRsWrapper`, with the same UUID. The environment variable that selects
  the native library is `DESIGNOPTRS_LIBRARY`. No alias keeps the earlier names.
- Follow the agreement with DesignOptPy. The native names and options of `designoptrs/CHANGELOG.md` reach Julia through the runtime operation metadata. The operation `brute_force_sampling` is now `sampling`.
- Follow the native audit remediation: hyphenated names, no model-work evidence, and truss analysis through the generic call.
- Keep later callback backtraces distinct when fieldless exceptions compare identical.
  Reuse a nested trace only when the current stack identifies the wrapper's propagation function.
- Accept packed Boolean arrays in pure error evidence without changing the native error category or message.
- Treat unavailable optional error evidence as nothing and document failed-accessor snapshot replacement.
- Defer busy finalizers through nonblocking queue locks and re-registration.
- Keep original inner callback traces when nested operations rethrow the same exception.
- Qualify fresh artifact copies and restore qualification environment settings after each run.

- Add native numerical calls without Python or external Julia packages.
- Add runtime registry documentation, native objects, and factory-only class namespaces.
- Preserve missing values, nonfinite Float64 bits, logical array shape, and native solver outcomes.
- Preserve rank-zero real and Boolean arrays through typed dense construction.
- Copy strided arrays, retain explicit Boolean/index kinds, and restore Julia's logical index order.
- Add synchronous callbacks, counted probes, scoped native callables, and original callback exception backtraces.
- Keep copied pure error evidence and task-local `last_error_details()` snapshots.
- Queue finalizer releases for the owner thread; add explicit close and release draining.
- Load native symbols and callback addresses at runtime for safe package precompilation.
- Add behavior suites and box, Rosenbrock, and Gaussian process examples.
