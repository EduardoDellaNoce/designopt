# Changelog

## Unreleased

- Restore independently installable and publishable core, point, surrogate, SSO,
  and truss distributions. `designopt` now installs the full family, X-Ray, and
  optional features. Preserve existing Python imports and add component selection
  to qualified publication.

- Made common-design search outcomes explicit (`FEASIBLE`,
  `CERTIFIED_INFEASIBLE`, and `SEARCH_MISS`) so bounded misses cannot poison
  proof-backed pruning caches.
- Added bounded workbook/literal/X-Ray inputs, projection preflight, safe CSV
  text export, contained/concurrent run archives, and default work limits for
  exhaustive family search and compensation paths. Added a shared immutable
  resource-policy vocabulary, lazy family iterators, generic XLSX ZIP
  preflight, transactional archive/export commits, and retained work-plan
  evidence.
- Made surrogate optimizer failure policy and diagnostics explicit, preserved
  fitted state transactionally on failed refits, and made expensive
  per-iteration active-learning model snapshots opt-in. The typed snapshot
  policy now supports metrics-only, lightweight parameters, periodic model
  checkpoints, and full legacy histories while preserving `save_models`.
- Added immutable X-Ray work plans for pairs, evaluations, figures, memory,
  export rows/bytes, plus a separate optimization plan for phase schedules,
  evaluator rows, and retained memory; reviewed advanced overrides with
  absolute caps; and supervisory background deadlines that discard late
  isolated results. Arbitrary callbacks are not claimed to be forcibly killed.
- Made local release qualification fail closed with stage timeouts and logs,
  CPython 3.12/3.13/3.14 and dependency-edge matrices,
  installed wheel/sdist behavior checks, source-policy/Bandit/dependency
  security gates, performance evidence, exact artifact hashes, a CycloneDX
  SBOM, unsigned provenance, and a separate explicit verify-before-publish
  command. Required evidence is transaction-fresh and path/hash-bound across
  the shared runner/publisher contract. Python 3.15+ and non-Windows hosts
  remain outside the claimed support policy.
- Upgraded performance qualification to paired-size v4 evidence with
  deterministic operation counts, scaling checks, correctness references,
  numeric tolerances, SHA-256 output checksums, measured streaming retention,
  and conservative calibrated wall-time ceilings that affect qualification.
- Synchronized package topology, registry availability, required versus
  optional dependencies, source paths, public constants, coverage policy,
  trust boundaries, support evidence, examples, and licensing language across
  the API and user documentation.
- Reorganized the project as a `uv` workspace with one MIT OR Apache-2.0 `designopt`
  library distribution and the independently versioned `designopt-xray` app.
- Flattened the main library distribution to the workspace-level
  `src/designopt` and `tests` directories.
- Split common, point optimization, surrogate, solution-space, and truss code
  into strong internal `designopt.*` modules with enforced dependency
  direction while packaging and versioning them together.
- Added `io`, `colors`, and `all` extras for optional OpenPyXL/defusedxml and
  cmocean integrations.
- Isolated the completed Matplotlib X-Ray controller as the `designopt-xray`
  application while retaining its reusable engine in `designopt.sso.xray`.
- Made the examples an independent workspace member and moved whole-family
  documentation into development-only owners.
- Removed legacy import namespaces.
- Added typed, sample-major dataclasses for records and typed result traces for
  solver returns.
- Added explicit random-generator injection throughout stochastic workflows.
- Added solution-space evaluation, box and component optimization,
  candidate regions, batch execution and sensitivity plots, and complete
  headless/interactive Box X-Ray state, workbook, and Matplotlib-controller
  workflows.
- Preserved candidate-region growth, scoring, normalization, redundancy, and
  sampling controls, plus callback option payloads for both
  custom callbacks and the built-in defaults.
- Added local, population, constrained, algebraic, sampling, and
  Bayesian point optimizers with common plotting contracts, including native
  bounded pattern and Pareto search.
- Added native two-phase simplex pivot traces, uniform early-stop callbacks,
  and optional Gaussian-process hyperparameter fitting.
- Added lean core geometry, sampling, numerical analysis, surrogate,
  product-family, truss, parsing, plotting, and run-archive utilities.
- Added cached exhaustive/metaheuristic product-family search, top-down active
  learning, native cascade-forward networks, optional SVM classification,
  workbook ingestion, and 2-D/3-D classifier-boundary visualization.
- Completed product-family common-design and grouping options, including
  automatic region-sample pooling, minimax ranking, cumulative scoring,
  physical constraints, injected optimizers, and deterministic fallback.
- Completed Bayesian-uncertainty and iterative SVM active-learning workflows,
  all six regional samplers, acquisition controls, resumption, deduplication,
  retraining, uncertainty-score search, and detailed immutable traces.
- Matched genetic-algorithm parent selection, heuristic crossover,
  inverse-fitness, callback-option, child-retention, RNG-consumption, and trace
  behavior.
- Expanded multifidelity thresholds/weights, compensation path and optimizer
  controls, region-grid callback options, figure export/animation controls,
  and run-archive console capture.
- Added nine Python tutorials, vectorized benchmark functions, automated
  behavioral tests, and executable architecture/typing/license checks.
- Added executable examples, a locked optional/development dependency graph,
  locally executed test/quality/pre-release scripts, a 78% combined-coverage
  floor, a 65% branch-only floor, risk-module line ratchets, isolated-package
  and wheel verification. The Python release workflow intentionally has no hosted CI job.
- Completed all 50 benchmark functions and added engineering,
  quadrotor, truss-design, and consolidated point-optimization applications.
- Added exact line-search/Pareto behavior, complete result/progress plotting,
  full truss visualization options, independent SSO trace retention,
  compensation retention controls, candidate lifecycle semantics,
  product-family multi-component/Bell/heuristic behavior, and low-level
  callback option forwarding.
- Promoted the shared array aliases and coercion helpers to the public
  `designopt.core.arrays` module, standardized every package on its PEP 695
  aliases and one `numpy.int64` integer array type, and removed the duplicated
  `grow_box` in favor of `designopt.core.geometry`.
- Split `designopt.sso.regions` and `designopt.point.plotting` into packages of
  per-region-family and per-plot-domain submodules; every public name stays
  importable from the original module path.
- Narrowed the `designopt.point`, `designopt.sso`, and `designopt.surrogate`
  package roots to entry points, options, enums, and result records; strategy
  protocols, callback aliases, and per-iteration records are imported from
  their owning submodules and documented there.
- Unified the optional-generator policy on fresh unseeded fallbacks, with the
  reproducible cross-validation partition seed as the one documented exception.
- Added the `designopt-xray` console script and `python -m designopt.xray`
  entry point for the X-Ray application.
- Standardized the application import package as `designopt.xray`, matching the
  namespace layout of every other code-bearing distribution.
