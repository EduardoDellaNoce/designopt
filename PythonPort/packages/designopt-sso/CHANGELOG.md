# Changelog

## Unreleased

First-release summary. No version of `designopt-sso` has been released yet.
This distribution provides Solution Space Optimization (SSO), product-family design, and the Box X-Ray engine.
SSO searches for regions of acceptable designs instead of one optimum. Import it through `designopt.sso`.

- Box SSO: `optimize_box` grows and trims a box of designs that the sampled evidence labels acceptable.
  The `rng` keyword is the only source of randomness, and the result records the initial generator state.
- Component SSO: `optimize_components` returns one region per component of a `ComponentLayout`.
  The candidate regions are bounding boxes, convex hulls, corner-removal regions, planar regions, and analytical regions.
- Evaluator adapters: `MappingEvaluator`, `CompositeDesignEvaluator`, `MultiFidelityEvaluator`,
  `FastForwardEvaluator`, and `CompensationEvaluator` implement the core `DesignEvaluator` protocol.
  `ModelWorkPolicy` caps the actual model rows of one operation.
- Result signals: `termination_reasons` keeps every triggered reason in priority order.
  `estimate_solution_space_purity` checks a returned region with fresh samples and reports a Wilson interval.
- Batch studies: `run_batch`, `designopt.sso.batch.batch_sso_stochastic_analysis`, and `iter_batch_sso_stochastic_analysis`
  give every case the same starting random state. `read_batch_cases` reads cases from CSV, XLSX, or XLSM tables.
- Product families (`designopt.sso.family`): assignment enumeration with work controls, shared boxes, and witness search
  for a common design. A bounded search miss does not certify that no shared design exists.
- Projections and plots: `evaluate_selective_projection` evaluates two-variable projections.
  `designopt.sso.plotting` and `designopt.sso.batch_plotting` draw them.
- Box X-Ray engine (`designopt.sso.xray`): domain configuration, a five-sheet workbook reader, sessions with
  result-freshness checks, and CSV and NPZ exports. It runs without a display.
- Optional extras: `io` (workbook reading through `designopt-core[io]`) and `all`.
- Requirements: Python 3.12 to 3.14, `designopt-core`, NumPy, SciPy 1.12 or later, and Matplotlib 3.11 or later.
- Limits: sampled evidence does not prove that every unsampled design is acceptable.
  An X-Ray projection request admits at most 2,000,000 total samples.
  The supported numeric domain is ordinary engineering magnitudes in double precision.

The [README](README.md) states the method, the options, the result signals, and the resource limits.
