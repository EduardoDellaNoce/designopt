# Changelog

## 0.1.0.dev0

- Established an MIT OR Apache-2.0 Python distribution with separately extractable
  `designopt` and `transparent_optimization` namespaces.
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
- Added two executable examples, a locked optional/development dependency
  graph, GitLab validation on Python 3.12--3.14, an 80% coverage gate, wheel
  verification.
