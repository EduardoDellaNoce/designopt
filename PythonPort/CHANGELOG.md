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
- Added nine Python tutorials, vectorized benchmark functions, automated
  behavioral tests, and executable architecture/typing/license checks.
