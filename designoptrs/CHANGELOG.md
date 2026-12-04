# Changelog

This file covers every DesignOptRs product: the Rust crates, the `designoptrs` Python package, the Julia wrapper, and the C++ interface.

## Unreleased

- `FigureShape::from_name` follows the choice-name rule, so `"Square"` selects `Square`, as
  `FigureColumn::from_name` does.
- `truss_diagnostic_svg` numbers every drawn member in 3D, also a member without a finite
  response, as in 2D.
- `truss_diagnostic_svg` checks the `deformed_options` line width only with displacements and the
  member-number font size only with `show_bar_numbers`, as `truss_structure_svg` does.
- `hartman3` uses the published weight 35 in row 4, column 3 (was 36). Its minimum is now -3.86278.
  Registered benchmark results that use Hartman (3D) change.
- `BayesianOptimizationResult::solver_status` always keeps the loop termination. A fresh final
  observation no longer copies `FinalFeasibilityFailed`, `FinalObjectiveThresholdFailed`, or
  `ObjectiveThreshold` into it.
- `StationarityOptions` has no `verify` field. `ConstrainedOptions::stationarity` is an `Option`;
  `None` skips the final stationarity check. The Python interface takes `"stationarity": None`.
- SQP rejects `initial_inequality_multipliers` and `initial_equality_multipliers` with `use_bfgs`
  or with `ConstrainedHessianModel::Objective`, which never read them.
- `BayesianIteration::acquisition_uncertainty_kind` has the new type
  `Option<AcquisitionUncertaintyKind>`, whose only value is `Latent`.
- `BenchmarkDefinition::compensation_is_a_space` is renamed `a_space_mask`.
- `ParetoSearchOptions::validate` checks the options without a box. `pareto_search` and
  `pareto_search_with_domain` call it first.
- `pareto_search_with_domain` returns `Evaluation` (was `InvalidInput`) for an objective vector
  with fewer than two entries or a changing length, as `pareto_search` does. Python
  `pareto_search_domain` raises RuntimeError (was ValueError) for it.

## 0.1.0 - 2026-11-30

First release.
