# Changelog

This file covers every DesignOptRs product: the Rust crates, the `designoptrs` Python package, the Julia wrapper, and the C++ interface.

## Unreleased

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
- `QuantityOfInterest::new` gives the violation color `[238, 102, 119]` (#EE6677, was
  `[255, 0, 0]`), as DesignOptPy does. A workbook quantity without a color text or fill takes it.
- The Python `XRayDomain` constructor names the variables `x1`, `x2`, ... (was `x0`, `x1`, ...),
  as `XRayDomain.from_stored_data` does.
- `designopt_xray` exports `BundleEvidence`, the return type of `XRaySession::bundle_evidence`.

## 0.1.0 - 2026-11-30

First release.
