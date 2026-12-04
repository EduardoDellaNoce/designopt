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
- `restricted_assignment_schemes` returns the empty partition for zero variants.
- Box SSO computes the geometry change only for an exploration batch that can converge, unless
  `save_geometry_change` is set. The record field is `None` more often.
- The common-design search checks the known designs before it returns for disjoint region bounds.
- Random grouping returns the accepted groups with the new `FamilyTermination::SamplingExhausted`
  and `FamilyStopReason::SamplingExhausted` (`"sampling-exhausted"`) when the sampler finds no new
  group, instead of an error.
- `BatchMetricSeries::run_status` is a required `BatchRunStatus` (box or component termination).
- `search_bounded` rejects sequential quadratic programming before it calls the evaluator.
- Python `box_sso_defaults` includes `trimming.workers`.
- Python `CandidateRegion.updated` and `region_trimming_candidates` have no `geometry_work`
  argument.

## 0.1.0 - 2026-11-30

First release.
