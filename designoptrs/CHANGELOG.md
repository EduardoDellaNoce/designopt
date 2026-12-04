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
- Changed selection of the SVM hyperparameter search (`SvmClassifier`): every pair that ties the best search score (within `1e-12`) is refitted on all rows, and the refit with the best training balanced accuracy wins, then the larger `C`. The search no longer stops at the first perfect score. The selected pair, `search_score`, `search_trials`, `estimator_fits`, and predictions can change. Tradeoff: all trials run, and each tied pair costs one more fit.
- Added `SvmFitDiagnostics::training_score` (also in the Python binding and the bridge records): the balanced accuracy of a two-class fit on its training rows.
- Changed `SvmFitDiagnostics::kernel_scale` from `Option<f64>` to `f64`, because every fit sets it.
- Removed the `StepTolerance` and `IterationLimit` variants of `HyperparameterTermination` (and their `"step-tolerance"` and `"iteration-limit"` names in the Python binding and the bridge records). No fit reported them.
- Renamed the trait `LimitSamplingAcquisition` to `OptimalSamplingAcquisition`, because optimal sampling also calls it for exploration requests.
- Changed the error of `train_from_observations` for a NaN in the supplied initial responses from `Evaluation` to `InvalidInput` (a `ValueError` instead of a `RuntimeError` in the Python binding). Evaluator output keeps `Evaluation`.
- Moved the split and leaf settings of `RegressionTreeOptions` into the new `TreeGrowthOptions` (field `tree`), next to `seed`. `EnsembleTreeOptions::tree` is now a `TreeGrowthOptions`, so a forest has no unused per-tree seed. The `tree` option of an ensemble in the Python binding and the bridge rejects `seed`.
- `ModelSelectionOptions::validation` is now the new `ModelSelectionValidation`: the fields of `CrossValidationOptions` without `retain_folds` and `refit_all_rows`, which selection never used. In the Python binding and the bridge, these two keys of the selection `validation` option are now unknown-option errors. A `validation` option without `shuffle` now keeps the selection default `shuffle=False`; before, the binding parsed it with the cross-validation default `shuffle=True`, so the folds and the selection can change.
- An unknown `nonconvergence` option of optimal sampling and Bayesian learning, in the Python binding and the bridge, now names the canonical choices `'use-candidate', 'error'` in its error.
- The input errors of the lessons `surrogate_mapping_equivalence` and `product_family_*` now name the command-line flag, such as `--sample-count`, instead of the DesignOptPy keyword `sample_count`.

## 0.1.0 - 2026-11-30

First release.
