# Changelog

This file covers every DesignOptPy distribution: `designoptpy`, its component packages, and the Box X-Ray application.

## Unreleased

- `hartman3` uses the published weight 35 in row 4, column 3 (was 36). Its minimum is now -3.86278.
  Registered benchmark results that use Hartman (3D) change.
- `michalewicz` rejects a `steepness` that is not a finite real scalar, or whose double is not finite.
  `perm0db` and `permdb` reject a complex `beta`.
- `backtracking_search` raises TypeError for a bool `maximum_step` or `directional_derivative`,
  as `golden_section_search` does for `maximum_step`.
- `optimization_quadratic_programming` and `solve_quadratic_program` raise TypeError for an
  `options` value that is not `ActiveSetOptions` or None, before any callback runs.
- `mma_subproblem` rejects a NaN or infinite asymptote with ValueError.
- `simplex` returns NUMERICAL_ERROR when an artificial-basis cleanup pivot fails, instead of
  raising FloatingPointError.
- `solver_status` always keeps the termination of the solver loop. A fresh final Bayesian
  observation and the final Pareto archive check no longer copy FINAL_FEASIBILITY_FAILED,
  FINAL_OBJECTIVE_THRESHOLD_FAILED, OBJECTIVE_THRESHOLD, or INFEASIBLE into it.
- `StationarityOptions` has no `verify` field. Set `stationarity=None` in the solver options
  (SLP, SQP, MMA, penalty and barrier, `ScipyMinimizeOptions`, `FeasibleStartOptions`) to skip
  the final stationarity check.
- `SqpOptions` rejects `initial_inequality_multipliers` and `initial_equality_multipliers` with
  `use_bfgs=True` or `use_lagrangian_quadratic_formulation=False`, which never read them.
- `ActiveSetOptions.save_tableau` and `print_tableau` are renamed `retain_history` and
  `print_progress`.
- `BayesianIteration.acquisition_uncertainty_kind` is typed `Literal["latent"] | None`, the
  values that the solver reports.
- `BenchmarkDefinition.compensation_is_a_space` is renamed `a_space_mask`.
- `designoptpy.point` exports the callback types `LineSearch`, `GradientFunction`,
  `HessianFunction`, and `ConjugacyCoefficientFunction`.
- `solve` calls the solver of a `SolverSpec` without an options type as `function(problem)` when
  no options value is supplied, in direct, workflow, and refinement calls. Such a solver needs no
  `options` parameter.
- Changed selection of the SVM hyperparameter search (`train_svm_classifier`): every pair that ties the best search score (within `1e-12`) is refitted on all rows, and the refit with the best training balanced accuracy wins, then the larger `C`. Before, the first tied pair won, which could label every training row alike. The selected pair, `search_score`, and predictions can change. Tradeoff: one more SVC fit per tied pair.
- Added `SklearnSvmClassifier.training_score`: the balanced accuracy of a two-class fit on its training rows.
- Renamed `ClassificationPrediction.boundary_distance` to `decision_score`, without an alias.
- Changed the sign of the scores of `SklearnSvmClassifier.predict` for a one-class fit of False: the scores are now positive for True, as in `decision_function`.
- Removed the `"solution"` name of `measure_choice`; use `"performance"`. `find_uncertainty_score` now defaults to `measure_choice="performance"`, so its records store `"performance"`.
- Renamed the protocol `LimitAcquisition` of `designoptpy.surrogate.sampling` to `OptimalSamplingAcquisition`, because optimal sampling also calls it for exploration requests.

## 0.1.0 - 2026-11-30

First release.
