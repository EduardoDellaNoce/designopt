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
- `numdiff.hessian` accepts `step_size=None`. It infers the step from the second-derivative weights, `epsilon**(1/4)` for the default stencil. The inference previously used first-derivative weights and was undocumented.
- `ContinuousVariableMapping` is frozen. Its normalized node arrays are read-only copies, so a later edit of a caller array or a field assignment cannot change a validated mapping.
- Tightened validation: a wrong option type raises `TypeError` and a wrong value `ValueError`. This changes the error type for non-Boolean switches and non-integer counts of `HitAndRunOptions`, `full_factorial_sample(condensed=...)`, `LatinHypercubeBackendOptions(strength=...)`, the two switches of `integrate_runge_kutta`, `derivative_with_low_pass_filter(startup_polynomial_degree=...)`, and `ConsoleLogging(severity_log_level=...)`. A Boolean is rejected where these expect a number. `ConsoleLogging(True)` and `startup_polynomial_degree=True` were accepted before. NumPy integer scalars are now accepted for these integers.
- `as_integer_array` rejects `timedelta64` data, so `is_valid_component_index` reports a duration group instead of raising `TypeError`.
- Tightened validation: `score_good_options` or `score_bad_options` given with a built-in or default scorer raise `ValueError`. They were silently ignored before.
- `TrussResult.conditioning_estimate` is renamed `condition_number`, because the default exact method gives the condition number itself. `condition_method` still tells exact values from lower bounds.
- `TrussResult.condition_number` is None when the unscaled condition number leaves the float64 range; it was `inf`. The design is still accepted, and the RuntimeWarning then states that the value is unavailable instead of reporting high sensitivity.
- Tightened validation: `read_workbook_model_data` raises `ValueError` for a nonempty `quantity_columns` with a two-sheet workbook. The selection was silently ignored before.
- `optimization_linear_programming` takes no `initial_design` argument. The simplex never used it; pass the bounds after the objective.
- Examples: the quadrotor cost fits (`motor_cost`, `frame_cost`, `esc_cost`, `battery_cost`, `propeller_cost`) take one vector of the property that sets the cost. `QuadrotorComponent.cost_column` names that property.
- Examples: `car_crash_good_geometry` reports a zero-area good region (limit force equal to `E/(d1 + d2)`) with its own message instead of calling the region empty.
- Examples: the disk figure of tutorial 2 states the disk validation count, not `validation_samples` of the sphere part.
- Tooling: a `StageResult` built without a status derives it from the exit status and error, so a nonzero exit is never recorded as `passed`.
- Tooling: the default security scan also covers the example sources.

## 0.1.0 - 2026-11-30

First release.
