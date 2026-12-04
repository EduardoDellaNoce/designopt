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
- Importing `designoptpy.xray.__main__` no longer runs the X-Ray command line.
  `python -m designoptpy.xray` still runs it.
- A direct assignment to `XRayDomain.physical_lower` or `physical_upper` raises ValueError when
  the new limit crosses the other limit. `configure` checks only the complete new pair.
- An X-Ray quantity given as a mapping without a color takes the record default #EE6677 (was
  pure red), as `QuantityOfInterest` and the workbook reader do.
- The Box X-Ray workbook accepts the `reuse_unchanged_projections` and `batch_across_pairs` rows
  in Other Options. `source_workbook` stays reader-assigned.
- The X-Ray legend keeps one entry per requirement when two requirements share a violation text.

## 0.1.0 - 2026-11-30

First release.
